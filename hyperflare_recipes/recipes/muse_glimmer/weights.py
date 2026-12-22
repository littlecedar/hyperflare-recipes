# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the text projections for each rank from the mixed ModelOpt checkpoint."""

from dataclasses import dataclass, replace

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader, transient_storage_context
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import ModelConfig, PREFIX

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


@weight_container(("qkv", "output", "input_norm", "post_attention_norm", "pre_feedforward_norm",
                   "post_feedforward_norm", "mlp_gate_up", "mlp_down"))
@dataclass(frozen=True)
class LayerWeights:
    qkv: object
    output: object
    input_norm: torch.Tensor
    post_attention_norm: torch.Tensor
    pre_feedforward_norm: torch.Tensor
    post_feedforward_norm: torch.Tensor
    mlp_gate_up: object
    mlp_down: object


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: object
    layers: tuple[LayerWeights, ...]
    allocated_bytes: int
    draft: object | None = None
    vision: object | None = None
    steering: object | None = None
    scale_scratch: tuple = ()

    @classmethod
    def load(
        cls,
        manifest,
        device,
        *,
        shard,
        progress=None,
        core_storage=None,
        draft_snapshot=None,
        vision: bool = False,
        steering_sidecar: str | None = None,
    ):
        config = ModelConfig.load(manifest.metadata_path)
        first, last, width = config.vocabulary_partition(shard)
        if draft_snapshot is not None:
            from .draft_config import DraftConfig
            config = replace(config, draft=DraftConfig.load(draft_snapshot, config))
        before = allocated_tensor_bytes(device)
        with transient_storage_context(core_storage), GlimmerLoader(
            manifest, device, prefixes=(PREFIX + ".", "lm_head."), progress=progress
        ) as loader:
            embedding = loader.load_embedding(config, shard)
            norm = loader.load_tensor(PREFIX + ".norm.weight", dtype=torch.bfloat16)
            head = loader.load_head(first, last, width)
            if head.out_features != width:
                raise ValueError("The Glimmer head must match the padded vocabulary partition")
            layers = tuple(loader.load_layer(i, config, shard) for i in range(config.layers))
        draft = None
        if draft_snapshot is not None:
            from .draft_weights import load_draft
            with transient_storage_context(core_storage):
                draft = load_draft(draft_snapshot, config.draft, device, shard, progress=progress)
        vision_weights = None
        if vision:
            from .vision import VisionWeights

            with transient_storage_context(core_storage):
                vision_weights = VisionWeights.load(manifest, config, device, progress=progress)
        steering = None
        if steering_sidecar is not None:
            from .steering import SteeringSidecar

            steering = SteeringSidecar.load(
                steering_sidecar,
                device,
                hidden_size=config.hidden,
                layer_count=config.layers,
            )
        return cls(
            config,
            shard,
            embedding,
            norm,
            head,
            layers,
            allocated_tensor_bytes(device) - before,
            draft=draft,
            vision=vision_weights,
            steering=steering,
        )


class GlimmerLoader(DirectWeightLoader):
    def load_head(self, first, last, width):
        """Both ranks need the same output width, including the final vocabulary tail."""
        return self.load_linear_group(("lm_head",), row_ranges=((first, last),), row_alignment=width)

    def load_embedding(self, config, shard):
        """Materialize the BF16 lookup table in bounded chunks using both NVFP4 scales."""
        prefix = PREFIX + ".embed_tokens"
        vocab, hidden = config.vocabulary, config.hidden
        source = self._sources[f"{prefix}.weight"]
        scale = self._sources[f"{prefix}.weight_scale"]
        scale2 = self._sources[f"{prefix}.weight_scale_2"]
        if (source.dtype != torch.uint8 or source.shape != (vocab, hidden // 2)
                or scale.dtype != torch.float8_e4m3fn or scale.shape != (vocab, hidden // 16)
                or scale2.dtype != torch.float32 or scale2.numel() != 1
                or not bool((torch.isfinite(scale2) & (scale2 > 0)).all())):
            raise ValueError(f"{prefix}: invalid W4A16_NVFP4 embedding storage")
        gain = float(scale2.item())
        first, last = shard.partition(hidden, alignment=16)
        source = source[:, first // 2:last // 2]
        scale = scale[:, first // 16:last // 16]
        hidden = last - first
        out = persistent_empty((vocab, hidden), dtype=torch.bfloat16, device=self.device)
        lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=self.device)
        chunk_rows = 4096
        w_buf = torch.empty((chunk_rows, hidden // 2), dtype=torch.uint8, device=self.device)
        s_buf = torch.empty((chunk_rows, hidden // 16), dtype=torch.float8_e4m3fn, device=self.device)
        for start in range(0, vocab, chunk_rows):
            rows = min(chunk_rows, vocab - start)
            w = w_buf[:rows]
            s = s_buf[:rows]
            self._copy(w, source[start:start + rows], numeric=False)
            self._copy(s, scale[start:start + rows], numeric=False)
            self._session.flush()
            lo = lut[(w & 0x0F).to(torch.int64)]
            hi = lut[((w >> 4) & 0x0F).to(torch.int64)]
            deq = torch.stack((lo, hi), dim=-1).view(rows, hidden // 16, 16)
            out[start:start + rows].copy_(
                (deq * (s.float() * gain).unsqueeze(-1)).reshape(rows, hidden).to(torch.bfloat16)
            )
        record_numeric_tensor(out)
        return out

    def load_layer(self, index, config, shard):
        a = config.attention(index)
        q = shard.partition(a.heads * a.key_dim, alignment=a.key_dim)
        kv = shard.partition(a.kv_heads * a.key_dim, alignment=a.key_dim)
        intermediate = shard.partition(config.intermediate, alignment=128)
        base = f"{PREFIX}.layers.{index}"
        # The loader checks both calibration scales before joining projection rows.
        qkv = self.load_linear_group(tuple(
            f"{base}.self_attn.{name}_proj" for name in ("q", "k", "v", "gate")
        ), row_ranges=(q, kv, kv, q))
        output = self.load_linear(base + ".self_attn.o_proj", columns=q)
        norms = self.load_tensors(tuple(
            f"{base}.{name}_layernorm.weight"
            for name in ("input", "post_attention", "pre_feedforward", "post_feedforward")
        ))
        gate_up = self.load_linear_group(
            (base + ".mlp.gate_proj", base + ".mlp.up_proj"), row_ranges=(intermediate, intermediate)
        )
        down = self.load_linear(base + ".mlp.down_proj", columns=intermediate)
        return LayerWeights(qkv, output, *norms, gate_up, down)
