# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared Muse-Glimmer dense decoder (52 layers, SwiGLU MLP, W4A16 head + softcap)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.embedding import PreparedEmbedding, PreparedShardedEmbedding
from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.paged_resume import PreparedResume as _PreparedResume
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import AttentionScratch, PreparedAttention
from .model import decoder_layer, norm
from .steering import steer_residual


@dataclass(frozen=True)
class Scratch:
    embedding: torch.Tensor
    local_embedding: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    mlp_gate_up: torch.Tensor
    mlp_act: torch.Tensor
    mlp_partial: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        tokens: int,
        samples: int,
        device,
        *,
        kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
        buffers=None,
    ) -> Scratch:
        from ignition.preparation.scratch import GraphBufferPool

        if buffers is None:
            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()

        def zeros(shape, dtype=torch.bfloat16):
            return buffers.zeros(shape, dtype)

        local_hidden = config.hidden // shard.world_size
        local_inter = config.intermediate // shard.world_size
        _, _, vocab_width = config.vocabulary_partition(shard)

        embedding = zeros((tokens, config.hidden))
        local_embedding = embedding if shard.world_size == 1 else zeros((tokens, local_hidden))
        normalized = zeros((tokens, config.hidden))

        root_buffers = buffers
        attention_cursor = buffers.fork()
        attention = AttentionScratch.allocate(
            config,
            shard,
            tokens,
            device,
            requests=samples,
            kv_dtype=kv_dtype,
            buffers=attention_cursor,
        )
        feedforward_cursor = buffers.fork()
        mlp_gate_up = feedforward_cursor.zeros((tokens, 2 * local_inter), torch.bfloat16)
        mlp_act = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)
        mlp_partial = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        mlp_output = feedforward_cursor.zeros((tokens, config.hidden), torch.bfloat16)
        root_buffers.join(attention_cursor, feedforward_cursor)

        return cls(
            embedding=embedding,
            local_embedding=local_embedding,
            normalized=normalized,
            attention=attention,
            mlp_gate_up=mlp_gate_up,
            mlp_act=mlp_act,
            mlp_partial=mlp_partial,
            mlp_output=mlp_output,
            hidden=root_buffers.zeros((samples, config.hidden), torch.bfloat16),
            local_logits=root_buffers.zeros((samples, vocab_width), torch.bfloat16),
            logits=root_buffers.zeros((samples, config.vocabulary), torch.bfloat16),
        )

    def rows(self, tokens: int, samples: int) -> Scratch:
        return type(self)(
            embedding=self.embedding[:tokens],
            local_embedding=self.local_embedding[:tokens],
            normalized=self.normalized[:tokens],
            attention=self.attention.rows(tokens),
            mlp_gate_up=self.mlp_gate_up[:tokens],
            mlp_act=self.mlp_act[:tokens],
            mlp_partial=self.mlp_partial[:tokens],
            mlp_output=self.mlp_output[:tokens],
            hidden=self.hidden[:samples],
            local_logits=self.local_logits[:samples],
            logits=self.logits[:samples],
        )


class PreparedFeedForward(torch.nn.Module):
    """SwiGLU with static checkpoint activation scales on both projections."""

    def __init__(
        self,
        weights,
        scratch: Scratch,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        workspace,
    ) -> None:
        super().__init__()
        self.gate_up = prepare_projection(
            scratch.normalized,
            weights.mlp_gate_up,
            scratch.mlp_gate_up,
            session=session,
            name=name + ".gate_up",
            workspace=workspace,
            activation_mode="quantized",
        ).functional(session=session)
        self.down_proj = prepare_projection(
            scratch.mlp_act,
            weights.mlp_down,
            scratch.mlp_partial,
            session=session,
            name=name + ".down_proj",
            workspace=workspace,
            activation_mode="quantized",
        ).functional(session=session)
        self.reduction = (
            None
            if runtime is None
            else PreparedAllReduce(
                scratch.mlp_partial,
                scratch.mlp_output,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".reduce",
            ).functional(session=session)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        projected = self.gate_up(flat)
        gate, up = projected.chunk(2, dim=-1)
        act = (F.silu(gate) * up).contiguous()
        out = self.down_proj(act)
        if self.reduction is not None:
            out = self.reduction(out)
        return out.view_as(hidden_states)


class PreparedDecoder:
    def __init__(
        self,
        weights,
        scratch: Scratch,
        metadata,
        pool,
        *,
        mode: str,
        runtime,
        embedding_runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        workspace,
        buffers=None,
        scoring=None,
        vocabulary_parallel: bool = False,
        vision=None,
    ) -> None:
        self.vocabulary_parallel = bool(vocabulary_parallel)
        self.weights = weights
        self.steering = getattr(weights, "steering", None)
        self.scratch = scratch
        self.metadata = metadata
        self.pool = pool
        self.mode = mode
        self.vision = vision if mode == "prefill" else None
        c = weights.config.text
        if weights.shard.world_size == 1:
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.embedding,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            ).functional(session=session, dynamic_inputs=True)
        else:
            self.embedding = PreparedShardedEmbedding(
                weights.embedding,
                metadata.token_ids,
                scratch.local_embedding,
                scratch.embedding,
                runtime=embedding_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".embedding",
                num_rows=metadata.live_counts[:1],
            ).functional(session=session, dynamic_inputs=True)
        self.embedding_norm = norm("rms", dimension=c["hidden_size"], eps=c["rms_norm_eps"], with_scale=False)
        self.layers = []
        for index, w in enumerate(weights.layers):
            prefix = f"{name}.layer{index}"
            attention = PreparedAttention(
                index,
                w,
                weights.config,
                weights.shard,
                scratch.normalized,
                scratch.attention,
                metadata,
                pool,
                mode=mode,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".attention",
                workspace=workspace,
                buffers=buffers,
            )
            feedforward = PreparedFeedForward(
                w,
                scratch,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=prefix + ".mlp",
                workspace=workspace,
            )
            self.layers.append(decoder_layer(weights.config, w, attention, feedforward))
        self.norm = norm("rms", weights.norm, dimension=c["hidden_size"], eps=c["rms_norm_eps"])
        self.target_layers = () if weights.draft is None else weights.config.draft.target_layers
        self.context_capture = None
        if self.target_layers:
            from hyperflare_recipes.components.dflash2 import PreparedContextCapture

            self.context_capture = PreparedContextCapture(
                metadata,
                len(self.target_layers) * c["hidden_size"],
                weights.config.draft.attention.window,
                compact_prefill=mode == "prefill",
            ).functional()
        self.auxiliary_shape = (
            (scratch.embedding.shape[0], 0)
            if self.context_capture is None
            else self.context_capture.shape
        )
        self.auxiliary = (
            None
            if self.context_capture is None
            else torch.zeros(self.auxiliary_shape, dtype=torch.bfloat16, device=scratch.embedding.device)
        )
        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                scratch.embedding,
                weights.head,
                vocabulary=weights.config.vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".prompt",
            )
        )
        if self.scoring is not None:
            self.scoring.parts = [
                (
                    start,
                    count,
                    SoftcappedProjection(projection, c["output_multiplier"], c["final_logit_softcapping"]),
                    reduction,
                )
                for start, count, projection, reduction in self.scoring.parts
            ]
        self.head = PreparedVocabularyProjection(
            scratch.hidden,
            weights.head,
            scratch.local_logits,
            scratch.local_logits if self.vocabulary_parallel else scratch.logits,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            gather=not self.vocabulary_parallel,
            buffers=buffers,
            workspace=workspace,
        ).functional(session=session)
        self.local_logits = (
            scratch.local_logits
            if (self.vocabulary_parallel or weights.shard.world_size > 1)
            else scratch.logits
        )
        self.output_multiplier = float(c["output_multiplier"])
        self.softcap = float(c["final_logit_softcapping"])

    def release_outputs(self) -> None:
        self.scratch = None
        self.auxiliary = None
        self.metadata = None
        self.local_logits = None

    def __call__(self, metadata=None):
        m = self.metadata if metadata is None else metadata
        token_scale = getattr(m, "steering_scale", None)
        if self.steering is not None and token_scale is None:
            raise ValueError("steering-enabled Muse-Glimmer decoder requires per-token steering scale metadata")
        if token_scale is not None and (
            token_scale.dtype != torch.float32
            or token_scale.ndim != 2
            or token_scale.shape[1] != 1
        ):
            raise ValueError(
                "Muse-Glimmer steering_scale must be FP32 [tokens, 1], got "
                f"{token_scale.dtype} {tuple(token_scale.shape)}"
            )
        hidden = self.embedding_norm(
            self.embedding(token_ids=m.token_ids, num_rows=m.live_counts[:1])
        )
        if self.vision is not None:
            self.vision.inject(m, hidden)
        if self.steering is not None and token_scale.shape[0] != hidden.shape[0]:
            raise ValueError(
                f"Muse-Glimmer steering_scale rows ({token_scale.shape[0]}) must match "
                f"hidden token rows ({hidden.shape[0]})"
            )
        capture = None if self.context_capture is None else self.context_capture.begin(m)
        records = [] if self.mode == "verify" else None
        for index, layer in enumerate(self.layers):
            layer_records = [] if records is not None else None
            layer.self_attn._active_metadata = m
            layer.self_attn._active_records = layer_records
            try:
                hidden = layer(hidden)
            finally:
                layer.self_attn._active_metadata = None
                layer.self_attn._active_records = None
            if self.steering is not None:
                hidden = steer_residual(hidden, self.steering.layers.get(index), token_scale)
            if records is not None:
                records.append(layer_records[0] if layer_records else None)
            if capture is not None and index in self.target_layers:
                column = self.target_layers.index(index) * hidden.shape[-1]
                capture = self.context_capture(capture, hidden, column)
        auxiliary = None if capture is None else capture[0]
        if self.scoring is not None:
            normalized = self.norm(hidden)
            self.scoring(normalized)
            sampled = normalized[m.sample_indices].contiguous()
        else:
            sampled = self.norm(hidden[m.sample_indices]).contiguous()
        logits = self.head(sampled)
        logits = torch.tanh(logits * self.output_multiplier / self.softcap) * self.softcap
        return sampled, logits, auxiliary, records

    def commit(self, counts: torch.Tensor, records=None, metadata=None) -> None:
        if records is None:
            return
        for layer, record in zip(self.layers, records, strict=True):
            if record is not None:
                layer.self_attn.commit(counts, record, metadata=metadata)

    def scratch_tensors(self):
        return tuple(layer.self_attn.scratch_tensors() for layer in self.layers)


class SoftcappedProjection:
    def __init__(self, projection, multiplier: float, softcap: float) -> None:
        self.projection = projection
        self.multiplier = float(multiplier)
        self.softcap = float(softcap)

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        value = self.projection(source)
        return torch.tanh(value * self.multiplier / self.softcap) * self.softcap


class PreparedResume(_PreparedResume):
    def __init__(self, weights, *args, **kwargs) -> None:
        super().__init__(weights, *args, **kwargs)
        c = weights.config.text
        self.projection = SoftcappedProjection(
            self.projection, c["output_multiplier"], c["final_logit_softcapping"]
        )
