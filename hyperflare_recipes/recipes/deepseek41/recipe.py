# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 Flash checkpoint, parameters, and tensor-parallel memory geometry."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ignition import planning
from ignition.declaration import (
    Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange, SpeculativeMethod,
)
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    ExpertScaleCompressionParameters,
    NativeDenseActivationsParameters,
    StreamOverlapParameters,
    TieredMoeOffloadParameters,
)
from .config import DFLY2_ALLOW_PATTERNS, DFLY2_DRAFT_DIRECTORY, DFLY2_REPOSITORY, DFLY2_REVISION, replicated_attention_bytes
from .tp3_policy import DeepSeek41TP3Policy


def _steering_sidecar_fingerprint(path: str | Path | None) -> str | None:
    """Return full SHA-256 hex digest of ``steering_sidecar`` bytes (or missing marker)."""
    if path is None:
        return None
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        return hashlib.sha256(resolved.read_bytes()).hexdigest()
    return f"missing:{resolved}"

_TRELLISMX_HEADROOM_OVERHEAD = 4 << 30
_STANDARD_HEADROOM_OVERHEAD = 8 << 30
_DS41_WORLD_SIZES = (1, 2, 3, 4, 6)


def _rank_costs_table(
    state_row_bytes: int,
    *,
    low_overhead_worlds: tuple[int, ...] = (1,),
    worlds: tuple[int, ...] = _DS41_WORLD_SIZES,
) -> MappingProxyType[int, RankCosts]:
    return MappingProxyType({
        world: RankCosts(
            state_row_bytes,
            113_920,
            _TRELLISMX_HEADROOM_OVERHEAD if world in low_overhead_worlds else _STANDARD_HEADROOM_OVERHEAD,
        )
        for world in worlds
    })


@dataclass(frozen=True)
class DeepSeek41Checkpoint(Checkpoint):
    """DeepSeek V4.1 checkpoint carrying authoritative TrellisMX, EXL3, or pre-encoded MXFP4 CSF metadata."""

    trellismx_sidecar_bytes: int | None = None
    preencoded_mxfp4_csf: bool = False
    exl3_codebook: str | None = None
    exl3_replicated_bytes: int = 0
    exl3_draft_replicated_bytes: int = 0
    exl3_estimate: Any | None = None


def _trellismx_sidecar_bytes(checkpoint: Checkpoint | None) -> int | None:
    return getattr(checkpoint, "trellismx_sidecar_bytes", None)


def _is_exl3_checkpoint(checkpoint: Checkpoint | None) -> bool:
    return getattr(checkpoint, "exl3_codebook", None) is not None


def _preencoded_mxfp4_csf(checkpoint: Checkpoint | None) -> bool:
    return bool(getattr(checkpoint, "preencoded_mxfp4_csf", False))


def _resolve_dfly2_checkpoint(snapshot, plan) -> tuple[str, bool]:
    from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

    local = Path(snapshot) / DFLY2_DRAFT_DIRECTORY
    if has_draft_checkpoint_files(local, allow_sharded=True):
        return str(local), True
    from huggingface_hub import snapshot_download

    return (
        str(
            snapshot_download(
                DFLY2_REPOSITORY,
                revision=DFLY2_REVISION,
                cache_dir=plan.hub_cache,
                allow_patterns=DFLY2_ALLOW_PATTERNS,
            )
        ),
        False,
    )


@dataclass(frozen=True)
class _DeepSeek41OffloadParameters(TieredMoeOffloadParameters):
    def status_parts(self, context: ParameterContext) -> list[str]:
        if (
            self.enabled
            and self.default_multi_gpu_predictor is None
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            return replace(self, default_multi_gpu_predictor="none").status_parts(context)
        return super().status_parts(context)


@dataclass(frozen=True)
class _DeepSeek41ScaleCompressionParameters(ExpertScaleCompressionParameters):
    """Clear the implicit CSF default only when the checkpoint declares no scale-compressed encoding (EXL3)."""

    def is_implicit_default(self, context: ParameterContext) -> bool:
        return (
            super().is_implicit_default(context)
            and context.checkpoint is not None
            and not context.checkpoint.scale_compressed_device_bytes
        )


@dataclass(frozen=True)
class DeepSeek41Parameters(RecipeParameters):
    """Preparation parameters for DeepSeek V4.1 Flash."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    stream_overlap: StreamOverlapParameters = StreamOverlapParameters()
    expert_scale_compression: ExpertScaleCompressionParameters = _DeepSeek41ScaleCompressionParameters(
        encoding="csf", implicit_default=True,
    )
    tiered_moe_offload: TieredMoeOffloadParameters = _DeepSeek41OffloadParameters(
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("nvfp4", "mxfp8"),
        draft_body_choices=("mxfp8",),
        markov_head_choices=("nvfp4", "fp8"),
    )
    mla_compute_mode: str = param(
        "bf16",
        flag="--mla-compute-mode",
        group="advanced options",
        choices=("auto", "bf16"),
        scope=ParameterScope.COMBINE,
        repro_always=True,
        help="constrain MLA arithmetic while retaining packed KV storage and compatible kernel tuning",
    )
    vocabulary_parallel_sampling: bool = param(
        False,
        flag="--vocabulary-parallel-sampling",
        group="advanced options",
        scope=ParameterScope.COMBINE,
        manifest_key="speculation.vocabulary_parallel_sampling",
        requires_speculation=True,
        default_label="full-vocabulary sampling",
        help="prepare vocabulary-sharded DSpark proposals and block rejection sampling",
        status_label=lambda v: "vocabulary-parallel block sampling" if v else None,
        in_dict=False,
    )
    row_shard_prefill: bool = param(
        False,
        flag="--row-shard-prefill",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="full-row all-reduce",
        help="reduce eligible prefill branch outputs into one contiguous row shard per rank,"
             " run row-local residual mixing on that shard, and gather normalized branch inputs back to full rows",
        status_label=lambda v: "row-sharded prefill" if v else None,
    )
    row_shard_attention: bool = param(
        False,
        flag="--row-shard-attention",
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        default_label="off",
        help="also run eligible prefill attention layers on each rank's row shard using"
             " replicated attention projections and KV gathers; requires --row-shard-prefill",
        status_label=lambda v: "row-sharded attention" if v else None,
    )
    steering_sidecar: str | None = param(
        None,
        flag="--steering-sidecar",
        metavar="PATH",
        value_type=str,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        help="path to a safetensors steering sidecar (core_parameters.steering_scale in [0, 1]) or a GLP v3 hc_fold_pre_engram GGUF control vector (core_parameters.steering_scale in [0, 4])",
        status_label=lambda v: f"steering sidecar ({Path(v).name})" if v else None,
    )
    packed_prefill: bool = param(
        False,
        flag="--packed-prefill",
        boolean_optional=True,
        group="advanced options",
        scope=ParameterScope.COMBINE,
        default_label="off",
        help="prepare packed multi-request text-only terminal prefill graphs for concurrent"
             " short and prefix-warmed prompt bursts",
        status_label=lambda v: "packed prefill" if v else None,
    )
    resident_max_concurrency: int | None = param(
        None,
        flag="--resident-max-concurrency",
        metavar="N",
        value_type=int,
        group="advanced options",
        scope=ParameterScope.DEPLOYMENT,
        help="override --max-concurrency (and scale explicit speculative budgets) on non-offload"
             " resident entries in a unified offload+resident export",
        status_label=lambda v: f"resident max concurrency {v}" if v is not None else None,
        in_dict=False,
    )
    # Recipe capability constraints (never CLI flags or manifest entries).
    # Single-host PCIe TP=3 requires TP=3 support in b12x DcpAllToAll; cross-host RoCE ranks
    # (multi_host=True, including SM121 GB10 hosts) use roce_oneshot collectives, which support
    # TP3 alongside TP4/TP6.
    vocabulary_parallel_world_sizes: tuple[int, ...] = (2, 4, 6)
    row_shard_prefill_world_sizes: tuple[int, ...] = (2, 4)

    @staticmethod
    def _pcie_dcp_supports_tp3() -> bool:
        try:
            from b12x.comm.pcie.pcie_dcp_a2a import SUPPORTED_WORLD_SIZES
            return 3 in SUPPORTED_WORLD_SIZES
        except Exception:
            return False

    def _allowed_vocabulary_parallel_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        sizes = list(self.vocabulary_parallel_world_sizes)
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            sizes.append(3)
        if self.tiered_moe_offload.enabled and not (
            self.speculation is not None and self.speculation.method == "dfly2"
        ):
            sizes.append(1)
        return tuple(sorted(set(sizes)))

    def _allowed_row_shard_prefill_world_sizes(self, context: ParameterContext) -> tuple[int, ...]:
        if (
            self.multi_host
            or (context.gpus and all(gpu.capability == (12, 1) for gpu in context.gpus))
            or self._pcie_dcp_supports_tp3()
        ):
            return tuple(sorted({3, *self.row_shard_prefill_world_sizes}))
        return self.row_shard_prefill_world_sizes

    def _is_unified_offload_export(self, context: ParameterContext) -> bool:
        return (
            self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.offload_only
            and getattr(context, "command", None) == "export"
        )

    def __post_init__(self):
        if type(self.row_shard_prefill) is not bool:
            raise TypeError("row_shard_prefill must be a boolean")
        if type(self.row_shard_attention) is not bool:
            raise TypeError("row_shard_attention must be a boolean")
        if type(self.packed_prefill) is not bool:
            raise TypeError("packed_prefill must be a boolean")
        if self.resident_max_concurrency is not None and (
            isinstance(self.resident_max_concurrency, bool)
            or not isinstance(self.resident_max_concurrency, int)
            or self.resident_max_concurrency < 1
        ):
            raise ValueError("resident_max_concurrency must be a positive integer")
        if self.vocabulary_parallel_sampling and (
            self.speculation is None or self.speculation.draft_tokens < 1
        ):
            raise ValueError("vocabulary-parallel sampling requires positive learned draft depth")
        if self.vocabulary_parallel_sampling and self.draft_quantization.markov_head_quantization == "nvfp4":
            raise ValueError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")

    @staticmethod
    def _is_single_gpu_probe(gpus: tuple[Any, ...]) -> bool:
        """Return whether ``gpus`` is Ignition auto-selection probing one device (replicated or TP=1)."""
        return bool(gpus) and len({gpu.index for gpu in gpus}) == 1

    def resolve_policy(
        self,
        context: ParameterContext | None = None,
        *,
        world_size: int | None = None,
        trellismx: bool | None = None,
    ) -> DeepSeek41TP3Policy:
        """Resolve the typed SM120 / TP=1..4 (MXFP4 & TrellisMX) memory, prefill, and decode policy."""
        world = world_size if world_size is not None else (
            context.world_size if context is not None and context.world_size is not None else 4
        )
        gpus = () if context is None else tuple(context.gpus or ())
        is_sm103 = bool(gpus and all(gpu.capability == (10, 3) for gpu in gpus))
        is_roce = bool(gpus and all(gpu.capability == (12, 1) for gpu in gpus))
        is_trellismx = (
            bool(trellismx)
            if trellismx is not None
            else (
                context is not None
                and not _is_exl3_checkpoint(context.checkpoint)
                and _trellismx_sidecar_bytes(context.checkpoint) is not None
            )
        )
        resident_budget = min((gpu.total_bytes for gpu in gpus), default=None)
        lcm_shards = None if context is None else getattr(context, "lcm_shards", None)
        multi_tp = bool(lcm_shards is not None and int(lcm_shards) != int(world))
        offload_enabled = bool(self.tiered_moe_offload.enabled)
        shared_extents = bool(not offload_enabled and self.tiered_moe_offload.uses_shared_extents)
        spec = self.speculation
        return DeepSeek41TP3Policy.resolve(
            world_size=world,
            prefill_chunk_size=self.prefill_chunk,
            row_shard_prefill=self.row_shard_prefill,
            row_shard_attention=self.row_shard_attention,
            packed_prefill=self.packed_prefill,
            vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
            stream_overlap=self.stream_overlap.enabled,
            dspark=spec is not None,
            mtp_only=bool(spec and spec.mtp_only),
            is_dfly2=bool(spec and spec.method == "dfly2"),
            is_sm103=is_sm103,
            is_roce=is_roce,
            tiered_offload=offload_enabled,
            shared_extents=shared_extents,
            multi_tp=multi_tp,
            trellismx=is_trellismx,
            speculative_graph_budget=int(spec.graph_budget) if (spec is not None and spec.graph_budget is not None) else 64,
            resident_budget_bytes=resident_budget,
        )

    def filter_world_sizes(self, world_sizes: tuple[int, ...], context: ParameterContext) -> tuple[int, ...]:
        sizes = super().filter_world_sizes(world_sizes, context)
        is_trellismx = _trellismx_sidecar_bytes(context.checkpoint) is not None
        is_exl3 = _is_exl3_checkpoint(context.checkpoint)
        is_sm103 = bool(context.gpus and all(gpu.capability == (10, 3) for gpu in context.gpus))
        if is_exl3:
            # EXL3 MUL1 Hadamard blocks (128 channels) require moe_intermediate_size (2304) % (size * 128) == 0.
            sizes = tuple(size for size in sizes if 2304 % (size * 128) == 0)
            if context.gpus:
                eligible_gpus = tuple(gpu for gpu in context.gpus if gpu.capability != (10, 3))
                if not eligible_gpus:
                    raise UsageError(
                        "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                    )
                if len(eligible_gpus) < len(context.gpus):
                    # On mixed SM103 + SM120/SM121 hosts, cap automatic world sizes to the eligible
                    # non-SM103 devices and skip smaller sizes that cannot fit on any eligible subset
                    # so Ignition does not fall back to mixing an SM103 device into a smaller group.
                    sizes = tuple(size for size in sizes if size <= len(eligible_gpus))
                    if context.recipe is not None and context.checkpoint is not None:
                        viable: list[int] = []
                        for size in sizes:
                            fitting_count = 0
                            for gpu in eligible_gpus:
                                try:
                                    if planning.fit(
                                        context.recipe,
                                        context.checkpoint,
                                        (gpu,) * size,
                                        parameters=self,
                                        explicit_flags=context.explicit_flags,
                                    ).fits:
                                        fitting_count += 1
                                        if fitting_count >= size:
                                            viable.append(size)
                                            break
                                except UsageError:
                                    continue
                        if viable:
                            sizes = tuple(viable)
        if not self.tiered_moe_offload.enabled:
            if not is_sm103 and not is_exl3:
                sizes = tuple(size for size in sizes if size != 1)
            if not is_trellismx and not is_exl3:
                sizes = tuple(size for size in sizes if size != 2)
        if self.vocabulary_parallel_sampling:
            allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_vocab)
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
            sizes = tuple(size for size in sizes if size in allowed_row_shard)
        return sizes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if _is_exl3_checkpoint(context.checkpoint):
            # Reject multi-GPU selections that include any SM103 device. Single-GPU probes from
            # Ignition automatic selection are disqualified via adjust_headroom_bytes so mixed
            # SM120/SM121 + SM103 hosts can still select eligible GPUs; homogeneous or explicit
            # single-GPU SM103 selections are rejected in filter_world_sizes and prepare().
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not self._is_single_gpu_probe(context.gpus)
            ):
                raise UsageError(
                    "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
                )
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for DeepSeek V4.1 EXL3 checkpoints")
            if self.tiered_moe_offload.extents_dir is not None:
                raise UsageError("--offload-extents-dir is not supported for DeepSeek V4.1 EXL3 checkpoints")
            exl3_world = self.tensor_parallel if self.tensor_parallel is not None else context.world_size
            if exl3_world is not None and 2304 % (exl3_world * 128) != 0:
                raise UsageError(
                    f"DeepSeek V4.1 EXL3 requires world size dividing moe_intermediate_size/128 "
                    f"(got TP={exl3_world}; supported: 1, 2, 3, 6)"
                )
        if self.speculation is not None and self.speculation.method == "dfly2":
            if self.speculation.draft_tokens < 1:
                raise UsageError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if self.speculation.draft_tokens > 5:
                raise UsageError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.vocabulary_parallel_sampling:
                raise UsageError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.draft_quantization.markov_head_quantization is not None:
                raise UsageError("DeepSeek V4.1 DFly2 has no Markov transition head")
        elif self.draft_quantization.draft_body_quantization is not None:
            raise UsageError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        if self.vocabulary_parallel_sampling:
            if self.speculation is None or self.speculation.draft_tokens < 1:
                raise UsageError("vocabulary-parallel sampling requires positive learned draft depth")
            if self.draft_quantization.markov_head_quantization == "nvfp4":
                raise UsageError("vocabulary-parallel sampling requires BF16 or row-scaled FP8 Markov weights")
            if context.world_size is not None:
                allowed_vocab = self._allowed_vocabulary_parallel_world_sizes(context)
                if context.world_size not in allowed_vocab:
                    allowed = " or ".join(map(str, allowed_vocab))
                    raise UsageError(
                        f"--vocabulary-parallel-sampling has no TP{context.world_size} gather; select {allowed} GPUs"
                    )
        if self.steering_sidecar is not None:
            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            if context.world_size == 1 and any(gpu.capability == (10, 3) for gpu in context.gpus):
                raise UsageError("reference SM103 preparation does not support --steering-sidecar")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise UsageError("--row-shard-attention requires --row-shard-prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill and not self._is_unified_offload_export(context):
            raise UsageError("--enable-offload cannot accompany --row-shard-prefill")
        if self.row_shard_prefill and not self._is_unified_offload_export(context):
            if context.world_size is not None:
                if context.world_size < 2:
                    raise UsageError("--row-shard-prefill requires tensor parallelism")
                allowed_row_shard = self._allowed_row_shard_prefill_world_sizes(context)
                if context.world_size not in allowed_row_shard:
                    supported = ", ".join(map(str, allowed_row_shard))
                    raise UsageError(
                        f"--row-shard-prefill is not supported at TP{context.world_size} for {context.alias};"
                        f" supported tensor-parallel sizes: {supported}"
                    )
            if (
                any(gpu.capability == (10, 3) for gpu in context.gpus)
                and not (_is_exl3_checkpoint(context.checkpoint) and self._is_single_gpu_probe(context.gpus))
            ):
                raise UsageError("--row-shard-prefill is not qualified on SM103; select SM120 or SM121 GPUs")
        if _preencoded_mxfp4_csf(context.checkpoint):
            if self.tiered_moe_offload.enabled:
                raise UsageError("--enable-offload is not supported for pre-encoded MXFP4 CSF checkpoints")
            lcm_shards = getattr(context, "lcm_shards", None)
            if self.tiered_moe_offload.extents_dir is not None and (lcm_shards is None or int(lcm_shards) <= 1):
                raise UsageError("--offload-extents-dir is not supported for pre-encoded MXFP4 CSF checkpoints")

    def _supports_shared_extents_gpus(self, context: ParameterContext) -> bool:
        """True when context GPUs are unspecified or all support SM120/SM121 shared extents."""
        gpus = tuple(getattr(context, "gpus", None) or ())
        return not gpus or self.tiered_moe_offload.supports_gpus(gpus)

    def _uses_canonical_resident_csf(self, context: ParameterContext) -> bool:
        """True when resident canonical LCM shared-extent MXFP4 keeps per-TP CSF scales."""
        lcm_shards = getattr(context, "lcm_shards", None)
        is_resident_budget = (
            not self.tiered_moe_offload.enabled
            or self._is_unified_offload_export(context)
        )
        return (
            is_resident_budget
            and self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
            and lcm_shards is not None
            and int(lcm_shards) > 1
            and self.expert_scale_compression.encoding == "csf"
            and not _is_exl3_checkpoint(getattr(context, "checkpoint", None))
            and _trellismx_sidecar_bytes(getattr(context, "checkpoint", None)) is None
        )

    def unified_export_entries(
        self, context: ParameterContext, *, kernel_cache, staging_dir=None,
    ):
        entries = super().unified_export_entries(
            context, kernel_cache=kernel_cache, staging_dir=staging_dir,
        )
        if entries is None or (not self.row_shard_prefill and self.resident_max_concurrency is None):
            return entries
        adjusted = []
        for entry in entries:
            child_params = entry.parameters
            strip_flags = list(entry.strip_flags)
            extra_args = list(entry.extra_args)
            if self.resident_max_concurrency is not None:
                strip_flags.append("--resident-max-concurrency")
                child_params = replace(child_params, resident_max_concurrency=None)
            if child_params.tiered_moe_offload.enabled:
                if self.row_shard_prefill:
                    child_params = replace(
                        child_params,
                        row_shard_prefill=False,
                        row_shard_attention=False,
                    )
                    strip_flags.extend(("--row-shard-prefill", "--row-shard-attention"))
            elif self.resident_max_concurrency is not None:
                target_mc = int(self.resident_max_concurrency)
                base_mc = int(child_params.max_concurrency)
                spec = child_params.speculation
                if spec is not None and base_mc > 0 and target_mc != base_mc:
                    new_cap = (
                        max(spec.draft_tokens + 1, (spec.token_capacity * target_mc + base_mc - 1) // base_mc)
                        if spec.token_capacity is not None
                        else None
                    )
                    new_budget = (
                        max(1, (spec.graph_budget * target_mc + base_mc - 1) // base_mc)
                        if spec.graph_budget is not None
                        else None
                    )
                    spec = replace(spec, token_capacity=new_cap, graph_budget=new_budget)
                child_params = replace(child_params, max_concurrency=target_mc, speculation=spec)
                strip_flags.extend((
                    "--max-concurrency",
                    "--speculative-token-capacity",
                    "--speculative-graph-budget",
                ))
                extra_args.extend(("--max-concurrency", str(target_mc)))
                if spec is not None and spec.token_capacity is not None:
                    extra_args.extend(("--speculative-token-capacity", str(spec.token_capacity)))
                if spec is not None and spec.graph_budget is not None:
                    extra_args.extend(("--speculative-graph-budget", str(spec.graph_budget)))
            adjusted.append(replace(
                entry,
                parameters=child_params,
                strip_flags=tuple(dict.fromkeys(strip_flags)),
                extra_args=tuple(extra_args),
            ))
        return tuple(adjusted)

    def adjust_headroom_bytes(self, headroom_bytes: int, context: ParameterContext) -> int:
        headroom_bytes = super().adjust_headroom_bytes(headroom_bytes, context)
        if (
            _is_exl3_checkpoint(context.checkpoint)
            and any(gpu.capability == (10, 3) for gpu in context.gpus)
        ):
            # Mark SM103 probes non-fitting during automatic selection on mixed hosts.
            return max(headroom_bytes, max(gpu.free_bytes for gpu in context.gpus) + 1)
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 2
            and _trellismx_sidecar_bytes(context.checkpoint) is not None
        ):
            # TP=2 resident 2.35 bpw TrellisMX keeps ~1.95 GiB free before tuning; _TUNING_GROWTH_BYTES
            # (1 GiB) already reserves physical headroom while plan.reserve_bytes still adds on top.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and not self.tiered_moe_offload.uses_shared_extents
            and context.world_size == 3
            and self.expert_scale_compression.encoding == "csf"
            and _trellismx_sidecar_bytes(context.checkpoint) is None
            and self.resolve_policy(context).memory.tight_vram_export
        ):
            # TP=3 all-resident (HOT=384) CSF MXFP4 on 96 GiB SM120 GPUs reserves physical
            # headroom via tight tuning growth + VMM scratch splitting; drop base planning
            # headroom so large chunks (up to PREFILL=18432) preserve >= 2.1M KV tokens.
            return 0
        if (
            not self.tiered_moe_offload.enabled
            and context.world_size == 4
            and self.tiered_moe_offload.uses_shared_extents
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.gpus
            and all(
                gpu.capability == (12, 0) and not getattr(gpu, "integrated", False)
                for gpu in context.gpus
            )
            and min(gpu.total_bytes for gpu in context.gpus) <= (100 << 30)
        ):
            # TP=4 shared-slab MXFP4 on 96 GiB discrete SM120 GPUs keeps ~2.72 GiB free before
            # tuning at concurrency 64; _TUNING_GROWTH_BYTES (1 GiB) reserves base physical
            # headroom while plan.reserve_bytes adds on top, so subtract only the base planning
            # headroom and preserve chunk-size headroom above 4,096 tokens.
            return max(0, headroom_bytes - planning.HEADROOM_BYTES)
        return headroom_bytes

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if (
            self.speculation is not None
            and self.speculation.method == "dspark"
            and context.checkpoint is not None
            and context.checkpoint.ranks is not None
            and context.world_size in context.checkpoint.ranks
        ):
            # Explicit --speculative-method dspark names the checkpoint integrated DSpark draft;
            # preserve checkpoint-specific rank costs (such as EXL3/TrellisMX TP1/TP2 graph budgets).
            costs = context.checkpoint.ranks[context.world_size]
        costs = super().adjust_rank_costs(costs, context)
        if context.world_size is None or _is_exl3_checkpoint(context.checkpoint):
            return costs
        policy = self.resolve_policy(context)
        if policy.memory.graph_overhead_bytes is not None:
            return replace(costs, graph_bytes=min(costs.graph_bytes, policy.memory.graph_overhead_bytes))
        return costs

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        shared_extents_active = (
            self.tiered_moe_offload.uses_shared_extents
            and self._supports_shared_extents_gpus(context)
        )
        if (
            shared_extents_active
            and not self._uses_canonical_resident_csf(context)
            and not _preencoded_mxfp4_csf(context.checkpoint)
            and context.recipe is not None
            and context.checkpoint is not None
            and context.world_size is not None
        ):
            # Single-slab shared and offloaded backbone routed experts bypass CSF scale
            # compression; start from native device bytes so CSF backbone scale savings are not subtracted.
            base = context.recipe.base_weights_bytes(
                context.checkpoint, context.world_size, self.speculation,
            )
            offload_params = self.tiered_moe_offload
            sidecar_bytes = _trellismx_sidecar_bytes(context.checkpoint)
            if sidecar_bytes is not None:
                offload_params = replace(offload_params, offloaded_expert_bytes=sidecar_bytes)
            weights_bytes = offload_params.adjust_weights_bytes(base, context)
        else:
            weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        exl3_estimate = getattr(context.checkpoint, "exl3_estimate", None)
        if exl3_estimate is not None and context.world_size is not None:
            is_dfly2 = self.speculation is not None and self.speculation.method == "dfly2"
            include_dspark = self.speculation is not None and not is_dfly2
            include_engram_full = (
                context.world_size > 1
                and not self.tiered_moe_offload.enabled
                and self.prefill_chunk >= 512
                and (not self.multi_host or self.row_shard_prefill)
            )
            try:
                weights_bytes = exl3_estimate.rank_weights_bytes(
                    context.world_size,
                    include_dspark=include_dspark,
                    vocabulary_parallel_sampling=self.vocabulary_parallel_sampling and context.world_size > 1,
                    include_engram_full=include_engram_full,
                    draft_head_quantization=(
                        None if not include_dspark else self.draft_quantization.draft_head_quantization
                    ),
                    markov_head_quantization=(
                        None if not include_dspark else self.draft_quantization.markov_head_quantization
                    ),
                    include_confidence_head=bool(
                        include_dspark and self.speculation is not None and self.speculation.draft_tokens > 0
                    ),
                    include_vision=True,
                )
            except ValueError as exc:
                raise UsageError(str(exc)) from exc
            if is_dfly2:
                dfly2_draft = RECIPE.speculative_methods["dfly2"].draft_bytes
                assert dfly2_draft is not None
                weights_bytes += -(-dfly2_draft // context.world_size)
        policy = self.resolve_policy(context) if context.world_size is not None else None
        if exl3_estimate is None and policy is not None and policy.memory.host_offload_bytes:
            weights_bytes = max(0, weights_bytes - policy.memory.host_offload_bytes)
        if self.row_shard_attention and context.world_size is not None:
            replicated = replicated_attention_bytes(
                context.world_size,
                prompt_logprobs=bool(self.prompt_logprobs and self.prompt_logprobs.enabled),
                mtp_only=bool(self.speculation and self.speculation.mtp_only),
                zero_rep_attention=bool(policy is not None and policy.memory.zero_rep_attention),
                rep_wob=bool(policy is not None and policy.memory.rep_wob),
            )
            if type(replicated) is not int or replicated < 0:
                raise ValueError("replicated_attention_bytes must return a non-negative integer")
            return weights_bytes + replicated
        return weights_bytes

    def manifest_parameters(self, context: ParameterContext) -> list[tuple[str, ParameterScope, Any]]:
        entries = super().manifest_parameters(context)
        steering_sha: str | None = None
        if self.steering_sidecar is not None:
            from hashlib import file_digest

            sidecar_path = Path(self.steering_sidecar).expanduser()
            if not sidecar_path.is_file():
                raise UsageError(f"--steering-sidecar file does not exist: {sidecar_path}")
            # Weight reuse compares target-weight parameters, not the sidecar path or tuning identity.
            try:
                with sidecar_path.open("rb") as sidecar:
                    digest = file_digest(sidecar, "sha256").hexdigest()
            except OSError as exc:
                raise UsageError(f"failed to read --steering-sidecar file {sidecar_path}: {exc}") from exc
            steering_sha = digest
            entries.append(("deepseek41.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, digest))
        if self.speculation is None:
            entries = [item for item in entries if item[0] != "speculation.vocabulary_parallel_sampling"]
        policy = self.resolve_policy(context)
        if policy.has_non_legacy_target_weight_layout(steering_sidecar_sha256=steering_sha):
            entries.append((
                "deepseek41.target_weight_layout_fingerprint",
                ParameterScope.TARGET_WEIGHT,
                policy.target_weight_layout_fingerprint(steering_sidecar_sha256=steering_sha),
            ))
        if policy.has_non_legacy_draft_weight_layout():
            entries.append((
                "deepseek41.draft_weight_layout_fingerprint",
                ParameterScope.DRAFT_WEIGHT,
                policy.draft_weight_layout_fingerprint(),
            ))
        return entries

    def to_dict(self, context: ParameterContext | None = None) -> dict[str, Any]:
        result = super().to_dict(context)
        if self.speculation is not None and isinstance(result.get("speculation"), dict):
            result["speculation"] = {
                **result["speculation"],
                "vocabulary_parallel_sampling": self.vocabulary_parallel_sampling,
            }
        return result


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group
    from .bootstrap import PreparationConfig, prepare_rank

    if plan.speculation is not None and plan.speculation.method == "dfly2":
        draft_checkpoint, draft_is_embedded = _resolve_dfly2_checkpoint(snapshot, plan)
    else:
        draft_checkpoint, draft_is_embedded = None, False
    from .exl3 import is_exl3_quantization
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    is_exl3 = _is_exl3_checkpoint(plan.checkpoint)
    if not is_exl3:
        cfg_file = Path(snapshot) / "config.json"
        if cfg_file.is_file():
            import json
            is_exl3 = is_exl3_quantization(json.loads(cfg_file.read_text()).get("quantization_config"))
    if is_exl3 and any(gpu.capability == (10, 3) for gpu in plan.gpus):
        raise UsageError(
            "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
        )
    tmx_source = None if is_exl3 else resolve_trellismx_source(snapshot, world_size=plan.world_size)
    prep_kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    if plan.parameters.tiered_moe_offload.enabled:
        from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

        model_tag = trellismx_predictor_model_tag(tmx_source)
        offload_params = plan.parameters.tiered_moe_offload
        if tmx_source is not None:
            offload_params = replace(
                offload_params,
                default_predictor_model=model_tag,
                default_multi_gpu_predictor="none",
            )
        resolved_offload = TieredMoeAttachment.resolve_parameters(
            offload_params,
            model_tag=model_tag,
            hub_cache=plan.hub_cache,
            world_size=plan.world_size,
        )
        prep_kwargs["parameters"] = replace(prep_kwargs["parameters"], tiered_moe_offload=resolved_offload)
    extra_config = (
        {
            "trellismx_sidecar_sha256": tmx_source.manifest_sha256,
            "trellismx_source": tmx_source,
        }
        if tmx_source is not None
        else ({"is_exl3": True} if is_exl3 else {})
    )
    policy = plan.parameters.resolve_policy(
        getattr(plan, "parameter_context", None),
        world_size=plan.world_size,
        trellismx=(tmx_source is not None),
    )
    config = PreparationConfig(
        **prep_kwargs,
        devices=tuple(range(plan.world_size)) if ranks is None else (0,) * plan.world_size,
        hosts=None if ranks is None else ranks.hosts,
        minimum_pages=plan.minimum_pages,
        draft_checkpoint=draft_checkpoint,
        draft_is_embedded=draft_is_embedded,
        sm103=getattr(plan, "sm103", None),
        lcm_shards=getattr(getattr(plan, "parameter_context", None), "lcm_shards", None),
        policy=policy,
        **extra_config,
    )
    if plan.world_size == 1:
        return prepare_rank(snapshot, config, rank=0, group=None, progress=progress, core_storage=core_storage)
    return prepare_group(snapshot, config, prepare_rank, progress=progress, core_storage=core_storage,
                         ranks=ranks, checkpoint=plan.checkpoint)


def _inspect_exl3_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    import json

    from .exl3 import estimate_exl3_checkpoint_bytes, is_exl3_quantization

    config_path = metadata / "config.json"
    if not config_path.is_file():
        return None
    raw = json.loads(config_path.read_text())
    if not is_exl3_quantization(raw.get("quantization_config")):
        return None
    estimate = estimate_exl3_checkpoint_bytes(metadata, raw)
    device_bytes = estimate.device_bytes
    draft_bytes = estimate.draft_bytes
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=draft_bytes,
        scale_compressed_device_bytes={},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        exl3_codebook=str(raw["quantization_config"]["codebook"]).strip().lower(),
        exl3_replicated_bytes=estimate.backbone_replicated_bytes,
        exl3_draft_replicated_bytes=estimate.draft_replicated_bytes,
        exl3_estimate=estimate,
    )


def _inspect_trellismx_replacement(metadata: Path, replacement: Checkpoint) -> Checkpoint | None:
    exl3 = _inspect_exl3_replacement(metadata, replacement)
    if exl3 is not None:
        return exl3
    from .trellismx import resolve_trellismx_source

    source = resolve_trellismx_source(metadata)
    base_fields = {item.name: getattr(replacement, item.name) for item in fields(Checkpoint)}
    if source is None:
        config_path = Path(metadata) / "config.json"
        if config_path.is_file():
            try:
                raw = json.loads(config_path.read_text())
            except Exception:
                raw = None
            quant = raw.get("quantization_config") if isinstance(raw, dict) else None
            if isinstance(quant, dict) and str(quant.get("quant_method", "")).lower() == "mxfp4_csf":
                return DeepSeek41Checkpoint(**base_fields, preencoded_mxfp4_csf=True)
        return None
    non_moe_bytes = max(
        0,
        replacement.device_bytes - RECIPE.parameters.tiered_moe_offload.offloaded_expert_bytes,
    )
    device_bytes = source.total_sidecar_bytes + non_moe_bytes
    base_fields.update(
        device_bytes=device_bytes,
        draft_bytes=replacement.draft_bytes,
        scale_compressed_device_bytes={"csf": device_bytes},
        ranks=_rank_costs_table(3_043_840, low_overhead_worlds=(1, 2)),
        plain_ranks=_rank_costs_table(2_841_088, low_overhead_worlds=(1, 2)),
    )
    return DeepSeek41Checkpoint(
        **base_fields,
        trellismx_sidecar_bytes=source.total_sidecar_bytes,
    )


def usage(prepared):
    report = prepared.memory_report
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))


RECIPE = Recipe(
    name="deepseek41",
    served_model_name="DeepSeek-V4.1-Flash",
    prepare=prepare,
    usage=usage,
    inspect_replacement=_inspect_trellismx_replacement,
    speculative_methods=MappingProxyType({
        "dspark": SpeculativeMethod(_rank_costs_table(3_043_840), draft_bytes=None),
        "dfly2": SpeculativeMethod(
            _rank_costs_table(2_847_232), draft_bytes=8_847_248_264, label="DFly2", mixed_prefill=False,
        ),
    }),
    # Recommended sampling, including top-p 1.0:
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference and
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference.
    # Repetition-penalty bounds enable measured use over prompt + output, matching vLLM/HF semantics.
    sampling_defaults=SamplingDefaults(
        temperature=1., top_p=1., top_k=-1,
        ranges={"repetition_penalty": SamplingRange(1., 1.1)},
    ),
    checkpoints=(
        Checkpoint(
            alias="deepseek-v4.1-flash",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1017",
            revision="1bae0e1088993b9b82de08f59de5be5a34e42170",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
        Checkpoint(
            alias="deepseek-v4.1-flash-1214",
            repository="deepseek-ai/DeepSeek-V4.1-Flash-1214",
            revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
            architecture="DeepseekV41ForCausalLM",
            stored_bytes=510_286_023_000,
            device_bytes=306_557_453_640,
            draft_bytes=7_932_874_632,
            # Real 1-bit CSF compresses ~12.6 GiB out of 15.82 GiB routed scales; retain the full draft budget.
            scale_compressed_device_bytes={"csf": 293_028_307_272},
        ),
    ),
    context=1048576,
    page_tokens=128,
    parameters=DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    max_images=4,
    image_bytes=32 << 20,
    ranks=_rank_costs_table(3_043_840),
    plain_ranks=_rank_costs_table(2_841_088),
)
