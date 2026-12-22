# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a Mistral 5 tensor-parallel rank before native Helios serving takes ownership."""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from hyperflare_recipes.components import side_streams
from hyperflare_recipes.components.collectives import (
    DMA_PREFILL_TOKENS,
    PreparedAllGather,
    PreparedAllReduce,
    _collective_reserve_sms,
    create_all_gather_runtime,
    create_all_reduce_runtime,
    create_prefill_dma_all_reduce_runtime,
    one_shot_all_reduce_tokens,
    prepare_sampling_broadcast,
)
from hyperflare_recipes.components.dense_epilogues import uses_quantized_dense_activation
from hyperflare_recipes.components.head_exchange import create_head_exchange, pack_width
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.grammar_delivery import (
    attach_recipe_grammar_delivery,
    resolve_grammar_delivery,
)
from hyperflare_recipes.components.maintenance import PreparedMaintenance as StateMaintenance
from hyperflare_recipes.components.mixed_batch import (
    mixed_graph_name,
    mixed_sample_rows,
    mixed_token_capacity,
)
from hyperflare_recipes.components.packed_prefill import (
    DEFAULT_PACKED_PREFILL_CANDIDATES,
    SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
    has_terminal_prefill_op,
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
    require_packed_prefill_support,
)
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
from hyperflare_recipes.components.prompt_logprobs import prefill_variants, terminal_prefill_capacities
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from hyperflare_recipes.components.token_state import PreparedTokenState
from hyperflare_recipes.components.vocabulary_logprobs import PreparedVocabularyParallelLogprobs
from hyperflare_recipes.components.steering import gather_token_steering_scale
from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
from hyperflare_recipes.components.weights import DirectWeightLoader, transient_storage_context
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from hyperflare_recipes.parameters import TieredMoeOffloadParameters
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.grammar_delivery import (
    publish_grammar_proposals,
    publish_single_token_grammar_proposals,
)
from ignition.components.sampling import (
    ERROR,
    RUNNING,
    AdmissionBuffers,
    DeviceRequestState,
    PreparedCompletion,
    PreparedSampling,
)
from ignition.components.state import gather_rows, save_hidden
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.bootstrap import BasePreparationConfig, validate_host_topology
from ignition.preparation.capture import capture_forwards
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.execution import GraphSignature
from ignition.preparation.compile_pool import worker_device_bytes_override
from ignition.preparation.host_memory import release_page_cache, release_unused, tuning_growth_bytes_override
from ignition.preparation.model import PreparedModel
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.triton import launch_triton, prepare_triton
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .attention import DCP_COMM_STREAM_PURPOSE
from .config import Mistral5Config
from .contract import prepare as prepare_contract
from .dcp import SLICE_ROWS, ContextParallel, ContextShards
from .decoder import (
    DecoderScratch,
    DecoderWorkspaces,
    Mistral5Metadata,
    PreparedMistral5Decoder,
    decoder_gdp_gated_scratch_flags,
    decoder_needs_tiered_prefill_acc,
    decoder_weights_have_mxfp8_inputs,
    decoder_weights_have_tiered_moe,
    decoder_weights_support_fused_w2_mxfp8,
)
from .frontend import CONTROL_TOKEN_IDS, VOCABULARY, prepare as prepare_frontend_settings, runtime_assets
from .gdp import GDPMultiLayerRecords, MixedGDPScratch
from .localspark import (
    DONOR_KV_BLOCK_IDX,
    DONOR_TOPK,
    LocalMTPPool,
    _gather_donor_selected_positions_kernel,
    _save_donor_selected_positions_kernel,
    validate_donor_blocks,
)
from .mixed import (
    MixedPromptMTPScratch,
    PreparedMixedSpeculativeRound,
    PreparedMixedW1Core,
    PreparedMixedW1Round,
)
from .mtp import MTPMetadata, MTPPool, PreparedMistral5MTP
from .pool import PAGE_TOKENS, Mistral5StatePool, continuation_layout, page_bytes
from .recipe import (
    RECIPE,
    Mistral5Parameters,
    _overlay_has_global_kv_tap,
    _overlay_has_mtp_experts,
    _overlay_sha256,
    tiered_model_tag,
)
from .speculative_state import ConvSpeculativeState
from .tokenizer import convert_with_config
from .vision import (
    VISION_HIDDEN_SIZE,
    VISION_WEIGHT_PREFIXES,
    PixtralVisionSpec,
    PixtralVisionWeights,
    PreparedPixtralVisionEncoder,
    VisionMetadata,
    VisionScratch,
    build_pixtral_rotary_cache,
)
from .vision_state import FEATURES, PATCH_CAPACITIES, PreparedVisionGeneration, VisionInputs
from .weights import Mistral5Weights, inspect_mistral5_checkpoint, validate_checkpoint_inventory

if TYPE_CHECKING:
    from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularySoftmax

# Functional graph families compiled through ForwardCache; bound Mistral 5 backbone and MTP graphs
# capture directly into CUDA graphs without TorchDynamo tracing.
_COMPILED_KINDS = ("vision", "resume", "init", "restore", "snapshot")
_SIDE_STREAM_PURPOSE = "mistral5-shortcut-moe"

# Mistral 5 has no bounded suffix replay window cap, so packed text-only terminal_prefill graphs
# extend the shared W_req=128 defaults with medium/long concurrent bursts (W_req=256, 512).
MISTRAL5_PACKED_PREFILL_CANDIDATES: tuple[tuple[int, int, int], ...] = (
    *DEFAULT_PACKED_PREFILL_CANDIDATES,
    (4, 256, 1024),
    (8, 256, 2048),
    (4, 512, 2048),
    (8, 512, 4096),
)
MISTRAL5_SMALL_BATCH_PACKED_PREFILL_CANDIDATES: tuple[tuple[int, int, int], ...] = (
    *SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
    (2, 256, 512),
    (2, 512, 1024),
)


def _default_parameters() -> Mistral5Parameters:
    return replace(RECIPE.parameters, max_concurrency=4)


def _terminal_prefill_capacities(
    prefill_caps: tuple[int, ...],
    *,
    has_terminal_op: bool | None = None,
) -> tuple[int, ...]:
    """Return prefill capacities above 256 that split into non-terminal and terminal_prefill graphs."""
    resolved = has_terminal_prefill_op() if has_terminal_op is None else bool(has_terminal_op)
    return terminal_prefill_capacities(prefill_caps, has_terminal_op=resolved)


def _sample_rows(config: PreparationConfig, slots: int) -> int:
    """Return max logit/sampling row count across decode, resume, and speculative rounds."""
    if not config.mtp:
        return slots
    return max(slots, max((b * w for b, w in config.speculative_shapes), default=slots))


def _max_absorb_tokens(config: PreparationConfig, slots: int) -> int:
    """Return max accepted tokens absorbed by MTP in one speculative decode round."""
    return max((b * w for b, w in config.speculative_shapes if w > 1), default=slots)


def _decode_batch_capacities(config: PreparationConfig, slots: int) -> tuple[int, ...]:
    """Return sorted distinct batch sizes that run MTP draft proposals."""
    batches = {b for b, w in config.speculative_shapes if w > 1}
    batches.update(b for enabled, b, w, _ in config.mixed_shapes if enabled and w > 1)
    return tuple(sorted(batches)) if batches else (slots,)


def _absorb_capacities(config: PreparationConfig, slots: int) -> tuple[int, ...]:
    """Return sorted distinct token counts absorbed by MTP across prefill, speculative, and mixed graphs."""
    w = config.mtp_local_window
    if w is not None:
        caps = {min(cap, w) for cap in config.prefill_capacities}
    else:
        caps = set(config.prefill_capacities)
    caps.update(packed for _, _, packed in config.packed_prefill_shapes)
    caps.update(b * w_spec for b, w_spec in config.speculative_shapes)
    for enabled, b, w_mix, p in config.mixed_shapes:
        if enabled:
            caps.add(p)
            caps.add(b * w_mix)
    return tuple(sorted(caps)) if caps else (slots,)


def _uses_vocabulary_parallel_sampling(config: PreparationConfig, world_size: int) -> bool:
    """True when tensor-parallel speculative rounds sample directly from sharded FP32 logits."""
    return bool(config.mtp and world_size > 1)


def _vocabulary_gather_rows(config: PreparationConfig, slots: int, *, world_size: int) -> int:
    """Return max rows gathered over the full-vocabulary channel (prefill/decode/resume vs speculative/mixed)."""
    if _uses_vocabulary_parallel_sampling(config, world_size):
        return max(slots, config.mixed_max_w1_samples)
    return max(_sample_rows(config, slots), config.mixed_max_samples)


def _sampling_summary_columns(world_size: int, max_width: int) -> int:
    """Return BF16 column count for the sharded vocabulary softmax/verification summary channel."""
    from hyperflare_recipes.components.vocabulary_sampling import verification_summary_words

    return 2 * verification_summary_words(max_width) * world_size


def _logprob_summary_columns(world_size: int) -> int:
    """Return BF16 column count for the sharded vocabulary parallel logprobs summary channel."""
    return 512 * world_size


def _speculative_sampling_collectives(
    config: PreparationConfig,
    *,
    slots: int,
    world_size: int,
    group,
    device: torch.device,
    coordinator,
    collective,
    ipc,
    cleanup: _RankCleanup | None = None,
) -> tuple[object | None, object | None]:
    """Allocate compact summary gather channels for sharded speculative sampling and logprobs."""
    if group is None or not _uses_vocabulary_parallel_sampling(config, world_size):
        return None, None
    if coordinator is not None and coordinator.spans_hosts:
        return collective, collective
    sample_rows = _sample_rows(config, slots)
    max_width = max((width for _, width in config.speculative_shapes), default=1)
    sampling_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=sample_rows,
        columns=_sampling_summary_columns(world_size, max_width),
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(sampling_collective)
    logprob_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=sample_rows,
        columns=_logprob_summary_columns(world_size),
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(logprob_collective)
    return sampling_collective, logprob_collective


def _uses_prefill_dma(config: PreparationConfig) -> bool:
    """True when single-host prefill chunks reach the PCIe DMA all-reduce threshold."""
    return config.prefill_chunk_size >= DMA_PREFILL_TOKENS


def _one_shot_all_reduce_tokens(
    config: PreparationConfig,
    slots: int,
    *,
    uses_prefill_dma: bool,
) -> int:
    """Return the token bound for the one-shot all-reduce channel."""
    sample_rows = _sample_rows(config, slots)
    max_absorb_tokens = _max_absorb_tokens(config, slots)
    prefill_tokens = (
        *config.prefill_capacities,
        *(packed for _, _, packed in config.packed_prefill_shapes),
    )
    if config.mtp_local_window is not None:
        prefill_tokens = (*prefill_tokens, min(config.prefill_chunk_size, config.mtp_local_window))
    if uses_prefill_dma:
        mixed_absorb_one_shot = max(
            (
                n
                for enabled, b, w, p in config.mixed_shapes
                if enabled
                for n in (p, b * w)
                if n < DMA_PREFILL_TOKENS
            ),
            default=0,
        )
        return one_shot_all_reduce_tokens(
            decode_tokens=sample_rows,
            prefill_capacities=prefill_tokens,
            dma_threshold=DMA_PREFILL_TOKENS,
            draft_tokens=max_absorb_tokens,
            extra_tokens=max(slots, config.mixed_max_one_shot_tokens, mixed_absorb_one_shot),
        )
    return max(
        config.prefill_chunk_size,
        sample_rows,
        max_absorb_tokens,
        slots,
        config.packed_prefill_max_tokens,
        config.mixed_max_tokens,
    )


def _prefill_collective_runtime(tokens: int, collective, prefill_collective):
    """Route ``>= DMA_PREFILL_TOKENS`` prefill reductions over ``prefill_collective`` when available."""
    if prefill_collective is not None and tokens >= DMA_PREFILL_TOKENS:
        return prefill_collective
    return collective


def _vision_all_reduce_tokens(
    config: PreparationConfig,
    model_cfg: Mistral5Config,
) -> int:
    """Return the hidden-width row bound covering Pixtral vision reductions, or 0 when disabled."""
    if config.language_model_only:
        return 0
    vision_cfg = getattr(model_cfg, "vision", None)
    vision_hidden = VISION_HIDDEN_SIZE if vision_cfg is None else int(vision_cfg.hidden_size)
    return -(-(max(PATCH_CAPACITIES) * vision_hidden) // model_cfg.dim)


def _collective_runtimes(
    config: PreparationConfig,
    model_cfg: Mistral5Config,
    *,
    slots: int,
    world_size: int,
    group,
    device: torch.device,
    coordinator,
    core_storage,
    cleanup: _RankCleanup | None = None,
) -> tuple[object | None, object | None, object | None, object | None]:
    """Allocate hidden, prefill, vocabulary, and vision collectives for one Mistral 5 rank."""
    if group is None:
        return None, None, None, None
    ipc = None if core_storage is None else core_storage.peer_storage
    sample_rows = _sample_rows(config, slots)
    vocab_gather_rows = _vocabulary_gather_rows(config, slots, world_size=world_size)
    max_tokens = max(config.prefill_chunk_size, sample_rows, config.packed_prefill_max_tokens, config.mixed_max_tokens)
    vision_tokens = _vision_all_reduce_tokens(config, model_cfg)
    if coordinator is not None and coordinator.spans_hosts:
        one_shot_tokens = _one_shot_all_reduce_tokens(config, slots, uses_prefill_dma=True)
        gather_bytes = max(
            vocab_gather_rows * (VOCABULARY // world_size) * 4,
            sample_rows * 256 * 4,
        )
        dsa_cfg = getattr(model_cfg, "dsa", None)
        if config.context_parallel and dsa_cfg is not None:
            exchange_rows = min(SLICE_ROWS, max_tokens)
            gather_bytes = max(
                gather_bytes,
                exchange_rows * (model_cfg.n_heads // world_size) * model_cfg.head_dim * 2,
                exchange_rows * pack_width(world_size, model_cfg.n_heads, model_cfg.head_dim) * 2,
                exchange_rows * 2 * dsa_cfg.topk * 2,
            )
        runtime = create_roce_runtime(
            group,
            device,
            max_tokens=one_shot_tokens,
            pipe_tokens=max(max_tokens, vision_tokens),
            hidden_size=model_cfg.dim,
            gather_bytes=gather_bytes,
            ring=config.roce_ring,
            ring_open=config.roce_chain,
            core_storage=core_storage,
        )
        if cleanup is not None:
            cleanup.collectives.append(runtime)
        vision_collective = None if config.language_model_only else runtime
        return runtime, runtime, runtime, vision_collective
    uses_prefill_dma = _uses_prefill_dma(config)
    dma_tokens = max(max_tokens if uses_prefill_dma else 0, vision_tokens)
    dma_collective = (
        create_prefill_dma_all_reduce_runtime(
            group,
            device,
            max_tokens=dma_tokens,
            hidden_size=model_cfg.dim,
            ipc=ipc,
            async_transfer_enabled=config.tiered_moe_offload.enabled,
        )
        if dma_tokens > 0
        else None
    )
    if cleanup is not None and dma_collective is not None:
        cleanup.collectives.append(dma_collective)
    prefill_collective = dma_collective if uses_prefill_dma else None
    one_shot_tokens = _one_shot_all_reduce_tokens(
        config,
        slots,
        uses_prefill_dma=prefill_collective is not None,
    )
    if vision_tokens > 0 and dma_collective is None:
        one_shot_tokens = max(one_shot_tokens, vision_tokens)
    collective = create_all_reduce_runtime(
        group,
        device,
        max_tokens=one_shot_tokens,
        hidden_size=model_cfg.dim,
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(collective)
    vision_collective = (
        (dma_collective if dma_collective is not None else collective)
        if vision_tokens > 0
        else None
    )
    # PreparedAllGather transports FP32 logits as two BF16 lanes per float32.
    vocabulary_collective = create_all_gather_runtime(
        group,
        device,
        max_rows=vocab_gather_rows,
        columns=(2 if model_cfg.unemb_logits_in_fp32 else 1) * VOCABULARY,
        ipc=ipc,
    )
    if cleanup is not None:
        cleanup.collectives.append(vocabulary_collective)
    return collective, prefill_collective, vocabulary_collective, vision_collective


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    """Preparation settings for one Mistral 5 single-rank or tensor-parallel rank group."""

    parameters: Mistral5Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    pages: int | None = None
    minimum_pages: int | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill.enabled

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
            candidates=MISTRAL5_PACKED_PREFILL_CANDIDATES,
            small_batch_candidates=MISTRAL5_SMALL_BATCH_PACKED_PREFILL_CANDIDATES,
        )

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def gdp_quantization(self) -> str | None:
        return self.parameters.gdp_quantization.gdp_quantization

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    @property
    def glp_steering(self) -> str | None:
        return self.parameters.glp_steering

    @property
    def tiered_moe_offload(self) -> TieredMoeOffloadParameters:
        return self.parameters.tiered_moe_offload

    @property
    def mtp_overlay(self) -> str | None:
        return self.parameters.localspark.mtp_overlay

    @property
    def mtp_local_window(self) -> int | None:
        return self.parameters.localspark.mtp_local_window

    @property
    def speculative_widths(self) -> tuple[int, ...]:
        base = super().speculative_widths
        if (
            self.parameters.speculation is not None
            and self.parameters.speculation.adaptive
            and self.parameters.speculation.draft_tokens == 3
            and self.tiered_moe_offload.enabled
            and 3 not in base
        ):
            return tuple(sorted((*base, 3)))
        return base

    @property
    def mtp(self) -> bool:
        return (
            self.parameters.speculation is not None
            and max(self.speculative_widths, default=1) > 1
        )

    @property
    def max_draft_tokens(self) -> int:
        if not self.mtp:
            return 0
        return max(self.speculative_widths) - 1

    @property
    def speculative_shapes(self) -> tuple[tuple[int, int], ...]:
        if not self.mtp:
            return ()
        return speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
        )

    @property
    def mixed_prefill(self) -> bool:
        return bool(self.parameters.mixed_prefill and self.parameters.mixed_prefill.enabled)

    @property
    def mixed_shapes(self) -> tuple[tuple[bool, int, int, int], ...]:
        if not self.mixed_prefill or self.parameters.mixed_prefill is None:
            return ()
        return self.parameters.mixed_prefill.shapes(
            self.max_active,
            self.prefill_chunk_size,
            self.parameters.speculation,
        )

    @property
    def mixed_max_tokens(self) -> int:
        return max((mixed_token_capacity(b, w, p) for _, b, w, p in self.mixed_shapes), default=0)

    @property
    def mixed_min_tokens(self) -> int:
        return min((mixed_token_capacity(b, w, p) for _, b, w, p in self.mixed_shapes), default=0)

    @property
    def mixed_max_samples(self) -> int:
        return max((mixed_sample_rows(b, w) for _, b, w, _ in self.mixed_shapes), default=0)

    @property
    def mixed_max_w1_samples(self) -> int:
        return max((mixed_sample_rows(b, 1) for _, b, w, _ in self.mixed_shapes if w == 1), default=0)

    @property
    def mixed_max_one_shot_tokens(self) -> int:
        return max(
            (t for _, b, w, p in self.mixed_shapes if (t := mixed_token_capacity(b, w, p)) < DMA_PREFILL_TOKENS),
            default=0,
        )

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        return prefill_capacities(self.prefill_chunk_size)

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def context_parallel(self) -> bool:
        return self.parameters.context_parallel.enabled and len(self.devices) > 1

    @property
    def page_tokens(self) -> int:
        return PAGE_TOKENS * (len(self.devices) if self.context_parallel else 1)

    @property
    def page_capacity(self) -> int:
        if self.pages is not None:
            return self.pages
        has_paged_mtp = bool(self.mtp and self.mtp_local_window is None)
        return self.minimum_pages or (self.context // self.page_tokens + int(has_paged_mtp)) * self.max_active

    @property
    def preparation_pages(self) -> int:
        min_prefill_pages = (
            -(-max(self.prefill_chunk_size, self.packed_prefill_max_tokens, self.mixed_max_tokens) // self.page_tokens)
            + 2
        )
        return min(self.page_capacity, max(2 * self.request_capacity, min_prefill_pages))

    @property
    def completion_token_capacity(self) -> int:
        return max((width for _, width in self.speculative_shapes), default=1) if self.mtp else 1

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Mistral5Parameters):
            raise TypeError("Mistral 5 PreparationConfig requires Mistral5Parameters")
        if (
            type(self.compile_decoder) is not bool
            or type(self.stream_overlap) is not bool
            or type(self.mixed_prefill) is not bool
        ):
            raise TypeError("compile_decoder, stream_overlap, and mixed_prefill must be booleans")
        if self.gdp_quantization not in (None, "mxfp8"):
            raise ValueError(
                f"gdp_quantization must be None or 'mxfp8', got {self.gdp_quantization!r}"
            )
        if self.mtp_only and (not self.mtp or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled MTP speculation with positive draft depth")
        if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
            raise ValueError(
                f"draft_head_quantization must be None, 'nvfp4', or 'mxfp8', got {self.draft_head_quantization!r}"
            )
        if self.draft_head_quantization is not None and not self.mtp:
            raise ValueError("--draft-head-quantization requires enabled MTP speculation with positive draft depth")
        if self.mtp_overlay is not None:
            if not self.mtp:
                raise ValueError("--mtp-overlay requires enabled MTP speculation with positive draft depth")
            if not Path(self.mtp_overlay).expanduser().is_file():
                raise ValueError(f"--mtp-overlay file not found: {self.mtp_overlay!r}")
            if _overlay_has_global_kv_tap(self.mtp_overlay) and self.context_parallel:
                raise ValueError(
                    "--mtp-overlay with GlobalKVTap requires replicated KV caches; "
                    "pass --no-context-parallel on TP > 1"
                )
        if self.mtp_local_window is not None:
            if not self.mtp:
                raise ValueError("--mtp-local-window requires enabled MTP speculation with positive draft depth")
            if type(self.mtp_local_window) is not int or self.mtp_local_window < 16:
                raise ValueError(f"--mtp-local-window must be an integer >= 16, got {self.mtp_local_window!r}")
        if self.packed_prefill and self.mtp_local_window is not None:
            raise ValueError("--packed-prefill is not supported with --mtp-local-window")
        if self.mixed_prefill:
            if self.mtp_local_window is not None:
                raise ValueError("--mixed-prefill cannot accompany --mtp-local-window")
            if self.mtp_overlay is not None and _overlay_has_global_kv_tap(self.mtp_overlay):
                raise ValueError("--mixed-prefill cannot accompany --mtp-overlay with GlobalKVTap")
        if self.mtp and max(self.speculative_widths) > 8:
            raise ValueError("Mistral 5 MTP verification supports at most seven draft tokens (width <= 8)")
        if self.speculative_fixed_width is not None and (
            type(self.speculative_fixed_width) is not int
            or self.speculative_fixed_width not in self.speculative_widths
        ):
            raise ValueError("fixed speculative width must belong to the configured widths")
        validate_host_topology(self.roce_ring, self.roce_chain, self.hosts)
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if (
            not isinstance(self.devices, tuple)
            or len(self.devices) not in (1, 2, 4, 8)
            or len(set(placements)) != len(self.devices)
            or (
                self.hosts is not None
                and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
            )
            or any(type(d) is not int or d < 0 for d in self.devices)
        ):
            raise ValueError("Mistral 5 requires one, two, four, or eight distinct CUDA devices")
        for name in ("context", "prefill_chunk_size", "max_active", "snapshot_budget_bytes", "headroom_bytes"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an integer")
        if not self.page_tokens <= self.context <= 1_048_576 or self.context % self.page_tokens:
            raise ValueError(
                f"Mistral 5 context must be {self.page_tokens}-aligned in [{self.page_tokens}, 1048576]"
            )
        if not PAGE_TOKENS <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % PAGE_TOKENS:
            raise ValueError(f"prefill chunk size must be {PAGE_TOKENS}-aligned in [{PAGE_TOKENS}, context]")
        require_packed_prefill_support(self.packed_prefill)
        request_capacity(self.max_active)
        if type(self.language_model_only) is not bool:
            raise TypeError("language_model_only must be a boolean")
        if not self.language_model_only:
            image_capacity(self.max_active, self.image_concurrency)
        if self.pages is not None and (type(self.pages) is not int or not 0 < self.pages <= 2_147_483_647):
            raise ValueError("page capacity must be a positive signed 32-bit integer")
        if self.minimum_pages is not None and (
            type(self.minimum_pages) is not int
            or self.minimum_pages <= 0
            or (self.pages is not None and self.minimum_pages > self.pages)
        ):
            raise ValueError("minimum page capacity must be positive and at most the fixed page capacity")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")


@dataclass(frozen=True)
class BatchInputs:
    """Fixed-address device upload buffers matching Helios text-forward input contracts."""

    request_state_rows: torch.Tensor
    row_slot_ids: torch.Tensor
    row_generations: torch.Tensor
    live_rows: torch.Tensor
    query_lengths: torch.Tensor
    token_ids: torch.Tensor
    page_tables: torch.Tensor
    sample_enabled: torch.Tensor
    steering_scales: torch.Tensor | None = field(default=None, kw_only=True)
    prefill_row: torch.Tensor | None = field(default=None, kw_only=True)

    @classmethod
    def allocate(
        cls,
        tokens: int,
        blocks: int,
        device: torch.device,
        *,
        capacity: int = 4,
        steering: bool = False,
        mixed: bool = False,
    ) -> BatchInputs:
        if any(type(v) is not int or v <= 0 for v in (tokens, blocks)):
            raise ValueError("Mistral 5 upload capacities require positive token and page counts")
        return cls(
            torch.zeros((capacity, 8), dtype=torch.int64, device=device),
            torch.full((capacity,), -1, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
            torch.zeros(tokens, dtype=torch.int64, device=device),
            torch.full((capacity, blocks), -1, dtype=torch.int32, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
            steering_scales=torch.zeros(capacity, dtype=torch.float32, device=device) if steering else None,
            prefill_row=torch.full((1,), -1, dtype=torch.int32, device=device) if mixed else None,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: val
            for name in self.__dataclass_fields__
            if (val := getattr(self, name)) is not None
        }


@dataclass(frozen=True)
class _ResumeWeights:
    """Adapter exposing ``shard`` and ``head`` to shared ``PreparedResume``."""

    shard: TensorParallelShard
    head: torch.Tensor


class _Mistral5Maintenance:
    """Collective init, restore, and snapshot transitions with shifted MTP trailing pages."""

    def __init__(
        self,
        mode: str,
        requests: DeviceRequestState,
        pool: Mistral5StatePool,
        commands: StateCommands,
        inputs: BatchInputs,
        records: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        capacity: int,
        admission_buffers: AdmissionBuffers,
        draft_tables: torch.Tensor | None = None,
        page_tokens: int = PAGE_TOKENS,
    ) -> None:
        self.pool = pool
        self.commands = commands
        self.tables = inputs.page_tables
        self.draft_tables = draft_tables
        self.requests = requests
        self.state_rows = inputs.request_state_rows
        transfer = PreparedStateTransfer(
            pool,
            commands,
            inputs.page_tables,
            pages=pool.target_partial_pages(),
            page_tokens=page_tokens,
            state_rows=inputs.request_state_rows,
            requests=requests,
            trailing_pages=() if draft_tables is None else pool.draft_pages(),
            trailing_tables=draft_tables,
            excluded_regions=tuple(
                region.name
                for region in pool.layout.regions
                if draft_tables is None and region.name.startswith("mtp.")
            ),
        )
        if mode == "snapshot":
            slots, epochs, count = inputs.row_slot_ids, inputs.row_generations, inputs.live_rows
        else:
            slots = admission_buffers.admission_slots
            epochs = admission_buffers.admission_generations
            count = admission_buffers.admission_count
        self.state = StateMaintenance(
            mode,
            requests,
            transfer,
            slots,
            epochs,
            count,
            records,
            frame,
            sequence,
            world_size=1 if runtime is None else runtime.world_size,
            capacity=capacity,
            admission_buffers=admission_buffers,
        )
        self.state.prepare()
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.state.functional()
        self.validation.functional(session=session)

    def __call__(self) -> None:
        validation, admission_errors = self.state.validate()
        totals = self.validation(validation)
        self.state.apply(totals, admission_errors=admission_errors)


class _Mistral5Batch:
    """Validate packed request submissions and populate bound ``Mistral5Metadata`` on GPU."""

    state_capacity: torch.Tensor | None = None

    def __init__(
        self,
        inputs: BatchInputs,
        requests: DeviceRequestState,
        metadata: Mistral5Metadata,
        *,
        mode: str,
        shard: TensorParallelShard,
        pages: torch.Tensor,
        state_capacity: torch.Tensor | None = None,
        validate_prefill=None,
        shards: ContextShards | None = None,
        max_query_tokens: int | None = None,
    ) -> None:
        if mode not in ("prefill", "decode"):
            raise ValueError(f"Mistral 5 batch mode must be 'prefill' or 'decode', got {mode!r}")
        rows = int(metadata.gdp.state_slot_ids.numel())
        tokens = int(metadata.token_ids.numel())
        if mode == "prefill":
            if rows > 1:
                if validate_prefill is not None:
                    raise ValueError("Mistral 5 packed prefill batches are text-only and forbid vision validators")
                if max_query_tokens is None or type(max_query_tokens) is not int or not 0 < max_query_tokens <= tokens:
                    raise ValueError(
                        f"Mistral 5 packed prefill requires max_query_tokens in (0, {tokens}], got {max_query_tokens!r}"
                    )
                resolved_max_query = max_query_tokens
            else:
                if max_query_tokens is not None and (
                    type(max_query_tokens) is not int or not 0 < max_query_tokens <= tokens
                ):
                    raise ValueError(
                        f"Mistral 5 prefill max_query_tokens must be in (0, {tokens}], got {max_query_tokens!r}"
                    )
                resolved_max_query = tokens if max_query_tokens is None else max_query_tokens
        else:
            if tokens != rows:
                raise ValueError("Mistral 5 decode batches require one token per sequence row")
            resolved_max_query = 1
        self.inputs = inputs
        self.requests = requests
        self.metadata = metadata
        self.mode = mode
        self.shard = shard
        self.pages = pages
        self.state_capacity = state_capacity
        self.rows = rows
        self.tokens = tokens
        self.max_query_tokens = resolved_max_query
        self.capacity = requests.capacity
        self.blocks = int(inputs.page_tables.shape[1])
        self.validate_prefill = validate_prefill
        self.shards = shards
        self.page_tokens = PAGE_TOKENS if shards is None else shards.page_tokens
        device = requests.generation.device
        self.token_ids_i64 = torch.zeros((tokens,), dtype=torch.int64, device=device)
        self.token_state = PreparedTokenState(
            requests,
            self.token_ids_i64,
            metadata.gdp.query_start_loc,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
        )
        self.token_state.prepare()

    def _resident_rows(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots = b.row_slot_ids[: self.rows].long()
        safe_slots = slots.clamp(0, self.capacity - 1)
        row_ids = torch.arange(self.rows, device=device)
        resident = (row_ids < b.live_rows) & (slots >= 0) & (slots < self.capacity)
        resident &= b.row_generations[: self.rows] == r.generation[safe_slots]
        return slots, safe_slots, resident

    def present_rows(self) -> torch.Tensor:
        """Return per-row mask of resident RUNNING requests in the current submission."""
        _, safe_slots, resident = self._resident_rows()
        return resident & (self.requests.status[safe_slots] == RUNNING)

    def validate(self, *, draft_tables: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, r = self.inputs, self.requests
        device = r.generation.device
        slots, safe_slots, resident = self._resident_rows()
        row_ids = torch.arange(self.rows, device=device)
        submitted = row_ids < b.live_rows
        slot_ids = torch.arange(self.capacity, device=device)
        block_ids = torch.arange(self.blocks, device=device)
        token_offsets = torch.arange(self.tokens, device=device)

        duplicate = ((slots[:, None] == slots[None, :]) & resident[:, None] & resident[None, :]).sum(1) > 1
        lengths = b.query_lengths[: self.rows] if self.mode == "prefill" else torch.ones_like(safe_slots)
        lengths_i64 = lengths.long()
        nonneg_lengths = lengths_i64.clamp_min(0)
        positions = r.consumed_tokens[safe_slots]
        ends = positions + nonneg_lengths
        live_rows_valid = (b.live_rows >= 0) & (b.live_rows <= self.rows)
        max_query = getattr(self, "max_query_tokens", self.tokens if self.mode == "prefill" else 1)
        valid = ~duplicate & live_rows_valid & (lengths_i64 > 0) & (lengths_i64 <= max_query)
        if self.mode == "prefill" and self.rows > 1:
            source_lengths = torch.where(submitted, nonneg_lengths, 0)
            source_ends = source_lengths.cumsum(0)
            source_starts = source_ends - source_lengths
            framing_ok = (
                live_rows_valid
                & ~(submitted & (lengths_i64 < 0)).any()
                & (source_ends[-1] <= self.tokens)
            )
            valid &= framing_ok
        pt = self.page_tokens
        valid &= (positions >= 0) & (ends <= self.blocks * pt)
        pages = b.page_tables[safe_slots]
        valid &= (
            ((pages >= 0) & (pages < self.pages))
            | (block_ids >= (ends[:, None] + pt - 1) // pt)
        ).all(1)
        state_rows = b.request_state_rows[safe_slots, 0]
        if self.state_capacity is not None:
            valid &= (state_rows > 0) & (state_rows < self.state_capacity)
        elif self.mode == "prefill" and self.rows > 1:
            valid &= state_rows > 0
        if draft_tables is not None and self.mode == "prefill":
            skip = (positions == 0).long()
            draft_length = (nonneg_lengths - skip).clamp_min(0)
            draft_start = (positions - 1).clamp_min(0)
            draft_end = draft_start + draft_length
            valid &= draft_end <= draft_tables.shape[1] * pt
            draft_pages = draft_tables[safe_slots]
            valid &= (
                ((draft_pages >= 0) & (draft_pages < self.pages))
                | (block_ids >= (draft_end[:, None] + pt - 1) // pt)
            ).all(1)
        pending = r.pending_token[safe_slots]
        uploaded = b.token_ids[: self.tokens]
        if self.mode == "prefill":
            token_invalid = (uploaded < 0) | (uploaded >= r.vocab_size)
            if self.rows > 1:
                bad_prefix = torch.cat(
                    (
                        torch.zeros(1, dtype=torch.int32, device=device),
                        token_invalid.to(torch.int32).cumsum(0),
                    )
                )
                s_clamped = source_starts.clamp(0, self.tokens)
                e_clamped = source_ends.clamp(0, self.tokens)
                lane_invalid = bad_prefix[e_clamped] > bad_prefix[s_clamped]
                valid &= (pending < 0) & ~lane_invalid
            else:
                invalid_tokens = token_invalid & (token_offsets < nonneg_lengths[0])
                valid &= (pending < 0) & ~invalid_tokens.any()
                if self.validate_prefill is not None:
                    valid &= self.validate_prefill(uploaded, lengths)
        else:
            valid &= (pending >= 0) & (pending < r.vocab_size)
        present = resident & (r.status[safe_slots] == RUNNING)
        bad = present & ~valid
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        present_slots = ((slot_ids[:, None] == slots[None, :]) & present[None, :]).any(1)
        validation_input = torch.zeros((1, max(8, 2 * self.capacity)), dtype=torch.bfloat16, device=device)
        validation_input[0, : self.capacity].copy_(bad_slots)
        validation_input[0, self.capacity : 2 * self.capacity].copy_(present_slots)
        return validation_input, present_slots

    def begin(
        self,
        validation_sum: torch.Tensor,
        present: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mark rejected slots and populate bound ``Mistral5Metadata``; returns ``(active, starts_pos, safe_slots)``."""
        participants = validation_sum[0, self.capacity : 2 * self.capacity]
        mismatch = (participants > 0) & (participants < self.shard.world_size)
        bad_slots = present & ((validation_sum[0, : self.capacity] > 0) | mismatch)
        self.requests.status.copy_(torch.where(bad_slots, ERROR, self.requests.status))
        self.requests.error_code.copy_(torch.where(bad_slots, 32, self.requests.error_code))

        self.token_state.gather()
        pending_tokens = self.token_state.pending_tokens
        positions = self.token_state.positions
        active_rows = self.token_state.active
        active = active_rows != 0
        b = self.inputs
        meta = self.metadata
        device = positions.device
        slots = b.row_slot_ids[: self.rows].long()
        safe_slots = slots.clamp(0, self.capacity - 1)
        state_rows = b.request_state_rows[safe_slots, 0]

        if self.mode == "prefill" and self.rows == 1:
            length = torch.where(active, b.query_lengths[:1], 0).to(torch.int32)
            start_pos = positions[0]
            is_fresh = start_pos == 0
            meta.gdp.query_start_loc[0].zero_()
            meta.gdp.query_start_loc[1:].copy_(length)
            meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
            meta.gdp.state_is_fresh.copy_(is_fresh.view(1))
            meta.gdp.num_accepted_tokens.fill_(1)
            meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh.view(1), state_rows, 0))
            meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
            meta.gdp.num_seqs.copy_(active.to(torch.int32))
            meta.gdp.num_tokens.copy_(length)

            meta.sparse_mqa.page_table.copy_(b.page_tables[safe_slots])
            offsets = torch.arange(self.tokens, dtype=torch.int64, device=device)
            live = offsets < length[0].long()
            pos = start_pos + offsets
            meta.sparse_mqa.request_ids.zero_()
            if self.shards is None:
                page_col = (pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
                phys_page = meta.sparse_mqa.page_table[0].index_select(0, page_col).to(torch.int64)
                valid_pos = live & (phys_page >= 0)
                global_pos = torch.where(valid_pos, pos, -1)
                meta.sparse_mqa.positions.copy_(global_pos)
                meta.sparse_mqa.slots.copy_(
                    torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
                )
                meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
                if meta.sparse_mqa.local_positions is not None:
                    meta.sparse_mqa.local_positions.copy_(global_pos)
            else:
                local_pos = pos.clamp(min=0) // self.shards.world
                page_col = (local_pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
                phys_page = meta.sparse_mqa.page_table[0].index_select(0, page_col).to(torch.int64)
                valid_pos = live & (phys_page >= 0)
                global_pos = torch.where(valid_pos, pos, -1)
                meta.sparse_mqa.positions.copy_(global_pos)
                meta.sparse_mqa.slots.copy_(self.shards.token_slots(global_pos, meta.sparse_mqa.page_table[:1]))
                local_lens = torch.where(valid_pos, self.shards.local_tokens(pos + 1).to(torch.int32), 0)
                meta.sparse_mqa.cache_lengths.copy_(local_lens)
                if meta.sparse_mqa.local_positions is not None:
                    meta.sparse_mqa.local_positions.copy_(local_lens.to(torch.int64) - 1)
            tok_i64 = torch.where(live, b.token_ids[: self.tokens], 0)
            self.token_ids_i64.copy_(tok_i64)
            meta.token_ids.copy_(tok_i64.to(torch.int32))
            if meta.logit_row_indices is not None:
                meta.logit_row_indices.copy_((length.long() - 1).clamp_min(0))
            if meta.steering_scale is not None:
                assert b.steering_scales is not None
                meta.steering_scale.copy_(torch.where(valid_pos, b.steering_scales[0], 0.0).unsqueeze(1))
        elif self.mode == "prefill":
            row_ids = torch.arange(self.rows, device=device)
            submitted = row_ids < b.live_rows
            raw_lengths = b.query_lengths[: self.rows].long().clamp_min(0)
            source_lengths = torch.where(submitted, raw_lengths, 0)
            source_starts = source_lengths.cumsum(0) - source_lengths
            lengths = torch.where(active, raw_lengths, 0).to(torch.int32)
            ends = lengths.cumsum(0, dtype=torch.int32)
            starts = ends - lengths
            is_fresh = positions == 0
            meta.gdp.query_start_loc[0].zero_()
            meta.gdp.query_start_loc[1:].copy_(ends)
            meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
            meta.gdp.state_is_fresh.copy_(is_fresh)
            meta.gdp.num_accepted_tokens.fill_(1)
            meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, state_rows, 0))
            meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
            meta.gdp.num_seqs.copy_(b.live_rows.clamp(0, self.rows))
            meta.gdp.num_tokens.copy_(ends[-1:])

            pages = torch.where(active[:, None], b.page_tables[safe_slots], -1)
            meta.sparse_mqa.page_table.copy_(pages)
            offsets = torch.arange(self.tokens, dtype=torch.int32, device=device)
            row_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(self.rows - 1)
            live = offsets < ends[-1]
            within = (offsets - starts[row_idx]).to(torch.int64)
            pos = positions[row_idx] + within
            torch.index_select(meta.sparse_mqa.page_table, 0, row_idx, out=meta.sparse_mqa.token_page_table)
            if self.shards is None:
                page_col = (pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
                phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
                valid_pos = live & (phys_page >= 0)
                global_pos = torch.where(valid_pos, pos, -1)
                meta.sparse_mqa.positions.copy_(global_pos)
                meta.sparse_mqa.slots.copy_(
                    torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
                )
                meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
                if meta.sparse_mqa.local_positions is not None:
                    meta.sparse_mqa.local_positions.copy_(global_pos)
            else:
                local_pos = pos.clamp(min=0) // self.shards.world
                page_col = (local_pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
                phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
                valid_pos = live & (phys_page >= 0)
                global_pos = torch.where(valid_pos, pos, -1)
                meta.sparse_mqa.positions.copy_(global_pos)
                meta.sparse_mqa.slots.copy_(
                    self.shards.token_slots(global_pos, meta.sparse_mqa.token_page_table)
                )
                local_lens = torch.where(valid_pos, self.shards.local_tokens(pos + 1).to(torch.int32), 0)
                meta.sparse_mqa.cache_lengths.copy_(local_lens)
                if meta.sparse_mqa.local_positions is not None:
                    meta.sparse_mqa.local_positions.copy_(local_lens.to(torch.int64) - 1)
            # Mark padded tail rows with request_ids = -1 so PreparedSelectedAttention and absorb_packed skip them.
            meta.sparse_mqa.request_ids.copy_(torch.where(valid_pos, row_idx, -1).to(torch.int32))
            src_idx = (source_starts[row_idx] + within).clamp(0, self.tokens - 1)
            tok_i64 = torch.where(valid_pos, b.token_ids[src_idx], 0)
            self.token_ids_i64.copy_(tok_i64)
            meta.token_ids.copy_(tok_i64.to(torch.int32))
            if meta.logit_row_indices is not None:
                meta.logit_row_indices.copy_((ends.long() - 1).clamp(0, self.tokens - 1))
            if meta.steering_scale is not None:
                assert b.steering_scales is not None
                meta.steering_scale.copy_(
                    gather_token_steering_scale(b.steering_scales[: self.rows], row_idx, valid_mask=valid_pos)
                )
        else:
            lengths = active.to(torch.int32)
            ends = lengths.cumsum(0, dtype=torch.int32)
            starts = ends - lengths
            is_fresh = positions == 0
            meta.gdp.query_start_loc[0].zero_()
            meta.gdp.query_start_loc[1:].copy_(ends)
            meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
            meta.gdp.state_is_fresh.copy_(is_fresh)
            meta.gdp.num_accepted_tokens.fill_(1)
            meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, state_rows, 0))
            meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
            meta.gdp.num_seqs.copy_(b.live_rows.clamp(0, self.rows))
            meta.gdp.num_tokens.copy_(ends[-1:])

            meta.sparse_mqa.page_table.copy_(b.page_tables[safe_slots])
            offsets = torch.arange(self.tokens, dtype=torch.int32, device=device)
            row_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(self.rows - 1)
            live = offsets < ends[-1]
            pos = positions[row_idx]
            meta.sparse_mqa.token_page_table.copy_(meta.sparse_mqa.page_table[row_idx])
            meta.sparse_mqa.request_ids.copy_(row_idx.to(torch.int32))
            if self.shards is None:
                page_col = (pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
                phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
                valid_pos = live & (phys_page >= 0)
                global_pos = torch.where(valid_pos, pos, -1)
                meta.sparse_mqa.positions.copy_(global_pos)
                meta.sparse_mqa.slots.copy_(
                    torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
                )
                meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
                if meta.sparse_mqa.local_positions is not None:
                    meta.sparse_mqa.local_positions.copy_(global_pos)
            else:
                local_pos = pos.clamp(min=0) // self.shards.world
                page_col = (local_pos // PAGE_TOKENS).clamp(0, self.blocks - 1)
                phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
                valid_pos = live & (phys_page >= 0)
                global_pos = torch.where(valid_pos, pos, -1)
                meta.sparse_mqa.positions.copy_(global_pos)
                meta.sparse_mqa.slots.copy_(
                    self.shards.token_slots(global_pos, meta.sparse_mqa.token_page_table)
                )
                local_lens = torch.where(valid_pos, self.shards.local_tokens(pos + 1).to(torch.int32), 0)
                meta.sparse_mqa.cache_lengths.copy_(local_lens)
                if meta.sparse_mqa.local_positions is not None:
                    meta.sparse_mqa.local_positions.copy_(local_lens.to(torch.int64) - 1)
            tok_i64 = torch.where(valid_pos, pending_tokens[row_idx], 0)
            self.token_ids_i64.copy_(tok_i64)
            meta.token_ids.copy_(tok_i64.to(torch.int32))
            if meta.steering_scale is not None:
                assert b.steering_scales is not None
                meta.steering_scale.copy_(
                    gather_token_steering_scale(b.steering_scales[: self.rows], row_idx, valid_mask=valid_pos)
                )
            if meta.logit_row_indices is not None:
                meta.logit_row_indices.copy_(starts.long().clamp(0, self.tokens - 1))

        return active, positions, safe_slots

    def finish(self) -> None:
        self.token_state.consume()


class _PreparedTextGeneration:
    """Execute validated Mistral 5 prefill or decode, commit token counters, and optionally sample."""

    def __init__(
        self,
        decoder: PreparedMistral5Decoder,
        batch: _Mistral5Batch,
        pool: Mistral5StatePool,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        vision_state: VisionState | None = None,
        grammar_delivery=None,
        sample: bool = True,
    ) -> None:
        self.decoder = decoder
        self.batch = batch
        self.pool = pool
        self.sequence = sequence
        self.vision_state = vision_state
        self.sample = bool(sample)
        self.grammar_delivery = (
            None if not self.sample else resolve_grammar_delivery(batch.requests, grammar_delivery)
        )
        device = batch.requests.generation.device
        val_buf = torch.zeros((1, max(8, 2 * batch.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            val_buf,
            torch.empty_like(val_buf),
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=session)
        self.sampling: PreparedSampling | None = None
        self.completion_recorder: PreparedCompletion | None = None
        rows = batch.rows
        if self.sample:
            assert decoder.scratch.logits is not None
            self.sampling = PreparedSampling(
                decoder.scratch.logits,
                batch.requests,
                batch.inputs.row_slot_ids[:rows],
                batch.inputs.row_generations[:rows],
                batch.inputs.live_rows,
                completion,
                frame,
                sequence,
                sample_enabled=batch.inputs.sample_enabled[:rows],
                grammar_delivery=False if self.grammar_delivery is None else self.grammar_delivery,
            )
            self.sampling.prepare()
            prepare_sampling_broadcast(
                self.sampling,
                runtime=vocabulary_runtime,
                session=session,
                coordinator=coordinator,
                name=f"{name}.sampling",
            )
            self.sampling.functional(session=session)
        else:
            self.completion_recorder = PreparedCompletion(
                batch.requests,
                batch.inputs.row_slot_ids[:rows],
                batch.inputs.row_generations[:rows],
                batch.inputs.live_rows,
                completion,
                frame,
                sequence,
            )
            self.completion_recorder.prepare()
        self._save_donor_opts: dict[str, object] | None = None
        self._save_donor_prog = None
        if getattr(pool, "include_donor_indices", False):
            assert batch.metadata.logit_row_indices is not None
            self._save_donor_grid = (batch.rows, DONOR_TOPK // 256, 1)
            self._save_donor_opts = dict(TOPK=DONOR_TOPK, BLOCK_K=256, num_warps=4)
            dummy_active = torch.zeros((batch.rows,), dtype=torch.int32, device=device)
            self._save_donor_prog = prepare_triton(
                _save_donor_selected_positions_kernel,
                (
                    decoder.scratch.sparse_mqa.indexer.selected_positions,
                    batch.metadata.logit_row_indices,
                    pool.donor_selected_positions,
                    batch.metadata.gdp.final_state_indices,
                    dummy_active,
                    decoder.scratch.sparse_mqa.indexer.selected_positions.stride(0),
                    pool.donor_selected_positions.stride(0),
                ),
                self._save_donor_grid,
                **self._save_donor_opts,
            ).compiled

    def forward(
        self,
        *,
        draft_tables: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run forward and either sample or record consumption; returns ``(final_hidden, active, start_positions, safe_slots)``."""
        validation_input, present = self.batch.validate(draft_tables=draft_tables)
        totals = self.validation(validation_input)
        active, start_positions, safe_slots = self.batch.begin(totals, present)
        embed_out = self.decoder.embedding()
        if self.vision_state is not None:
            self.vision_state.inject(self.batch.metadata, embed_out)
        logits, final_hidden = self.decoder.forward_embeddings(
            embed_out,
            compute_logits=self.sample,
        )
        # Always persist selected last-token hidden state and donor indices so cross-chunk
        # MTP absorption and mid-prefill snapshots observe exact continuation state.
        active_i32 = active.to(torch.int32)
        save_hidden(
            self.decoder.scratch.selected_hidden,
            self.pool.last_hidden,
            self.batch.metadata.gdp.final_state_indices,
            active_i32,
        )
        if self._save_donor_prog is not None:
            assert self.batch.metadata.logit_row_indices is not None and self._save_donor_opts is not None
            launch_triton(
                _save_donor_selected_positions_kernel,
                self._save_donor_prog,
                (
                    self.decoder.scratch.sparse_mqa.indexer.selected_positions,
                    self.batch.metadata.logit_row_indices,
                    self.pool.donor_selected_positions,
                    self.batch.metadata.gdp.final_state_indices,
                    active_i32,
                    self.decoder.scratch.sparse_mqa.indexer.selected_positions.stride(0),
                    self.pool.donor_selected_positions.stride(0),
                ),
                self._save_donor_grid,
                **self._save_donor_opts,
            )
        self.batch.finish()
        if self.sample:
            assert logits is not None and self.sampling is not None
            if self.grammar_delivery is not None:
                publish_single_token_grammar_proposals(
                    self.batch.requests,
                    self.batch.inputs.row_slot_ids[: self.batch.rows],
                    self.batch.inputs.row_generations[: self.batch.rows],
                    self.batch.inputs.live_rows,
                    self.sequence,
                    grammar_delivery=self.grammar_delivery,
                )
            self.sampling.run(logits)
        else:
            assert self.completion_recorder is not None
            self.completion_recorder()
        return final_hidden, active, start_positions, safe_slots

    def __call__(self) -> None:
        self.forward()


class _PreparedMTPPrefill:
    """Run Mistral 5 text prefill and absorb shifted ``(token[t+1], hidden[t])`` pairs into MTP."""

    def __init__(
        self,
        generation: _PreparedTextGeneration,
        mtp: PreparedMistral5MTP,
        draft_tables: torch.Tensor | None,
    ) -> None:
        if int(getattr(generation.batch, "rows", 1)) > 1 and (mtp.is_local or draft_tables is None):
            raise ValueError(
                "packed MTP prefill requires paged draft_tables and is not supported with --mtp-local-window"
            )
        self.generation = generation
        self.mtp = mtp
        self.draft_tables = draft_tables
        self.tokens = generation.batch.tokens
        self.dim = generation.decoder.config.dim

    def __call__(self) -> None:
        g = self.generation
        b = g.batch
        rows = int(getattr(b, "rows", 1))
        device = b.requests.generation.device
        slots = b.inputs.row_slot_ids[:rows].long().clamp(0, b.capacity - 1)
        raw_state_rows = b.inputs.request_state_rows[slots, 0]
        mem_cap = getattr(g.pool, "memory_capacity", None)
        if isinstance(mem_cap, torch.Tensor):
            safe_state_rows = torch.minimum(raw_state_rows.clamp_min(0), (mem_cap[0] - 1).clamp_min(0))
        else:
            safe_state_rows = raw_state_rows.clamp(0, g.pool.last_hidden.shape[0] - 1)
        previous = torch.empty((rows, self.dim), dtype=torch.bfloat16, device=device)
        gather_rows(g.pool.last_hidden, safe_state_rows, previous)

        final_hidden, active, start_positions, safe_slots = g.forward(draft_tables=self.draft_tables)
        if rows > 1:
            if self.mtp.is_local or self.draft_tables is None:
                raise ValueError(
                    "packed MTP prefill requires paged draft_tables and is not supported with --mtp-local-window"
                )
            self.mtp.absorb_packed(
                b.token_ids_i64,
                final_hidden,
                previous,
                row_ids=b.metadata.sparse_mqa.request_ids,
                row_starts=b.metadata.gdp.query_start_loc[:-1],
                start_positions=start_positions,
                active=active,
                page_tables=self.draft_tables[safe_slots],
            )
            return

        before = start_positions[0]
        length = b.metadata.gdp.num_tokens[0].long()
        skip = (before == 0).long()
        draft_length = torch.where(active[0], (length - skip).clamp_min(0), 0)
        draft_start = (before - 1).clamp_min(0)

        rows_idx = torch.arange(self.tokens, dtype=torch.int64, device=device)
        src_idx = (rows_idx + skip).clamp_max(self.tokens - 1)
        shifted_tokens = b.token_ids_i64[src_idx]
        shifted_hidden = final_hidden[(src_idx - 1).clamp_min(0)]
        shifted_hidden = torch.where(((rows_idx == 0) & (before > 0))[:, None], previous, shifted_hidden)
        if self.mtp.is_local:
            assert isinstance(self.mtp.pool, LocalMTPPool)
            w_cap = min(self.tokens, self.mtp.pool.window_size)
            tail_off = (draft_length - w_cap).clamp_min(0)
            tail_len = (draft_length - tail_off).clamp_max(w_cap)
            tail_start = draft_start + tail_off
            tail_idx = (tail_off + torch.arange(w_cap, dtype=torch.int64, device=device)).clamp_max(self.tokens - 1)
            self.mtp.absorb_batch(
                shifted_tokens[tail_idx].unsqueeze(0),
                shifted_hidden[tail_idx].unsqueeze(0),
                start_positions=tail_start.view(1),
                counts=tail_len.view(1).to(torch.int32),
                state_rows=b.inputs.request_state_rows[safe_slots, 0],
            )
        else:
            assert self.draft_tables is not None
            self.mtp.absorb_batch(
                shifted_tokens.unsqueeze(0),
                shifted_hidden.unsqueeze(0),
                start_positions=draft_start.view(1),
                counts=draft_length.view(1).to(torch.int32),
                page_tables=self.draft_tables[safe_slots],
            )


class _MTPCollectives:
    """Dispatch MTP residual-width, latent-width, and vocabulary collective calls per prepared graph row capacity."""

    def __init__(
        self,
        *,
        dim_row_counts: tuple[int, ...],
        latent_row_counts: tuple[int, ...],
        vocab_row_counts: tuple[int, ...],
        dim: int,
        latent_dim: int,
        vocab_size: int,
        local_vocab: int,
        logits_dtype: torch.dtype,
        device: torch.device,
        runtime,
        prefill_runtime=None,
        vocabulary_runtime,
        coordinator,
        session,
        name: str,
        include_vocab_gather: bool = True,
    ) -> None:
        self._dim = dim
        self._latent_dim = latent_dim
        self._dim_ar: dict[int, PreparedAllReduce] = {}
        self._latent_ar: dict[int, PreparedAllReduce] = {}
        self._vocab_ag: dict[int, PreparedAllGather] = {}
        if runtime is not None and getattr(runtime, "world_size", 1) > 1:
            dim_rows = tuple(sorted(set(dim_row_counts)))
            if dim_rows:
                dim_src = torch.zeros((dim_rows[-1], dim), dtype=torch.bfloat16, device=device)
                dim_dst = torch.empty_like(dim_src)
                for rows in dim_rows:
                    ar_d = PreparedAllReduce(
                        dim_src[:rows],
                        dim_dst[:rows],
                        runtime=_prefill_collective_runtime(rows, runtime, prefill_runtime),
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.ar_dim_{rows}",
                    )
                    ar_d.functional(session=session)
                    self._dim_ar[rows] = ar_d

            latent_rows = tuple(sorted(set(latent_row_counts)))
            if latent_rows:
                lat_src = torch.zeros((latent_rows[-1], latent_dim), dtype=torch.bfloat16, device=device)
                lat_dst = torch.empty_like(lat_src)
                for rows in latent_rows:
                    ar_l = PreparedAllReduce(
                        lat_src[:rows],
                        lat_dst[:rows],
                        runtime=_prefill_collective_runtime(rows, runtime, prefill_runtime),
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.ar_latent_{rows}",
                    )
                    ar_l.functional(session=session)
                    self._latent_ar[rows] = ar_l

            if include_vocab_gather:
                vocab_rows = tuple(sorted(set(vocab_row_counts)))
                if vocab_rows:
                    local_logits = torch.zeros((vocab_rows[-1], local_vocab), dtype=logits_dtype, device=device)
                    full_logits = torch.zeros((vocab_rows[-1], vocab_size), dtype=logits_dtype, device=device)
                    for rows in vocab_rows:
                        ag = PreparedAllGather(
                            local_logits[:rows],
                            full_logits[:rows],
                            runtime=vocabulary_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"{name}.vocab_ag_{rows}",
                        )
                        ag.functional(session=session)
                        self._vocab_ag[rows] = ag

    def all_reduce(self, tensor: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        rows, cols = int(tensor.shape[0]), int(tensor.shape[1])
        table = self._dim_ar if cols == self._dim else self._latent_ar
        op = table.get(rows)
        if op is None:
            raise KeyError(f"no prepared MTP all-reduce for shape {(rows, cols)}")
        if out is not None:
            return op(tensor, out)
        reduced = op(tensor)
        tensor.copy_(reduced)
        return tensor

    def vocab_all_gather(self, local_logits: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        rows = int(local_logits.shape[0])
        op = self._vocab_ag.get(rows)
        if op is None:
            raise KeyError(f"no prepared MTP vocab all-gather for {rows} rows")
        return op(local_logits, out)


class _SpeculativeContext:
    """Shared device state and prepared MTP drafter owned across speculative rounds."""

    def __init__(
        self,
        weights: Mistral5Weights,
        pool: Mistral5StatePool,
        requests: DeviceRequestState,
        inputs: BatchInputs,
        *,
        workspaces: DecoderWorkspaces,
        completion: CompletionOutputs,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        session: RecordedPreparationSession,
        runtime,
        prefill_runtime=None,
        vocabulary_runtime,
        coordinator,
        sampling_runtime=None,
        logprob_runtime=None,
        max_prefill_tokens: int,
        decode_batch_capacities: tuple[int, ...],
        absorb_capacities: tuple[int, ...],
        max_verify_tokens: int,
        min_verify_tokens: int,
        max_draft_tokens: int,
        stream_overlap: bool,
        context: ContextParallel | None = None,
        page_tokens: int = PAGE_TOKENS,
        offload_overlap: bool = False,
        mtp_local_window: int | None = None,
        max_conv_batch: int | None = None,
        max_record_slots: int | None = None,
    ) -> None:
        device = pool.backing.device
        blocks = int(inputs.page_tables.shape[1])
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.workspaces = workspaces
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.session = session
        self.runtime = runtime
        self.prefill_runtime = prefill_runtime
        self.vocabulary_runtime = vocabulary_runtime
        self.sampling_runtime = sampling_runtime
        self.logprob_runtime = logprob_runtime
        self.vocabulary_parallel = sampling_runtime is not None and weights.shard.world_size > 1
        self.coordinator = coordinator
        self.max_width = int(max_draft_tokens) + 1
        self.stream_overlap = stream_overlap
        self.context = context
        self.shards = None if context is None else context.shards
        self.page_tokens = page_tokens
        self.offload_overlap = bool(offload_overlap)
        self.mtp_local_window = mtp_local_window
        self.has_paged_mtp = mtp_local_window is None
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables: torch.Tensor | None = (
            torch.full_like(inputs.page_tables, -1) if self.has_paged_mtp else None
        )
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        if mtp_local_window is not None:
            lk, lv = pool.local_mtp_kv()
            self.mtp_pool: MTPPool | LocalMTPPool = LocalMTPPool(lk, lv, window_size=mtp_local_window)
        else:
            mtp_view = pool.mtp()
            assert mtp_view.index_k_cache is not None
            self.mtp_pool = MTPPool.from_views(
                mtp_view.key_cache,
                mtp_view.value_cache,
                mtp_view.index_k_cache,
            )
        decode_caps = tuple(sorted(set(decode_batch_capacities)))
        absorb_caps = tuple(sorted(set(absorb_capacities)))
        max_decode_batch = decode_caps[-1]
        eff_max_prefill_tokens = (
            max(*absorb_caps, min(max_prefill_tokens, mtp_local_window))
            if mtp_local_window is not None
            else max_prefill_tokens
        )
        logits_dtype = torch.float32 if weights.config.unemb_logits_in_fp32 else torch.bfloat16
        self.mtp_collectives = (
            _MTPCollectives(
                dim_row_counts=tuple(sorted({*decode_caps, *absorb_caps, eff_max_prefill_tokens})),
                latent_row_counts=decode_caps,
                vocab_row_counts=decode_caps,
                dim=weights.config.dim,
                latent_dim=weights.config.moe.expert_latent_dim,
                vocab_size=weights.config.vocab_size,
                local_vocab=weights.config.local_vocab_size(weights.shard),
                logits_dtype=logits_dtype,
                device=device,
                runtime=runtime,
                prefill_runtime=prefill_runtime,
                vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name="mistral5.mtp",
                include_vocab_gather=not self.vocabulary_parallel,
            )
            if weights.shard.world_size > 1
            else None
        )
        assert weights.mtp is not None
        draft_lm_head = weights.lm_head if weights.mtp.draft_head is None else weights.mtp.draft_head
        donor_kv = pool.sparse_mqa(DONOR_KV_BLOCK_IDX) if weights.mtp.global_kv_tap is not None else None
        self.mtp = PreparedMistral5MTP(
            weights.config,
            weights.mtp,
            weights.embedding,
            draft_lm_head,
            self.mtp_pool,
            donor_kv=donor_kv,
            max_batch_size=max_decode_batch,
            max_prefill_tokens=eff_max_prefill_tokens,
            decode_batch_capacities=decode_caps,
            absorb_capacities=absorb_caps,
            prefill_cache_only=True,
            max_pages_per_seq=blocks,
            default_depth=max(1, max_draft_tokens),
            shard=weights.shard,
            session=session,
            workspace=workspaces.main,
            all_reduce=None if self.mtp_collectives is None else self.mtp_collectives.all_reduce,
            vocab_all_gather=(
                None
                if self.mtp_collectives is None or self.vocabulary_parallel
                else self.mtp_collectives.vocab_all_gather
            ),
            prefill_compute_logits=False,
            name="mistral5.mtp",
            context=None if self.mtp_local_window is not None else context,
        )
        self.conv_states_by_batch: dict[int, ConvSpeculativeState] = {}
        self._gdp_conv_views = tuple(state.conv_state for state in pool.gdp_states())
        cfg = weights.config
        record_slots = max(1, max_verify_tokens if max_record_slots is None else max_record_slots)
        self.shared_gdp_records = GDPMultiLayerRecords.allocate(
            cfg.num_gdp_blocks,
            record_slots,
            cfg.local_gdp_v_heads(weights.shard),
            1,
            device,
            num_householder=cfg.gdp.num_householder,
            key_head_dim=cfg.gdp.qk_head_dim,
            value_head_dim=cfg.gdp.v_head_dim,
        )
        conv_dim = cfg.gdp.conv_dim // weights.shard.world_size
        conv_batch = max(max_decode_batch, 1 if max_conv_batch is None else max_conv_batch)
        self.shared_conv_snapshot = torch.zeros(
            (cfg.num_gdp_blocks, conv_batch, cfg.gdp.conv_kernel_size - 1, conv_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        weights_support_mxfp8 = decoder_weights_support_fused_w2_mxfp8(weights, device)
        verify_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
            max_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        verify_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
            min_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        verify_gdp_mx, verify_gdp_bf16 = decoder_gdp_gated_scratch_flags(
            weights,
            min_verify_tokens,
            max_verify_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        has_tiered_moe = decoder_weights_have_tiered_moe(weights)
        self.shared_verify_scratch = DecoderScratch.allocate(
            max_verify_tokens,
            weights.config,
            device,
            world_size=weights.shard.world_size,
            logit_rows=max_verify_tokens,
            compute_logits=True,
            context_parallel=context is not None,
            remote=False if context is None else context.remote,
            gather_logits=not self.vocabulary_parallel,
            allocate_w2_mx=verify_w2_mx,
            allocate_intermediate=not verify_all_fused,
            include_mxfp8_gdp_gated=verify_gdp_mx,
            include_bf16_gdp_gated=verify_gdp_bf16,
            allocate_mxfp8=decoder_weights_have_mxfp8_inputs(weights),
            allocate_tiered_scratch=has_tiered_moe,
            allocate_tiered_prefill_acc=decoder_needs_tiered_prefill_acc(
                weights, max_verify_tokens, mode="verify"
            ),
            dedicated_selected_positions=pool.include_donor_indices,
        )

    def verify_scratch_for(self, tokens: int) -> DecoderScratch:
        return self.shared_verify_scratch.rows(tokens, logit_rows=tokens)

    def gdp_records_for(self, batch: int, width: int) -> GDPMultiLayerRecords:
        return self.shared_gdp_records.view(batch, width)

    def conv_state_for_batch(self, batch: int, max_width: int) -> ConvSpeculativeState:
        existing = self.conv_states_by_batch.get(batch)
        if existing is not None:
            return existing
        cfg = self.weights.config
        conv_dim = cfg.gdp.conv_dim // self.weights.shard.world_size
        shared_snap = getattr(self, "shared_conv_snapshot", None)
        state = ConvSpeculativeState(
            num_layers=cfg.num_gdp_blocks,
            max_seqs=batch,
            conv_dim=conv_dim,
            device=self.pool.backing.device,
            max_width=max(max_width, self.max_width),
            null_state_index=0,
            allocate_verify_inputs=False,
            snapshot=None if shared_snap is None else shared_snap[:, :batch],
        )
        state.bind_conv_states(self._gdp_conv_views, index_dtype=torch.int64)
        self.conv_states_by_batch[batch] = state
        return state


class _PreparedSpeculativeRound:
    """Propose up to ``width - 1`` MTP drafts, verify with target backbone, and commit exact hybrid state."""

    def __init__(self, ctx: _SpeculativeContext, batch: int, width: int, name: str) -> None:
        self.ctx = ctx
        self.batch = batch
        self.width = width
        self.name = name
        self.vocabulary_parallel = ctx.vocabulary_parallel
        device = ctx.pool.backing.device
        blocks = int(ctx.inputs.page_tables.shape[1])
        vocab = ctx.requests.vocab_size
        cfg = ctx.weights.config
        self.local_vocab = cfg.local_vocab_size(ctx.weights.shard) if self.vocabulary_parallel else vocab

        self.gdp_records = ctx.gdp_records_for(batch, width)
        self.verify_metadata = Mistral5Metadata.allocate(
            batch * width,
            batch,
            blocks,
            device,
            use_local_positions=ctx.context is not None,
            logit_rows=batch * width,
            steering=(ctx.inputs.steering_scales is not None),
        )
        verify_overlap = ctx.stream_overlap and (ctx.weights.shard.world_size > 1 or batch * width >= 16 or ctx.offload_overlap)
        self.verify_decoder = PreparedMistral5Decoder(
            ctx.weights,
            ctx.pool,
            self.verify_metadata,
            mode="verify",
            session=ctx.session,
            workspace=ctx.workspaces.main,
            moe_workspace=ctx.workspaces.moe if verify_overlap else ctx.workspaces.main,
            scratch=ctx.verify_scratch_for(batch * width),
            name=f"{name}.target",
            stream_overlap=verify_overlap,
            max_width=width,
            gdp_records=self.gdp_records,
            gather_logits=not self.vocabulary_parallel,
            runtime=ctx.runtime,
            vocabulary_runtime=ctx.vocabulary_runtime,
            coordinator=ctx.coordinator,
            context=ctx.context,
        )
        self.conv_state = ctx.conv_state_for_batch(batch, width)
        self.validate_meta = Mistral5Metadata.allocate(batch, batch, blocks, device)
        self.validator = _Mistral5Batch(
            ctx.inputs,
            ctx.requests,
            self.validate_meta,
            mode="decode",
            shard=ctx.weights.shard,
            pages=ctx.pool.memory_capacity[1:],
            state_capacity=ctx.pool.memory_capacity[:1],
            shards=ctx.shards,
        )
        val_buf = torch.zeros((1, max(8, 2 * ctx.requests.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            val_buf,
            torch.empty_like(val_buf),
            runtime=ctx.runtime,
            coordinator=ctx.coordinator,
            session=ctx.session,
            name=f"{name}.validation",
        )
        self.validation.functional(session=ctx.session)

        drafts_example = torch.zeros((batch, width - 1), dtype=torch.int64, device=device)
        candidates_example = torch.zeros((batch, width), dtype=torch.int64, device=device)
        valid_example = torch.zeros((batch, width - 1), dtype=torch.bool, device=device)
        seed_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        offset_example = torch.zeros((batch,), dtype=torch.int64, device=device)
        row_args = (
            ctx.requests,
            ctx.inputs.row_slot_ids[:batch],
            ctx.inputs.row_generations[:batch],
            ctx.inputs.live_rows,
        )
        limits = ctx.inputs.query_lengths[:batch]

        self.sharded_proposal: PreparedVocabularySoftmax | None = None
        self.sharded_logprobs: PreparedVocabularyParallelLogprobs | None = None
        self._has_raw_lse = False
        if self.vocabulary_parallel:
            from hyperflare_recipes.components.vocabulary_sampling import (
                NORM_STATS_WORDS,
                PreparedVocabularyBlockVerification,
                PreparedVocabularySoftmax,
                sampling_policy_uses_filters,
            )

            self.sampling_layouts = {}
            assert self.verify_decoder.scratch.local_logits is not None
            local_vocab = self.local_vocab
            start = ctx.weights.shard.rank * local_vocab
            logits_bw = self.verify_decoder.scratch.local_logits.view(batch, width, local_vocab)
            probs_example = torch.zeros((batch, width - 1, local_vocab), dtype=torch.float32, device=device)
            draft_norm_stats_example = torch.zeros(
                (batch, width - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            target_probs_example = torch.empty((batch, width, local_vocab), dtype=torch.float32, device=device)
            target_valid_example = torch.empty((batch, width), dtype=torch.bool, device=device)
            target_norm_stats_example = torch.empty(
                (batch, width, NORM_STATS_WORDS), dtype=torch.float32, device=device
            )
            raw_lse_example = (
                torch.empty((batch, width), dtype=torch.float32, device=device)
                if ctx.completion.logprobs is not None
                else None
            )
            self._has_raw_lse = raw_lse_example is not None
            sharded_options = dict(
                start=start,
                runtime=ctx.sampling_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                token_limits=limits,
            )
            self.proposals = ()
            if width > 1:
                assert ctx.mtp._decode.logits is not None
                draft_logits_example = ctx.mtp._decode.logits[:batch, None, :].expand(batch, width - 1, -1)
                self.sharded_proposal = PreparedVocabularySoftmax(
                    draft_logits_example,
                    probs_example,
                    valid_example,
                    *row_args,
                    drafts_example,
                    seeds=seed_example,
                    offsets=offset_example,
                    tokens=drafts_example,
                    norm_stats=draft_norm_stats_example,
                    name=f"{name}.proposal",
                    **sharded_options,
                )
                self.sharded_proposal.prepare()
            row_offsets = (
                self.verify_metadata.gdp.query_start_loc[:batch]
                if getattr(ctx.requests, "grammar_delivery", None) is not None
                else None
            )
            self.target_dist = PreparedVocabularySoftmax(
                logits_bw,
                target_probs_example,
                target_valid_example,
                *row_args,
                drafts_example,
                apply_filters=sampling_policy_uses_filters(RECIPE.sampling_defaults),
                norm_stats=target_norm_stats_example,
                raw_lse=raw_lse_example,
                logprob_requested=ctx.completion.requested if raw_lse_example is not None else None,
                row_offsets=row_offsets,
                name=f"{name}.target",
                **sharded_options,
            )
            self.target_dist.prepare()
            self.verify_op = PreparedVocabularyBlockVerification(
                probs_example,
                drafts_example,
                target_probs_example,
                *row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=target_valid_example,
                draft_norm_stats=draft_norm_stats_example,
                target_norm_stats=target_norm_stats_example,
                name=f"{name}.verification",
                **sharded_options,
            )
            self.verify_op.prepare()
            self.sharded_logprobs = PreparedVocabularyParallelLogprobs(
                logits_bw,
                ctx.completion,
                *row_args[1:],
                ctx.frame,
                vocabulary=vocab,
                offset=start,
                runtime=ctx.logprob_runtime,
                session=ctx.session,
                coordinator=ctx.coordinator,
                name=f"{name}.logprobs",
                raw_lse=raw_lse_example,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                *row_args[1:],
                ctx.completion,
                ctx.frame,
                ctx.sequence,
                logprobs=self.sharded_logprobs,
                rng=ctx.rng,
                token_limits=limits,
            )
            self.commit_op.prepare()
            if self.sharded_proposal is not None:
                self.sharded_proposal.functional(session=ctx.session)
            self.target_dist.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)
        else:
            self.sampling_layouts = {
                "target": PreparedSpeculativeDistributions.scratch_layout(batch, width, vocab),
                "verify": PreparedStochasticVerification.scratch_layout(batch, width, vocab),
            }
            if width > 1:
                self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(batch, 1, vocab)

            draft_logits_example = torch.zeros((batch, 1, vocab), dtype=torch.float32, device=device)
            probs_example = torch.zeros((batch, width - 1, vocab), dtype=torch.float32, device=device)
            sampled_example = torch.zeros((batch,), dtype=torch.int64, device=device)
            sampling_scratch = self._sampling_scratch(device)

            assert self.verify_decoder.scratch.logits is not None
            logits_bw = self.verify_decoder.scratch.logits.view(batch, width, vocab)

            self.target_dist = PreparedSpeculativeDistributions(
                logits_bw,
                *row_args,
                drafts_example,
                token_limits=limits,
                row_offsets=self.verify_metadata.gdp.query_start_loc[:batch],
                workspace=sampling_scratch["target"],
            )
            self.proposals = tuple(
                PreparedDraftDistribution(
                    draft_logits_example,
                    *row_args,
                    drafts_example,
                    prefix_offset=step,
                    seed=seed_example,
                    offset=offset_example,
                    sampled=sampled_example,
                    workspace=sampling_scratch["proposal"],
                )
                for step in range(width - 1)
            )
            self.target_dist.prepare()
            for proposal in self.proposals:
                proposal.prepare()
            self.verify_op = PreparedStochasticVerification(
                probs_example,
                drafts_example,
                self.target_dist.probabilities,
                *row_args,
                rng=ctx.rng,
                draft_valid=valid_example,
                target_valid=self.target_dist.valid,
                token_limits=limits,
                workspace=sampling_scratch["verify"],
            )
            self.verify_op.prepare()
            prepare_sampling_broadcasts(
                self.proposals,
                self.verify_op,
                collectives=ctx.collectives,
                session=ctx.session,
                name=name,
            )
            self.commit_op = PreparedSpeculativeCommit(
                ctx.requests,
                self.verify_op.output,
                candidates_example,
                ctx.inputs.row_slot_ids[:batch],
                ctx.inputs.row_generations[:batch],
                ctx.inputs.live_rows,
                ctx.completion,
                ctx.frame,
                ctx.sequence,
                logits=logits_bw,
                rng=ctx.rng,
                token_limits=limits,
            )
            self.commit_op.prepare()

            self.target_dist.functional(session=ctx.session)
            for proposal in self.proposals:
                proposal.functional(session=ctx.session)
            self.verify_op.functional(session=ctx.session)
            self.commit_op.functional(session=ctx.session)

        self.commit_task: side_streams.Task | None = None
        if ctx.stream_overlap and device.type == "cuda":
            verify_dec = self.verify_decoder
            verify_meta = self.verify_metadata
            conv_st = self.conv_state

            def _run_commit_and_rollback(
                inputs,
                _outputs,
                _dec=verify_dec,
                _meta=verify_meta,
                _conv=conv_st,
            ):
                emitted_in = inputs[0]
                _dec.commit_gdp_speculation(
                    source_state_indices=_meta.gdp.initial_state_indices,
                    accepted_lens=emitted_in,
                    num_seqs=_meta.gdp.num_seqs,
                    final_state_indices=_meta.gdp.final_state_indices,
                )
                _conv.rollback_speculative_tail(
                    _meta.gdp.initial_state_indices,
                    emitted_in,
                    _meta.gdp.num_seqs,
                    final_state_indices=_meta.gdp.final_state_indices,
                )

            self.commit_task = side_streams.register(
                _run_commit_and_rollback,
                "mistral5-spec-state",
                device,
                low_priority=True,
            )

        self.donor_sel_buf: torch.Tensor | None = None
        self.donor_pt_buf: torch.Tensor | None = None
        self.donor_clens_buf: torch.Tensor | None = None
        self._gather_donor_prog = None
        self._save_donor_prog = None
        if ctx.pool.include_donor_indices:
            self._donor_grid = (batch, DONOR_TOPK // 256, 1)
            self._donor_opts = dict(TOPK=DONOR_TOPK, BLOCK_K=256, num_warps=4)
            dummy_rows = torch.zeros((batch,), dtype=torch.int64, device=device)
            dummy_act = torch.zeros((batch,), dtype=torch.int32, device=device)
            self._save_donor_prog = prepare_triton(
                _save_donor_selected_positions_kernel,
                (
                    self.verify_decoder.scratch.sparse_mqa.indexer.selected_positions,
                    dummy_rows,
                    ctx.pool.donor_selected_positions,
                    dummy_rows,
                    dummy_act,
                    self.verify_decoder.scratch.sparse_mqa.indexer.selected_positions.stride(0),
                    ctx.pool.donor_selected_positions.stride(0),
                ),
                self._donor_grid,
                **self._donor_opts,
            ).compiled
            if width > 1:
                d_lane = ctx.mtp.decode_lane(batch)
                self.donor_sel_buf = torch.full((d_lane.rows, DONOR_TOPK), -1, dtype=torch.int32, device=device)
                if batch < d_lane.rows:
                    self.donor_pt_buf = torch.full((d_lane.rows, blocks), -1, dtype=torch.int32, device=device)
                    self.donor_clens_buf = torch.zeros((d_lane.rows,), dtype=torch.int32, device=device)
                self._gather_donor_prog = prepare_triton(
                    _gather_donor_selected_positions_kernel,
                    (
                        ctx.pool.donor_selected_positions,
                        dummy_rows,
                        self.donor_sel_buf,
                        ctx.pool.donor_selected_positions.stride(0),
                        self.donor_sel_buf.stride(0),
                    ),
                    self._donor_grid,
                    **self._donor_opts,
                ).compiled

    def close(self) -> None:
        """Deregister post-verify side-stream task."""
        if self.commit_task is not None:
            self.commit_task.close()
            self.commit_task = None

    def _sampling_scratch(self, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
        return {
            role: {
                key: torch.empty(shape, dtype=dtype, device=device)
                for key, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def _run_mtp_draft_step(
        self,
        tokens: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        page_tables: torch.Tensor | None,
        active_mask: torch.Tensor,
        *,
        step_idx: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one MTP decode step on the lane sized to ``self.batch`` without host syncs."""
        mtp = self.ctx.mtp
        b = self.batch
        d = mtp.decode_lane(b)
        if mtp.is_local:
            assert d.local_decode_positions is not None
            d.token_ids[:b].copy_(tokens)
            d.input_hidden[:b].copy_(hidden)
            d.local_decode_positions[:b].copy_(torch.where(active_mask, positions, -1))
            if b < d.rows:
                d.token_ids[b:].zero_()
                d.input_hidden[b:].zero_()
                d.local_decode_positions[b:].fill_(-1)
            d.run_full(compute_logits=True, local_step_idx=step_idx)
        else:
            assert page_tables is not None and d.metadata is not None
            src_pages = int(page_tables.shape[1])
            meta = MTPMetadata.for_decode_batch(
                positions, page_tables, active_mask=active_mask, shards=self.ctx.shards
            )

            d.token_ids[:b].copy_(tokens)
            d.input_hidden[:b].copy_(hidden)
            d.metadata.positions[:b].copy_(meta.positions)
            d.metadata.slot_mapping[:b].copy_(meta.slot_mapping)
            d.metadata.cache_lengths[:b].copy_(meta.cache_lengths)
            d.metadata.page_table[:b, :src_pages].copy_(meta.page_table)
            if src_pages < d.max_pages:
                d.metadata.page_table[:b, src_pages:].fill_(-1)
            if b < d.rows:
                d.token_ids[b:].zero_()
                d.input_hidden[b:].zero_()
                d.metadata.positions[b:].fill_(-1)
                d.metadata.slot_mapping[b:].fill_(-1)
                d.metadata.cache_lengths[b:].zero_()
                d.metadata.page_table[b:].fill_(-1)

            d.run_full(compute_logits=True)

        assert d.logits is not None
        if not self.vocabulary_parallel and mtp.vocab_all_gather is not None:
            full_logits = mtp.vocab_all_gather(d.logits, mtp.full_logits_buffer(d.rows))
            return d.output_hidden[:b].clone(), full_logits[:b]
        return d.output_hidden[:b].clone(), d.logits[:b]

    def _populate_verify_metadata(
        self,
        safe_slots: torch.Tensor,
        limits: torch.Tensor,
        active: torch.Tensor,
        before: torch.Tensor,
        candidates: torch.Tensor,
    ) -> None:
        ctx = self.ctx
        b, w = self.batch, self.width
        blocks = int(ctx.inputs.page_tables.shape[1])
        device = safe_slots.device
        meta = self.verify_metadata

        lengths = torch.where(active, limits, 0).to(torch.int32)
        ends = lengths.cumsum(0, dtype=torch.int32)
        starts = ends - lengths
        state_rows = ctx.inputs.request_state_rows[safe_slots, 0]
        is_fresh = before == 0

        meta.gdp.query_start_loc[0].zero_()
        meta.gdp.query_start_loc[1:].copy_(ends)
        meta.gdp.state_slot_ids.copy_(torch.where(active, state_rows, -1))
        meta.gdp.state_is_fresh.copy_(is_fresh)
        meta.gdp.num_accepted_tokens.fill_(1)
        meta.gdp.initial_state_indices.copy_(torch.where(active & ~is_fresh, state_rows, 0))
        meta.gdp.final_state_indices.copy_(torch.where(active, state_rows, 0))
        meta.gdp.num_seqs.copy_(ctx.inputs.live_rows.clamp(0, b))
        meta.gdp.num_tokens.copy_(ends[-1:])

        meta.sparse_mqa.page_table.copy_(ctx.inputs.page_tables[safe_slots])
        offsets = torch.arange(b * w, dtype=torch.int32, device=device)
        row_idx = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(b - 1)
        col_idx = (offsets - starts[row_idx]).long()
        live = offsets < ends[-1]
        pos = before[row_idx] + col_idx
        meta.sparse_mqa.token_page_table.copy_(meta.sparse_mqa.page_table[row_idx])
        meta.sparse_mqa.request_ids.copy_(row_idx.to(torch.int32))
        if ctx.shards is None:
            page_col = (pos // PAGE_TOKENS).clamp(0, blocks - 1)
            phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
            valid_pos = live & (phys_page >= 0)
            global_pos = torch.where(valid_pos, pos, -1)
            meta.sparse_mqa.positions.copy_(global_pos)
            meta.sparse_mqa.slots.copy_(
                torch.where(valid_pos, phys_page * PAGE_TOKENS + (pos % PAGE_TOKENS), -1)
            )
            meta.sparse_mqa.cache_lengths.copy_(torch.where(valid_pos, (pos + 1).to(torch.int32), 0))
            if meta.sparse_mqa.local_positions is not None:
                meta.sparse_mqa.local_positions.copy_(global_pos)
        else:
            local_pos = pos.clamp(min=0) // ctx.shards.world
            page_col = (local_pos // PAGE_TOKENS).clamp(0, blocks - 1)
            phys_page = meta.sparse_mqa.page_table[row_idx, page_col].to(torch.int64)
            valid_pos = live & (phys_page >= 0)
            global_pos = torch.where(valid_pos, pos, -1)
            meta.sparse_mqa.positions.copy_(global_pos)
            meta.sparse_mqa.slots.copy_(ctx.shards.token_slots(global_pos, meta.sparse_mqa.token_page_table))
            local_lens = torch.where(valid_pos, ctx.shards.local_tokens(pos + 1).to(torch.int32), 0)
            meta.sparse_mqa.cache_lengths.copy_(local_lens)
            if meta.sparse_mqa.local_positions is not None:
                meta.sparse_mqa.local_positions.copy_(local_lens.to(torch.int64) - 1)

        flat_src = (row_idx.long() * w + col_idx).clamp(0, b * w - 1)
        tok_i64 = torch.where(valid_pos, candidates.reshape(-1)[flat_src], 0)
        meta.token_ids.copy_(tok_i64.to(torch.int32))
        assert meta.logit_row_indices is not None
        cols = torch.arange(w, dtype=torch.int64, device=device)
        meta.logit_row_indices.copy_((starts[:, None].long() + cols).clamp(0, b * w - 1).reshape(-1))
        if meta.steering_scale is not None:
            assert ctx.inputs.steering_scales is not None
            meta.steering_scale.copy_(
                gather_token_steering_scale(ctx.inputs.steering_scales[:b], row_idx, valid_mask=valid_pos)
            )

    def _validate_round(
        self,
        slots: torch.Tensor,
        safe: torch.Tensor,
        limits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validate speculative widths, target page tables, and shifted draft tables for active rows only."""
        ctx = self.ctx
        w = self.width
        device = safe.device
        validation, present = self.validator.validate()
        present_row = self.validator.present_rows()
        before_req = ctx.requests.consumed_tokens[safe]
        end = before_req + limits
        pt = ctx.page_tokens
        bad = (limits < 1) | (limits > w) | (end > ctx.inputs.page_tables.shape[1] * pt)
        pages = ctx.inputs.page_tables[safe]
        block_ids = torch.arange(pages.shape[1], device=device)
        required = block_ids < (end[:, None] + pt - 1) // pt
        bad |= (required & ((pages < 0) | (pages >= self.validator.pages))).any(1)
        if ctx.draft_tables is not None:
            draft_start = (before_req - 1).clamp_min(0)
            draft_end = draft_start + limits
            bad |= draft_end > ctx.draft_tables.shape[1] * pt
            draft_pages = ctx.draft_tables[safe]
            draft_required = block_ids < (draft_end[:, None] + pt - 1) // pt
            bad |= (draft_required & ((draft_pages < 0) | (draft_pages >= self.validator.pages))).any(1)
        bad = present_row & bad
        slot_ids = torch.arange(ctx.requests.capacity, device=device)
        bad_slots = ((slot_ids[:, None] == slots[None, :]) & bad[None, :]).any(1)
        validation[0, : ctx.requests.capacity].add_(bad_slots)
        return validation, present

    def __call__(self) -> None:
        ctx = self.ctx
        b, w = self.batch, self.width
        dim = ctx.weights.config.dim
        vocab = ctx.requests.vocab_size
        device = ctx.inputs.token_ids.device

        scratch = self._sampling_scratch(device)
        slots = ctx.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, ctx.requests.capacity - 1)
        limits = ctx.inputs.query_lengths[:b]
        slot_ids = torch.arange(ctx.requests.capacity, device=device)

        validation, present = self._validate_round(slots, safe, limits)

        totals = self.validation(validation)
        active, _, _ = self.validator.begin(totals, present)
        before = ctx.requests.consumed_tokens[safe]
        pending = ctx.requests.pending_token[safe]

        previous = torch.empty((b, dim), dtype=torch.bfloat16, device=device)
        state_rows = ctx.inputs.request_state_rows[safe, 0]
        gather_rows(ctx.pool.last_hidden, state_rows, previous)

        base_offset = torch.where(
            ctx.draft_generation[safe] == ctx.requests.generation[safe],
            ctx.draft_offset[safe],
            0,
        )
        seed = ctx.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, self.local_vocab), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        draft_norm_stats = None
        if self.vocabulary_parallel:
            from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

            draft_norm_stats = torch.zeros((b, w - 1, NORM_STATS_WORDS), dtype=torch.float32, device=device)
        gates = None
        if self.vocabulary_parallel and self.sharded_proposal is not None:
            gates = self.sharded_proposal.prepare_proposal_step_gates(limits, valid=valid, tokens=drafts)
        else:
            sampled = torch.zeros_like(before)

        if w > 1:
            d_lane = ctx.mtp.decode_lane(b)
            if ctx.pool.include_donor_indices and d_lane.global_kv_tap is not None:
                assert self.donor_sel_buf is not None and self._gather_donor_prog is not None
                launch_triton(
                    _gather_donor_selected_positions_kernel,
                    self._gather_donor_prog,
                    (
                        ctx.pool.donor_selected_positions,
                        state_rows,
                        self.donor_sel_buf,
                        ctx.pool.donor_selected_positions.stride(0),
                        self.donor_sel_buf.stride(0),
                    ),
                    self._donor_grid,
                    **self._donor_opts,
                )
                if b < d_lane.rows:
                    assert self.donor_pt_buf is not None and self.donor_clens_buf is not None
                    self.donor_sel_buf[b:].fill_(-1)
                    self.donor_pt_buf[:b].copy_(ctx.inputs.page_tables[safe])
                    self.donor_pt_buf[b:].fill_(-1)
                    self.donor_clens_buf[:b].copy_(before.to(torch.int32))
                    self.donor_clens_buf[b:].zero_()
                    d_lane.global_kv_tap.prepare_round_slots(
                        self.donor_sel_buf, self.donor_pt_buf, self.donor_clens_buf
                    )
                else:
                    d_lane.global_kv_tap.prepare_round_slots(
                        self.donor_sel_buf, ctx.inputs.page_tables[safe], before.to(torch.int32)
                    )
            if ctx.mtp.is_local:
                assert d_lane.local_decode_state_rows is not None and d_lane.local_decode_committed_lens is not None
                d_lane.local_decode_state_rows[:b].copy_(state_rows)
                d_lane.local_decode_committed_lens[:b].copy_((before - 1).clamp_min(0).to(torch.int32))
                if b < d_lane.rows:
                    d_lane.local_decode_state_rows[b:].zero_()
                    d_lane.local_decode_committed_lens[b:].zero_()

        draft_hidden = previous
        for step in range(w - 1):
            proposing = active & (step < limits - 1)
            raw_token = pending if step == 0 else drafts[:, step - 1]
            token = torch.where(proposing, raw_token, 0)
            draft_pos = before - 1 + step
            draft_hidden, draft_logits = self._run_mtp_draft_step(
                token,
                draft_hidden,
                draft_pos,
                None if ctx.draft_tables is None else ctx.draft_tables[safe],
                proposing,
                step_idx=step,
            )
            if self.vocabulary_parallel:
                assert self.sharded_proposal is not None
                self.sharded_proposal.run_step(
                    step,
                    draft_logits[:, None, :].expand(b, w - 1, -1),
                    drafts,
                    seeds=seed,
                    offsets=base_offset,
                    tokens=drafts,
                    probabilities=probabilities,
                    valid=valid,
                    norm_stats=draft_norm_stats,
                    token_limits=limits,
                    step_gates=gates,
                )
            else:
                self.proposals[step].run(
                    scratch["proposal"],
                    draft_logits.view(b, 1, vocab),
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * step,
                    sampled=sampled,
                )
                probabilities[:, step].copy_(scratch["proposal"]["probabilities"][:, 0])
                drafts[:, step].copy_(sampled)
                valid[:, step].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        match = active[None, :] & (slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        base = torch.where(match, base_offset[None, :], 0).sum(1)
        ctx.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), ctx.draft_offset))
        ctx.draft_generation.copy_(torch.where(matched, ctx.requests.generation, ctx.draft_generation))

        candidates = torch.cat((pending[:, None], drafts), dim=1)
        self._populate_verify_metadata(safe, limits, active, before, candidates)

        gd = getattr(self.target_dist, "grammar_delivery", None)
        cu_i32 = self.verify_metadata.gdp.query_start_loc[:b]
        if gd is not None:
            row_counts = self.verify_metadata.gdp.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                ctx.inputs.row_slot_ids[:b],
                ctx.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                ctx.inputs.live_rows,
                self.verify_metadata.gdp.num_tokens,
                drafts,
                ctx.requests.generation,
                ctx.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                ctx.sequence,
            )

        self.conv_state.snapshot_history(
            self.verify_metadata.gdp.initial_state_indices,
            self.verify_metadata.gdp.num_seqs,
        )
        verify_logits, _ = self.verify_decoder()
        assert verify_logits is not None
        if self.vocabulary_parallel:
            from hyperflare_recipes.components.vocabulary_sampling import NORM_STATS_WORDS

            logits_bw = verify_logits.view(b, w, self.local_vocab)
            target_norm_stats = torch.empty((b, w, NORM_STATS_WORDS), dtype=torch.float32, device=device)
            raw_lse = torch.empty((b, w), dtype=torch.float32, device=device) if self._has_raw_lse else None
            target_probs, target_valid, _ = self.target_dist.run(
                logits_bw,
                drafts,
                norm_stats=target_norm_stats,
                token_limits=limits,
                raw_lse=raw_lse,
                **({"row_offsets": cu_i32} if gd is not None else {}),
            )
            acceptance = self.verify_op.run(
                probabilities,
                drafts,
                target_probs,
                valid,
                target_valid,
                token_limits=limits,
                draft_norm_stats=draft_norm_stats,
                target_norm_stats=target_norm_stats,
            )
            committed = self.commit_op(logits_bw, acceptance=acceptance, inputs=candidates, raw_lse=raw_lse)
        else:
            logits_bw = verify_logits.view(b, w, vocab)
            self.target_dist.run(
                scratch["target"],
                logits_bw,
                candidates=drafts,
                **({"row_offsets": cu_i32} if gd is not None else {}),
            )
            acceptance = self.verify_op.run(
                scratch["verify"],
                probabilities,
                scratch["target"]["probabilities"],
                scratch["target"]["valid"],
                drafts=drafts,
                draft_valid=valid,
            )
            committed = self.commit_op(logits_bw, acceptance=acceptance, inputs=candidates)

        emitted = committed.emitted_count.to(torch.int32)
        commit_inputs: list[torch.Tensor] | None = None
        commit_outputs: list[torch.Tensor] | None = None
        if self.commit_task is not None:
            gdp0 = ctx.pool.gdp_states()[0]
            commit_inputs = [
                emitted,
                self.verify_metadata.gdp.initial_state_indices,
                self.verify_metadata.gdp.final_state_indices,
                self.verify_metadata.gdp.num_seqs,
            ]
            commit_outputs = [gdp0.recurrent_state]
            self.commit_task.launch(verify_logits, commit_inputs, commit_outputs)
        else:
            self.verify_decoder.commit_gdp_speculation(
                source_state_indices=self.verify_metadata.gdp.initial_state_indices,
                accepted_lens=emitted,
                num_seqs=self.verify_metadata.gdp.num_seqs,
                final_state_indices=self.verify_metadata.gdp.final_state_indices,
            )
            self.conv_state.rollback_speculative_tail(
                self.verify_metadata.gdp.initial_state_indices,
                emitted,
                self.verify_metadata.gdp.num_seqs,
                final_state_indices=self.verify_metadata.gdp.final_state_indices,
            )

        hidden_bw = self.verify_decoder.scratch.selected_hidden.view(b, w, dim)
        row_arange = torch.arange(b, device=device)
        last_hidden = hidden_bw[row_arange, (emitted - 1).clamp_min(0).long()]
        emitted_active = (emitted > 0).to(torch.int32)
        emitted_state_rows = torch.where(emitted > 0, state_rows, 0)
        save_hidden(
            last_hidden,
            ctx.pool.last_hidden,
            emitted_state_rows,
            emitted_active,
        )
        if self._save_donor_prog is not None:
            last_verify_row = (
                self.verify_metadata.gdp.query_start_loc[:b].long() + (emitted - 1).clamp_min(0).long()
            ).clamp(0, b * w - 1)
            launch_triton(
                _save_donor_selected_positions_kernel,
                self._save_donor_prog,
                (
                    self.verify_decoder.scratch.sparse_mqa.indexer.selected_positions,
                    last_verify_row,
                    ctx.pool.donor_selected_positions,
                    emitted_state_rows,
                    emitted_active,
                    self.verify_decoder.scratch.sparse_mqa.indexer.selected_positions.stride(0),
                    ctx.pool.donor_selected_positions.stride(0),
                ),
                self._donor_grid,
                **self._donor_opts,
            )

        context_bw = torch.cat((previous[:, None, :], hidden_bw[:, :-1, :]), dim=1)
        if ctx.mtp.is_local:
            ctx.mtp.absorb_batch(
                candidates,
                context_bw,
                start_positions=(before - 1).clamp_min(0),
                counts=emitted,
                state_rows=state_rows,
            )
        else:
            assert ctx.draft_tables is not None
            ctx.mtp.absorb_batch(
                candidates,
                context_bw,
                start_positions=(before - 1).clamp_min(0),
                counts=emitted,
                page_tables=ctx.draft_tables[safe],
            )
        if self.commit_task is not None:
            assert commit_inputs is not None and commit_outputs is not None
            # In local-window mode, local_mtp_k/v live inside ctx.pool.backing and overlap the
            # strided byte span of commit_outputs[0] (gdp0.recurrent_state), which fails
            # side_streams.Task.join's disjoint-storage check. absorb_lane(b * w).qkv is a
            # disjoint scratch allocation, and speculative graphs capture directly without
            # Inductor reordering so _write_local_ring_kv_kernel is already enqueued on the
            # main stream before join() waits on the side-stream event.
            join_anchor = ctx.mtp.absorb_lane(b * w).qkv if ctx.mtp.is_local else ctx.mtp.pool.key_cache
            self.commit_task.join(join_anchor, commit_inputs, commit_outputs)


_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES = 256 << 20


def _is_integrated_cuda(device: str | torch.device) -> bool:
    return bool(
        torch.device(device).type == "cuda"
        and getattr(torch.cuda.get_device_properties(device), "is_integrated", False)
    )


def _tuning_growth_scope(device: str | torch.device):
    # Apply tight integrated growth budget on all unified-memory GPUs so large
    # Mistral 5 exports reserve maximum room for candidate tuning fixtures.
    return tuning_growth_bytes_override(0) if _is_integrated_cuda(device) else nullcontext()


def _compile_worker_scope(device: str | torch.device):
    return (
        worker_device_bytes_override(_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES)
        if _is_integrated_cuda(device)
        else nullcontext()
    )


def _collect_close_resources(
    decoders,
    speculative_rounds,
    *collectives,
) -> tuple[object, ...]:
    """Return deduplicated non-None resources owned by ``PreparedModel`` teardown."""
    return tuple(c for c in dict.fromkeys((*decoders, *speculative_rounds, *collectives)) if c is not None)


def _moe_workspace_required_bytes(decoders) -> int:
    """Return max routed-branch scratch bytes required across overlapped decoders bound to ``workspaces.moe``."""
    required = 0
    for decoder in decoders:
        if not getattr(decoder, "stream_overlap", False):
            continue
        for block in getattr(decoder, "blocks", ()):
            moe = getattr(block, "moe", None)
            if moe is None:
                continue
            for member in (
                getattr(moe, "proj_down", None),
                getattr(moe, "experts", None),
                getattr(moe, "proj_up", None),
            ):
                plan = None if member is None else getattr(member, "plan", None)
                if plan is not None:
                    required = max(required, int(plan.memory_requirements().scratch_nbytes))
    return required


def _decoder_scratch_tensors(scratch: DecoderScratch) -> list[torch.Tensor]:
    """Collect distinct CUDA tensors owned by one ``DecoderScratch`` for zero-range export exclusion."""
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    pending: list[object] = [scratch]
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            if item.is_cuda:
                tensors.append(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "__dataclass_fields__"):
            pending.extend(vars(item).values())
    return tensors


def _preparation_identities(
    params: dict[str, object],
    headers: list[str],
    config: PreparationConfig,
    world_size: int,
    *,
    steering_sidecar_sha256: str | None = None,
    glp_steering_sha256: str | None = None,
    tiered_identity: dict[str, str] | None = None,
    has_global_kv_tap: bool | None = None,
) -> tuple[str, dict[str, object], str]:
    """Build tuning identity, compiled-forward namespace, and server config identity."""
    tuning_payload: dict[str, object] = {
        "params": params,
        "headers": headers,
        "world_size": world_size,
        "contract": "mistral5.graph-inputs.v1",
        "vision": not config.language_model_only,
        "mtp": config.mtp,
    }
    if config.context_parallel:
        tuning_payload["context_parallel"] = True
    forward_namespace: dict[str, object] = {}
    if config.mixed_prefill:
        forward_namespace["mixed_prefill"] = True
    if config.draft_head_quantization is not None:
        forward_namespace["draft_head_quantization"] = config.draft_head_quantization
    if config.gdp_quantization is not None:
        tuning_payload["gdp_quantization"] = config.gdp_quantization
        forward_namespace["gdp_quantization"] = config.gdp_quantization
    if config.packed_prefill:
        forward_namespace["packed_prefill"] = True
    if steering_sidecar_sha256 is not None:
        forward_namespace["steering_sidecar_sha256"] = steering_sidecar_sha256
    if glp_steering_sha256 is not None:
        forward_namespace["glp_steering_sha256"] = glp_steering_sha256
    if tiered_identity:
        forward_namespace.update(tiered_identity)
    gkv_active = (
        _overlay_has_global_kv_tap(config.mtp_overlay)
        if has_global_kv_tap is None
        else bool(has_global_kv_tap)
    )
    if gkv_active:
        tuning_payload["has_global_kv_tap"] = True
        forward_namespace["has_global_kv_tap"] = True
    if config.mtp_overlay is not None:
        # Keep the overlay content digest out of tuning_payload so swapping overlays with
        # identical graph topology reuses the warm 40-layer backbone tuning cache.
        forward_namespace["mtp_overlay_sha256"] = _overlay_sha256(config.mtp_overlay)
    if config.mtp_local_window is not None:
        tuning_payload["mtp_local_window"] = config.mtp_local_window
        forward_namespace["mtp_local_window"] = config.mtp_local_window
    tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
    identity = hashlib.sha256(
        json.dumps({**tuning_payload, **forward_namespace}, sort_keys=True).encode()
    ).hexdigest()
    return tuning_identity, forward_namespace, identity


def _is_low_vram_discrete_gpu(device: torch.device) -> bool:
    from .recipe import _LOW_VRAM_HOST_OFFLOAD_MAX_BYTES

    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(device)
    return not bool(props.is_integrated) and int(props.total_memory) <= _LOW_VRAM_HOST_OFFLOAD_MAX_BYTES


_TIERED_MTP_OVERLAY_SALT_MARKER = ".mistral5_mtp_overlay_salt"


def _tiered_mtp_overlay_salt(
    mtp_overlay: str | Path | None,
    *,
    include_mtp_moe: bool,
) -> str | None:
    """Return a tiered-MoE checkpoint_key salt when an MTP overlay overrides routed experts."""
    if mtp_overlay is None or not include_mtp_moe:
        return None
    if not _overlay_has_mtp_experts(mtp_overlay):
        return None
    return f"mtp_overlay:{_overlay_sha256(mtp_overlay)}"


def _validate_tiered_extents_overlay_salt(
    extents_dir: Path,
    *,
    overlay_salt: str | None,
) -> None:
    """Fail closed when reusing an extents directory across mismatched MTP expert overlays."""
    marker_path = extents_dir / _TIERED_MTP_OVERLAY_SALT_MARKER
    existing_entries = (
        [entry for entry in extents_dir.iterdir() if entry.name != _TIERED_MTP_OVERLAY_SALT_MARKER]
        if extents_dir.is_dir()
        else []
    )
    if marker_path.exists():
        if not existing_entries:
            if marker_path.is_file():
                marker_path.unlink()
        else:
            try:
                recorded = marker_path.read_text(encoding="utf-8").strip() if marker_path.is_file() else ""
            except OSError as exc:
                raise ValueError(
                    f"Cannot read MTP overlay marker {marker_path}; use a fresh --offload-extents-dir"
                ) from exc
            if overlay_salt is None:
                raise ValueError(
                    f"Tiered MoE extents directory {extents_dir} was populated with an MTP expert overlay "
                    f"({recorded or 'unknown'}); use a fresh --offload-extents-dir for base or dense-only exports"
                )
            if recorded != overlay_salt:
                raise ValueError(
                    f"Tiered MoE extents directory {extents_dir} was populated with a different MTP expert overlay "
                    f"({recorded or 'unknown'} != {overlay_salt}); use a fresh --offload-extents-dir"
                )
            return
    if overlay_salt is not None:
        if existing_entries:
            raise ValueError(
                f"Tiered MoE extents directory {extents_dir} already contains extents without a matching "
                f"MTP expert overlay marker ({overlay_salt}); use a fresh --offload-extents-dir or omit "
                "--offload-extents-dir to use an isolated default cache directory"
            )
        extents_dir.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(f"{overlay_salt}\n", encoding="utf-8")


def _configure_tiered_moe(
    config: PreparationConfig,
    manifest: Any,
    *,
    shard: TensorParallelShard,
    group: Any,
    is_low_vram_discrete: bool,
) -> TieredMoeAttachment:
    """Configure tiered MoE offload or shared extents with MTP expert overlay isolation."""
    model_cfg: Mistral5Config = manifest.config
    include_mtp_moe = bool(config.mtp and model_cfg.mtp is not None and model_cfg.mtp.is_moe)
    num_moe_layers = sum(1 for block in model_cfg.blocks if block.is_moe) + (1 if include_mtp_moe else 0)
    max_decode_tokens = max(
        max(config.batch_capacities, default=1),
        max((b * w for b, w in config.speculative_shapes), default=1),
    )
    s_active_decode = min(
        model_cfg.moe.num_experts,
        max(80, min(160, max_decode_tokens * model_cfg.moe.num_experts_per_tok)),
    )
    s_active_prefill = 64 if (config.tiered_moe_offload.enabled and is_low_vram_discrete) else 80
    overlay_salt = _tiered_mtp_overlay_salt(config.mtp_overlay, include_mtp_moe=include_mtp_moe)
    tiered = TieredMoeAttachment.configure(
        config.tiered_moe_offload,
        model_tag=tiered_model_tag(dim=model_cfg.dim),
        num_layers=num_moe_layers,
        num_experts=model_cfg.moe.num_experts,
        hidden_size=model_cfg.moe.expert_latent_dim,
        intermediate_size=model_cfg.moe.expert_hidden_dim // shard.world_size,
        top_k=model_cfg.moe.num_experts_per_tok,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        checkpoint_key_salt=overlay_salt,
        s_active_decode=s_active_decode,
        s_active_prefill=s_active_prefill,
        max_decode_tokens=max_decode_tokens,
        is_sigmoid_router=True,
        router_score_mode="sigmoid",
        rank=shard.rank,
        world_size=shard.world_size,
        lcm_shards=None,
        include_mtp=include_mtp_moe,
    )
    if tiered.config is not None:
        try:
            _validate_tiered_extents_overlay_salt(
                tiered.config.extents_dir,
                overlay_salt=overlay_salt,
            )
        except BaseException:
            tiered.close()
            raise
    return tiered


@torch.no_grad()
@with_autotune_effort
def prepare_rank(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    group,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Load, tune, and capture Mistral 5 vision and text graphs on one TP rank."""
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    if (shard.world_size > 1) != (group is not None):
        raise ValueError("a Mistral 5 rank group exists exactly when more than one rank prepares")
    device_ordinal = config.devices[rank]
    device = torch.device("cuda", device_ordinal)
    torch.cuda.set_device(device)

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_mistral5_checkpoint(snapshot)
        model_cfg: Mistral5Config = manifest.config
        if config.context > model_cfg.max_position_embeddings:
            raise ValueError(
                f"Mistral 5 context {config.context} exceeds max_position_embeddings "
                f"{model_cfg.max_position_embeddings}"
            )
        validate_checkpoint_inventory(
            manifest,
            include_mtp=config.mtp,
            include_vision=not config.language_model_only,
        )

    cleanup = _RankCleanup(device)
    try:
        is_low_vram_discrete = _is_low_vram_discrete_gpu(device)
        tiered = _configure_tiered_moe(
            config,
            manifest,
            shard=shard,
            group=group,
            is_low_vram_discrete=is_low_vram_discrete,
        )
        cleanup.tiered = tiered

        host_weight_allocator = (
            core_storage.host_allocate
            if (tiered.enabled and core_storage is not None and is_low_vram_discrete)
            else None
        )

        with phase(progress, "Load model weights"):
            weights = Mistral5Weights.load(
                manifest,
                device,
                shard=shard,
                include_mtp=config.mtp,
                prepare_b12x_moe=True,
                draft_head_quantization=config.draft_head_quantization,
                gdp_quantization=config.gdp_quantization,
                steering_sidecar=config.steering_sidecar,
                glp_steering=config.glp_steering,
                tiered_packer=tiered.packer,
                host_allocator=host_weight_allocator,
                mtp_overlay=config.mtp_overlay,
                load_mtp_indexer=(config.mtp_local_window is None),
                core_storage=core_storage,
                progress=progress,
            )
            if config.language_model_only:
                vision_weights = None
            else:
                vision_spec = PixtralVisionSpec.from_config(model_cfg)
                with transient_storage_context(core_storage):
                    with DirectWeightLoader(
                        manifest,
                        device,
                        prefixes=VISION_WEIGHT_PREFIXES,
                        progress=progress,
                    ) as vision_loader:
                        vision_weights = PixtralVisionWeights.load(
                            vision_loader,
                            spec=vision_spec,
                            shard=shard,
                            host_allocator=host_weight_allocator,
                        )
        if _is_integrated_cuda(device):
            paths_to_evict = list(manifest.shard_paths)
            if config.mtp_overlay is not None:
                paths_to_evict.append(Path(config.mtp_overlay).expanduser().resolve())
            release_page_cache(paths_to_evict)
        if tiered.enabled or tiered.shares_resident_slabs:
            tiered.bind_weights(weights, device=device, core_storage=core_storage)
        release_unused()
        torch.cuda.empty_cache()

        return _prepare_rank_body(
            snapshot,
            config,
            rank=rank,
            group=group,
            progress=progress,
            core_storage=core_storage,
            shard=shard,
            device_ordinal=device_ordinal,
            device=device,
            manifest=manifest,
            model_cfg=model_cfg,
            weights=weights,
            vision_weights=vision_weights,
            tiered=tiered,
            cleanup=cleanup,
        )
    except BaseException:
        cleanup.close()
        raise


class _RankCleanup:
    """Track preparation-owned resources so partial ``prepare_rank`` failures release them cleanly."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.graphs: dict[str, object] = {}
        self.decoders: list[object] = []
        self.session: RecordedPreparationSession | None = None
        self.grammar_delivery: object | None = None
        self.collectives: list[object] = []
        self.tiered: TieredMoeAttachment | None = None

    def close(self) -> None:
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        for graph in self.graphs.values():
            graph.reset()
        for decoder in dict.fromkeys(self.decoders):
            try:
                decoder.close()
            except Exception:
                pass
        if self.session is not None:
            self.session.close()
        if self.grammar_delivery is not None:
            self.grammar_delivery.close()
        for resource in dict.fromkeys(self.collectives):
            if resource is not None:
                resource.close()
        if self.tiered is not None:
            self.tiered.close()


def _prepare_rank_body(
    snapshot: Path,
    config: PreparationConfig,
    *,
    rank: int,
    group,
    progress,
    core_storage,
    shard: TensorParallelShard,
    device_ordinal: int,
    device: torch.device,
    manifest,
    model_cfg: Mistral5Config,
    weights: Mistral5Weights,
    vision_weights,
    tiered: TieredMoeAttachment,
    cleanup: _RankCleanup,
) -> PreparedModel:
    with phase(progress, "Allocate model state and collectives"):
        has_global_kv_tap = bool(weights.mtp is not None and weights.mtp.global_kv_tap is not None)
        if has_global_kv_tap:
            validate_donor_blocks(model_cfg)
            if config.context_parallel:
                raise ValueError(
                    "GlobalKVTap requires replicated KV caches; pass --no-context-parallel on TP > 1"
                )
        has_paged_mtp = bool(config.mtp and config.mtp_local_window is None)
        layout = continuation_layout(
            model_cfg,
            shard,
            speculative_tokens=config.max_draft_tokens,
            include_mtp=config.mtp,
            mtp_trailing_pages=has_paged_mtp,
            include_donor_indices=has_global_kv_tap,
            mtp_local_window=config.mtp_local_window,
        )
        bytes_per_page = page_bytes(model_cfg, shard, include_mtp=has_paged_mtp)
        snapshots = 1 if core_storage is not None else max(1, layout.snapshot_capacity(config.snapshot_budget_bytes))
        slots = config.request_capacity
        state_rows = snapshots + slots
        pages = config.preparation_pages if core_storage is not None else config.page_capacity
        blocks = config.context // config.page_tokens
        total_device_bytes = torch.cuda.mem_get_info(device)[1]
        max_cache_pages = minimum_across_ranks(total_device_bytes // bytes_per_page, group)
        max_state_rows = minimum_across_ranks(max(state_rows + 1, total_device_bytes // layout.row_bytes), group)
        backed_slots = state_rows + 1 if core_storage is not None else None

        pool = Mistral5StatePool.for_model(
            model_cfg,
            state_rows + 1,
            pages,
            device,
            shard=shard,
            speculative_tokens=config.max_draft_tokens,
            include_mtp=config.mtp,
            mtp_trailing_pages=has_paged_mtp,
            page_tokens=config.page_tokens,
            include_donor_indices=has_global_kv_tap,
            mtp_local_window=config.mtp_local_window,
            storage=core_storage,
            maximum_pages=max_cache_pages,
            maximum_rows=max_state_rows,
            backed_slots=backed_slots,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        has_steering = weights.steering is not None or weights.glp_steering is not None
        inputs = BatchInputs.allocate(
            max(config.prefill_chunk_size, config.packed_prefill_max_tokens, config.mixed_max_tokens),
            blocks,
            device,
            capacity=slots,
            steering=has_steering,
            mixed=config.mixed_prefill,
        )
        admission = AdmissionBuffers.allocate(device, vocab_size=VOCABULARY, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity),
            device=device,
        )
        mixed_completions = (completion.private(), completion.private()) if config.mixed_shapes else None
        grammar_delivery = attach_recipe_grammar_delivery(
            requests,
            config,
            completion,
            frame=frame,
            min_packed_rows=config.packed_prefill_max_batch,
            shard=shard,
        )
        cleanup.grammar_delivery = grammar_delivery

        coordinator = CollectivePreparation(group) if group is not None else None
        ipc = None if core_storage is None else core_storage.peer_storage
        sample_rows = _sample_rows(config, slots)
        max_tokens = max(config.prefill_chunk_size, sample_rows, config.packed_prefill_max_tokens, config.mixed_max_tokens)
        exchange_rows = min(SLICE_ROWS, max_tokens)
        collective, prefill_collective, vocabulary_collective, vision_collective = _collective_runtimes(
            config,
            model_cfg,
            slots=slots,
            world_size=shard.world_size,
            group=group,
            device=device,
            coordinator=coordinator,
            core_storage=core_storage,
            cleanup=cleanup,
        )
        sampling_collective, logprob_collective = _speculative_sampling_collectives(
            config,
            slots=slots,
            world_size=shard.world_size,
            group=group,
            device=device,
            coordinator=coordinator,
            collective=collective,
            ipc=ipc,
            cleanup=cleanup,
        )
        context: ContextParallel | None = None
        if config.context_parallel and group is not None:
            shards = ContextShards.on(rank, shard.world_size, device)
            if coordinator is not None and coordinator.spans_hosts:
                context = ContextParallel(
                    shards=shards,
                    heads=collective,
                    candidates=collective,
                    coordinator=coordinator,
                    remote=True,
                )
            else:
                head_runtime = create_head_exchange(
                    group,
                    device,
                    max_rows=exchange_rows,
                    heads=model_cfg.n_heads,
                    head_dim=model_cfg.head_dim,
                    ipc=ipc,
                )
                cleanup.collectives.append(head_runtime)
                cand_runtime = create_all_gather_runtime(
                    group,
                    device,
                    max_rows=exchange_rows,
                    columns=2 * model_cfg.dsa.topk * shard.world_size,
                    ipc=ipc,
                )
                cleanup.collectives.append(cand_runtime)
                context = ContextParallel(
                    shards=shards,
                    heads=head_runtime,
                    candidates=cand_runtime,
                    coordinator=coordinator,
                    remote=False,
                )

        dcp_shards = None if context is None else context.shards
        tuning_identity, forward_namespace, identity = _preparation_identities(
            json.loads((snapshot / "params.json").read_text(encoding="utf-8")),
            [s.header_sha256 for s in manifest.shards],
            config,
            shard.world_size,
            steering_sidecar_sha256=None if weights.steering is None else weights.steering.sha256.hex(),
            glp_steering_sha256=None if weights.glp_steering is None else weights.glp_steering.sha256.hex(),
            tiered_identity=tiered.identity_fields(),
            has_global_kv_tap=has_global_kv_tap,
        )
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=tuning_identity,
            forward_namespace=forward_namespace,
            workload_schema="mistral5-hybrid-tp-v1",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        cleanup.session = session
        register_benchmark_state(
            session,
            pool.reserved_backing,
            storage=pool.reserved_backing,
            restore=pool.clear_for_preparation,
        )
        min_reserve_sms = 0
        if config.stream_overlap and context is not None:
            min_reserve_sms = max(
                _collective_reserve_sms(context.heads),
                _collective_reserve_sms(context.candidates),
            )
        workspaces = DecoderWorkspaces.create(
            device,
            stream_overlap=config.stream_overlap,
            runtime=collective,
            min_reserve_sms=min_reserve_sms,
        )
        session.register_scratch(workspaces.main)
        if config.stream_overlap:
            aux_streams = [side_streams.side_stream(device, _SIDE_STREAM_PURPOSE)]
            if context is not None and not context.remote:
                aux_streams.append(
                    side_streams.side_stream(device, DCP_COMM_STREAM_PURPOSE, high_priority=True)
                )
            session.add_auxiliary_streams(aux_streams)

        buffers: dict[str, torch.Tensor] = dict(
            inputs.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask,
            request_pending_token=requests.pending_token,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        tiered.register_buffers(buffers)

        vision_state = vision_inputs = vision_prefill = vision_storage = vision_rotary = None
        vision_owners: list[object] = []
        if vision_weights is not None:
            vision_inputs = VisionInputs.allocate(device)
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=CONTROL_TOKEN_IDS["[IMG]"],
                features=FEATURES,
                hidden=model_cfg.dim,
                image_slots=config.image_concurrency,
            )
            vision_storage = VisionScratch.allocate(max(PATCH_CAPACITIES), device, spec=vision_weights.spec, shard=shard)
            vision_rotary = build_pixtral_rotary_cache(vision_weights.spec, device)
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        spec_ctx: _SpeculativeContext | None = None
        if config.mtp:
            mixed_spec_records = max(
                (b * w for en, b, w, _ in config.mixed_shapes if en and w > 1),
                default=0,
            )
            max_verify_tokens = max((b * w for b, w in config.speculative_shapes), default=config.max_active)
            max_conv_batch = max(
                max((b for b, _ in config.speculative_shapes), default=1),
                max((b for en, b, w, _ in config.mixed_shapes if en and w > 1), default=1),
            )
            spec_ctx = _SpeculativeContext(
                weights,
                pool,
                requests,
                inputs,
                workspaces=workspaces,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                runtime=collective,
                prefill_runtime=prefill_collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                sampling_runtime=sampling_collective,
                logprob_runtime=logprob_collective,
                max_prefill_tokens=max(config.prefill_chunk_size, sample_rows, config.mixed_max_tokens),
                decode_batch_capacities=_decode_batch_capacities(config, slots),
                absorb_capacities=_absorb_capacities(config, slots),
                max_verify_tokens=max_verify_tokens,
                min_verify_tokens=min((b * w for b, w in config.speculative_shapes), default=1),
                max_draft_tokens=config.max_draft_tokens,
                stream_overlap=config.stream_overlap,
                context=context,
                page_tokens=config.page_tokens,
                offload_overlap=bool(tiered.enabled),
                mtp_local_window=config.mtp_local_window,
                max_conv_batch=max_conv_batch,
                max_record_slots=max(max_verify_tokens, mixed_spec_records),
            )
            if has_paged_mtp:
                assert spec_ctx.draft_tables is not None
                buffers["draft_page_tables"] = spec_ctx.draft_tables

    forwards: dict[str, object] = {}
    signatures: dict[str, GraphSignature] = {}
    prefill_decoders: dict[
        int, tuple[PreparedMistral5Decoder, _Mistral5Batch, dict[str, _PreparedTextGeneration]]
    ] = {}
    packed_prefill_decoders: dict[
        tuple[int, int, int], tuple[PreparedMistral5Decoder, _Mistral5Batch, _PreparedTextGeneration]
    ] = {}
    decode_decoders: dict[int, PreparedMistral5Decoder] = {}
    speculative_rounds: list[_PreparedSpeculativeRound] = []
    mixed_rounds: list[object] = []
    mixed_decoders: list[PreparedMistral5Decoder] = []
    zero_scratch_tensors: list[torch.Tensor] = []

    graph_modes = serving_modes(config.mtp, config.mtp_only)
    terminal_caps = frozenset(_terminal_prefill_capacities(config.prefill_capacities))
    steer_field = ("steering_scales",) if has_steering else ()
    base_prefill_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        *steer_field,
    )
    base_decode_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        *steer_field,
    )
    spec_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "query_lengths",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        *(("draft_page_tables",) if has_paged_mtp else ()),
        *steer_field,
    )
    base_mixed_fields = (
        "request_state_rows",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "prefill_row",
        "query_lengths",
        "token_ids",
        "page_tables",
        "sample_enabled",
        "sampling_grammar_mask",
        *steer_field,
    )
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")

    graph_count = (
        len(graph_modes)
        * (
            len(config.prefill_capacities)
            + len(terminal_caps)
            + len(config.packed_prefill_shapes)
            + 4 * len(config.batch_capacities)
        )
        + (len(config.batch_capacities) if False in graph_modes else 0)
        + (len(config.speculative_shapes) if config.mtp else 0)
        + len(config.mixed_shapes)
        + (len(PATCH_CAPACITIES) if vision_state is not None else 0)
    )

    with phase(progress, "Construct graph catalog", total=graph_count) as stage:
        def add(
            name: str,
            fn: object,
            kind: str,
            rows: int,
            tokens: int,
            fields,
            *,
            enabled=None,
            packed_token_capacity: int = 0,
            prefill_capacity: int = 0,
        ) -> None:
            forwards[name] = fn
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_token_capacity,
                prefill_capacity=prefill_capacity,
            )
            stage.update(advance=1)

        if vision_state is not None and vision_weights is not None and vision_storage is not None:
            assert vision_inputs is not None
            for cap in reversed(PATCH_CAPACITIES):
                name = f"vision{cap}"
                v_meta = VisionMetadata.allocate(cap, 1, device)
                encoder = PreparedPixtralVisionEncoder(
                    vision_weights,
                    vision_storage.rows(cap),
                    v_meta,
                    session=session,
                    name=name,
                    attention_workspace=workspaces.main,
                    rotary_cache=vision_rotary,
                    runtime=vision_collective,
                    coordinator=coordinator,
                ).functional(session=session)
                v_fwd = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(name, v_fwd, "vision", 1, cap, (*vision_inputs.buffers(), "vision_feature_slot"))
                vision_owners.extend((v_meta, encoder, v_fwd))

        # Construct one shared backbone decoder per prefill capacity, reused by both MTP and non-MTP modes.
        # On TP1 prefill there are no collectives to hide and both MoE and the mixer saturate SMs;
        # running serially avoids L2/CTA contention and skips a dedicated prefill moe_workspace.
        prefill_stream_overlap = config.stream_overlap and shard.world_size > 1
        all_prefill_token_caps = (
            *config.prefill_capacities,
            *(packed for _, _, packed in config.packed_prefill_shapes),
        )
        max_prefill_cap = max(all_prefill_token_caps)
        min_prefill_cap = min(all_prefill_token_caps)
        max_shared_tokens = max(max_prefill_cap, config.mixed_max_tokens)
        min_shared_tokens = (
            min(min_prefill_cap, config.mixed_min_tokens)
            if config.mixed_min_tokens > 0
            else min_prefill_cap
        )
        weights_support_mxfp8 = decoder_weights_support_fused_w2_mxfp8(weights, device)
        prefill_w2_mx = weights_support_mxfp8 and uses_quantized_dense_activation(
            max_shared_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        prefill_all_fused = weights_support_mxfp8 and uses_quantized_dense_activation(
            min_shared_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        prefill_gdp_mx, prefill_gdp_bf16 = decoder_gdp_gated_scratch_flags(
            weights,
            min_shared_tokens,
            max_shared_tokens,
            activation_mode="auto",
            session=session,
            device=device,
        )
        shared_logit_rows = max(1, config.packed_prefill_max_batch, config.mixed_max_samples)
        shared_full_logit_rows = max(
            1,
            config.packed_prefill_max_batch,
            config.mixed_max_w1_samples
            if _uses_vocabulary_parallel_sampling(config, shard.world_size)
            else config.mixed_max_samples,
        )
        shared_prefill_scratch = DecoderScratch.allocate(
            max_shared_tokens,
            model_cfg,
            device,
            world_size=shard.world_size,
            logit_rows=shared_logit_rows,
            full_logit_rows=shared_full_logit_rows,
            compute_logits=True,
            context_parallel=context is not None,
            remote=False if context is None else context.remote,
            allocate_w2_mx=prefill_w2_mx,
            allocate_intermediate=not prefill_all_fused,
            include_mxfp8_gdp_gated=prefill_gdp_mx,
            include_bf16_gdp_gated=prefill_gdp_bf16,
            allocate_mxfp8=decoder_weights_have_mxfp8_inputs(weights),
            allocate_tiered_scratch=tiered.enabled,
            allocate_tiered_prefill_acc=tiered.enabled,
            dedicated_selected_positions=pool.include_donor_indices,
        )
        zero_scratch_tensors.extend(_decoder_scratch_tensors(shared_prefill_scratch))
        prefill_indexer_supertile_k = 4096 if (tiered.enabled and _is_low_vram_discrete_gpu(device)) else 0
        for cap in reversed(config.prefill_capacities):
            prefill_runtime = _prefill_collective_runtime(cap, collective, prefill_collective)
            meta = Mistral5Metadata.allocate(
                cap,
                1,
                blocks,
                device,
                shared_page_table=True,
                use_local_positions=context is not None,
                logit_rows=1,
                steering=has_steering,
            )
            decoder = PreparedMistral5Decoder(
                weights,
                pool,
                meta,
                mode="prefill",
                session=session,
                workspace=workspaces.main,
                moe_workspace=workspaces.moe if prefill_stream_overlap else workspaces.main,
                scratch=shared_prefill_scratch.rows(cap, logit_rows=1),
                name=f"prefill{cap}",
                stream_overlap=prefill_stream_overlap,
                indexer_supertile_k=prefill_indexer_supertile_k,
                runtime=prefill_runtime,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                context=context,
            )
            cleanup.decoders.append(decoder)
            batch = _Mistral5Batch(
                inputs,
                requests,
                meta,
                mode="prefill",
                shard=shard,
                pages=pool.memory_capacity[1:],
                state_capacity=pool.memory_capacity[:1],
                validate_prefill=None if vision_state is None else vision_state.validate_prefill,
                shards=dcp_shards,
            )
            generations: dict[str, _PreparedTextGeneration] = {}
            for graph_kind, sample in prefill_variants("prefill", cap, terminal_caps):
                generations[graph_kind] = _PreparedTextGeneration(
                    decoder,
                    batch,
                    pool,
                    completion,
                    frame,
                    sequence,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=f"{graph_kind}{cap}.gen",
                    vision_state=vision_state,
                    grammar_delivery=grammar_delivery,
                    sample=sample,
                )
            prefill_decoders[cap] = (decoder, batch, generations)

        # Share one per-token page-table buffer across all serialized packed prefill shapes.
        shared_packed_token_page_table: torch.Tensor | None = None
        if config.packed_prefill_shapes:
            shared_packed_token_page_table = torch.zeros(
                (config.packed_prefill_max_tokens, blocks),
                dtype=torch.int32,
                device=device,
            )
            zero_scratch_tensors.append(shared_packed_token_page_table)
        for shape in reversed(config.packed_prefill_shapes):
            batch_rows, req_tokens, packed_tokens = shape
            base_name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens)
            prefill_runtime = _prefill_collective_runtime(packed_tokens, collective, prefill_collective)
            assert shared_packed_token_page_table is not None
            meta = Mistral5Metadata.allocate(
                packed_tokens,
                batch_rows,
                blocks,
                device,
                shared_page_table=False,
                token_page_table=shared_packed_token_page_table[:packed_tokens],
                use_local_positions=context is not None,
                logit_rows=batch_rows,
                steering=has_steering,
            )
            decoder = PreparedMistral5Decoder(
                weights,
                pool,
                meta,
                mode="prefill",
                session=session,
                workspace=workspaces.main,
                moe_workspace=workspaces.moe if prefill_stream_overlap else workspaces.main,
                scratch=shared_prefill_scratch.rows(packed_tokens, logit_rows=batch_rows),
                name=base_name,
                stream_overlap=prefill_stream_overlap,
                indexer_supertile_k=0,
                runtime=prefill_runtime,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                context=context,
            )
            cleanup.decoders.append(decoder)
            batch = _Mistral5Batch(
                inputs,
                requests,
                meta,
                mode="prefill",
                shard=shard,
                pages=pool.memory_capacity[1:],
                state_capacity=pool.memory_capacity[:1],
                validate_prefill=None,
                shards=dcp_shards,
                max_query_tokens=req_tokens,
            )
            generation = _PreparedTextGeneration(
                decoder,
                batch,
                pool,
                completion,
                frame,
                sequence,
                runtime=collective,
                vocabulary_runtime=vocabulary_collective,
                coordinator=coordinator,
                session=session,
                name=f"{base_name}.gen",
                vision_state=None,
                grammar_delivery=grammar_delivery,
                sample=True,
            )
            packed_prefill_decoders[shape] = (decoder, batch, generation)

        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            for cap in reversed(config.prefill_capacities):
                _, _, generations = prefill_decoders[cap]
                for graph_kind, _ in prefill_variants("prefill", cap, terminal_caps):
                    generation = generations[graph_kind]
                    name = f"{graph_kind}{cap}" + suffix
                    fwd: object = generation
                    fields = list(base_prefill_fields)
                    if enabled:
                        assert spec_ctx is not None
                        fwd = _PreparedMTPPrefill(generation, spec_ctx.mtp, spec_ctx.draft_tables)
                        if has_paged_mtp:
                            fields.append("draft_page_tables")
                    if vision_state is not None:
                        fields.extend(("vision_token_indices", "vision_feature_slot"))
                    add(name, fwd, graph_kind, 1, cap, fields, enabled=enabled)
            for shape in config.packed_prefill_shapes:
                batch_rows, req_tokens, packed_tokens = shape
                _, _, generation = packed_prefill_decoders[shape]
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                fwd = generation
                fields = list(base_prefill_fields)
                if enabled:
                    assert spec_ctx is not None
                    fwd = _PreparedMTPPrefill(generation, spec_ctx.mtp, spec_ctx.draft_tables)
                    if has_paged_mtp:
                        fields.append("draft_page_tables")
                # Contract 3: packed multi-request prefill graphs omit vision bindings (text-only).
                add(
                    name,
                    fwd,
                    "terminal_prefill",
                    batch_rows,
                    req_tokens,
                    fields,
                    enabled=enabled,
                    packed_token_capacity=packed_tokens,
                )

            if not enabled:
                for b_cap in config.batch_capacities:
                    name = f"decode{b_cap}"
                    meta = Mistral5Metadata.allocate(
                        b_cap,
                        b_cap,
                        blocks,
                        device,
                        use_local_positions=context is not None,
                        logit_rows=b_cap,
                        steering=has_steering,
                    )
                    decoder = PreparedMistral5Decoder(
                        weights,
                        pool,
                        meta,
                        mode="decode",
                        session=session,
                        workspace=workspaces.main,
                        moe_workspace=workspaces.moe,
                        name=name,
                        stream_overlap=config.stream_overlap,
                        runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        context=context,
                    )
                    decode_decoders[b_cap] = decoder
                    cleanup.decoders.append(decoder)
                    zero_scratch_tensors.extend(_decoder_scratch_tensors(decoder.scratch))
                    batch = _Mistral5Batch(
                        inputs,
                        requests,
                        meta,
                        mode="decode",
                        shard=shard,
                        pages=pool.memory_capacity[1:],
                        state_capacity=pool.memory_capacity[:1],
                        shards=dcp_shards,
                    )
                    generation = _PreparedTextGeneration(
                        decoder,
                        batch,
                        pool,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        vocabulary_runtime=vocabulary_collective,
                        coordinator=coordinator,
                        session=session,
                        name=f"{name}.gen",
                        grammar_delivery=grammar_delivery,
                    )
                    add(name, generation, "decode", b_cap, 1, base_decode_fields, enabled=False)

        if spec_ctx is not None:
            zero_scratch_tensors.extend(_decoder_scratch_tensors(spec_ctx.shared_verify_scratch))
            zero_scratch_tensors.extend(
                (
                    spec_ctx.shared_gdp_records.delta_cache,
                    spec_ctx.shared_gdp_records.k_cache,
                    spec_ctx.shared_gdp_records.decay_cache,
                )
            )
            for b_cap, width in sorted(config.speculative_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                name = f"speculative{b_cap}x{width}"
                round_op = _PreparedSpeculativeRound(spec_ctx, b_cap, width, name)
                speculative_rounds.append(round_op)
                cleanup.decoders.append(round_op)
                cleanup.decoders.append(round_op.verify_decoder)
                zero_scratch_tensors.extend(
                    t
                    for t in (
                        round_op.donor_sel_buf,
                        round_op.donor_pt_buf,
                        round_op.donor_clens_buf,
                    )
                    if t is not None
                )
                add(name, round_op, "speculative", b_cap, width, spec_fields, enabled=True)

        shared_mixed_gdp_scratch: MixedGDPScratch | None = None
        shared_mixed_prompt_mtp_scratch: MixedPromptMTPScratch | None = None
        shared_token_page_table: torch.Tensor | None = None
        mixed_w1_cores: dict[tuple[int, int], PreparedMixedW1Core] = {}
        if config.mixed_shapes:
            assert mixed_completions is not None
            prompt_completion, decode_completion = mixed_completions
            max_mixed_prefill = max(p for _, _, _, p in config.mixed_shapes)
            max_mixed_decode = max(b * w for _, b, w, _ in config.mixed_shapes)
            max_mixed_batch = max(b for _, b, _, _ in config.mixed_shapes)
            shared_mixed_gdp_scratch = MixedGDPScratch.allocate(
                max_mixed_prefill,
                max_mixed_decode,
                model_cfg.gdp,
                device,
                world_size=shard.world_size,
            )
            zero_scratch_tensors.extend(shared_mixed_gdp_scratch.tensors())
            shared_token_page_table = torch.zeros(
                (config.mixed_max_tokens, blocks), dtype=torch.int32, device=device
            )
            zero_scratch_tensors.append(shared_token_page_table)
            if any(en for en, _, _, _ in config.mixed_shapes):
                shared_mixed_prompt_mtp_scratch = MixedPromptMTPScratch.allocate(
                    max_mixed_prefill,
                    max_mixed_batch,
                    model_cfg.dim,
                    device,
                )
                zero_scratch_tensors.extend(shared_mixed_prompt_mtp_scratch.tensors())
            mixed_ordered = sorted(
                config.mixed_shapes,
                key=lambda shape: (mixed_token_capacity(shape[1], shape[2], shape[3]), shape[0]),
                reverse=True,
            )
            for enabled, b_cap, width, prefill_cap in mixed_ordered:
                suffix = "-no-mtp" if config.mtp and not enabled else ""
                name = mixed_graph_name(b_cap, width, prefill_cap, suffix=suffix)
                tokens = mixed_token_capacity(b_cap, width, prefill_cap)
                mixed_runtime = _prefill_collective_runtime(tokens, collective, prefill_collective)
                fields = (*base_mixed_fields, *(("draft_page_tables",) if enabled else ()))
                if width == 1:
                    core_key = (b_cap, prefill_cap)
                    core = mixed_w1_cores.get(core_key)
                    if core is None:
                        core = PreparedMixedW1Core(
                            weights=weights,
                            pool=pool,
                            requests=requests,
                            inputs=inputs,
                            workspaces=workspaces,
                            shared_prefill_scratch=shared_prefill_scratch,
                            shared_mixed_gdp_scratch=shared_mixed_gdp_scratch,
                            completion=completion,
                            prompt_completion=prompt_completion,
                            decode_completion=decode_completion,
                            frame=frame,
                            sequence=sequence,
                            session=session,
                            runtime=collective,
                            prefill_runtime=mixed_runtime,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator,
                            context=context,
                            batch=b_cap,
                            prefill=prefill_cap,
                            stream_overlap=prefill_stream_overlap,
                            indexer_supertile_k=prefill_indexer_supertile_k,
                            page_tokens=config.page_tokens,
                            name=mixed_graph_name(b_cap, 1, prefill_cap),
                            shared_token_page_table=shared_token_page_table,
                        )
                        mixed_w1_cores[core_key] = core
                        mixed_decoders.append(core.mixed_decoder)
                        cleanup.decoders.append(core.mixed_decoder)
                    round_op = PreparedMixedW1Round(
                        core,
                        spec_ctx=spec_ctx if enabled else None,
                        prompt_mtp_scratch=shared_mixed_prompt_mtp_scratch if enabled else None,
                    )
                    mixed_rounds.append(round_op)
                    add(
                        name,
                        round_op,
                        "mixed",
                        b_cap,
                        1,
                        fields,
                        enabled=enabled,
                        prefill_capacity=prefill_cap,
                    )
                else:
                    assert enabled and spec_ctx is not None and shared_mixed_prompt_mtp_scratch is not None
                    round_op = PreparedMixedSpeculativeRound(
                        spec_ctx,
                        batch=b_cap,
                        width=width,
                        prefill=prefill_cap,
                        name=name,
                        shared_prefill_scratch=shared_prefill_scratch,
                        shared_mixed_gdp_scratch=shared_mixed_gdp_scratch,
                        prompt_mtp_scratch=shared_mixed_prompt_mtp_scratch,
                        prompt_completion=prompt_completion,
                        decode_completion=decode_completion,
                        prefill_runtime=mixed_runtime,
                        stream_overlap=prefill_stream_overlap,
                        indexer_supertile_k=prefill_indexer_supertile_k,
                        shared_token_page_table=shared_token_page_table,
                    )
                    mixed_rounds.append(round_op)
                    mixed_decoders.append(round_op.mixed_decoder)
                    cleanup.decoders.append(round_op)
                    cleanup.decoders.append(round_op.mixed_decoder)
                    zero_scratch_tensors.extend(round_op.disposable_tensors())
                    add(
                        name,
                        round_op,
                        "mixed",
                        b_cap,
                        width,
                        fields,
                        enabled=True,
                        prefill_capacity=prefill_cap,
                    )

        resume_weights = _ResumeWeights(shard=weights.shard, head=weights.lm_head)
        for enabled in graph_modes:
            suffix = "-no-mtp" if config.mtp and not enabled else ""
            for b_cap in config.batch_capacities:
                name = f"resume{b_cap}" + suffix
                resume_op = PreparedResume(
                    resume_weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=b_cap,
                    runtime=collective,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    logits_dtype=torch.float32 if model_cfg.unemb_logits_in_fp32 else torch.bfloat16,
                    workspace=workspaces.main,
                    grammar_delivery=grammar_delivery,
                )
                add(name, resume_op, "resume", b_cap, 1, (*row_inputs, "sampling_grammar_mask", *steer_field), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    m_name = f"{mode}{b_cap}" + suffix
                    maint_op = _Mistral5Maintenance(
                        mode,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=collective,
                        coordinator=coordinator,
                        session=session,
                        name=m_name,
                        capacity=b_cap,
                        admission_buffers=admission,
                        draft_tables=spec_ctx.draft_tables if (enabled and spec_ctx is not None and has_paged_mtp) else None,
                        page_tokens=config.page_tokens,
                    )
                    m_fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(
                        m_name,
                        maint_op,
                        mode,
                        b_cap,
                        1,
                        (*m_fields, "page_tables", *(("draft_page_tables",) if (enabled and has_paged_mtp) else ()), *commands.buffers()),
                        enabled=enabled,
                    )

        # Finalize the dedicated side-stream MoE scratch arena inside session.tune()'s retained storage scope.
        if workspaces.moe is not workspaces.main:
            overlapped_decoders = tuple(
                dict.fromkeys(
                    (
                        *(dec for dec, _, _ in prefill_decoders.values()),
                        *(dec for dec, _, _ in packed_prefill_decoders.values()),
                        *decode_decoders.values(),
                        *(round_op.verify_decoder for round_op in speculative_rounds),
                        *mixed_decoders,
                    )
                )
            )

            def _finalize_moe_workspace() -> None:
                moe_required = _moe_workspace_required_bytes(overlapped_decoders)
                workspaces.moe.tensor = torch.empty(0, dtype=torch.uint8, device=device)
                if moe_required > 0:
                    workspaces.moe.reserve(moe_required)
                workspaces.moe.finalize(group=None if coordinator is None else coordinator.group)
                workspaces.moe.freeze()

            session.register_finalizer(_finalize_moe_workspace)

    vision_storage = None
    torch.cuda.empty_cache()

    growth_scope = _tuning_growth_scope(device)
    compile_scope = _compile_worker_scope(device)
    with phase(progress, "Prepare and tune kernels") as stage, transient_storage_context(core_storage), growth_scope:
        tuning = session.tune(show_progress=progress is not None and rank == 0, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id
    workspaces.release_preparation()

    def materialize() -> None:
        if vision_inputs is not None:
            vision_inputs.vision_slot.fill_(-1)
        pool.clear_for_preparation()

    from hyperflare_recipes.components.pdl_compile import pdl_compile_options

    with compile_scope:
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=collective,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            compile_options=pdl_compile_options(device),
            compile_kinds=_COMPILED_KINDS,
        )
    cleanup.graphs = graphs
    tiered_export = tiered.export_kwargs(
        stream=stream,
        graph_pool=graph_pool,
        core_storage=core_storage,
        serving_graph_names=tuple(graphs.keys()),
    )

    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)

    converted = convert_with_config(snapshot)
    frontend_settings = prepare_frontend_settings(
        snapshot,
        language_model_only=config.language_model_only,
        converted=converted,
    )
    assets = runtime_assets(snapshot, tokenizer=converted[0])
    # MTP predicts token t+1 from (token_t, target_hidden_{t-1}), so committed MTP state
    # lags target consumed_tokens by one token in both paged KV and continuation-row local
    # ring-buffer modes. Local-window exports omit draft_page_tables while snapshotting
    # local_mtp_k/v and donor_selected_positions atomically with each continuation row.
    model_contract = prepare_contract(
        signatures,
        buffers,
        pool,
        image_slots=config.image_concurrency,
        vocabulary=VOCABULARY,
        draft_lag=1 if config.mtp else None,
        include_vision=not config.language_model_only,
        page_tokens=config.page_tokens,
        replicated=context is None,
        steering=has_steering,
    )
    server_config: dict[str, object] = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": config.page_tokens,
        "frontend": frontend_settings,
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": model_contract,
    }
    if config.mtp:
        server_config.update(
            speculative_widths=tuple(sorted({width for _, width in config.speculative_shapes})),
            speculative_token_capacity=speculative_token_capacity(
                config.max_active,
                max(config.speculative_widths),
                config.speculative_token_capacity,
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    weights_bytes = weights.allocated_bytes + (0 if vision_weights is None else vision_weights.allocated_bytes)
    mapped_host_bytes = weights.mapped_host_bytes + (0 if vision_weights is None else vision_weights.mapped_host_bytes)
    memory = {
        "rank": rank,
        "world_size": shard.world_size,
        "device": device_ordinal,
        "weights_bytes": weights_bytes,
        "mapped_host_bytes": mapped_host_bytes,
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "state_row_bytes": layout.row_bytes,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": config.page_tokens,
        "kv_bytes": pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": workspaces.total_bytes,
        "graphs": len(graphs),
        "prefill_capacities": config.prefill_capacities,
        "packed_prefill": config.packed_prefill,
        "packed_prefill_shapes": config.packed_prefill_shapes,
        "mixed_prefill": config.mixed_prefill,
        "mixed_shapes": config.mixed_shapes,
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "tuning": tuning,
        "compiled_decoder": config.compile_decoder,
    }
    if tiered.runtime is not None and tiered.config is not None and tiered.packer is not None and tiered.packer.layout is not None:
        memory["offloaded_bytes"] = (
            tiered.config.num_layers * tiered.config.num_experts * tiered.packer.layout.slab_bytes
        )

    weight_roots: dict[str, object] = {"weights": weights}
    weight_components: dict[str, str] = {
        "weights.embedding": "embedding",
        "weights.readout_logit": "readout",
        "weights.norm": "norm",
        "weights.lm_head": "lm_head",
    }
    if weights.mtp is not None:
        weight_components["weights.mtp"] = "mtp"
    if weights.steering is not None:
        weight_components["weights.steering"] = "steering"
    if weights.glp_steering is not None:
        weight_components["weights.glp_steering"] = "glp_steering"
    if vision_weights is not None:
        weight_roots["vision"] = vision_weights
        weight_components["vision"] = "vision"
    rebuild_weights = declare_weights(
        weight_roots,
        components=weight_components,
        layers=("blocks",),
    )

    zero_tensors: list[torch.Tensor] = [
        workspaces.main.tensor,
        *([workspaces.moe.tensor] if workspaces.moe is not workspaces.main else ()),
        *([vision_state.arena] if vision_state is not None else ()),
        *zero_scratch_tensors,
    ]
    if spec_ctx is not None:
        zero_tensors.append(spec_ctx.shared_conv_snapshot)
        zero_tensors.extend(spec_ctx.mtp.disposable_tensors())

    decoders = tuple(
        dict.fromkeys(
            (
                *(dec for dec, _, _ in prefill_decoders.values()),
                *(dec for dec, _, _ in packed_prefill_decoders.values()),
                *decode_decoders.values(),
                *(round_op.verify_decoder for round_op in speculative_rounds),
                *mixed_decoders,
            )
        )
    )
    dcp_collectives = () if context is None else (context.heads, context.candidates)
    close_resources = _collect_close_resources(
        decoders,
        (*speculative_rounds, *mixed_rounds),
        *dcp_collectives,
        *tiered.close_resources(),
        prefill_collective,
        vision_collective,
        sampling_collective,
        logprob_collective,
        vocabulary_collective,
        collective,
    )
    return PreparedModel(
        rebuild_weights=rebuild_weights,
        device=device_ordinal,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        grammar_delivery=grammar_delivery,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=close_resources,
        export_zero_ranges=(*storage_ranges(zero_tensors), *completion.zero_ranges(), *tiered.zero_ranges()),
        **tiered_export,
        resources=(
            weights,
            vision_weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            workspaces,
            forwards,
            compiled,
            stream,
            graph_pool,
            session,
            coordinator,
            collective,
            prefill_collective,
            vision_collective,
            vocabulary_collective,
            context,
            sampling_collective,
            logprob_collective,
            spec_ctx,
            vision_state,
            vision_inputs,
            vision_prefill,
            vision_rotary,
            vision_owners,
            prefill_decoders,
            packed_prefill_decoders,
            decode_decoders,
            speculative_rounds,
            mixed_completions,
            shared_mixed_gdp_scratch,
            shared_mixed_prompt_mtp_scratch,
            shared_token_page_table,
            mixed_w1_cores,
            mixed_rounds,
            *tiered.resources(),
        ),
    )


def prepare(
    snapshot: Path,
    config: PreparationConfig = PreparationConfig(),
    *,
    progress=None,
    core_storage=None,
) -> PreparedModel:
    """Prepare a single-GPU Mistral 5 instance."""
    if len(config.devices) != 1:
        raise ValueError("single-rank Mistral 5 preparation requires one device")
    return prepare_rank(
        snapshot,
        config,
        rank=0,
        group=None,
        progress=progress,
        core_storage=core_storage,
    )


__all__ = [
    "BatchInputs",
    "PreparationConfig",
    "prepare",
    "prepare_rank",
]
