# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare DeepSeek text weights, file-backed Engram tables, and native graph catalogs."""

from collections.abc import Callable, Mapping, Sequence
import contextlib
import ctypes
import hashlib
import inspect
import json
import math
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import torch

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prefill_capacity import (
    aligned_prefill_capacities,
    row_shard_prefill_alignment,
)
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
    terminal_prefill_capacities,
)

from ignition.components.capacity import (
    speculative_token_capacity, batch_capacities,
    request_capacity, serving_modes,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.parameters import (
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
)
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from .contract import prepare as prepare_contract, PATCH_CAPACITIES, INPUT_VOCABULARY
from hyperflare_recipes.components.deepseek_vision import (PreparedVision, VisionInputs, VisionScratch,
    PrefillVisionInputs, PreparedVisionGeneration, VisionState)
from hyperflare_recipes.parameters import (
    ExpertScaleCompressionParameters,
    TieredMoeOffloadParameters,
)
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_all_reduce_runtime, create_dma_all_reduce_runtime, create_result_broadcast_runtime
from ignition.preparation.disposable import storage_ranges
from ignition.preparation import core_snapshot
from ignition.preparation.compile_pool import worker_device_bytes_override
try:
    from ignition.preparation.examples import set_declaration_pool
except ImportError:
    set_declaration_pool = None
try:
    from ignition.preparation.examples import flush_declaration_pool, retire_declaration_pools
except ImportError:
    flush_declaration_pool = retire_declaration_pools = None
try:
    from ignition.preparation.examples import declaration_summary
except ImportError:
    declaration_summary = None
from ignition.preparation.execution import (
    GraphSignature,
    TunedBinding,
    TuningGraph,
    set_graph_instantiation_flags,
)
from ignition.preparation.host_memory import (
    device_memory_info,
    release_unused,
    tuning_growth_bytes_override,
    virtual_device_memory,
)
from hyperflare_recipes.components.image_specs import DEEPSEEK41_IMAGE_SPEC
from hyperflare_recipes.components.frontend_assets import verified_file_asset
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.runtime_core import record_export_graph
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_recipes.components.packed_prefill import (
    NON_AR_PACKED_PREFILL_MAX_TOKENS,
    has_terminal_prefill_op,
    packed_prefill_graph_name,
    packed_prefill_max_batch,
    packed_prefill_max_tokens,
    packed_prefill_shapes as _packed_prefill_shapes,
)
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.vocabulary_sampling import sampling_policy_uses_filters
from .recipe import DeepSeek41Parameters, RECIPE
from .tp3_policy import DeepSeek41TP3Policy, compute_row_shard_splits
from .attention import HIERARCHICAL_INDEXER_QUERY_ROWS, INDEXER_QUERY_ROWS
from .config import DFly2Config
from .decoder import PreparedDecoder, Scratch, DraftScratch
from .decoder_prefill import encoder_capacities
from .dfly2 import PreparedDFly2Context, PreparedDFly2Draft
from .dfly2_weights import DFly2Weights
from hyperflare_recipes.components.dspark import PreparedContext, PreparedMarkov
from .dspark import PreparedDraft
from .engram import LookaheadInputs, Tables
from hyperflare_recipes.components.grammar_delivery import (
    attach_recipe_grammar_delivery,
    grammar_delivery_enabled,
)
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from .pool import ContinuationPool, PAGE_TOKENS, continuation_layout, page_bytes
from hyperflare_recipes.components.paged_resume import PreparedResume
from .weights import (
    ModelWeights,
    annotate_deepseek41_weights,
    effective_backbone_scale_compression,
    vision_host_parked,
)
from .sm103 import SM103Config, packed_speculative_depth_shapes as _packed_speculative_depth_shapes
from ignition.preparation.bootstrap import BasePreparationConfig


_CONTEXT = partial(PreparedContext, compact_prefill=True)
_CONTEXT_DFLY2 = partial(PreparedDFly2Context, compact_prefill=True)
ENGRAM_SINGLE_CHUNK_DECODE_TOKENS = 320
FORWARD_NAMESPACE_KEYS = ("cute_megakernel", "steering")


def build_forward_namespace(weights, policy: DeepSeek41TP3Policy | None) -> dict[str, object]:
    """Return forward-only compilation namespace keys isolated from b12x kernel tuning."""
    ns: dict[str, object] = {}
    steering = getattr(weights, "steering", None)
    if steering is not None:
        ns["steering"] = (
            tuple(sorted(steering.layers)),
            steering.sha256.hex(),
            getattr(steering, "format", "safetensors-v1"),
            float(getattr(steering, "scale_maximum", 1.0)),
        )
    if policy is not None and policy.decode.use_cute_megakernel:
        ns["cute_megakernel"] = (
            int(policy.decode.cute_megakernel_max_rows),
            bool(policy.decode.cute_megakernel_draft),
            bool(policy.decode.cute_megakernel_full_layer),
        )
    return ns


def forward_namespace_exclude_for(
    kind: str,
    *,
    encoder_only: bool = False,
    weights=None,
    uses_cute_megakernel: bool = False,
) -> tuple[str, ...]:
    """Return ``compilation_namespace_exclude`` keys for a DS41 forward of ``kind``."""
    if kind in ("vision", "resume", "init", "restore", "snapshot"):
        return FORWARD_NAMESPACE_KEYS
    if kind in ("prefill", "terminal_prefill", "scored_prefill"):
        exclude = [] if uses_cute_megakernel else ["cute_megakernel"]
        decoder_start = (
            None
            if weights is None
            else getattr(getattr(weights, "config", None), "decoder_start", None)
        )
        if encoder_only and decoder_start is not None:
            steering = getattr(weights, "steering", None)
            if steering is None or all(layer >= decoder_start for layer in steering.layers):
                exclude.append("steering")
        return tuple(sorted(exclude))
    return ()


def _has_terminal_prefill_op() -> bool:
    return has_terminal_prefill_op()


_DEFAULT_CREATE_DMA_ALL_REDUCE = create_dma_all_reduce_runtime


def _dma_all_reduce_capable_target():
    """Return ('wrapper', fn) or ('direct', cls) if ``all_reduce_capable=False`` is supported."""
    try:
        sig = inspect.signature(create_dma_all_reduce_runtime)
        if "all_reduce_capable" in sig.parameters:
            return "wrapper", create_dma_all_reduce_runtime
        if create_dma_all_reduce_runtime is not _DEFAULT_CREATE_DMA_ALL_REDUCE:
            has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            return ("wrapper", create_dma_all_reduce_runtime) if has_var_kw else (None, None)
    except (TypeError, ValueError):
        pass
    try:
        from b12x.comm.pcie import DmaAllReduce

        if "all_reduce_capable" in inspect.signature(DmaAllReduce.__init__).parameters:
            return "direct", DmaAllReduce
    except (ImportError, TypeError, ValueError):
        pass
    return None, None


def _dma_runtime_kwargs(target, *, use_memop_sync: bool, sym_ag_fast_mode: int = 1) -> dict[str, object]:
    """Return ``use_memop_sync`` / ``sym_ag_fast_mode`` kwargs accepted by ``target``."""
    kwargs: dict[str, object] = {}
    try:
        callable_obj = target.__init__ if isinstance(target, type) else target
        params = inspect.signature(callable_obj).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "use_memop_sync" in params or has_var_kw:
            kwargs["use_memop_sync"] = bool(use_memop_sync)
        if "sym_ag_fast_mode" in params or has_var_kw:
            kwargs["sym_ag_fast_mode"] = int(sym_ag_fast_mode)
    except (TypeError, ValueError):
        pass
    return kwargs


def _dma_memop_sync_kwargs(target, use_memop_sync: bool) -> dict[str, bool]:
    """Return ``{"use_memop_sync": bool}`` when accepted by ``target``."""
    kw = _dma_runtime_kwargs(target, use_memop_sync=use_memop_sync)
    return {"use_memop_sync": bool(kw["use_memop_sync"])} if "use_memop_sync" in kw else {}


def prefill_collective_all_reduce_capable(config, *, dma_ar_mode=None) -> bool:
    """Return False when single-host PCIe allocates ``prefill_collective`` with ``all_reduce_capable=False``."""
    world = len(config.devices)
    hosts = getattr(config, "hosts", None)
    if world <= 1 or (hosts is not None and len(set(hosts)) > 1):
        return True
    if getattr(config, "tiered_moe_offload", None) is not None and config.tiered_moe_offload.enabled:
        return True
    policy = getattr(config, "policy", None)
    if policy is None or not policy.prefill.rs_only_dma:
        return True
    if 5120 % world and not policy.prefill.prefill_dma:
        return True
    if dma_ar_mode is None:
        dma_ar_mode, _ = _dma_all_reduce_capable_target()
    rs_only_prefill = bool(
        dma_ar_mode is not None
        and config.row_shard_prefill
        and config.stream_overlap
        and not config.prompt_logprobs
        and world > 1
    )
    return not rs_only_prefill


def _pack_dataclass_persistent(obj, *, host_allocator=None, host_fields=()):
    """Move a frozen dataclass's device tensor fields into packed persistent storage (or MAPPED_HOST)."""
    updates = {}
    host_regions = []
    host_field_set = set(host_fields)
    for field_name in obj.__dataclass_fields__:
        value = getattr(obj, field_name)
        if not isinstance(value, torch.Tensor):
            continue
        if field_name in host_field_set and host_allocator is not None:
            region = host_allocator(field_name, tuple(value.shape), value.dtype)
            region.host_view.zero_()
            updates[field_name] = region.device_view
            host_regions.append(region)
        else:
            updates[field_name] = persistent_copy(value)
    return (replace(obj, **updates) if updates else obj), tuple(host_regions)


def packed_shapes(max_active, width, token_capacity, graph_budget, policy: DeepSeek41TP3Policy | None):
    from ignition.components.capacity import packed_speculative_shapes

    prune_p64 = bool(policy is not None and policy.decode.prune_wide_p64)
    cap = token_capacity
    if prune_p64:
        eff_cap = cap if cap is not None else max(request_capacity(max_active), width)
        cap = min(eff_cap, 64)
    shapes = packed_speculative_shapes(max_active, width, cap, graph_budget)
    if prune_p64:
        shapes = tuple(sorted(s for s in shapes if s[1] <= 64))
    return shapes


def vocabulary_channels(config, sample_rows):
    policy = getattr(config, "policy", None)
    parallel = config.vocabulary_parallel_sampling
    rows = sample_rows
    if parallel and (policy is None or policy.memory.trim_vocab_gather):
        if policy is not None and policy.memory.trim_vocab_gather:
            # Under vocabulary-parallel sampling, decode/verify/prefill heads never gather logits
            # (gather=False), and PreparedResume chunks its gather by runtime.max_batch_size,
            # so a 1-row channel packs cleanly inside small_peer_slab (-16 MiB PeerStorage).
            rows = 1
        else:
            rows = min(sample_rows, max(1, *config.batch_capacities))
    skip_draft = bool(policy is not None and policy.memory.skip_draft_vocab_gather and parallel)
    return rows, bool(config.dspark and not config.is_dfly2) and not (parallel or skip_draft)


def _materialize_unbacked_pools(pools, *, primary_exc: BaseException | None = None) -> None:
    """Re-materialize every ScratchPool with unbacked VMM segments independently."""
    first_error: Exception | None = None
    for sp in pools:
        if sp is None or not getattr(sp, "unbacked", None):
            continue
        try:
            sp.materialize()
        except Exception as cleanup_exc:
            if primary_exc is not None:
                primary_exc.add_note(f"ScratchPool materialize cleanup failed: {cleanup_exc!r}")
            elif first_error is None:
                first_error = cleanup_exc
            else:
                first_error.add_note(f"Additional ScratchPool materialize cleanup failed: {cleanup_exc!r}")
    if first_error is not None:
        raise first_error


class _PushV2Inbox:
    """IPC-shared Push-v2 P2P inbox for native CuTe ``W4A8PersistentLayerMegakernel``."""

    def __init__(self, ipc, local_ptr: int, nbytes: int, remote_ptrs: tuple[int, ...], peer_ptrs: torch.Tensor):
        self._ipc = ipc
        self._local_ptr = local_ptr
        self.nbytes = nbytes
        self._remote_ptrs = remote_ptrs
        self.peer_ptrs = peer_ptrs
        self._closed = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        for ptr in self._remote_ptrs:
            try:
                self._ipc.cudaIpcCloseMemHandle(ptr)
            except Exception:
                pass
        try:
            self._ipc.cudaFree(self._local_ptr)
        except Exception:
            pass


def _push_v2_inbox_aligned_bytes(policy: DeepSeek41TP3Policy | None, world: int) -> int:
    """Return 256-byte-aligned Push-v2 inbox byte size, or 0 when inactive/unsupported."""
    if (
        policy is None
        or not policy.decode.use_cute_megakernel
        or not policy.decode.cute_megakernel_full_layer
        or world <= 1
    ):
        return 0
    try:
        from b12x.moe.persistent import PUSH_V2_SUPPORTED_WORLD_SIZES, persistent_layer_inbox_nbytes
        from hyperflare_recipes.components.ds41_trellismx_megakernel import (
            supported_trellismx_layer_world_sizes,
        )
    except ImportError:
        return 0
    supported_worlds = set(PUSH_V2_SUPPORTED_WORLD_SIZES) | set(supported_trellismx_layer_world_sizes())
    if world not in supported_worlds:
        return 0
    max_rows = int(policy.decode.cute_megakernel_max_rows)
    return ((int(persistent_layer_inbox_nbytes(max_rows, world, hidden=5120)) + 255) // 256) * 256


def _allocate_push_v2_inbox(
    policy: DeepSeek41TP3Policy | None,
    *,
    group,
    coordinator,
    device,
    core_storage,
    world: int,
    small_ipc=None,
):
    """Allocate per-rank IPC-exchanged Push-v2 inboxes when full-layer CuTe megakernel is active."""
    if (
        policy is None
        or not policy.decode.use_cute_megakernel
        or not policy.decode.cute_megakernel_full_layer
        or group is None
        or coordinator is None
        or coordinator.spans_hosts
        or core_storage is None
        or core_storage.peer_storage is None
    ):
        return None
    from b12x.moe.persistent import (
        PUSH_V2_SUPPORTED_WORLD_SIZES,
        pack_peer_ptrs_tensor,
        persistent_layer_inbox_nbytes,
    )
    from ignition.preparation.peer_storage import CudaByteBufferView
    from hyperflare_recipes.components.ds41_trellismx_megakernel import (
        supported_trellismx_layer_world_sizes,
    )

    supported_worlds = set(PUSH_V2_SUPPORTED_WORLD_SIZES) | set(supported_trellismx_layer_world_sizes())
    if world not in supported_worlds or world <= 1:
        return None
    import torch.distributed as dist

    ipc = core_storage.peer_storage if small_ipc is None else small_ipc
    max_rows = int(policy.decode.cute_megakernel_max_rows)
    nbytes = ((int(persistent_layer_inbox_nbytes(max_rows, world, hidden=5120)) + 255) // 256) * 256
    local_ptr = int(ipc.cudaMalloc(nbytes))
    try:
        torch.as_tensor(CudaByteBufferView(local_ptr, nbytes), device=device).zero_()
        local_handle = ipc.cudaIpcGetMemHandleBytes(local_ptr)
        handles = [None] * world
        dist.all_gather_object(handles, local_handle, group=group)
        rank = dist.get_rank(group=group)
        ptrs: list[int] = []
        remote_ptrs: list[int] = []
        for r, handle in enumerate(handles):
            if r == rank:
                ptrs.append(local_ptr)
            else:
                rptr = int(ipc.cudaIpcOpenMemHandleBytes(handle))
                ptrs.append(rptr)
                remote_ptrs.append(rptr)
        peer_ptrs = persistent_copy(pack_peer_ptrs_tensor(ptrs, device))
        return _PushV2Inbox(ipc, local_ptr, nbytes, tuple(remote_ptrs), peer_ptrs)
    except Exception:
        try:
            ipc.cudaFree(local_ptr)
        except Exception:
            pass
        raise


def _default_parameters() -> DeepSeek41Parameters:
    return DeepSeek41Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        mla_compute_mode="auto",
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=None),
        speculation=SpeculationParameters(
            draft_tokens=5,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=64,
        ),
        vision=VisionParameters(),
        prompt_logprobs=PromptLogprobsParameters(),
    )


def _context_gather_runtime(config, group, device, *, coordinator, core_storage, collective=None, small_ipc=None):
    """Allocate a BF16 column-gather channel for output-sharded ``mtp.0.main_proj``."""
    from .weights import main_projection_partition

    world = len(config.devices)
    if not config.dspark or world < 2 or coordinator is None:
        return None
    part = main_projection_partition(5120, TensorParallelShard(0, world))
    if part is None:
        return None
    columns = (part[1] - part[0]) * world
    if coordinator.spans_hosts:
        return collective
    ipc = core_storage.peer_storage if small_ipc is None else small_ipc
    return create_all_gather_runtime(
        group, device, max_rows=max(128, config.decode_tokens, config.packed_prefill_max_tokens), columns=columns,
        ipc=ipc)


def _prepare_draft(*args, draft_vocabulary_runtime, vocabulary_runtime=None,
                   logit_slice=None, backbone=None, **kwargs):
    # Fixed-width PCIe channels distinguish FP32 target words from BF16 proposals.
    runtime = vocabulary_runtime if draft_vocabulary_runtime is None else draft_vocabulary_runtime
    return PreparedDraft(*args, vocabulary_runtime=runtime,
                         logit_slice=logit_slice, backbone=backbone, **kwargs)


def _forward_factories(mla_compute_mode, *, vision,
                       draft_vocabulary_runtime=None, kv_runtime=None, engram_gather_runtime=None,
                       examples=None, row_shard_prefill=False, row_shard_attention=False, dfly2=False,
                       policy: DeepSeek41TP3Policy | None = None,
                       push_v2_peer_ptrs=None):
    """Bind attention arithmetic, the proposal head's BF16 gather channel, and typed TP3/TP4 policy."""
    draft_factory = (
        partial(PreparedDFly2Draft, mla_compute_mode=mla_compute_mode, examples=examples)
        if dfly2 else
        partial(_prepare_draft, draft_vocabulary_runtime=draft_vocabulary_runtime,
                mla_compute_mode=mla_compute_mode, examples=examples, policy=policy,
                push_v2_peer_ptrs=push_v2_peer_ptrs)
    )
    return (partial(PreparedDecoder, vision=vision, mla_compute_mode=mla_compute_mode,
                    kv_runtime=kv_runtime, engram_gather_runtime=engram_gather_runtime,
                    examples=examples, row_shard_prefill=row_shard_prefill,
                    row_shard_attention=row_shard_attention, policy=policy,
                    push_v2_peer_ptrs=push_v2_peer_ptrs),
            draft_factory)


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: DeepSeek41Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = (0, 1, 2, 3)
    # Device ordinals are host-local when each rank runs on its own Spark.
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    minimum_pages: int = 8
    # An explicit cache capacity makes memory comparisons independent of automatic sizing.
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    draft_is_embedded: bool = False
    speculation_reference_graphs: bool = False
    sm103: SM103Config | None = None
    lcm_shards: int | None = None
    trellismx_sidecar_sha256: str | None = None
    trellismx_source: object | None = None
    is_exl3: bool = False
    policy: DeepSeek41TP3Policy | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str | None:
        return None if self.parameters.speculation is None else self.parameters.speculation.method

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.markov_head_quantization

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return self.parameters.vocabulary_parallel_sampling

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def steering_sidecar(self) -> str | None:
        return self.parameters.steering_sidecar

    @property
    def expert_scale_compression(self) -> str | None:
        return self.parameters.expert_scale_compression.encoding

    @property
    def mla_compute_mode(self) -> str:
        return self.parameters.mla_compute_mode

    @property
    def row_shard_prefill(self) -> bool:
        return self.parameters.row_shard_prefill

    @property
    def row_shard_attention(self) -> bool:
        return self.parameters.row_shard_attention

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def packed_prefill(self) -> bool:
        return self.parameters.packed_prefill

    def packed_prefill_shapes_for(self, *, all_reduce_capable: bool | None = None) -> tuple[tuple[int, int, int], ...]:
        """Compact text-only multi-request ``terminal_prefill`` `(B, W_req, P)` shapes."""
        ar_capable = (
            prefill_collective_all_reduce_capable(self)
            if all_reduce_capable is None
            else bool(all_reduce_capable)
        )
        policy = getattr(self, "policy", None)
        max_tokens = (
            None
            if ar_capable
            else (
                policy.prefill.non_ar_packed_prefill_max_tokens
                if policy is not None
                else NON_AR_PACKED_PREFILL_MAX_TOKENS
            )
        )
        return _packed_prefill_shapes(
            enabled=self.packed_prefill,
            max_active=self.max_active,
            request_capacity=self.request_capacity,
            prefill_chunk_size=self.prefill_chunk_size,
            max_tokens=max_tokens,
        )

    @property
    def packed_prefill_shapes(self) -> tuple[tuple[int, int, int], ...]:
        """Compact text-only multi-request ``terminal_prefill`` `(B, W_req, P)` shapes."""
        return self.packed_prefill_shapes_for()

    @property
    def packed_prefill_max_tokens(self) -> int:
        return packed_prefill_max_tokens(self.packed_prefill_shapes)

    @property
    def packed_prefill_max_batch(self) -> int:
        return packed_prefill_max_batch(self.packed_prefill_shapes)

    @property
    def packed_verification(self) -> bool:
        return bool(self.parameters.speculation and self.parameters.speculation.packed_verification)

    @property
    def draft_prefix_selection(self) -> str:
        if self.parameters.speculation is None:
            return "cpu"
        return self.parameters.speculation.draft_prefix_selection

    def __post_init__(self):
        if not isinstance(self.parameters, DeepSeek41Parameters):
            raise TypeError("DeepSeek V4.1 PreparationConfig requires DeepSeek41Parameters")
        if self.speculative_method not in (None, "dspark", "dfly2"):
            raise ValueError("DeepSeek V4.1 speculative method must be None, 'dspark', or 'dfly2'")
        if self.mtp_only and (not self.dspark
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if (self.draft_head_quantization is not None or self.markov_head_quantization is not None
                or self.draft_body_quantization is not None) and (not self.dspark or self.draft_tokens < 1):
            raise ValueError("draft precision overrides require positive learned draft depth")
        if self.is_dfly2:
            if not self.draft_tokens:
                raise ValueError("DeepSeek V4.1 DFly2 requires positive draft depth")
            if max(self.speculative_widths) > 6:
                raise ValueError("DeepSeek V4.1 DFly2-B6 supports at most five draft tokens")
            if not self.draft_checkpoint:
                raise ValueError("DeepSeek V4.1 DFly2 requires a resolved draft checkpoint")
            if not self.vocabulary_parallel_sampling:
                raise ValueError("DeepSeek V4.1 DFly2 requires --vocabulary-parallel-sampling")
            if self.markov_head_quantization is not None:
                raise ValueError("DeepSeek V4.1 DFly2 has no Markov transition head")
            if self.draft_body_quantization not in (None, "mxfp8"):
                raise ValueError("DeepSeek V4.1 DFly2 draft body quantization must be None or 'mxfp8'")
        else:
            if self.speculative_widths and max(self.speculative_widths) > 8:
                raise ValueError("DeepSeek V4.1 draft model supports at most seven draft tokens")
            if self.draft_body_quantization is not None:
                raise ValueError("DeepSeek V4.1 draft body quantization requires --speculative-method dfly2")
        from hyperflare_recipes.components.compressed_mla import validate_mla_compute_mode

        validate_mla_compute_mode(self.mla_compute_mode)
        self.speculative_shapes
        self.packed_speculative_shapes
        drafting = self.dspark and self.draft_tokens > 0
        if drafting:
            if not self.packed_verification or self.draft_prefix_selection != "gpu":
                raise ValueError("DeepSeek V4.1 DSpark requires packed GPU draft prefix selection")
            if self.speculative_fixed_width is not None or self.speculation_reference_graphs:
                raise ValueError("DeepSeek V4.1 DSpark requires adaptive packed GPU rounds")
        elif self.packed_verification or self.draft_prefix_selection != "cpu" or self.speculation_reference_graphs:
            raise ValueError("packed GPU speculation requires positive DSpark draft depth")
        if self.expert_scale_compression not in (None, "csf"):
            raise ValueError("DeepSeek V4.1 expert scale compression must be None or 'csf'")
        if type(self.stream_overlap) is not bool:
            raise TypeError("stream_overlap must be a boolean")
        if self.row_shard_attention and not self.row_shard_prefill:
            raise ValueError("row_shard_attention requires row_shard_prefill")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill:
            raise ValueError("tiered_moe_offload cannot accompany row_shard_prefill")
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        if self.sm103 is not None and (not isinstance(self.sm103, SM103Config)
                or self.hosts is not None or self.kernel_cache is None):
            raise ValueError("SM103 preparation requires explicit placement and kernel cache on one local GPU")
        if self.sm103 is not None and self.expert_scale_compression is not None:
            raise ValueError("SM103 MegaMoE requires expanded native expert scales; CSF checkpoint loading remains lossless")
        if self.sm103 is not None:
            if self.prompt_logprobs:
                raise ValueError("reference SM103 preparation does not support --prompt-logprobs")
            if self.row_shard_prefill:
                raise ValueError("reference SM103 preparation does not support --row-shard-prefill")
            if self.packed_prefill:
                raise ValueError("reference SM103 preparation does not support --packed-prefill")
            if self.vocabulary_parallel_sampling:
                raise ValueError("reference SM103 preparation does not support vocabulary-parallel sampling on one GPU")
            if self.is_dfly2:
                raise ValueError("reference SM103 preparation does not support --speculative-method dfly2")
            if self.steering_sidecar is not None:
                raise ValueError("reference SM103 preparation does not support --steering-sidecar")
            if self.draft_head_quantization not in (None, "nvfp4", "mxfp8"):
                raise ValueError("reference SM103 draft head quantization must be None, 'nvfp4', or 'mxfp8'")
            if self.markov_head_quantization not in (None, "fp8"):
                raise ValueError("reference SM103 Markov head quantization must be None or 'fp8'")
        if self.lcm_shards is not None:
            if type(self.lcm_shards) is not int or self.lcm_shards <= 0:
                raise ValueError("lcm_shards must be a positive integer")
            from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

            if isinstance(self.devices, tuple) and len(self.devices) > 0:
                EmbeddingHeadPartition.resolve_lcm_shards(24, len(self.devices), self.lcm_shards)
        if self.is_exl3:
            if self.tiered_moe_offload.uses_shared_extents:
                raise ValueError(
                    "DeepSeek V4.1 EXL3 checkpoints do not support tiered MoE offload or --offload-extents-dir"
                )
            if self.sm103 is not None:
                raise ValueError("DeepSeek V4.1 EXL3 checkpoints do not support SM103 preparation")
            if self.trellismx_source is not None or self.trellismx_sidecar_sha256 is not None:
                raise ValueError("DeepSeek V4.1 EXL3 checkpoints do not support TrellisMX sidecars")
        worlds = (
            (1,) if self.sm103 is not None
            else (
                (1, 2, 3, 6) if self.is_exl3
                else (
                    (1, 2, 3, 4, 6) if self.tiered_moe_offload.enabled
                    else ((2, 3, 4, 6) if self.trellismx_sidecar_sha256 is not None else (3, 4, 6))
                )
            )
        )
        if (not isinstance(self.devices, tuple) or len(self.devices) not in worlds
                or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(type(d) is not int or d < 0 for d in self.devices)):
            raise ValueError(
                "DeepSeek V4.1 Flash preparation requires three, four, or six distinct GPUs, "
                "TP1/TP2 with --enable-offload, TP2 with TrellisMX sidecars, TP1/TP2/TP3/TP6 with EXL3, "
                "or explicit SM103 TP1 preparation"
            )
        if self.is_dfly2 and len(self.devices) < 2:
            raise ValueError("DeepSeek V4.1 DFly2 requires tensor parallelism with at least two GPUs")
        spans_hosts = self.hosts is not None and len(set(self.hosts)) > 1
        if len(self.devices) == 3 and not spans_hosts and (
            self.vocabulary_parallel_sampling or self.row_shard_prefill
        ):
            if not self.parameters._pcie_dcp_supports_tp3():
                raise ValueError(
                    "TP3 vocabulary-parallel sampling and row-sharded prefill require cross-host RoCE ranks"
                    " or TP3 support in b12x DcpAllToAll"
                )
        from ignition.planning import host_shape_error

        if self.policy is None:
            resolved = DeepSeek41TP3Policy.resolve(
                world_size=len(self.devices),
                prefill_chunk_size=self.prefill_chunk_size,
                row_shard_prefill=self.row_shard_prefill,
                row_shard_attention=self.row_shard_attention,
                packed_prefill=self.packed_prefill,
                vocabulary_parallel_sampling=self.vocabulary_parallel_sampling,
                stream_overlap=self.stream_overlap,
                dspark=self.dspark,
                mtp_only=self.mtp_only,
                is_dfly2=self.is_dfly2,
                is_sm103=self.sm103 is not None,
                is_roce=spans_hosts,
                tiered_offload=self.tiered_moe_offload.enabled,
                trellismx=self.trellismx_sidecar_sha256 is not None,
                speculative_graph_budget=int(
                    self.parameters.speculation.graph_budget
                    if (self.parameters.speculation is not None and self.parameters.speculation.graph_budget is not None)
                    else 64
                ),
            )
            object.__setattr__(self, "policy", resolved)

        error = host_shape_error(self.roce_ring, self.roce_chain, None if self.hosts is None else len(self.hosts))
        if error:
            raise ValueError(error)
        if not PAGE_TOKENS <= self.context <= 1048576 or self.context % PAGE_TOKENS:
            raise ValueError("DeepSeek context must be 128-aligned in [128,1048576]")
        if not 64 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 64:
            raise ValueError("prefill chunk size must be 64-aligned in [64,context]")
        if (self.sm103 is not None and self.sm103.prefill_staging is not None
                and self.sm103.prefill_staging.min_rows > self.prefill_chunk_size):
            raise ValueError("prefill staging row threshold exceeds the prepared prefill capacity")
        if self.packed_prefill and not _has_terminal_prefill_op():
            raise ValueError(
                "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
            )
        request_capacity(self.max_active)
        if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
            raise ValueError("fixed verification width must belong to the prepared widths")
        if self.minimum_pages <= 0 or self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("page and snapshot budgets must be positive and headroom nonnegative")
        if self.kv_pages is not None and (type(self.kv_pages) is not int or self.kv_pages < self.minimum_pages):
            raise ValueError("kv_pages must cover the minimum page capacity")

    @property
    def request_capacity(self):
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self):
        alignment = row_shard_prefill_alignment(
            row_shard_prefill=self.row_shard_prefill,
            world_size=len(self.devices),
            stream_overlap=self.stream_overlap,
            supported_world_sizes=self.parameters.row_shard_prefill_world_sizes,
        )
        ladder = aligned_prefill_capacities(self.prefill_chunk_size, alignment=alignment)
        policy = getattr(self, "policy", None)
        kept = None if policy is None else policy.prefill.prefill_graphs
        if kept is None:
            return ladder
        allowed = set(ladder)
        allowed.update((16, 64, 128))
        if self.prefill_chunk_size % 768 == 0:
            allowed.update(range(768, self.prefill_chunk_size + 1, 768))
        if self.prefill_chunk_size % 512 == 0:
            allowed.update(range(512, self.prefill_chunk_size + 1, 512))
        if not set(kept) <= allowed or kept[-1] != self.prefill_chunk_size:
            raise ValueError(
                f"policy.prefill.prefill_graphs {','.join(map(str, kept))}: must be a subset of the prefill "
                f"ladder {','.join(map(str, ladder))} ending at the chunk {self.prefill_chunk_size}"
            )
        return kept

    @property
    def batch_capacities(self):
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return tuple((batch, width) for batch, width in
            speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)
            if width == 1) if self.dspark else ()

    @property
    def packed_speculative_shapes(self):
        if self.sm103 is not None:
            return tuple(sorted({(batch, tokens) for batch, _, tokens in self.packed_speculative_depth_shapes}))
        if not self.draft_tokens:
            return ()
        return packed_shapes(
            self.max_active,
            max(self.speculative_widths),
            self.speculative_token_capacity,
            self.speculative_graph_budget,
            getattr(self, "policy", None),
        )

    @property
    def packed_speculative_depth_shapes(self):
        return _packed_speculative_depth_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget) if self.draft_tokens else ()

    @property
    def decode_tokens(self):
        return max(
            self.request_capacity,
            max((tokens for _, tokens in self.packed_speculative_shapes), default=0),
        )

    @property
    def is_dfly2(self):
        return self.dspark and self.speculative_method == "dfly2"

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def draft_block_size(self):
        return (self.draft_tokens + 1) if self.is_dfly2 else self.draft_tokens

    @property
    def all_reduce_tokens(self):
        return max(self.decode_tokens, self.request_capacity * self.draft_block_size,
                   *(capacity for capacity in self.prefill_capacities if capacity < 512))

    @property
    def pcie_all_reduce_tokens(self):
        # Cover [5 * decode_tokens, 5120] BF16 Engram reductions and any prefill
        # capacities that cannot satisfy DmaAllReduce native shard alignment (e.g.
        # 512 / 1024 on TP=3/6 where 5120 % world != 0) in one PCIe all-reduce.
        world = len(self.devices)
        fallback_prefill = [
            capacity
            for capacity in self.prefill_capacities
            if not _prefill_uses_dma(capacity, world, stream_overlap=self.stream_overlap)
        ]
        fallback_prefill.extend(
            packed
            for _, _, packed in self.packed_prefill_shapes
            if not _prefill_uses_dma(packed, world, stream_overlap=self.stream_overlap)
        )
        return max(self.all_reduce_tokens, 5 * self.decode_tokens, *fallback_prefill)

    @property
    def completion_token_capacity(self):
        return max(self.speculative_widths) if self.dspark else 1


def _packed_proposal_depth(batch: int, packed_tokens: int, max_drafts: int) -> int:
    if batch < 1 or packed_tokens <= batch or max_drafts < 1:
        raise ValueError("packed proposal depth requires batch >= 1, packed_tokens > batch, and max_drafts >= 1")
    return min(max_drafts, packed_tokens - 1)


@dataclass(frozen=True)
class _DecodePolicy:
    """Decode prologue fusion policy passed to SpeculativePreparation.

    ``fuse_decode_prologue=True`` also sets the default for
    ``early_engram_publish`` in ``PreparedPackedSpeculativeRound``.
    """

    fuse_decode_prologue: bool = True


@dataclass(frozen=True)
class _SpeculationPolicy:
    """Speculation policy container read by parallel draft and packed speculation."""

    decode: _DecodePolicy = _DecodePolicy()


_SPECULATION_POLICY = _SpeculationPolicy()


def _prepare_speculation_catalog(config, speculation, *, add, buffers,
                                 forward_inputs, host_allocate, device):
    if speculation is None:
        return None
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    policy = getattr(config, "policy", None)
    glue_pass2 = bool(policy is not None and policy.decode.glue_pass2)

    def glue(round_):
        if glue_pass2 and hasattr(round_, "validator"):
            round_.validator.functional_validation = True
        return round_

    confidence = None
    if config.draft_tokens:
        from ignition.components.capacity import proposal_shapes
        from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound

        slots = config.request_capacity
        confidence = host_allocate("proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
        buffers["proposal_confidence"] = confidence.device_view
        prefix_limits = persistent_zeros(slots, torch.int32, device)
        buffers["speculative_prefix_limits"] = prefix_limits
        packed_inputs = (
            *(field for field in forward_inputs if field != "query_lengths"),
            "speculative_prefix_limits",
        )
        packed_batches = {batch for batch, _ in config.packed_speculative_shapes}
        proposals = {}
        if config.is_dfly2:
            for batch, depth in sorted(proposal_shapes(config.max_active, config.draft_tokens), reverse=True):
                if batch not in packed_batches:
                    continue
                name = f"proposal{batch}x{depth + 1}"
                source = glue(PreparedParallelDraftRound(speculation, batch, depth + 1, name,
                    proposal_only=True))
                source.prepare()
                proposals[(batch, depth)] = source
        else:
            for batch in sorted(packed_batches, reverse=True):
                depths = sorted(
                    {
                        _packed_proposal_depth(batch, packed_tokens, config.draft_tokens)
                        for b, packed_tokens in config.packed_speculative_shapes
                        if b == batch
                    },
                    reverse=True,
                )
                widest = depths[0]
                widest_name = f"proposal{batch}x{widest + 1}"
                source = glue(PreparedParallelDraftRound(speculation, batch, widest + 1, widest_name,
                    proposal_only=True))
                source.prepare()
                proposals[(batch, widest)] = source
                backbone = getattr(source, "draft", None)
                for eff_drafts in depths[1:]:
                    name = f"proposal{batch}x{eff_drafts + 1}"
                    narrower = glue(PreparedParallelDraftRound(speculation, batch, eff_drafts + 1, name,
                        proposal_only=True, draft_backbone=backbone))
                    narrower.prepare()
                    proposals[(batch, eff_drafts)] = narrower
    packed = []
    for batch, packed_tokens in sorted(config.packed_speculative_shapes,
            key=lambda shape: (shape[1], shape[0]), reverse=True):
        logical_width = max(config.speculative_widths)
        eff_drafts = (
            config.draft_tokens
            if config.is_dfly2
            else _packed_proposal_depth(batch, packed_tokens, config.draft_tokens)
        )
        eff_width = eff_drafts + 1
        target_name = f"verification{batch}x{eff_width}-tokens{packed_tokens}"
        target = glue(PreparedParallelDraftRound(speculation, batch, eff_width, target_name,
            generate_proposals=False, target_token_capacity=packed_tokens,
            reported_verification_width=logical_width))
        target.prepare()
        name = f"packed-speculative{batch}x{logical_width}-drafts{eff_drafts}-tokens{packed_tokens}"
        forward = PreparedPackedSpeculativeRound(proposals[(batch, eff_drafts)], target, prefix_limits,
            confidence.device_view, name=name,
            fuse_decode_prologue=bool(policy is not None and policy.decode.fuse_decode_prologue))
        packed.append((name, forward, batch, logical_width, packed_tokens, eff_drafts))
    for batch, _ in reversed(config.speculative_shapes):
        name = f"speculative{batch}x1"
        forward = glue(PreparedParallelDraftRound(speculation, batch, 1, name))
        forward.prepare()
        add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
    for name, forward, batch, logical_width, packed_tokens, eff_drafts in packed:
        add(name, forward, "speculative", batch, logical_width, packed_inputs,
            enabled=True, packed_tokens=packed_tokens, draft_tokens=eff_drafts)
    return confidence


def _prefill_uses_dma(capacity: int, world: int, *, stream_overlap: bool) -> bool:
    """Return whether a prefill capacity satisfies DmaAllReduce shard alignment."""
    if capacity < 512 or world <= 1:
        return False
    align = world * 8
    if (capacity * 5120) % align != 0:
        return False
    if stream_overlap and capacity >= 1024 and capacity % 2 == 0:
        if ((capacity // 2) * 5120) % align != 0:
            return False
    return True


def _prefill_dma_tokens(config) -> int:
    """Compute the DmaAllReduce token capacity needed across all prepared prefill graphs."""
    def _full_tokens(cap: int) -> int:
        return ((cap * 6 + 4) // 5 + 63) // 64 * 64

    world = len(config.devices)
    dma_caps = tuple(
        cap
        for cap in config.prefill_capacities
        if _prefill_uses_dma(cap, world, stream_overlap=config.stream_overlap)
    )
    if not dma_caps:
        return _full_tokens(config.prefill_chunk_size)
    if (
        not config.row_shard_prefill
        or not config.stream_overlap
        or config.prompt_logprobs
        or world <= 1
    ):
        return _full_tokens(max(dma_caps))

    policy = getattr(config, "policy", None)
    weights = None if policy is None else policy.prefill.row_shard_weights
    align = 2 * world * 128
    needed = 0
    for cap in dma_caps:
        if cap >= 768 and cap % align == 0:
            splits, _ = compute_row_shard_splits(cap // 2, world, weights)
            needed = max(needed, world * max(splits))
        else:
            needed = max(needed, _full_tokens(cap))
    for _, _, packed in getattr(config, "packed_prefill_shapes", ()):
        if _prefill_uses_dma(packed, world, stream_overlap=config.stream_overlap):
            needed = max(needed, _full_tokens(packed))
    return needed or _full_tokens(max(dma_caps))


def _small_peer_slab_bytes(config, verification_samples: int, world: int) -> int:
    """Compute exact 2 MiB-aligned PeerSlab capacity packing small collectives + Push-v2 inbox.

    Uses ``b12x.comm.pcie.pcie_dcp_a2a._staging_layout`` (including WordExchange chunk banks and
    per-entry 256-byte PeerSlab alignment) so ``push_v2_inbox`` never overflows the slab into an
    extra 16 MiB VMM chunk.
    """
    from .weights import main_projection_partition

    def _align256(nbytes: int) -> int:
        return ((int(nbytes) + 255) // 256) * 256

    try:
        from b12x.comm.pcie import pcie_dcp_a2a as _dcp_mod
    except ImportError:
        _dcp_mod = None

    def _dcp_bytes(rows: int, cols: int) -> int:
        if _dcp_mod is not None and hasattr(_dcp_mod, "_staging_layout") and cols % (world * 64) == 0:
            signal_bytes = int(getattr(_dcp_mod, "_SIGNAL_BYTES", 266240))
            try:
                from b12x.comm.pcie import pcie_oneshot as _oneshot_mod

                loader = getattr(_oneshot_mod, "_load_extension", None)
                if callable(loader):
                    mod = loader()
                    if mod is not None and hasattr(mod, "meta_size"):
                        signal_bytes = max(signal_bytes, int(mod.meta_size()))
            except Exception:
                pass
            layout = _dcp_mod._staging_layout(
                signal_bytes=signal_bytes,
                world_size=world,
                max_batch_size=rows,
                total_heads=cols // 64,
                head_dim=64,
            )
            return _align256(int(layout.slab_bytes))
        per_bank = rows * cols * 2 + rows * (cols // 64) * 4 + 4096
        local_elems = cols // world
        ex_words = min(8192 if world == 8 else 4096, rows * local_elems // 2) if world in (2, 3, 4, 8) else 0
        ex_chunks = (ex_words + 63) // 64
        per_bank += ex_chunks * world * 64 * 8
        counter_bytes = _align256(ex_chunks * 4) if ex_chunks else 0
        return _align256(2 * per_bank + counter_bytes + (288 << 10))

    sample_rows = max(verification_samples, config.request_capacity * config.draft_block_size)
    vocab_rows, _ = vocabulary_channels(config, sample_rows)
    _, local_vocab = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
    policy = getattr(config, "policy", None)
    total = 0
    if vocab_rows == 1:
        total += _dcp_bytes(1, local_vocab * world * 2)
    if config.dspark:
        total += _align256(320 << 10)  # result_collective
        part = main_projection_partition(5120, TensorParallelShard(0, world))
        if part is not None:
            total += _dcp_bytes(
                max(128, config.decode_tokens, config.packed_prefill_max_tokens),
                (part[1] - part[0]) * world,
            )
    if config.vocabulary_parallel_sampling:
        total += _dcp_bytes(verification_samples, 64 * world)
        total += _dcp_bytes(verification_samples, 512 * world)
    if (
        policy is not None
        and policy.prefill.defer_cr_mlp1_mode == "512"
        and getattr(config, "row_shard_attention", False)
        and getattr(config, "prefill_chunk_size", 0) >= 768
        and world > 1
        and _dma_all_reduce_capable_target()[0] is not None
    ):
        weights = policy.prefill.row_shard_weights
        if config.prefill_chunk_size % (2 * world * 128) == 0:
            splits, _ = compute_row_shard_splits(config.prefill_chunk_size // 2, world, weights)
            max_kv_shard_rows = max(splits)
        else:
            max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
        if max_kv_shard_rows > 0:
            shard_bytes = _align256(max_kv_shard_rows * 512 * 2)
            total += _align256((world - 1) * shard_bytes + 272 * 128 + 4096)
    push_v2_bytes = _push_v2_inbox_aligned_bytes(policy, world)
    if push_v2_bytes > 0:
        total += _align256(push_v2_bytes)
    if total <= 0:
        return 2 << 20
    gran = 2 << 20
    return ((total + gran - 1) // gran) * gran


def _collective_runtimes(config, group, device, *, coordinator, core_storage, verification_samples,
                         load_engram_full=False, small_ipc=None):
    """Share one RoCE channel across ordered graph collectives on separate hosts."""
    if len(config.devices) == 1:
        return None, None, None, None, None
    tokens = max(config.prefill_chunk_size, config.decode_tokens, config.request_capacity * config.draft_block_size)
    sample_rows = max(verification_samples, config.request_capacity * config.draft_block_size)
    layouts = ()
    if config.dspark:
        from hyperflare_recipes.components.draft_sampling import PreparedDraftBlockBroadcast
        from hyperflare_recipes.components.speculation import SpeculativeAcceptance

        batch = max(config.batch_capacities)
        layouts = (SpeculativeAcceptance.broadcast_layout(batch, max(config.speculative_widths)),)
        if config.draft_tokens:
            layouts += (PreparedDraftBlockBroadcast.broadcast_layout(batch, config.draft_tokens),)
    if coordinator.spans_hosts:
        from hyperflare_recipes.components.collectives import packed_broadcast_layout
        from .weights import main_projection_partition

        result_bytes = max((packed_broadcast_layout(layout.values())[1] for layout in layouts), default=0)
        _, local_vocab = TensorParallelShard(0, len(config.devices)).padded_partition(129280, alignment=64)
        main_part = (
            main_projection_partition(5120, TensorParallelShard(0, len(config.devices)))
            if config.dspark else None
        )
        context_gather_bytes = (
            max(128, config.decode_tokens, config.packed_prefill_max_tokens) * (main_part[1] - main_part[0]) * 2
            if main_part is not None else 0
        )
        gather_bytes = max(sample_rows * local_vocab * 4,
                           context_gather_bytes,
                           (result_bytes + 15) // 16 * 16)
        decode_tokens = max(config.all_reduce_tokens, config.decode_tokens * 5)
        runtime = create_roce_runtime(group, device, max_tokens=decode_tokens, pipe_tokens=tokens,
            hidden_size=5120, gather_bytes=gather_bytes, ring=config.roce_ring, ring_open=config.roce_chain, core_storage=core_storage)
        return runtime, runtime, runtime, runtime if layouts else None, runtime if config.dspark else None
    ipc = core_storage.peer_storage
    world = len(config.devices)
    policy = getattr(config, "policy", None)
    if config.tiered_moe_offload.enabled:
        # Helios rejects combining peer DMA copy nodes with AsyncTransfer channels.
        collective = create_all_reduce_runtime(
            group,
            device,
            max_tokens=max(config.pcie_all_reduce_tokens, config.prefill_chunk_size),
            hidden_size=5120,
            ipc=ipc,
        )
        prefill = None
    else:
        dma_ar_mode, dma_ar_target = _dma_all_reduce_capable_target()
        rs_only_prefill = bool(
            policy is not None
            and policy.prefill.rs_only_dma
            and dma_ar_mode is not None
            and config.row_shard_prefill
            and config.stream_overlap
            and not config.prompt_logprobs
            and world > 1
        )
        compact_oneshot = bool(policy is not None and policy.memory.compact_oneshot)
        if rs_only_prefill and compact_oneshot:
            small_prefill_floor = 128 if any(cap < 512 for cap in config.prefill_capacities) else 0
            collective_tokens = max(
                config.decode_tokens,
                config.request_capacity * config.draft_block_size,
                small_prefill_floor,
            )
        else:
            collective_tokens = config.pcie_all_reduce_tokens
        if policy is not None and policy.memory.engram_single_chunk_decode:
            collective_tokens = max(collective_tokens, ENGRAM_SINGLE_CHUNK_DECODE_TOKENS)
        collective = create_all_reduce_runtime(group, device, max_tokens=collective_tokens, hidden_size=5120, ipc=ipc)
        has_dma_prefill = any(
            _prefill_uses_dma(cap, world, stream_overlap=config.stream_overlap)
            for cap in (
                *config.prefill_capacities,
                *(packed for _, _, packed in getattr(config, "packed_prefill_shapes", ())),
            )
        )
        if has_dma_prefill:
            row_align = world // math.gcd(world, 5120 // 8)
            row_pad = row_align if row_align > 1 else 0
            if not load_engram_full and not config.row_shard_prefill:
                dma_tokens = ((config.prefill_chunk_size + 63) // 64) * 64 + row_pad
            else:
                dma_tokens = _prefill_dma_tokens(config) + row_pad
            use_memop_sync = bool(policy is not None and getattr(policy.prefill, "use_memop_sync", False))
            sym_ag_fast_mode = 1 if policy is None else int(getattr(policy.prefill, "sym_ag_fast_mode", 1))
            if rs_only_prefill and dma_ar_mode == "wrapper":
                prefill = dma_ar_target(group, device,
                    max_tokens=dma_tokens, hidden_size=5120, ipc=ipc, all_reduce_capable=False,
                    **_dma_runtime_kwargs(dma_ar_target, use_memop_sync=use_memop_sync, sym_ag_fast_mode=sym_ag_fast_mode))
            elif rs_only_prefill and dma_ar_mode == "direct":
                prefill = dma_ar_target(exchange_group=group, device=device,
                    max_bytes=dma_tokens * 5120 * 2, ipc=ipc, all_reduce_capable=False,
                    **_dma_runtime_kwargs(dma_ar_target, use_memop_sync=use_memop_sync, sym_ag_fast_mode=sym_ag_fast_mode))
            else:
                prefill = create_dma_all_reduce_runtime(group, device,
                    max_tokens=dma_tokens, hidden_size=5120, ipc=ipc,
                    **_dma_runtime_kwargs(create_dma_all_reduce_runtime, use_memop_sync=use_memop_sync, sym_ag_fast_mode=sym_ag_fast_mode))
        else:
            prefill = None
    _, local_vocab = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
    vocabulary_rows, draft_vocabulary_channel = vocabulary_channels(config, sample_rows)
    vocab_ipc = small_ipc if (small_ipc is not None and vocabulary_rows == 1) else ipc
    vocabulary = create_all_gather_runtime(group, device, max_rows=vocabulary_rows,
        columns=local_vocab * world * 2, ipc=vocab_ipc)
    draft_vocabulary = (
        create_all_gather_runtime(group, device, max_rows=sample_rows,
            columns=local_vocab * world, ipc=ipc)
        if draft_vocabulary_channel
        else None
    )
    result_ipc = ipc if small_ipc is None else small_ipc
    result = create_result_broadcast_runtime(group, device, layouts=layouts, ipc=result_ipc) if layouts else None
    return collective, prefill, vocabulary, result, draft_vocabulary


def _release_preparation_session_owners(session, *, tight_tp3_resident: bool) -> None:
    """Release tuning, example, and compiled-program owners before retiring scratch pools."""
    if tight_tp3_resident:
        session.clear_tuning_owners()
    if hasattr(session, "release_example_owners"):
        session.release_example_owners()
    if hasattr(session, "reclaim_programs"):
        session.reclaim_programs()


# Side-stream purposes in DeepSeek-V4.1 that may invoke cuBLAS during warmup/capture:
# - `ds41-index`: IndexSideChain runs `UnquantizedProjection` (`project_gates`, `index_weight`).
# - `dspark-context`: PreparedContext side stream runs MXFP8 projections with `activation_mode="auto"`.
# All other DS41 side streams (`ds41-engram`, `ds41-prefill-shared`, `mhc`, `ds41-logprobs`,
# `ds41-host-embed`, `ds41-csf-decode`, `ds41-wgather-unpack`, `ds41-kv-p2p`) never invoke cuBLAS;
# excluding them avoids allocating dead 8 MiB workspace blocks per stream in `_cublas_workspace_pool`.
_CUBLAS_AUX_SIDE_STREAM_PURPOSES: tuple[str, ...] = ("ds41-index", "dspark-context")


def _register_cublas_auxiliary_streams(session, device, *, policy) -> None:
    """Register only cuBLAS-using DS41 side streams and skip unused arena aux cuBLAS seeding."""
    from hyperflare_recipes.components import side_streams as _side_streams

    session.add_auxiliary_streams(
        _side_streams.streams_on(device, _CUBLAS_AUX_SIDE_STREAM_PURPOSES)
    )
    if policy is not None and policy.decode.index_side_stream:
        # When `index_side_stream` is active, `ConcurrentAttentionAux` omits `index_weight`
        # from `arena._auxiliary_stream`, leaving no cuBLAS callers on the arena aux stream.
        if hasattr(session, "set_skip_arena_aux_cublas_seed"):
            session.set_skip_arena_aux_cublas_seed(True)
        else:
            session._skip_arena_aux_cublas_seed = True


def _flush_examples_declaration_pools(
    examples: dict,
    examples_pools: list,
    *,
    next_pool_factory=None,
) -> None:
    """Flush declaration example pools across both new and unmodified flare 0.7.4 ABIs."""
    if not examples_pools:
        return
    if flush_declaration_pool is not None:
        if next_pool_factory is not None:
            flush_declaration_pool(examples, next_pool=next_pool_factory())
            for _ep in examples_pools[:-1]:
                if _ep.pool is not None and not _ep.unbacked:
                    _ep.release_backing()
        else:
            flush_declaration_pool(examples)
            for _ep in examples_pools:
                if _ep.pool is not None and not _ep.unbacked:
                    _ep.release_backing()
    else:
        for _stale_key in examples.pop(("declaration_tensor.pool_keys",), ()):
            examples.pop(_stale_key, None)
        examples.pop(("declaration_tensor.pool",), None)
        if next_pool_factory is None:
            examples.pop(("declaration_tensor.pool_factory",), None)
        examples[("declaration_tensor.pool_bytes",)] = 0
        for _ep in examples_pools:
            if _ep.pool is not None and not _ep.unbacked:
                _ep.release_backing()
        if next_pool_factory is not None:
            examples[("declaration_tensor.pool",)] = next_pool_factory()


def _release_core_storage_preparation_caches(
    core_storage, device, *, tight_tp3_resident: bool
) -> None:
    """Release idle cached segments held by ``core_storage`` before graph capture.

    Drops an idle retained pool unconditionally when no retained storage scope is active.
    On tight TP=3 resident exports, also rotates ``core_storage.pool`` to a fresh
    ``torch.cuda.MemPool`` backed by the same allocator so PyTorch 2.x returns ~1 GiB of
    0-allocated cached segments to CUDA while keeping live allocations intact.
    """
    if core_storage is None:
        return
    if (
        getattr(core_storage, "_retained_storage_depth", 0) == 0
        and getattr(core_storage, "_retained_pool", None) is not None
    ):
        core_storage._retained_pool = None
    if (
        not tight_tp3_resident
        or getattr(core_storage, "_scope", None) is None
        or getattr(core_storage, "_allocator", None) is None
    ):
        return
    import gc

    gc.collect()
    torch.cuda.synchronize(device)
    old_scope = core_storage._scope
    old_pool = core_storage.pool
    old_scope.__exit__(None, None, None)
    new_pool = torch.cuda.MemPool(core_storage._allocator.allocator())
    core_storage._preparation_pools.add(new_pool.id)
    core_storage.pool = new_pool
    core_storage._scope = torch.cuda.use_mem_pool(new_pool, device=core_storage.device)
    core_storage._scope.__enter__()
    del old_scope, old_pool
    gc.collect()
    torch.cuda.empty_cache()


def _release_dynamic_regions(core_storage, unbacked_dynamic):
    """Unmap VMM backing for dynamic KV/state regions while preserving their virtual reservations."""
    for region in core_storage.dynamic_regions:
        if region.nbytes <= 0:
            continue
        unbacked_dynamic.append((region, region.nbytes))
        while region.mappings:
            addr, sz = region.mappings[-1]
            region.cuda.call("cuMemUnmap", ctypes.c_uint64(addr), ctypes.c_size_t(sz))
            region.mappings.pop()
            region.nbytes -= sz


def _restore_dynamic_regions(unbacked_dynamic):
    """Restore VMM backing for previously unmapped dynamic KV/state regions."""
    while unbacked_dynamic:
        region, saved_nbytes = unbacked_dynamic[-1]
        region.grow(saved_nbytes)
        unbacked_dynamic.pop()


def _bind_reference_draft_heads(model, config):
    if model.draft is None or (config.draft_head_quantization is None and config.markov_head_quantization is None):
        return
    if model.draft_head is not None or model.target_head is not None or model.markov_head is not None:
        return
    from hyperflare_recipes.components.markov_sampling import fp8_markov_head
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head

    draft_head = target_head = None
    if config.draft_head_quantization == "nvfp4":
        draft_head = nvfp4_draft_head(model.lm_head.weight)
    elif config.draft_head_quantization == "mxfp8":
        draft_head = mxfp8_draft_head(model.lm_head.weight)
        target_head = draft_head
    markov_head = (fp8_markov_head(model.draft.markov_w2.weight)
                   if config.markov_head_quantization == "fp8" else None)
    model.bind_draft_heads(draft_head=draft_head, target_head=target_head, markov_head=markov_head)


def _prepare_reference_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    import gc
    from deepinfer.model_executor.execution_settings import ExecutionSettings
    from deepinfer.model_executor.parallel_utils.parallel_state import LocalProcessGroup, PG
    from ignition.preparation.persistent import allocated_tensor_bytes
    from .config import ModelConfig
    from .reference_checkpoint import ReferenceCheckpoint
    from .reference_engram import ReferenceEngramDelivery
    from .reference_model import (
        ReferenceExpertPreparation, ReferenceModel, reference_yoco_keep_tokens,
    )
    from .reference_parameters import ReferenceParameters

    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    if rank != 0 or group is not None or len(config.devices) != 1:
        raise ValueError("reference SM103 preparation requires one local GPU rank")
    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) != (10, 3):
        raise ValueError("reference SM103 preparation requires an SM103 GPU")
    if torch.distributed.is_initialized():
        raise ValueError("reference SM103 preparation requires single-device process geometry")
    if PG.world is None:
        PG.initialize_local()
    if not isinstance(PG.world, LocalProcessGroup):
        raise ValueError("reference SM103 preparation requires LocalProcessGroup")

    with phase(progress, "Inspect checkpoint"):
        checkpoint = ReferenceCheckpoint(snapshot)
        metadata_path = checkpoint.source.metadata_path
        model_config = ModelConfig.load(metadata_path)
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    dspark_loaded = config.dspark and config.draft_tokens > 0
    config.sm103.validate_model(model_config, dspark=dspark_loaded)
    modes = serving_modes(config.dspark, config.mtp_only)
    verification_width = max(config.speculative_widths) if dspark_loaded else 1
    yoco_keep_tokens = reference_yoco_keep_tokens(
        model_config.decoder_start if model_config.decoder_start is not None else model_config.layers,
        model_config.layers, model_config.text["sliding_window"], verification_width,
        config.prefill_chunk_size)
    target_row_set = set(config.prefill_capacities)
    if yoco_keep_tokens is not None:
        target_row_set.add(yoco_keep_tokens)
    if False in modes:
        target_row_set.update(config.batch_capacities)
    if True in modes:
        target_row_set.update(batch for batch, _ in config.speculative_shapes)
        target_row_set.update(tokens for _, _, tokens in config.packed_speculative_depth_shapes)
    target_rows = tuple(sorted(target_row_set))
    draft_rows = tuple(sorted({batch * (width - 1) for batch, width, _ in config.packed_speculative_depth_shapes}))

    identity = hashlib.sha256(json.dumps({"config": json.loads((metadata_path / "config.json").read_text()),
        "headers": [s.header_sha256 for s in checkpoint.source.shards], "world_size": 1,
        "contract": "deepseek41.reference-sm103.v2",
        "sm103": config.sm103.to_dict()}, sort_keys=True).encode()).hexdigest()
    session = RecordedPreparationSession(
        compile_workers=config.compile_workers, autotune_effort=config.autotune_effort,
        tuning_replica=config.tuning_replica, native_dense_activations=config.native_dense_activations,
        lock_gpu_clocks=config.lock_gpu_clocks, device=device, checkpoint=identity,
        workload_schema="deepseek41-reference-sm103", numerical_policy="reference-checkpoint",
        coordinator=None, headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
    session.__enter__()

    before_weights = allocated_tensor_bytes(device)
    with phase(progress, "Load reference model and tiered experts"):
        compute_sm_count = 0
        if config.sm103.dynamic_mover is not None:
            import deep_gemm
            from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

            _, compute_sm_count = query_green_context_compute_sms(
                device.index, config.sm103.dynamic_mover.worker_sm_count
            )
            deep_gemm.set_num_sms(compute_sm_count)
        with core_storage.transient(allow_pinned=True):
            parameters = ReferenceParameters(checkpoint)
            parameters.load_ordinary(device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        delivery = ReferenceEngramDelivery.from_checkpoint(checkpoint, parameters.config.gpt,
            capacity=max(config.prefill_chunk_size, config.decode_tokens),
            sequence=sequence, frame=frame, host_allocator=core_storage.host_allocate)
        verification_samples = (config.request_capacity * max(config.speculative_widths)
                                if config.packed_verification else config.decode_tokens)
        execution = ExecutionSettings(draft_tokens=config.draft_tokens, batch_invariant=False,
            yoco_prefill_truncation="compact" if yoco_keep_tokens is not None else "off",
            index_memory_limit=max(256 << 20, config.context * 1024),
            sampler_topk=0, confidence_temperature=1.)
        model = ReferenceModel(parameters, None, delivery, execution=execution,
            context=config.context, request_capacity=config.request_capacity,
            prefill_tokens=config.prefill_chunk_size, verification_tokens=verification_samples,
            yoco_keep_tokens=yoco_keep_tokens)
        del parameters
        gc.collect()
        release_unused()
        with core_storage.transient():
            _bind_reference_draft_heads(model, config)
            if config.sm103.host_embed_tokens:
                from .reference_model import relocate_embed_tokens_to_host

                relocate_embed_tokens_to_host(model, core_storage)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
        with core_storage.transient(allow_pinned=True):
            experts = ReferenceExpertPreparation.load(checkpoint, dict(config.sm103.placements),
                target_rows=target_rows, draft_rows=draft_rows, storage=core_storage,
                kernel_cache=config.kernel_cache, session=session,
                host_lane_clusters=config.sm103.host_lane_clusters, dspark=dspark_loaded,
                dynamic_mover=config.sm103.dynamic_mover, compute_sm_count=compute_sm_count,
                inline_csf=config.sm103.inline_csf)
            model.attach_experts(experts)
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()
    weights_bytes = max(0, allocated_tensor_bytes(device) - before_weights)

    if progress is not None:
        progress(f"Resident reference tensors: {weights_bytes / (1 << 30):.3f} GiB")
    tier_bytes = config.sm103.expert_bytes(model_config, dspark=dspark_loaded)
    return _assemble_reference_prepared_model(model, config=config, metadata_path=metadata_path,
        snapshot_name=snapshot.name, identity=identity, session=session, core_storage=core_storage,
        sequence=sequence, frame=frame, weights_bytes=weights_bytes, tier_bytes=tier_bytes,
        has_vision=model_config.vision is not None, progress=progress,
        compute_sm_count=compute_sm_count)


def _assemble_reference_prepared_model(model, *, config, metadata_path, snapshot_name, identity,
                                       session, core_storage, sequence, frame, weights_bytes,
                                       tier_bytes, has_vision=True, progress=None,
                                       compute_sm_count=0):
    import inspect
    from hyperflare_recipes.components.speculation import SpeculativeRngState
    from ignition.preparation.compilation import _OPTIONS as _COMPILE_OPTIONS
    from ignition.preparation.tensor_metadata import record_numeric_tensor
    from .reference_cache import ReferenceCacheLayout, ReferenceCacheStorage, ReferenceCacheTransaction
    from .reference_engram import ReferenceEngramHistory
    from .reference_generation import ReferenceGeneration, ReferencePrefill
    from .reference_model import _restore_reference_process_globals, declare_reference_weights
    from .reference_resume import ReferenceResume
    from .reference_speculation import ReferenceSpeculation
    from .reference_vision import ReferenceVision

    device = torch.device("cuda", config.devices[0])
    shard = TensorParallelShard(0, 1)
    experts, delivery = model.experts, model.delivery
    if compute_sm_count == 0 and experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import query_green_context_compute_sms

        _, compute_sm_count = query_green_context_compute_sms(
            device.index, experts.mover.worker_sm_count
        )
    dspark_loaded = config.dspark and config.draft_tokens > 0
    modes = serving_modes(config.dspark, config.mtp_only)

    with core_storage.transient():
        _bind_reference_draft_heads(model, config)
    from hyperflare_recipes.components.sm103_projection import LOW_LATENCY_FP8_MAX_ROWS

    target_small_rows = sorted({
        *(r for r in config.batch_capacities if r <= LOW_LATENCY_FP8_MAX_ROWS),
        *(b for b, _ in config.speculative_shapes if b <= LOW_LATENCY_FP8_MAX_ROWS),
        *(t for _, _, t in config.packed_speculative_depth_shapes if t <= LOW_LATENCY_FP8_MAX_ROWS),
    })
    draft_small_rows = sorted({
        b * (w - 1) for b, w, _ in config.packed_speculative_depth_shapes
        if 1 <= b * (w - 1) <= LOW_LATENCY_FP8_MAX_ROWS
    })
    _restore_reference_process_globals(compute_sm_count)
    model.bind_low_latency_fp8_projections(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        session=session, kernel_cache=config.kernel_cache)
    sm103_decode_resources = model.bind_sm103_decode_optimizations(
        target_rows=target_small_rows, draft_rows=draft_small_rows,
        kernel_cache=config.kernel_cache, session=session,
        stream_overlap=config.stream_overlap, compute_sm_count=compute_sm_count)
    with phase(progress, "Allocate reference model state"):
        verification_width = max(config.speculative_widths) if dspark_loaded else 1
        geometry = ReferenceCacheLayout.from_config(model.cfg, verification_width=verification_width,
            page_tokens=PAGE_TOKENS, dspark=dspark_loaded)
        snapshots = geometry.continuation.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = sum(shape[0] for _, shape in geometry.pages)
        total_memory = virtual_device_memory(device, None, tuning_replica=config.tuning_replica)
        max_row_bytes = min(total_memory, 64 << 30)
        max_page_bytes = min(total_memory, 160 << 30)
        pool = ReferenceCacheStorage.allocate(geometry, state_rows + 1, pages, device,
            storage=core_storage,
            maximum_pages=max(pages, max_page_bytes // bytes_per_page),
            maximum_rows=max(state_rows + 1, max_row_bytes // geometry.continuation.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots))
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        history = ReferenceEngramHistory.from_config(pool.reserved_region("engram_history"), model.cfg)
        requests = DeviceRequestState.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, slots), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=model.cfg.vocab_size, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)

        vision_state = vision_inputs = vision_prefill = feature_pool = None
        if has_vision and config.image_concurrency:
            tuner = model.vision_language_tuner
            vision_weights = {name: getattr(tuner.params, name)
                              for name in ("image_start", "image_end", "image_newline")}
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros((config.image_concurrency, 4096,
                    vision_weights["image_start"].numel()), dtype=torch.bfloat16, device=device)
            vision_state = VisionState(vision_weights, inputs, vision_prefill, requests, features=4096,
                token_base=model.cfg.vocab_size,
                sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)

        buffers = dict(inputs.buffers(), **delivery.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        expert_stagers = {}
        staging = None if config.sm103 is None else config.sm103.prefill_staging
        if staging is not None:
            from hyperflare_recipes.components.megamoe_staging import PreparedExpertStage

            streams = ([torch.cuda.Stream(device=device, priority=-1) for _ in range(2)]
                       if config.stream_overlap else [None, None])
            placements = dict(config.sm103.placements)
            stage_limit = (model.model.yoco_boundary_layer_idx
                           if model.yoco_keep_tokens is not None and model.yoco_keep_tokens < staging.min_rows
                           else len(model.model.layers))
            mover_layer_indices = (
                {tier: idx for idx, (tier, _) in enumerate(experts.mover.layers)}
                if experts.mover is not None else {}
            )
            for index in range(stage_limit):
                expert = experts.weights[f"layers.{index}.ffn"]
                placement = placements[f"layers.{index}.ffn"]
                host_experts = placement.host
                is_indir = bool(expert.host_tier is not None and getattr(expert.host_tier, "indirection", False))
                cold_budget = (placement.experts - len(placement.hbm)) if is_indir else (
                    0 if expert.host_tier is None else expert.host_tier.rows
                )
                if expert.host_tier is not None and cold_budget >= staging.min_cold_experts:
                    worker_mover = None
                    mover_layer_idx = None
                    if is_indir:
                        stage_map = expert.host_tier.live_slot_map
                        stage_ids = range(expert.host_tier.rows)
                        max_cold_rows = cold_budget
                        if expert.host_tier in mover_layer_indices:
                            worker_mover = experts.mover
                            mover_layer_idx = mover_layer_indices[expert.host_tier]
                    else:
                        stage_map = expert.expert_map
                        stage_ids = host_experts
                        max_cold_rows = None
                    expert_stagers[index] = PreparedExpertStage(
                        expert.host_tier, streams[len(expert_stagers) % 2],
                        stage_map, stage_ids, session=session, workspace=arena,
                        name=f"prefill-stage-{index}", min_cold=staging.min_cold_experts,
                        worker_mover=worker_mover, layer_idx=mover_layer_idx,
                        max_cold_rows=max_cold_rows)
            if not expert_stagers:
                raise ValueError("prefill staging requires eligible target host experts")
        model.bind_prefill_staging(expert_stagers, min_rows=1024 if staging is None else staging.min_rows)

    from ignition.preparation import runtime_core_pb2 as _pb2

    reference_terminal_window = 256
    has_terminal_prefill = (
        hasattr(_pb2, "TERMINAL_PREFILL")
        and model.yoco_keep_tokens is not None
        and config.prefill_chunk_size > reference_terminal_window
    )
    terminal_prefill_count = (
        sum(1 for capacity in config.prefill_capacities if capacity > reference_terminal_window)
        if has_terminal_prefill else 0
    )
    forwards, signatures = {}, {}
    count = (len(modes) * (len(config.prefill_capacities) + terminal_prefill_count + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_depth_shapes)
             + (len(config.batch_capacities) if False in modes else 0)
             + (len(PATCH_CAPACITIES) if vision_state is not None else 0))
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    confidence = rng = proposal_generation = proposal_offset = None
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            nonlocal catalog_previous
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields),
                speculation_enabled=enabled, packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, None):
                for capacity in capacities:
                    variants = (
                        (("prefill", False), ("terminal_prefill", True))
                        if has_terminal_prefill and kind == "prefill" and capacity > reference_terminal_window
                        else ((kind, True),)
                    )
                    for graph_kind, terminal in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        batch_op = PreparedBatch(inputs, requests, Metadata.allocate(capacity, rows, blocks, device),
                            mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill" else None)
                        if terminal:
                            forward = ReferenceGeneration(model, batch_op, history, completion, frame, sequence,
                                session=session, vision=vision_state if mode == "prefill" else None,
                                speculation_enabled=enabled, workspace=arena, name=name)
                        else:
                            forward = ReferencePrefill(model, batch_op, history, completion, frame, sequence,
                                vision=vision_state)
                        fields = ((*forward_inputs, "vision_token_indices", "vision_feature_slot")
                                  if mode == "prefill" and vision_state is not None else forward_inputs)
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)

        if config.dspark:
            rng = SpeculativeRngState.allocate(device, capacity=slots)
            proposal_generation = torch.zeros(slots, dtype=torch.int64, device=device)
            proposal_offset = torch.zeros(slots, dtype=torch.int64, device=device)
            for tensor in (rng.generation, rng.target_offset, proposal_generation, proposal_offset):
                record_numeric_tensor(tensor)
            shared_transaction = ReferenceCacheTransaction(pool) if config.draft_tokens else None
            if config.draft_tokens:
                confidence = core_storage.host_allocate(
                    "proposal_confidence", (2, slots, config.draft_tokens), torch.float32)
                confidence.host_view.zero_()
                buffers["proposal_confidence"] = confidence.device_view
                prefix_limits = torch.zeros(slots, dtype=torch.int32, device=device)
                buffers["speculative_prefix_limits"] = prefix_limits
                packed_inputs = tuple(field for field in forward_inputs if field != "query_lengths")
                packed_inputs += ("speculative_prefix_limits",)
            for batch, _ in reversed(config.speculative_shapes):
                name = f"speculative{batch}x1"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=1)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, workspace=arena)
                add(name, forward, "speculative", batch, 1, forward_inputs, enabled=True)
            for batch, logical_width, packed_tokens in sorted(config.packed_speculative_depth_shapes,
                    key=lambda shape: (shape[2], shape[0], shape[1]), reverse=True):
                depth = logical_width - 1
                name = f"packed-speculative{batch}x{logical_width}-drafts{depth}-tokens{packed_tokens}"
                batch_op = PreparedBatch(inputs, requests, Metadata.allocate(batch, batch, blocks, device),
                    mode="decode", shard=shard, pool=pool, verification_width=logical_width)
                forward = ReferenceSpeculation(model, batch_op, history, completion, frame, sequence,
                    rng=rng, proposal_generation=proposal_generation, proposal_offset=proposal_offset,
                    session=session, prefix_limits=prefix_limits, confidence_output=confidence.device_view,
                    target_token_capacity=packed_tokens, transaction=shared_transaction, workspace=arena)
                add(name, forward, "speculative", batch, logical_width, packed_inputs,
                    enabled=True, packed_tokens=packed_tokens, draft_tokens=depth)

        if vision_state is not None:
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                encoder = ReferenceVision(
                    model.vision_language_tuner, vision_inputs, capacity=capacity, compute_sm_count=compute_sm_count
                )
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        draft_excluded = (tuple(f"layer{model.cfg.num_hidden_layers + i}.window"
                                for i in range(len(model.draft.layers)))
                          if model.draft is not None else ())
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = ReferenceResume(model, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, session=session, speculation_enabled=enabled, workspace=arena, name=name)
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=None, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled,
                        excluded_regions=() if enabled else draft_excluded)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    h24_split_arrive = None
    try:
        from b12x.attention._shared.mla.h24_decode import shared_split_arrive as _h24_split_arrive
    except ImportError:
        _h24_split_arrive = None
    if _h24_split_arrive is not None and device.type == "cuda":
        h24_split_arrive = _h24_split_arrive(device)
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        msg = (f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
               f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
               f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free")
        progress(msg)
        progress(f"Graph operand allocation by operation: {catalog_bytes}")

    unbacked_dynamic = []

    def release_dynamic_regions():
        # Dynamic KV and state regions are unbacked while CompilePool workers run because
        # materialize() restores them before warmup and CUDA graph capture.
        if not config.compile_decoder:
            return
        torch.cuda.synchronize(device)
        _release_dynamic_regions(core_storage, unbacked_dynamic)

    def restore_dynamic_regions():
        _restore_dynamic_regions(unbacked_dynamic)

    def materialize():
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        arena.release_preparation()
        release_unused()
        # Prefill cold-expert staging forks large staging planes onto auxiliary
        # streams; disabling Inductor peak-memory reordering keeps the fork ahead
        # of smaller main-stream work while retaining storage reuse.
        compile_options = ({**_COMPILE_OPTIONS, "reorder_for_peak_memory": False}
                           if expert_stagers else None)
        # DeepGEMM lazily allocates per-stream barrier/workspace tensors on first use and
        # asserts CaptureStatus::None. Because capture_forwards warms on a separate stream,
        # seed the capture stream once here in persistent storage before graph capture.
        import deep_gemm as _dg
        _h = int(model.cfg.hidden_size)
        _hc = int(getattr(model.cfg, "hc_mult", 4))
        _e = 64
        _k = 1
        with core_storage.transient(allow_pinned=True):
            _x = torch.zeros((1, _h), dtype=torch.bfloat16, device=device)
            _res = torch.zeros((1, _hc, _h), dtype=torch.bfloat16, device=device)
            _pm = torch.zeros((1, _hc, 1), dtype=torch.float32, device=device)
            _cm = torch.zeros((1, _hc, _hc), dtype=torch.float32, device=device)
            _fn = torch.zeros((_hc * (_hc + 2), _hc * _h), dtype=torch.float32, device=device)
            _ms = torch.zeros((3,), dtype=torch.float32, device=device)
            _mb = torch.zeros((_hc * (_hc + 2),), dtype=torch.float32, device=device)
            _nw = torch.ones((_h,), dtype=torch.bfloat16, device=device)
            _nres = torch.empty_like(_res)
            _npm = torch.empty_like(_pm)
            _ncm = torch.empty_like(_cm)
            _y = torch.empty_like(_x)
            _gw = torch.zeros((_e, _h), dtype=torch.bfloat16, device=device)
            _gids = torch.empty((1, _k), dtype=torch.int64, device=device)
            _gprob = torch.empty((1, _k), dtype=torch.float32, device=device)
            _ks = torch.zeros((1,), dtype=torch.int32, device=device)
            _ke = torch.zeros((1,), dtype=torch.int32, device=device)
            _sblk = torch.zeros((1, 4), dtype=torch.int32, device=device)
            _cb = torch.zeros((32, _h), dtype=torch.bfloat16, device=device)
            _cd = torch.empty((1, 32), dtype=torch.bfloat16, device=device)
        from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_pools, _warmup_stream

        warm_stream = _warmup_stream(device)
        _seed_warmup_workspaces(warm_stream, device)
        warm_pool = _warmup_pools[torch.cuda.current_device() if device.index is None else device.index]
        mhc_streams = tuple(
            s for s in (stream, getattr(model, "_sm103_aux_stream", None)) if s is not None
        )
        cublaslt_streams = tuple(
            s for s in (getattr(model, "_sm103_aux_kv_stream", None),) if s is not None
        )
        for _seed_stream in (*mhc_streams, warm_stream):
            pool_ctx = (
                torch.cuda.use_mem_pool(warm_pool, device=device)
                if _seed_stream is warm_stream
                else contextlib.nullcontext()
            )
            with pool_ctx, torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "mega_mhc"):
                    _dg.mega_mhc(
                        _x, _res, None, _pm, _cm,
                        fn=_fn, mix_scales=_ms, mix_bases=_mb, hc_mult=_hc,
                        hc_norm_eps=1e-20, hc_pre_eps=1e-6, hc_post_scale=2.0,
                        sinkhorn_eps=1e-6, num_sinkhorn_iters=20,
                        rmsnorm_weight=_nw, rmsnorm_eps=1e-20, rmsnorm_scale=1.0,
                        new_residual=_nres, new_prev_mix=None, new_post_mix=_npm,
                        new_comb_res_mix=_ncm, y_bf16=_y,
                    )
                if _seed_stream in (stream, warm_stream):
                    if hasattr(_dg, "bf16_mega_gate"):
                        _dg.bf16_mega_gate(
                            _x, _gw, num_topk=_k, use_shared_as_routed=False,
                            num_shared_experts=0, routed_scaling_factor=1.0,
                            ep_rank=0, scoring_func="sqrtsoftplus", out=(_gids, _gprob),
                        )
                    if hasattr(_dg, "get_sparse_mqa_logits_metadata"):
                        _dg.get_sparse_mqa_logits_metadata(
                            _ks, _ke, 0, _sblk, torch.float8_e4m3fn, 16,
                        )
            _seed_stream.synchronize()
        for _seed_stream in cublaslt_streams:
            with torch.cuda.stream(_seed_stream):
                if hasattr(_dg, "cublaslt_gemm_nt"):
                    _dg.cublaslt_gemm_nt(_x, _cb, _cd)
            _seed_stream.synchronize()
        del (_x, _res, _pm, _cm, _fn, _ms, _mb, _nw, _nres, _npm, _ncm, _y,
             _gw, _gids, _gprob, _ks, _ke, _sblk, _cb, _cd)
        torch.cuda.empty_cache()
        release_dynamic_regions()
        capture_kwargs = {}
        if "compile_options" in inspect.signature(capture_forwards).parameters:
            capture_kwargs["compile_options"] = compile_options
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
            pool=graph_pool, collective=None, coordinator=None, compile_decoder=config.compile_decoder,
            progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
            materialize=materialize, warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "decode", "resume", "speculative", "vision"),
            **capture_kwargs)
        persistent_worker = None
        if experts.mover is not None:
            persistent_worker = experts.mover.capture_worker_graph(
                name="sm103_expert_mover", retain_graphs=config.retain_graphs, stream=stream
            )
            buffers[experts.mover.control_buffer_name] = experts.mover.control_region.device_view
    finally:
        restore_dynamic_regions()
        if feature_pool is not None:
            feature_pool.materialize()
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    for stager in expert_stagers.values():
        stager.decision.zero_()
    if experts.mover is not None:
        experts.mover.reset_runtime_state()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    free, total = torch.cuda.mem_get_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot_name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None, rows=1,
            embedding_tables=range(delivery.num_tables))}
    staging_estimate = 0
    if config.sm103 is not None and config.sm103.prefill_staging is not None:
        from types import SimpleNamespace
        geom = experts.weights["layers.0.ffn"].workspace.geometry
        staging_model = SimpleNamespace(
            text={"hidden_size": geom.hidden, "moe_intermediate_size": geom.intermediate}
        )
        staging_estimate = config.sm103.staging_bytes(staging_model)
    workspace_bytes = sum(workspace.buffer.nbytes for workspace in {
        id(w.workspace): w.workspace for w in experts.weights.values()}.values())
    expert_host_bytes = sum(region.extent for w in experts.weights.values()
                            if w.host_tier is not None for region in w.host_tier.regions)
    offloaded_bytes = sum(weight_src.nbytes + scale_src.nbytes
                          for weight_src, scale_src in delivery.sources.values())
    memory = {"rank": 0, "world_size": 1, "device": config.devices[0],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights_bytes, "mapped_host_bytes": expert_host_bytes,
        "expert_tier_bytes": tier_bytes,
        "expert_staging_scratch_estimate": staging_estimate,
        "megamoe_workspace_bytes": workspace_bytes,
        "expert_scale_compression": None,
        "sm103": config.sm103.to_dict(),
        "mla_compute_mode": config.mla_compute_mode,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": False,
        "target_logits_dtype": "bfloat16" if getattr(model, "target_head", None) is not None else "float32",
        "draft_logits_dtype": ("bfloat16" if config.draft_head_quantization is not None else "float32") if config.dspark else None,
        "offloaded_bytes": offloaded_bytes,
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * geometry.continuation.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder,
        "draft_prefix_selection": config.draft_prefix_selection}
    if config.dspark:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            packed_speculative_depth_shapes=config.packed_speculative_depth_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_depth_shapes))
    disposable = [delivery.buffers()]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    worker_kwargs = {"persistent_workers": (persistent_worker,)} if persistent_worker is not None else {}
    prepared = PreparedModel(rebuild_weights=declare_reference_weights(model),
        device=config.devices[0], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        export_zero_ranges=(*storage_ranges(disposable), *completion.zero_ranges(),
            *(storage_ranges((h24_split_arrive,)) if h24_split_arrive is not None else ())),
        export_events=delivery.export_events(),
        embedding_catalog=delivery.resident_catalog(),
        core_data=delivery,
        resources=(model, experts, experts.mover, delivery, history, pool, requests, inputs, admission, commands,
            forwards, compiled, stream, graph_pool, session, h24_split_arrive, rng, proposal_generation, proposal_offset,
            confidence, vision_state, vision_inputs, vision_prefill, feature_pool,
            *sm103_decode_resources),
        close_resources=(),
        **worker_kwargs)
    if experts.mover is not None:
        from hyperflare_recipes.components.sm103_expert_mover import attach_worker_metrics_to_export_manifest

        attach_worker_metrics_to_export_manifest(
            prepared, core_storage, control_buffer_name=experts.mover.control_buffer_name
        )
    if confidence is not None:
        prepared.proposal_confidence = confidence.host_view
    return prepared


def _kv_gather_runtime(config, group, device, *, coordinator, core_storage, prefill_collective=None, small_ipc=None):
    """Allocate a peer-to-peer or AG-only DMA KV gather channel for single-host row-sharded attention."""
    if (len(config.devices) < 2
            or coordinator is None
            or coordinator.spans_hosts
            or not config.row_shard_attention
            or config.prefill_chunk_size < 768):
        return None
    world = len(config.devices)
    policy = getattr(config, "policy", None)
    weights = None if policy is None else policy.prefill.row_shard_weights
    if config.prefill_chunk_size % (2 * world * 128) == 0:
        splits, _ = compute_row_shard_splits(config.prefill_chunk_size // 2, world, weights)
        max_kv_shard_rows = max(splits)
    else:
        max_kv_shard_rows = config.prefill_chunk_size // (2 * world)
    if max_kv_shard_rows <= 0:
        return None
    defer_mode = "off" if policy is None else policy.prefill.defer_cr_mlp1_mode
    if prefill_collective is not None and defer_mode != "off":
        use_memop_sync = bool(policy is not None and getattr(policy.prefill, "use_memop_sync", False))
        dma_ar_mode, dma_ar_target = _dma_all_reduce_capable_target()
        kv_hidden = 1024 if defer_mode == "all" else 512
        kv_ipc = small_ipc if (small_ipc is not None and kv_hidden == 512) else core_storage.peer_storage
        if dma_ar_mode == "wrapper":
            return dma_ar_target(
                group, device,
                max_tokens=world * max_kv_shard_rows, hidden_size=kv_hidden,
                ipc=kv_ipc, all_reduce_capable=False,
                **_dma_memop_sync_kwargs(dma_ar_target, use_memop_sync),
            )
        if dma_ar_mode == "direct":
            return dma_ar_target(
                exchange_group=group, device=device,
                max_bytes=world * max_kv_shard_rows * kv_hidden * 2,
                ipc=kv_ipc, all_reduce_capable=False,
                **_dma_memop_sync_kwargs(dma_ar_target, use_memop_sync),
            )
    if prefill_collective is not None and policy is not None and policy.prefill.share_kv_on_prefill:
        return None
    from b12x.comm.pcie.pcie_dcp_a2a import (
        DCP_A2A_REQUIRED_SMS, SUPPORTED_WORLD_SIZES as _DCP_WORLD_SIZES,
    )

    if (world not in _DCP_WORLD_SIZES
            or torch.cuda.get_device_properties(device).multi_processor_count < DCP_A2A_REQUIRED_SMS):
        return None
    return create_all_gather_runtime(
        group, device, max_rows=5 * max_kv_shard_rows,
        columns=512 * world, ipc=core_storage.peer_storage)


def _graph_instantiation_flags_for_kind(kind: str | None) -> int:
    """Return CUDA graph instantiation flags for ``kind``.

    All stream-overlapped graphs preserve per-node stream priority attributes
    (``AUTO_FREE_ON_LAUNCH (1) | USE_NODE_PRIORITY (8) = 9``): prefill uses
    high-priority weight-gather/Engram lookup1 and low-priority shared-down/
    host-embed-B, while decode/speculative graphs rely on ``low_priority=True``
    on ``ds41-engram`` so Engram projection yields SMs to main-stream attention
    and mHC kernels.
    """
    del kind
    return 9


def _w4a8_resident_repack_chunk_experts(world_size: int) -> int:
    """Use a 2-expert repack scratch chunk (7.5 MiB) on tight-VRAM TP=3, 16 experts elsewhere."""
    return 2 if world_size == 3 else 16


def _resolve_resident_canonical_offload_params(
    offload_params: TieredMoeOffloadParameters,
    *,
    lcm_shards: int | None,
    lcm_atom_dir: Path | None,
    tmx_source: object | None,
    device_capability: tuple[int, int] | Callable[[], tuple[int, int]] | None,
    is_exl3: bool = False,
    tuning_replica: object | None = None,
) -> TieredMoeOffloadParameters:
    """Enable canonical LCM MXFP4 atom sharing under ignition's ``lcm_atom_dir`` for pure-resident multi-TP exports.

    Pure-resident multi-TP exports (e.g. ``ignition export deepseek41 --tp 3,4``) do not route
    through ``--offload-extents-dir`` or override ``unified_export_entries()``; instead they share
    2-tensor logical FP4 atoms under ignition's internal ``--_lcm-atom-dir`` staging directory on
    SM120/SM121 without mutating ``config.parameters`` or leaking into ``reproduction_args()``.
    """
    if (
        (tuning_replica is not None and getattr(tuning_replica, "index", 0) > 0)
        or offload_params.enabled
        or offload_params.extents_dir is not None
        or is_exl3
        or tmx_source is not None
        or lcm_shards is None
        or int(lcm_shards) <= 1
        or lcm_atom_dir is None
    ):
        return offload_params
    capability = device_capability() if callable(device_capability) else device_capability
    if capability not in TieredMoeOffloadParameters.SUPPORTED_GPU_CAPABILITIES:
        return offload_params
    return replace(
        offload_params,
        extents_dir=str(Path(lcm_atom_dir) / "canonical-mxfp4-extents"),
        auto_extents_dir=True,
    )


def _preparation_identity_payload(
    config_json: Mapping[str, object],
    headers: Sequence[str],
    *,
    world_size: int,
    expert_scale_compression: str | None = None,
    trellismx_manifest_sha256: str | None = None,
    dfly_identity: Mapping[str, object] | None = None,
    steering_sidecar_sha256: str | None = None,
) -> dict[str, object]:
    """Build the deterministic tuning/forward-identity payload for DeepSeek V4.1 preparation."""
    payload: dict[str, object] = {
        "config": config_json,
        "headers": list(headers),
        "world_size": world_size,
        "contract": "deepseek41.graph-inputs.v1",
    }
    if expert_scale_compression is not None:
        payload["expert_scale_compression"] = expert_scale_compression
    if trellismx_manifest_sha256 is not None:
        payload["trellismx_manifest_sha256"] = trellismx_manifest_sha256
    if dfly_identity is not None:
        payload["speculative_method"] = "dfly2"
        payload["dfly2"] = dfly_identity
    if steering_sidecar_sha256 is not None:
        payload["steering_sidecar_sha256"] = steering_sidecar_sha256
    return payload


def _capture_w4a8_resident_repack(
    layers,
    *,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    stream: torch.cuda.Stream,
    graph_pool,
    core_storage,
    serving_graph_names,
    chunk_experts: int = 16,
    kernel_cache: Path | str | None = None,
):
    """Capture an idempotent startup tuning graph that repacks logical MXFP4 resident experts to W4A8.

    Repacking is gated inside the GPU kernels on ``w4a8_repack_needed[0] != 0`` and cleared to ``0``
    at the end of the graph. Live preparation and ``ignition debug-serve`` keep the flag at ``0`` so
    already-prepared weights stay untouched, while exported cores initialize the flag to ``1`` via a
    4-byte ``StridedInitializerSpec`` alongside the raw logical MXFP4 weight segments.
    """
    import tempfile
    from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

    if type(chunk_experts) is not int or chunk_experts <= 0:
        raise ValueError("chunk_experts must be a positive integer")
    if hidden_size % 8 != 0 or intermediate_size % 8 != 0:
        raise ValueError("W4A8 resident repack requires hidden_size and intermediate_size divisible by 8")
    w1_rows = 2 * intermediate_size
    w13_q_cols = hidden_size // 8
    w2_q_cols = intermediate_size // 8
    w13_words = w1_rows * w13_q_cols
    w2_words = hidden_size * w2_q_cols

    layer_specs = []
    for layer_idx, layer in enumerate(layers):
        experts = getattr(getattr(layer, "experts", None), "experts", layer)
        impl = getattr(experts, "_impl", None)
        rep = getattr(impl, "representation", None)
        rep_val = getattr(rep, "value", None)
        if impl is None or rep_val is None or not hasattr(rep_val, "w13_rp") or not hasattr(rep_val, "w2_rp"):
            raise ValueError(f"resident layer {layer_idx} does not expose b12x W4A8 repacked weights")
        n64_repack = bool(getattr(rep_val, "n64_repack", False))
        weight_pack = str(getattr(rep_val, "weight_pack", "standard")).strip().lower()
        if weight_pack not in ("standard", "canonical_presplit"):
            raise ValueError(
                f"resident layer {layer_idx} unsupported W4A8 weight_pack {weight_pack!r}"
            )
        canonical_presplit = int(weight_pack == "canonical_presplit")
        w13_layout = str(getattr(getattr(impl, "plan", None), "w13_layout", "w13")).lower()
        if w13_layout != "w13":
            raise ValueError(
                f"resident layer {layer_idx} W4A8 repack requires w13_layout == 'w13', got {w13_layout!r}"
            )
        w13_rp = impl.w1_fp4
        w2_rp = impl.w2_fp4
        if not (w13_rp.is_contiguous() and w2_rp.is_contiguous()):
            raise ValueError(f"resident layer {layer_idx} W4A8 expert weights must be contiguous")
        num_experts = int(w13_rp.shape[0])
        w13_i32 = w13_rp.view(torch.int32).reshape(num_experts, -1)
        w2_i32 = w2_rp.view(torch.int32).reshape(num_experts, -1)
        if int(w13_i32.shape[1]) != w13_words or int(w2_i32.shape[1]) != w2_words:
            raise ValueError(
                f"resident layer {layer_idx} W4A8 word counts ({int(w13_i32.shape[1])}, {int(w2_i32.shape[1])}) "
                f"do not match in-place logical geometry ({w13_words}, {w2_words})"
            )
        if not n64_repack and (
            w1_rows % 256 != 0 or hidden_size % 256 != 0 or intermediate_size % 128 != 0
        ):
            raise ValueError(
                f"resident layer {layer_idx} W4A8 rp repack requires 256/128-aligned geometry without tail padding"
            )
        layer_specs.append((w13_i32, w2_i32, num_experts, n64_repack, canonical_presplit))

    if not layer_specs:
        raise ValueError("W4A8 resident repack requires at least one expert layer")
    max_chunk = max(min(chunk_experts, num_experts) for _, _, num_experts, _, _ in layer_specs)
    max_words = max(w13_words, w2_words)

    cache_dir = (
        Path(kernel_cache)
        if kernel_cache is not None
        else Path(tempfile.gettempdir()) / "flare-tiered-moe-kernel"
    )
    mod = init_tiered_kernel(cache_dir)

    repack_needed = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_status = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_ready = persistent_zeros((1,), dtype=torch.int32, device=device)
    repack_scratch = persistent_empty((max_chunk * max_words,), dtype=torch.int32, device=device)
    for tensor in (repack_needed, repack_status, repack_ready, repack_scratch):
        record_numeric_tensor(tensor)

    # Materialize every kernel before graph capture while repack_needed == 0 so live prepared GPU
    # weights stay untouched and stream capture never triggers lazy module loading.
    transient_ctx = transient_storage_context(core_storage)
    with torch.cuda.device(device), transient_ctx:
        caller_stream = torch.cuda.current_stream(device)
        stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            warm_needed = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_ready = torch.zeros((1,), dtype=torch.int32, device=device)
            warm_status = torch.zeros((1,), dtype=torch.int32, device=device)
            first_w13, first_w2, _, first_n64, first_canonical_presplit = layer_specs[0]
            mod.tiered_moe_repack_w4a8_resident(
                first_w13,
                first_w2,
                repack_scratch,
                repack_scratch,
                hidden_size,
                intermediate_size,
                int(first_n64),
                warm_needed,
                int(first_canonical_presplit),
            )
            mod.tiered_moe_finish_w4a8_repack(warm_needed, warm_ready, warm_status)
        stream.synchronize()
        del warm_needed, warm_ready, warm_status

    def _record_all():
        for w13_i32, w2_i32, _, n64_repack, canonical_presplit in layer_specs:
            mod.tiered_moe_repack_w4a8_resident(
                w13_i32,
                w2_i32,
                repack_scratch,
                repack_scratch,
                hidden_size,
                intermediate_size,
                int(n64_repack),
                repack_needed,
                int(canonical_presplit),
            )
        mod.tiered_moe_finish_w4a8_repack(repack_needed, repack_ready, repack_status)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.device(device), torch.cuda.graph(graph, pool=graph_pool, stream=stream):
        _record_all()
    stream.synchronize()
    if core_storage is not None:
        record_export_graph(graph, core_storage)
    tuner = TuningGraph(
        graph=graph,
        outputs=("w4a8_repack_ready",),
        status_buffer="w4a8_repack_status",
    )
    binding = TunedBinding(buffer="w4a8_repack_ready", tuning_graph="w4a8_resident_repack")
    bindings = {name: (binding,) for name in serving_graph_names}
    return (
        {"w4a8_resident_repack": tuner},
        bindings,
        {
            "w4a8_repack_needed": repack_needed,
            "w4a8_repack_ready": repack_ready,
            "w4a8_repack_status": repack_status,
        },
        repack_scratch,
    )


_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES = 256 << 20


def _is_tight_integrated_preparation(device, *, is_exl3: bool, world_size: int) -> bool:
    """True on unified-memory GPUs whose resident DeepSeek V4.1 shards need tight preparation budgets."""
    return bool(
        torch.cuda.get_device_properties(device).is_integrated
        and (is_exl3 or world_size == 3)
    )


def _tuning_growth_scope(device, *, is_exl3: bool, world_size: int):
    if _is_tight_integrated_preparation(device, is_exl3=is_exl3, world_size=world_size):
        return tuning_growth_bytes_override(0)
    return contextlib.nullcontext()


def _compile_worker_scope(device, *, is_exl3: bool, world_size: int):
    if _is_tight_integrated_preparation(device, is_exl3=is_exl3, world_size=world_size):
        return worker_device_bytes_override(_TIGHT_INTEGRATED_COMPILE_WORKER_DEVICE_BYTES)
    return contextlib.nullcontext()


def _preflight_exl3_engram_tables(metadata_path: Path, manifest) -> None:
    """Verify external FP8 Engram tables are indexed and readable before loading 40 EXL3 backbone layers."""
    from ignition.preparation.checkpoint_source import source_size

    cfg_file = metadata_path / "config.json"
    if not cfg_file.is_file():
        return
    raw = json.loads(cfg_file.read_text())
    text = raw.get("text_config")
    if not isinstance(text, dict):
        return
    engram_layers = text.get("engram_layer_ids") or ()
    engram_counts = text.get("engram_num_embeddings") or ()
    if len(engram_counts) != len(engram_layers):
        raise ValueError(
            "DeepSeek V4.1 EXL3 config has mismatched engram_layer_ids "
            f"({len(engram_layers)}) and engram_num_embeddings ({len(engram_counts)})"
        )
    if not engram_layers:
        return
    tensors = getattr(manifest, "tensors", None)
    snapshot = getattr(manifest, "snapshot", None)
    if not isinstance(tensors, Mapping):
        return
    missing: list[str] = []
    for layer, raw_rows in zip(engram_layers, engram_counts, strict=True):
        expected_rows = int(raw_rows)
        for suffix, columns, expected_dtype in (("weight", 256, "F8_E4M3"), ("scale", 8, "F8_E8M0")):
            name = f"layers.{layer}.engram.embed.{suffix}"
            entry = tensors.get(name)
            if entry is None:
                missing.append(name)
                continue
            if (
                tuple(entry.shape) != (expected_rows, columns)
                or entry.dtype != expected_dtype
            ):
                raise ValueError(
                    f"{name}: invalid Engram table geometry or dtype "
                    f"(expected {expected_dtype} {(expected_rows, columns)}, "
                    f"got {entry.dtype} {tuple(entry.shape)})"
                )
            if snapshot is not None:
                shard_path = Path(snapshot) / entry.shard
                try:
                    shard_bytes = int(source_size(shard_path))
                except (OSError, KeyError):
                    missing.append(f"{name} (shard {entry.shard})")
                    continue
                offset = getattr(entry, "offset", None)
                needed = expected_rows * columns
                if offset is not None and int(offset) + needed > shard_bytes:
                    raise ValueError(
                        f"{name}: Engram table payload exceeds shard {entry.shard} size "
                        f"({int(offset) + needed} > {shard_bytes})"
                    )
    if missing:
        raise ValueError(
            "DeepSeek V4.1 EXL3 checkpoint is missing required Engram table tensor(s): "
            f"{", ".join(missing)}; merge and index the external FP8 Engram shards "
            "(for example model-00047-of-00048.safetensors and model-00048-of-00048.safetensors "
            "from the matching DeepSeek-V4.1-Flash base checkpoint) into the snapshot before exporting"
        )


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage=None):
    if config.sm103 is not None:
        return _prepare_reference_rank(snapshot, config, rank=rank, group=group,
                                       progress=progress, core_storage=core_storage)
    if core_storage is None:
        raise ValueError("DeepSeek preparation requires core storage")
    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(rank, len(config.devices))
    lcm_shards = config.lcm_shards
    if lcm_shards is None:
        lcm_shards = core_snapshot.current_lcm_shards()
    if lcm_shards is not None:
        from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition

        EmbeddingHeadPartition.resolve_lcm_shards(24, shard.world_size, lcm_shards)
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    policy = config.policy
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")
    coordinator = CollectivePreparation(group) if group is not None else None
    load_engram_full = (
        shard.world_size > 1
        and not config.tiered_moe_offload.enabled
        and max(max(config.prefill_capacities, default=0), config.packed_prefill_max_tokens) >= 512
        and (coordinator is None or not coordinator.spans_hosts or config.row_shard_prefill)
        and (policy is None or policy.memory.engram_full_projection)
    )
    from hyperflare_recipes.components.sm103 import is_sm103
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from .exl3 import is_exl3_quantization
    from .trellismx import resolve_trellismx_source, trellismx_predictor_model_tag

    is_exl3 = config.is_exl3
    if not is_exl3:
        cfg_file = metadata_path / "config.json"
        if cfg_file.is_file():
            is_exl3 = is_exl3_quantization(json.loads(cfg_file.read_text()).get("quantization_config"))
    if is_exl3:
        if is_sm103(device):
            raise ValueError(
                "DeepSeek V4.1 EXL3 checkpoints are not supported on SM103; select SM120 or SM121 GPUs"
            )
        if config.tiered_moe_offload.uses_shared_extents:
            raise ValueError(
                "DeepSeek V4.1 EXL3 checkpoints do not support tiered MoE offload or --offload-extents-dir"
            )
        _preflight_exl3_engram_tables(metadata_path, manifest)
    tmx_source = (
        None
        if is_exl3
        else (
            config.trellismx_source
            if config.trellismx_source is not None
            else resolve_trellismx_source(manifest.snapshot, world_size=shard.world_size)
        )
    )
    model_tag = trellismx_predictor_model_tag(tmx_source)
    offload_params = config.tiered_moe_offload
    if tmx_source is not None and offload_params.enabled:
        offload_params = replace(
            offload_params,
            default_predictor_model=model_tag,
            default_multi_gpu_predictor="none",
        )
    base_offload_params = offload_params
    export_opts = core_snapshot._OPTIONS.get()
    if config.tuning_replica is None or config.tuning_replica.index == 0:
        offload_params = _resolve_resident_canonical_offload_params(
            offload_params,
            lcm_shards=lcm_shards,
            lcm_atom_dir=None if export_opts is None else getattr(export_opts, "lcm_atom_dir", None),
            tmx_source=tmx_source,
            device_capability=lambda: torch.cuda.get_device_capability(device),
            is_exl3=is_exl3,
            tuning_replica=config.tuning_replica,
        )
    tiered = TieredMoeAttachment.configure(
        offload_params,
        model_tag=model_tag,
        num_layers=40,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304 // shard.world_size,
        top_k=6,
        kernel_cache=config.kernel_cache,
        manifest=manifest,
        group=group,
        checkpoint_key_salt=tmx_source.manifest_sha256 if tmx_source is not None else None,
        external_experts=tmx_source is not None,
        s_active_decode=128,
        s_active_prefill=128,
        router_score_mode="sqrtsoftplus",
        k_dma=1,
        k_nvme=4,
        rank=shard.rank,
        world_size=shard.world_size,
        lcm_shards=lcm_shards,
    )
    if offload_params is not base_offload_params and tiered.shares_resident_slabs and progress is not None:
        progress(f"Canonical resident MXFP4 expert atom sharing: LCM={lcm_shards}")
    dfly_identity = None
    with core_storage.transient():
        peers = (
            None
            if group is None or coordinator is None or coordinator.spans_hosts or core_storage.peer_storage is None
            else (group, core_storage.peer_storage)
        )
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress,
                                    dspark=config.dspark and not config.is_dfly2,
                                    confidence=config.draft_tokens > 0 and not config.is_dfly2,
                                    expert_scale_compression=config.expert_scale_compression,
                                    draft_head_quantization=None if config.is_dfly2 else config.draft_head_quantization,
                                    markov_head_quantization=None if config.is_dfly2 else config.markov_head_quantization,
                                    vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
                                    engram_full_projection=load_engram_full,
                                    row_shard_attention=config.row_shard_attention,
                                    tiered_packer=tiered.packer,
                                    share_expert_slabs=tiered.shares_resident_slabs,
                                    steering_sidecar=config.steering_sidecar,
                                    lcm_shards=lcm_shards,
                                    trellismx_source=tmx_source,
                                    host_allocator=None if core_storage is None else getattr(core_storage, "host_allocate", None),
                                    policy=policy,
                                    peers=peers)
        if config.is_dfly2:
            from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
            from .config import (
                DFLY2_ALLOW_PATTERNS,
                DFLY2_DRAFT_DIRECTORY,
                DFLY2_REPOSITORY,
                DFLY2_REVISION,
            )

            dfly_snapshot = resolve_draft_snapshot(
                config.draft_checkpoint,
                repository=DFLY2_REPOSITORY,
                revision=DFLY2_REVISION,
                rank=rank,
                hosts=config.hosts,
                allow_patterns=DFLY2_ALLOW_PATTERNS,
                allow_sharded=True,
                local_subdir=snapshot / DFLY2_DRAFT_DIRECTORY,
                expect_local_subdir=config.draft_is_embedded,
            ).resolve()
            dfly_manifest = inspect_indexed_checkpoint(dfly_snapshot)
            dfly_identity = {
                "config": json.loads((dfly_manifest.metadata_path / "config.json").read_text()),
                "headers": [s.header_sha256 for s in dfly_manifest.shards],
                "body_quantization": config.draft_body_quantization,
                "head_quantization": config.draft_head_quantization,
            }
            del dfly_manifest
            dfly_cfg = DFly2Config.load(dfly_snapshot, weights.config)
            dfly_model_cfg = replace(weights.config, draft_override=dfly_cfg)
            dfly_weights = DFly2Weights.load(
                dfly_snapshot, dfly_model_cfg, device, shard=shard, target_head=weights.head,
                progress=progress, expert_scale_compression=config.expert_scale_compression,
                draft_head_quantization=config.draft_head_quantization,
                draft_body_quantization=config.draft_body_quantization,
            )
            weights = replace(
                weights,
                config=dfly_model_cfg,
                draft=dfly_weights,
                allocated_bytes=weights.allocated_bytes + dfly_weights.allocated_bytes,
            )
            annotate_deepseek41_weights(
                weights,
                lcm_shards=lcm_shards,
                vocabulary_parallel_sampling=config.vocabulary_parallel_sampling,
            )
        release_unused()
    tiered.bind_weights(weights, device=device, core_storage=core_storage)
    if progress is not None:
        progress("Target head: BF16 checkpoint weights with FP32 accumulation and logits")
    prefill_scratch_pools = scored_scratch_pools = ()
    examples_pools: list = []
    feature_pool = vision_scratch_pool = None
    unbacked_dynamic: list = []
    extra_host_regions: list = []
    small_peer_slab = None
    push_v2_inbox = None
    tight_tp3_resident = bool(
        policy is not None
        and policy.memory.tight_vram_export
        and not config.tiered_moe_offload.enabled
    )
    primary_exc: BaseException | None = None
    if progress is not None:
        progress(f"Resident model tensors: {weights.allocated_bytes / (1 << 30):.3f} GiB per rank")
        if getattr(weights, "embedding_host_region", None) is not None:
            progress(f"Host-mapped embed_tokens: {weights.embedding_host_region.nbytes / (1 << 30):.3f} GiB per rank")
        if getattr(weights, "vision_host_region", None) is not None:
            progress(f"Host-mapped vision weights: {weights.vision_host_region.nbytes / (1 << 30):.3f} GiB per rank")
    sequence = persistent_zeros(1, torch.int64, device)
    frame = persistent_zeros(1, torch.int32, device)
    grammar_readiness = grammar_delivery_enabled(shard=shard)
    tables = Tables.prepare(
        manifest,
        weights.config,
        tokens=max(config.prefill_chunk_size, config.decode_tokens),
        device=device,
        sequence=sequence,
        frame=frame,
        host_allocator=core_storage.host_allocate,
        progress=progress,
        shard=shard,
        lcm_shards=lcm_shards,
        extra_readiness_intervals=int(grammar_readiness),
        engram_staging_host=bool(policy is not None and policy.memory.engram_staging_host),
    )
    with phase(progress, "Allocate model state and collectives"):
        layout = continuation_layout(weights.config, dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots * (max(config.speculative_widths) if config.dspark else 1)
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config)
        total_memory = virtual_device_memory(device, group, tuning_replica=config.tuning_replica)
        max_row_bytes = min(total_memory, 64 << 30)
        pool = ContinuationPool.allocate(weights.config, state_rows + 1, pages, device,
            storage=core_storage, maximum_pages=total_memory // bytes_per_page,
            maximum_rows=max(state_rows + 1, max_row_bytes // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots),
            dspark=config.dspark and not config.is_dfly2, dfly2=config.is_dfly2)
        if tight_tp3_resident and policy.memory.unmap_dynamic_during_compile:
            _release_dynamic_regions(core_storage, unbacked_dynamic)
        has_steering = getattr(weights, "steering", None) is not None
        admission_host_alloc = (
            core_storage.host_allocate
            if (shard.world_size > 1 and policy is not None and policy.memory.admission_histogram_host)
            else None
        )
        requests, requests_host = _pack_dataclass_persistent(
            DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots),
            host_allocator=admission_host_alloc,
            host_fields=("histogram",),
        )
        extra_host_regions.extend(requests_host)
        inputs = BatchInputs.allocate(
            config.prefill_chunk_size, blocks, device, capacity=slots, steering=has_steering, persistent=True,
        )
        admission, admission_host = _pack_dataclass_persistent(
            AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots),
            host_allocator=admission_host_alloc,
            host_fields=("admission_histogram",),
        )
        extra_host_regions.extend(admission_host)
        commands, _ = _pack_dataclass_persistent(StateCommands.allocate(device, capacity=slots))
        completion, _ = _pack_dataclass_persistent(
            CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        )
        grammar_delivery = attach_recipe_grammar_delivery(
            requests, config, completion,
            timings=tables.timings if grammar_readiness else None,
            readiness_interval=len(tables.geometry.layer_ids) if grammar_readiness else None,
            shard=shard,
        )
        verification_samples = (
            slots * max(config.speculative_widths)
            if config.packed_verification else config.decode_tokens
        )
        if (
            policy is not None
            and policy.memory.peer_slab
            and coordinator is not None
            and not coordinator.spans_hosts
            and shard.world_size > 1
            and core_storage.peer_storage is not None
        ):
            try:
                from ignition.preparation.peer_storage import PeerSlab
            except ImportError:
                PeerSlab = None
            if PeerSlab is not None:
                small_peer_slab = PeerSlab(
                    core_storage.peer_storage,
                    group=group,
                    capacity_bytes=_small_peer_slab_bytes(config, verification_samples, shard.world_size),
                    alignment=256,
                    fallback=True,
                )
        small_ipc = core_storage.peer_storage if small_peer_slab is None else small_peer_slab
        collective, prefill_collective, vocabulary_collective, result_collective, draft_vocabulary_collective = _collective_runtimes(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            verification_samples=verification_samples, load_engram_full=load_engram_full,
            small_ipc=small_ipc)
        kv_collective = _kv_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            prefill_collective=prefill_collective, small_ipc=small_ipc)
        context_collective = _context_gather_runtime(
            config, group, device, coordinator=coordinator, core_storage=core_storage,
            collective=collective, small_ipc=small_ipc)
        prefill_ar_capable = bool(getattr(prefill_collective, "all_reduce_capable", True))
        prefill_half_slot_ar = bool(
            (policy is None or policy.prefill.half_slot_prefill_ar)
            and getattr(prefill_collective, "half_slot_all_reduce", False)
        )
        prefill_ar_max_bytes = int(
            getattr(
                prefill_collective,
                "all_reduce_max_bytes",
                getattr(prefill_collective, "max_bytes", 0),
            )
        )
        packed_shapes = config.packed_prefill_shapes_for(all_reduce_capable=prefill_ar_capable)
        packed_max_tokens = packed_prefill_max_tokens(packed_shapes)
        packed_max_batch = packed_prefill_max_batch(packed_shapes)
        use_vp_sampling = config.vocabulary_parallel_sampling and shard.world_size > 1
        sampling_collective = logprob_collective = None
        if use_vp_sampling:
            sampling_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=64 * shard.world_size,
                ipc=small_ipc))
            logprob_collective = (collective if coordinator.spans_hosts else create_all_gather_runtime(
                group, device, max_rows=verification_samples, columns=512 * shard.world_size,
                ipc=small_ipc))
        push_v2_inbox = _allocate_push_v2_inbox(
            policy, group=group, coordinator=coordinator, device=device,
            core_storage=core_storage, world=shard.world_size, small_ipc=small_ipc,
        )
        engram_readiness = (
            None if (policy is not None and policy.prefill.engram_no_readiness_barrier) else collective
        )
        tables = replace(
            tables,
            readiness_runtime=engram_readiness,
            share_token_map=bool(policy is not None and policy.memory.share_engram_token_map),
        )
        effective_scale_compression = effective_backbone_scale_compression(
            config.expert_scale_compression,
            offload_enabled=tiered.enabled,
            share_expert_slabs=tiered.shares_resident_slabs,
            lcm_shards=lcm_shards,
            trellismx=tmx_source is not None,
        )
        tuning_payload = _preparation_identity_payload(
            json.loads((metadata_path / "config.json").read_text()),
            [s.header_sha256 for s in manifest.shards],
            world_size=shard.world_size,
            expert_scale_compression=effective_scale_compression,
            trellismx_manifest_sha256=None if tmx_source is None else tmx_source.manifest_sha256,
            dfly_identity=dfly_identity,
            steering_sidecar_sha256=None if getattr(weights, "steering", None) is None else weights.steering.sha256.hex(),
        )
        tuning_identity = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True).encode()).hexdigest()
        identity_payload = {**tuning_payload, **tiered.identity_fields()}
        if getattr(weights, "vision_host_region", None) is not None:
            identity_payload["host_vision_weights"] = True
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        forward_ns = {**tiered.identity_fields(), **build_forward_namespace(weights, policy)}
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=tuning_identity, forward_namespace=forward_ns,
            workload_schema="deepseek41-text", numerical_policy="default", coordinator=coordinator,
            race_budget=(1 if tight_tp3_resident else None),
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        if policy is not None:
            from hyperflare_recipes.fixtures.mxfp4_indexer import set_benchmark_cache_bytes

            set_benchmark_cache_bytes(session, int(policy.memory.indexer_bench_mib) << 20)
        if not (tight_tp3_resident and policy.memory.unmap_dynamic_during_compile):
            session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        examples_flush = 0 if policy is None else int(policy.memory.examples_pool_flush_bytes)
        if set_declaration_pool is not None and examples_flush > 0:
            def _new_examples_pool():
                sp = core_storage.scratch_pool()
                examples_pools.append(sp)
                return sp

            try:
                _decl_params = inspect.signature(set_declaration_pool).parameters
            except (TypeError, ValueError):
                _decl_params = {}
            _decl_kw = {}
            if "pool_factory" in _decl_params:
                _decl_kw["pool_factory"] = _new_examples_pool
                _decl_kw["flush_bytes"] = examples_flush
            set_declaration_pool(
                examples,
                _new_examples_pool(),
                exclude_prefixes=("vision.", "ds41_wgather."),
                **_decl_kw,
            )
        else:
            def _new_examples_pool():
                return contextlib.nullcontext()
        candidate_tokens = config.prefill_chunk_size
        if (weights.config.decoder_start is not None
                and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start):
            candidate_tokens = max(min(candidate_tokens, 128), packed_max_tokens)
        engram_chunk_rows = 0 if policy is None else int(policy.prefill.engram_chunk_rows)
        share_engram_residual = bool(policy is not None and policy.memory.share_engram_residual)
        prefill_engram_chunk_rows = 0 if load_engram_full else engram_chunk_rows
        scratch_options = dict(
            engram_chunk_rows=engram_chunk_rows,
            share_engram_residual=share_engram_residual,
        )
        prefill_scratch_options = dict(
            engram_chunk_rows=prefill_engram_chunk_rows,
            share_engram_residual=share_engram_residual,
            engram_full_projection=load_engram_full,
            engram_non_gather_rows=max(512, packed_max_tokens),
        )
        split_count = 0 if policy is None else int(policy.memory.scratch_pool_split)
        if split_count > 1:
            prefill_scratch_pools = tuple(core_storage.scratch_pool() for _ in range(split_count))
            prefill_storage = Scratch.allocate(
                config.prefill_chunk_size, packed_max_batch, shard.world_size, device,
                candidate_tokens=candidate_tokens, split_pools=prefill_scratch_pools,
                **prefill_scratch_options,
            )
        else:
            prefill_storage = Scratch.allocate(
                config.prefill_chunk_size, packed_max_batch, shard.world_size, device,
                candidate_tokens=candidate_tokens,
                **prefill_scratch_options,
            )
        if config.prompt_logprobs:
            if split_count > 1:
                scored_scratch_pools = tuple(core_storage.scratch_pool() for _ in range(split_count))
                scored_storage = Scratch.allocate(
                    config.prefill_chunk_size, 1, shard.world_size, device,
                    candidate_tokens=config.prefill_chunk_size, split_pools=scored_scratch_pools,
                    **scratch_options,
                )
            else:
                scored_storage = Scratch.allocate(
                    config.prefill_chunk_size, 1, shard.world_size, device,
                    candidate_tokens=config.prefill_chunk_size,
                    **scratch_options,
                )
        else:
            scored_storage = None
        decoder_storage = Scratch.allocate(
            config.decode_tokens, verification_samples, shard.world_size, device,
            **scratch_options,
        )
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = None
        if weights.vision is not None and config.image_concurrency > 0:
            vision_inputs = VisionInputs.allocate(
                device, patches=max(PATCH_CAPACITIES),
                host_allocator=(
                    core_storage.host_allocate
                    if (policy is not None and policy.memory.vision_host) else None
                ),
            )
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            arena_shape = (config.image_concurrency, 4096, weights.vision["image_start"].numel())
            if policy is not None and policy.memory.vision_arena_host:
                vision_arena_region = core_storage.host_allocate(
                    "vision_feature_arena", arena_shape, torch.bfloat16
                )
                extra_host_regions.append(vision_arena_region)
                feature_arena = vision_arena_region.device_view
            else:
                feature_pool = core_storage.scratch_pool()
                with feature_pool:
                    feature_arena = torch.zeros(arena_shape, dtype=torch.bfloat16, device=device)
            vision_state = VisionState(weights.vision, inputs, vision_prefill, requests, features=4096,
                token_base=129280, sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1, image_slots=config.image_concurrency, arena=feature_arena)
            vision_storage = {}
        decoder_factory, draft_factory = _forward_factories(config.mla_compute_mode,
            vision=vision_state,
            draft_vocabulary_runtime=draft_vocabulary_collective,
            kv_runtime=kv_collective,
            engram_gather_runtime=prefill_collective,
            examples=examples,
            row_shard_prefill=config.row_shard_prefill,
            row_shard_attention=config.row_shard_attention,
            dfly2=config.is_dfly2,
            policy=policy,
            push_v2_peer_ptrs=None if push_v2_inbox is None else push_v2_inbox.peer_ptrs)
        buffers = dict(inputs.buffers(), **tables.buffers(), **commands.buffers(), **{
            name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        tiered.register_buffers(buffers)
        lookahead_inputs = (
            LookaheadInputs.allocate(config.prefill_chunk_size, config.request_capacity, device)
            if tables.prefetch_mailboxes else None
        )
        if lookahead_inputs is not None:
            buffers.update(lookahead_inputs.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())
        base_context_factory = (
            partial(_CONTEXT, side_stream=True)
            if (policy is not None and policy.decode.context_side_stream)
            else _CONTEXT
        )
        context_factory = (
            partial(base_context_factory, runtime=context_collective, coordinator=coordinator, examples=examples)
            if context_collective is not None else partial(base_context_factory, examples=examples)
        )
        scored_context_factory = (
            partial(PreparedContext, runtime=context_collective, coordinator=coordinator, examples=examples)
            if context_collective is not None else partial(PreparedContext, examples=examples)
        )
        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        speculation = None
        if config.dspark:
            from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation

            speculation = SpeculativePreparation(weights, tables, pool, requests, inputs, decoder_storage,
                draft_tokens=config.draft_tokens,
                completion=completion, frame=frame, sequence=sequence,
                session=session, workspace=arena,
                runtime=collective, vocabulary_runtime=vocabulary_collective,
                markov_runtime=None, coordinator=coordinator, result_runtime=result_collective,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=use_vp_sampling,
                vocabulary_filter_targets=sampling_policy_uses_filters(RECIPE.sampling_defaults),
                sampling_runtime=sampling_collective, logprob_runtime=logprob_collective,
                share_vocabulary_columns=bool(policy is not None and policy.memory.share_vocab_columns),
                stage_markov_rows=bool(policy is not None and policy.memory.markov_stage_rows and use_vp_sampling),
                logprob_single_exchange=(
                    True if policy is None else bool(policy.decode.logprob_single_exchange)
                ),
                policy=_SPECULATION_POLICY if policy is None else policy,
                forwards=DSparkForwards(
                    decoder_factory, DraftScratch,
                    _CONTEXT_DFLY2 if config.is_dfly2 else context_factory,
                    draft_factory,
                    None if config.is_dfly2 else PreparedMarkov,
                ),
                block_size=config.draft_block_size if config.is_dfly2 else None,
                logit_offset=1 if config.is_dfly2 else 0)

    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)
    del manifest
    modes = serving_modes(config.dspark, config.mtp_only)
    has_terminal_op = _has_terminal_prefill_op()
    if packed_shapes and not has_terminal_op:
        raise ValueError(
            "--packed-prefill requires an Ignition runtime_core_pb2 with TERMINAL_PREFILL support"
        )
    has_terminal_prefill = has_terminal_op and weights.config.decoder_start is not None
    if has_terminal_prefill:
        skip_spec = None if policy is None else policy.prefill.prefill_skip_suffix
        if skip_spec is not None:
            terminal_capacities = frozenset(
                encoder_capacities(skip_spec, config.prefill_capacities, chunk=config.prefill_chunk_size)
            )
        else:
            terminal_capacities = frozenset(
                terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=has_terminal_prefill)
            )
    else:
        terminal_capacities = frozenset()
    count = (len(modes) * (prefill_graph_count(config.prefill_capacities, scoring)
                           + len(terminal_capacities)
                           + len(packed_shapes)
                           + 4 * len(config.batch_capacities))
             + len(config.speculative_shapes) + len(config.packed_speculative_shapes)
             + (len(config.batch_capacities) if False in modes else 0))
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes = {}
    catalog_previous = torch.cuda.memory_allocated(device)
    _wrap_staged = None
    if policy is not None and policy.prefill.staged_compile:
        from .staged import wrap_staged_forward as _wrap_staged
    with phase(progress, "Construct graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0,
                draft_tokens=None, encoder_only=False):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            inner_forward = getattr(forward, "forward", forward)
            uses_cute = any(
                getattr(layer, "cute_megakernel", None) is not None
                for layer in getattr(getattr(inner_forward, "decoder", None), "layers", ())
            )
            exclude = forward_namespace_exclude_for(
                kind, encoder_only=encoder_only, weights=weights, uses_cute_megakernel=uses_cute,
            )
            if exclude:
                forward.compilation_namespace_exclude = exclude
            if _wrap_staged is not None:
                forward = _wrap_staged(
                    forward, kind=kind, name=name, encoder_only=encoder_only, policy=policy,
                )
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                                              packed_token_capacity=packed_tokens, draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0)
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        glue_pass2 = bool(policy is not None and policy.decode.glue_pass2)
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                    config.prefill_capacities, () if enabled else config.batch_capacities, scoring):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if kind == "prefill" and capacity in terminal_capacities
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(
                            capacity, rows, blocks, device, steering=has_steering,
                        )
                        storage = prefill_storage if mode == "prefill" else decoder_storage
                        if graph_kind == "scored_prefill":
                            storage = scored_storage
                        scratch[name] = storage.rows(capacity, rows)
                        from b12x.comm import pcie
                        cap_pad_bytes = ((capacity + shard.world_size - 1) // shard.world_size * shard.world_size) * 5120 * 2
                        use_prefill_collective = (
                            prefill_collective is not None
                            and mode == "prefill"
                            and (
                                (
                                    capacity >= 512
                                    if prefill_ar_capable
                                    else (
                                        (capacity >= 768 and capacity % (2 * shard.world_size * 128) == 0)
                                        or (
                                            prefill_half_slot_ar
                                            and capacity >= 512
                                            and cap_pad_bytes <= prefill_ar_max_bytes
                                        )
                                    )
                                )
                                and (
                                    not isinstance(prefill_collective, pcie.DmaAllReduce)
                                    or _prefill_uses_dma(capacity, shard.world_size, stream_overlap=config.stream_overlap)
                                )
                            )
                        )
                        decoder = decoder_factory(mode_weights, tables, scratch[name], metadata[name], pool,
                            mode=mode,
                            scoring=scoring if graph_kind == "scored_prefill" else None,
                            runtime=prefill_collective if use_prefill_collective else collective,
                            suffix_runtime=collective if use_prefill_collective else None,
                            vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, workspace=arena,
                            encoder_only=encoder_only,
                            lookahead_inputs=lookahead_inputs if graph_kind == "prefill" else None)
                        batch = PreparedBatch(inputs, requests, metadata[name], mode=mode, shard=shard, pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=vision_state.validate_prefill if vision_state is not None and mode == "prefill" else None,
                            fuse_decode_prologue=(
                                (mode == "decode")
                                if policy is None
                                else bool(policy.decode.fuse_decode_prologue)
                            ),
                            )
                        if glue_pass2:
                            batch.functional_validation = True
                        ctx_factory = (
                            (PreparedDFly2Context if graph_kind == "scored_prefill" else _CONTEXT_DFLY2)
                            if config.is_dfly2 else
                            (scored_context_factory if graph_kind == "scored_prefill" else context_factory)
                        )
                        forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                            coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                            context_factory=ctx_factory,
                            sample=sample)
                        if getattr(decoder, "is_asym_row_shard", False):
                            forward.compilation_variant = f"rank{shard.rank}"
                        fields = (*forward_inputs, "vision_token_indices", "vision_feature_slot") if mode == "prefill" and vision_state is not None else forward_inputs
                        if graph_kind == "prefill" and lookahead_inputs is not None:
                            fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields,
                            enabled=enabled, encoder_only=encoder_only)
            if examples_pools:
                _flush_examples_declaration_pools(
                    examples, examples_pools, next_pool_factory=_new_examples_pool
                )
                release_unused()
                torch.cuda.empty_cache()
            packed_meta_ctx = _new_examples_pool() if (packed_shapes and examples_flush > 0) else contextlib.nullcontext()
            for batch_rows, req_tokens, packed_tokens in packed_shapes:
                name = packed_prefill_graph_name(batch_rows, req_tokens, packed_tokens, suffix=suffix)
                with packed_meta_ctx:
                    metadata[name] = Metadata.allocate(
                        packed_tokens, batch_rows, blocks, device, max_query_tokens=req_tokens,
                        steering=has_steering,
                    )
                scratch[name] = prefill_storage.rows(packed_tokens, batch_rows)
                from b12x.comm import pcie
                packed_pad_bytes = ((packed_tokens + shard.world_size - 1) // shard.world_size * shard.world_size) * 5120 * 2
                use_packed_prefill_collective = (
                    prefill_collective is not None
                    and (
                        prefill_ar_capable
                        or (prefill_half_slot_ar and packed_pad_bytes <= prefill_ar_max_bytes)
                    )
                    and packed_tokens >= 512
                    and (
                        not isinstance(prefill_collective, pcie.DmaAllReduce)
                        or _prefill_uses_dma(packed_tokens, shard.world_size, stream_overlap=config.stream_overlap)
                    )
                )
                decoder = decoder_factory(
                    mode_weights, tables, scratch[name], metadata[name], pool,
                    mode="prefill",
                    scoring=None,
                    runtime=prefill_collective if use_packed_prefill_collective else collective,
                    suffix_runtime=collective if use_packed_prefill_collective else None,
                    vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, workspace=arena,
                    encoder_only=False,
                    lookahead_inputs=None,
                )
                batch = PreparedBatch(
                    inputs, requests, metadata[name], mode="prefill", shard=shard, pool=pool,
                    input_vocabulary=None,
                    validate_prefill=None,
                )
                if glue_pass2:
                    batch.functional_validation = True
                ctx_factory = _CONTEXT_DFLY2 if config.is_dfly2 else context_factory
                forward = PreparedGeneration(
                    decoder, batch, completion, frame, sequence, runtime=collective,
                    coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                    context_factory=ctx_factory,
                    sample=True,
                )
                add(
                    name, forward, "terminal_prefill", batch_rows, req_tokens,
                    forward_inputs, enabled=enabled, packed_tokens=packed_tokens,
                )
        examples_released = False
        if examples_pools:
            _flush_examples_declaration_pools(examples, examples_pools)
            examples_released = True
            release_unused()
            torch.cuda.empty_cache()
        confidence = _prepare_speculation_catalog(config, speculation, add=add, buffers=buffers,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate, device=device)
        if vision_state is not None:
            stage_vision = bool(policy is not None and policy.memory.vision_stage)
            if stage_vision and not vision_host_parked(weights.vision, core_storage.host_regions):
                if progress is not None:
                    progress("policy.memory.vision_stage ignored: vision tower is resident")
                stage_vision = False
            use_shared_vision_slab = bool(policy is not None and policy.memory.shared_vision_slab)
            largest = max(PATCH_CAPACITIES)
            if split_count > 1 and not use_shared_vision_slab:
                vision_scratch_pool = core_storage.scratch_pool()
                with vision_scratch_pool:
                    vision_max = VisionScratch.allocate(largest, device, hidden=5120)
            else:
                vision_max = VisionScratch.allocate(
                    largest, device, hidden=5120, shared_slab=use_shared_vision_slab or tight_tp3_resident
                )
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name,
                    stage_weights=stage_vision,
                    kernel_copy=(policy is not None and policy.memory.vision_stage_copy == "kernel"),
                    examples=examples)
                add(name, PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        resume_inputs = (*row_inputs, *(("steering_scales",) if has_steering else ()), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                    coordinator=coordinator, session=session, name=name, logits_dtype=torch.float32,
                    workspace=arena)
                add(name, forward, "resume", capacity, 1, resume_inputs, enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=collective, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled)
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)
    h24_split_arrive = None
    try:
        from b12x.attention._shared.mla.h24_decode import shared_split_arrive as _h24_split_arrive
    except ImportError:
        _h24_split_arrive = None
    if _h24_split_arrive is not None and device.type == "cuda":
        h24_split_arrive = _h24_split_arrive(device)
    release_unused()
    torch.cuda.empty_cache()
    if progress is not None:
        progress(f"before tuning: {torch.cuda.memory_allocated(device) >> 20} MiB allocated, "
                 f"{torch.cuda.memory_reserved(device) >> 20} MiB reserved, "
                 f"{torch.cuda.mem_get_info(device)[0] >> 20} MiB free, "
                 f"{device_memory_info(device)[0] >> 20} MiB available")
        progress(f"Graph operand allocation by operation: {catalog_bytes}")

    def release_dynamic_regions():
        if not (tight_tp3_resident and policy.memory.unmap_dynamic_during_compile and config.compile_decoder):
            return
        torch.cuda.synchronize(device)
        _release_dynamic_regions(core_storage, unbacked_dynamic)

    def materialize():
        if unbacked_dynamic:
            _restore_dynamic_regions(unbacked_dynamic)
        if feature_pool is not None:
            feature_pool.materialize()
        if vision_scratch_pool is not None and vision_scratch_pool.pool is not None:
            vision_scratch_pool.materialize()
        for _sp in (*prefill_scratch_pools, *scored_scratch_pools, *examples_pools):
            if _sp is not None and _sp.pool is not None:
                _sp.materialize()
        pool.clear_for_preparation()

    if feature_pool is not None:
        feature_pool.release_backing()
    if examples_pools and not examples_released:
        for _ep in examples_pools:
            if _ep.pool is not None and not _ep.unbacked:
                _ep.release_backing()
        release_unused()
        torch.cuda.empty_cache()

    if tight_tp3_resident and policy.memory.tuning_growth_mib is not None:
        growth_scope = tuning_growth_bytes_override(int(policy.memory.tuning_growth_mib) << 20)
    else:
        growth_scope = _tuning_growth_scope(
            device, is_exl3=weights.config.is_exl3, world_size=shard.world_size
        )
    if tight_tp3_resident and policy.memory.compiler_worker_device_bytes is not None:
        compile_scope = worker_device_bytes_override(int(policy.memory.compiler_worker_device_bytes))
    else:
        compile_scope = _compile_worker_scope(
            device, is_exl3=weights.config.is_exl3, world_size=shard.world_size
        )
    try:
        with (
            growth_scope,
            phase(progress, "Prepare and tune kernels") as stage,
            core_storage.transient(),
        ):
            tuning = session.tune(
                show_progress=progress is not None and rank == 0,
                console=stage.console,
            )
        # Dedicated capture stream outside PyTorch's 32-slot round-robin pool so it never
        # aliases persistent auxiliary/DMA side streams and serializes captured graphs.
        try:
            from weakref import finalize
            from cuda.bindings import driver as cuda

            with torch.cuda.device(device):
                _st, _sh = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
                if _st != cuda.CUresult.CUDA_SUCCESS:
                    raise RuntimeError(f"cannot create capture stream: {_st}")
                stream = torch.cuda.ExternalStream(int(_sh), device=device)
            finalize(stream, cuda.cuStreamDestroy, _sh).atexit = False
        except Exception:
            stream = torch.cuda.Stream(device=device)
        graph_pool = core_storage.graph_pool.id
        if speculation is not None:
            speculation.release_examples()
        metadata.clear()
        scratch.clear()
        examples.clear()
        vision_max = vision_storage = None
        prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
        _release_preparation_session_owners(session, tight_tp3_resident=tight_tp3_resident)
        arena.release_preparation()
        _release_core_storage_preparation_caches(
            core_storage, device, tight_tp3_resident=tight_tp3_resident
        )
        release_unused()
        import gc as _gc

        _gc.collect()
        _clear_ws = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if callable(_clear_ws):
            _clear_ws()
        torch.cuda.empty_cache()
        if retire_declaration_pools is not None:
            retire_declaration_pools(examples)
        for _sp in (*prefill_scratch_pools, *scored_scratch_pools, *examples_pools, vision_scratch_pool):
            if _sp is not None and _sp.pool is not None:
                _sp.retire(discard_unbacked=True)
        release_dynamic_regions()
        _gc.collect()
        torch.cuda.empty_cache()
        if core_storage is not None and hasattr(core_storage, "seal_low_window"):
            core_storage.seal_low_window()
        _register_cublas_auxiliary_streams(session, device, policy=policy)
        _before_run = None
        if tight_tp3_resident:
            def _before_run(_name):
                torch.cuda.empty_cache()
                if (torch.cuda.mem_get_info(device)[0] >> 20) < 768:
                    _gc.collect()
                    torch.cuda.empty_cache()
        capture_collectives = (
            (collective, prefill_collective)
            if (prefill_collective is not None and prefill_collective is not collective)
            else collective
        )
        with compile_scope:
            graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device, stream=stream,
                pool=graph_pool, collective=capture_collectives, coordinator=coordinator, compile_decoder=config.compile_decoder,
                progress=progress, cache_root=config.kernel_cache, retain_graphs=config.retain_graphs,
                materialize=materialize, warmup_storage=core_storage, before_run=_before_run,
                compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision"))
        if core_storage is not None and config.stream_overlap and config.retain_graphs:
            for g_name, graph in graphs.items():
                if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                    sig = signatures.get(g_name)
                    kind = None if sig is None else getattr(sig, "kind", None)
                    set_graph_instantiation_flags(graph, _graph_instantiation_flags_for_kind(kind))
        repack_tuning_graphs = None
        repack_tuned_bindings = None
        repack_scratch = None
        repack_needed = None
        repack_resources = ()
        if getattr(tiered, "uses_canonical_w4a8_atoms", False) and not config.tiered_moe_offload.enabled:
            repack_tuning_graphs, repack_tuned_bindings, repack_buffers, repack_scratch = _capture_w4a8_resident_repack(
                weights.layers,
                hidden_size=5120,
                intermediate_size=2304 // shard.world_size,
                device=device,
                stream=stream,
                graph_pool=graph_pool,
                core_storage=core_storage,
                serving_graph_names=tuple(graphs.keys()),
                chunk_experts=_w4a8_resident_repack_chunk_experts(shard.world_size),
                kernel_cache=config.kernel_cache,
            )
            repack_needed = repack_buffers["w4a8_repack_needed"]
            buffers.update(repack_buffers)
            repack_resources = (*repack_buffers.values(), repack_scratch)
        tiered_export = tiered.export_kwargs(
            stream=stream, graph_pool=graph_pool, core_storage=core_storage,
            serving_graph_names=tuple(graphs.keys()),
            tuning_graphs=repack_tuning_graphs,
            tuned_bindings=repack_tuned_bindings,
            repack_flag=repack_needed,
        )
    except BaseException as exc:
        primary_exc = exc
        if grammar_delivery is not None:
            grammar_delivery.close()
        tiered.close()
        if push_v2_inbox is not None:
            push_v2_inbox.close()
        raise
    finally:
        if unbacked_dynamic:
            _restore_dynamic_regions(unbacked_dynamic)
        _materialize_unbacked_pools(
            (feature_pool, vision_scratch_pool, *prefill_scratch_pools, *scored_scratch_pools, *examples_pools),
            primary_exc=primary_exc,
        )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    if group is not None:
        torch.distributed.barrier(group=group)
    free, total = torch.cuda.mem_get_info(device)
    assets = {"tokenizer": verified_file_asset(metadata_path / "tokenizer.json")}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {"identity": identity, "model_id": snapshot.name,
        "max_sequence_tokens": config.context, "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages, "state_rows": state_rows, "snapshots": snapshots, "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(metadata_path, eos_token_ids=[1], prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(), "assets": assets,
        "model_contract": prepare_contract(signatures, buffers, pool,
            image_slots=config.image_concurrency if vision_state is not None else 0,
            page_tokens=PAGE_TOKENS, draft_lag=0 if config.dspark else None,
            embedding_tables=range(len(tables.sources)),
            steering=has_steering,
            steering_scale_maximum=1.0 if weights.steering is None else weights.steering.scale_maximum)}
    mapped_host_bytes = (
        (weights.embedding_host_region.nbytes if getattr(weights, "embedding_host_region", None) is not None else 0)
        + (weights.vision_host_region.nbytes if getattr(weights, "vision_host_region", None) is not None else 0)
        + sum(r.nbytes for r in extra_host_regions if hasattr(r, "nbytes"))
    )
    memory = {"rank": rank, "world_size": shard.world_size, "device": config.devices[rank],
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes, "mapped_host_bytes": mapped_host_bytes,
        "host_vision_weights": getattr(weights, "vision_host_region", None) is not None,
        "expert_scale_compression": config.expert_scale_compression,
        "mla_compute_mode": config.mla_compute_mode,
        "row_shard_prefill": config.row_shard_prefill,
        "row_shard_attention": config.row_shard_attention,
        "packed_prefill": config.packed_prefill,
        "packed_prefill_shapes": packed_shapes,
        "speculative_method": config.speculative_method,
        "draft_body_quantization": config.draft_body_quantization,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "vocabulary_parallel_sampling": use_vp_sampling,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "offloaded_bytes": sum(tables.partition(ordinal, shard.rank).rows * 264
                               for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes, "state_rows": state_rows,
        "preparation_state_rows": int(pool.memory_capacity[0].item()),
        "preparation_state_bytes": int(pool.memory_capacity[0].item()) * layout.row_bytes,
        "pages": pages, "page_bytes": bytes_per_page, "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page, "completion_output_bytes": completion.nbytes, "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs), "prefill_capacities": config.prefill_capacities,
        "indexer_query_rows": INDEXER_QUERY_ROWS,
        "hierarchical_indexer_query_rows": HIERARCHICAL_INDEXER_QUERY_ROWS,
        "free_device_bytes": free, "total_device_bytes": total, "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "tuning": tuning, "compiled_decoder": config.compile_decoder,
        "tp3_policy": None if policy is None else policy.to_metadata()}
    if scoring is not None:
        memory.update(scoring.memory_report())
    memory["draft_prefix_selection"] = config.draft_prefix_selection
    if config.dspark:
        server_config.update(speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_shapes=config.speculative_shapes,
            packed_speculative_shapes=config.packed_speculative_shapes,
            speculative_graph_budget=config.speculative_graph_budget,
            packed_speculative_graphs=len(config.packed_speculative_shapes))
    from hyperflare_recipes.components.mxfp4_indexer import dsa_merge_state_zero_ranges

    disposable = [tables.buffers()]
    if repack_scratch is not None:
        disposable.append(repack_scratch)
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        while hasattr(forward, "forward"):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)
    weight_components = ("embedding", "norm", "head", "vision", "draft")
    if getattr(weights, "steering", None) is not None:
        weight_components += ("steering",)
    if weights.replicated_attention is not None:
        weight_components += ("replicated_attention",)
    model = PreparedModel(rebuild_weights=declare_weights(weights, components=weight_components), device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        **tiered_export,
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges(disposable), *completion.zero_ranges(),
                           *dsa_merge_state_zero_ranges(device),
                           *(storage_ranges((h24_split_arrive,)) if h24_split_arrive is not None else ()),
                           *tiered.zero_ranges()),
        export_events=tables.events(),
        grammar_delivery=grammar_delivery,
        embedding_catalog=tables.resident_catalog(),
        core_data=tables if rank == 0 else None,
        resources=(scoring, weights, tables, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session, h24_split_arrive,
            collective, prefill_collective, vocabulary_collective, draft_vocabulary_collective, result_collective, sampling_collective, logprob_collective, kv_collective, context_collective, small_peer_slab, push_v2_inbox, coordinator, speculation, confidence,
            vision_state, vision_inputs, vision_prefill, feature_pool, tuple(extra_host_regions), *repack_resources, *tiered.resources()),
        close_resources=tuple(dict.fromkeys(c for c in
            (scoring, sampling_collective, logprob_collective, result_collective, prefill_collective, kv_collective, context_collective, vocabulary_collective, draft_vocabulary_collective, collective, push_v2_inbox, small_peer_slab, getattr(weights, "embedding_host_region", None), getattr(weights, "vision_host_region", None), *tiered.close_resources()) if c is not None)))
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    if rank == 0 and policy is not None:
        model.package_sidecars = {"tp3-policy.json": policy.to_metadata()}
    return model
