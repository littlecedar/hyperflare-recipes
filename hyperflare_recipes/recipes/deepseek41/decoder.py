# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel DeepSeek text stack with lagged hyperconnections."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
import inspect
import itertools
import math
import weakref

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from b12x.preparation import PreparedCall

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components.collectives import (
    ConcurrentAllGather,
    ConcurrentAllReduce,
    ConcurrentAllToAll,
    ConcurrentGatherShards,
    ConcurrentReduceScatter,
    PreparedAllGather,
    PreparedAllReduce,
    PreparedAllToAll,
    PreparedChunkedAllReduce,
    PreparedChunkedGatherShards,
    PreparedGatherShards,
    PreparedReduceScatter,
    _roce_reserve_sms,
    order_barrier,
    row_shard_surfaces,
)
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.expert_overlap import ConcurrentSharedExpert
from hyperflare_recipes.components.host_embedding import HostRowGather
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.mhc import (
    MHCScratch,
    MHCWeights,
    POST_PRE_INPLACE_MIN_TOKENS,
    PreparedMHC,
    PreparedMHCPost,
    supports_finalize_mxfp8,
)
from hyperflare_recipes.components.mhc_overlap import (
    PreparedFusedMhcAllReducePostYNorm,
    SplitLaggedMHC,
    link_fused_mhc_layers as _link_fused_mhc_layers,
    pack_mxfp8_scale_mma,
)
from hyperflare_recipes.components.ds41_mxfp4_megakernel import (
    PreparedDS41FullLayerMegakernel,
    PreparedDS41Mxfp4Megakernel,
    link_cute_megakernel_post_norm_layers as _link_cute_megakernel_post_norm_layers,
)
from hyperflare_recipes.components.ds41_trellismx_megakernel import (
    PreparedDS41TrellisMXLayerMegakernel,
)
from hyperflare_recipes.components.mlp import MLPScratch, PreparedMLP
from hyperflare_recipes.components.moe import (
    PreparedRoutedExperts,
    PreparedRouter,
    RouteRecord,
    RouterScratch,
    record_routed_expert_tensors,
    release_unused_csf_scale_templates,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.ring_commit import PreparedRingCommit
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.components.weight_gather import (
    DS41AttentionWeightGatherer,
    PendingDS41QbGather,
    PhasedDS41Qb,
    WeightGatherPolicy,
    full_ds41_attention_template,
    is_gatherable_ds41_attention,
)

from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import declare, register_finalizer

from .attention import (
    AttentionGeometry,
    AttentionIndices,
    AttentionScratch,
    PreparedAttention,
    PreparedGlobalKV,
    Rotary,
    ShardAttentionInputs,
    _slice_shard_page_table,
    _split_kv_pack_r1_views3,
    _split_kv_pack_r2,
    _split_kv_pack_r2_views3,
    commit_compressor_pending_3l,
    normalize,
    query_dep_tensor,
)
from .config import DFly2Config
from .decoder_prefill import PreparedDecoderSuffix
from .draft_feedback import concatenate_stream_means
from .engram import (
    EngramScratch,
    PreparedEngram,
    PreparedTableRequests,
    _engram_order_after,
)
from .steering import LayerSteering, steer_attention, steer_hc_fold, steer_shared_expert
from .tp3_policy import DeepSeek41TP3Policy, compute_row_shard_splits
from .trellismx import has_trellismx_p8_attachment

_mxfp8_scale_mma = pack_mxfp8_scale_mma


def _default_policy(
    policy: DeepSeek41TP3Policy | None,
    *,
    world_size: int = 1,
    tokens: int = 1,
    row_shard_prefill: bool = False,
    row_shard_attention: bool = False,
) -> DeepSeek41TP3Policy:
    if policy is not None:
        return policy
    return DeepSeek41TP3Policy(
        world_size=int(world_size),
        prefill_chunk_size=int(tokens),
        row_shard_prefill=bool(row_shard_prefill),
        row_shard_attention=bool(row_shard_attention),
    )


# ---------------------------------------------------------------------------
# Auxiliary CUDA event slot for hide_wob_8k (zero-stall cr_mlp_1 join)
# ---------------------------------------------------------------------------

_DECODER_AUX_EVENTS: dict[tuple[int, int], torch.cuda.Event] = {}
_MLP1_EVENTS: weakref.WeakValueDictionary[int, "_Mlp1EventSlot"] = weakref.WeakValueDictionary()
_MLP1_EVENT_HANDLES = itertools.count()


class _Mlp1EventSlot:
    """Lazily created persistent CUDA event whose ``.handle`` matches Ignition AOT's ``*handle`` rule."""

    def __init__(self) -> None:
        self.event = None
        self.handle = next(_MLP1_EVENT_HANDLES)
        _MLP1_EVENTS[self.handle] = self

    def get(self):
        if self.event is None:
            self.event = torch.cuda.Event()
        return self.event


@torch.library.custom_op("flare::record_aux_mlp1_event", mutates_args=("output", "channel_token"))
def _record_aux_mlp1_event(
    output: torch.Tensor,
    channel_token: torch.Tensor,
    stream_handle: int,
    event_handle: int,
) -> None:
    """Record a CUDA event on aux stream after ``cr_mlp_1`` and before ``start_wo_b_only``."""
    del channel_token
    if not output.is_cuda or stream_handle == 0:
        return
    slot = _MLP1_EVENTS.get(int(event_handle))
    if slot is not None:
        ev = slot.get()
    else:
        key = (int(output.device.index or 0), int(event_handle))
        ev = _DECODER_AUX_EVENTS.get(key)
        if ev is None:
            ev = torch.cuda.Event()
            _DECODER_AUX_EVENTS[key] = ev
    ev.record(torch.cuda.ExternalStream(stream_handle, device=output.device))


@_record_aux_mlp1_event.register_fake
def _fake_record_aux_mlp1_event(output, channel_token, stream_handle, event_handle):
    pass


@torch.library.custom_op("flare::wait_aux_mlp1_event", mutates_args=("output",))
def _wait_aux_mlp1_event(
    output: torch.Tensor,
    keep_alive: list[torch.Tensor],
    dep: torch.Tensor,
    event_handle: int,
) -> None:
    """Join only ``cr_mlp_1`` event on main stream without stalling on in-flight ``wo_b`` P2P on aux."""
    del keep_alive, dep
    if not output.is_cuda:
        return
    slot = _MLP1_EVENTS.get(int(event_handle))
    if slot is not None:
        ev = slot.event
    else:
        key = (int(output.device.index or 0), int(event_handle))
        ev = _DECODER_AUX_EVENTS.get(key)
    if ev is not None:
        torch.cuda.current_stream(output.device).wait_event(ev)


@_wait_aux_mlp1_event.register_fake
def _fake_wait_aux_mlp1_event(output, keep_alive, dep, event_handle):
    pass


@torch.library.custom_op("flare::record_aux_event", mutates_args=("anchor",))
def _record_aux_event(
    anchor: torch.Tensor,
    stream_handle: int,
    event_handle: int,
) -> None:
    """Record a CUDA event on an auxiliary stream ordered on ``anchor``."""
    if not anchor.is_cuda or stream_handle == 0:
        return
    slot = _MLP1_EVENTS.get(int(event_handle))
    if slot is not None:
        ev = slot.get()
    else:
        key = (int(anchor.device.index or 0), int(event_handle))
        ev = _DECODER_AUX_EVENTS.get(key)
        if ev is None:
            ev = torch.cuda.Event()
            _DECODER_AUX_EVENTS[key] = ev
    ev.record(torch.cuda.ExternalStream(stream_handle, device=anchor.device))


@_record_aux_event.register_fake
def _fake_record_aux_event(anchor, stream_handle, event_handle):
    pass


@torch.library.custom_op(
    "flare::join_ffn_packed_gather_views3_event",
    mutates_args=("full_vals", "full_srows", "full_smma", "route_ids", "route_weights"),
)
def _join_ffn_packed_gather_views3_event(
    source: torch.Tensor,
    full_vals: torch.Tensor,
    full_srows: torch.Tensor,
    full_smma: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    dependencies: list[torch.Tensor],
    dependency: torch.Tensor,
    event_handle: int,
) -> None:
    """Join only ``p_ffn_a`` views3 gather via CUDA event without stalling on queued ``blk0`` behind it on aux."""
    del dependencies, dependency
    if not source.is_cuda:
        return
    slot = _MLP1_EVENTS.get(int(event_handle))
    if slot is not None:
        ev = slot.event
    else:
        key = (int(source.device.index or 0), int(event_handle))
        ev = _DECODER_AUX_EVENTS.get(key)
    if ev is not None:
        torch.cuda.current_stream(source.device).wait_event(ev)


@_join_ffn_packed_gather_views3_event.register_fake
def _fake_join_ffn_packed_gather_views3_event(
    source, full_vals, full_srows, full_smma, route_ids, route_weights, dependencies, dependency, event_handle
):
    pass


@dataclass(frozen=True)
class _PendingA2AOnStream:
    source: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]
    stream_handle: int


@torch.library.custom_op("flare::start_a2a_on_p2p", mutates_args=("output",))
def _start_a2a_on_p2p(
    source: torch.Tensor,
    output: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
    stream_handle: int,
    wait_rs_handle: int,
) -> None:
    """Launch disjoint-runtime AllToAll on a dedicated stream anchored on ReduceScatter ``p2p_done_event``."""
    del dependencies
    owner = collectives._OWNERS[int(handle)]
    if owner.concurrent_input is not None:
        send = owner.concurrent_input
        if send.data_ptr() != source.data_ptr():
            send.copy_(source)
    else:
        send = source
    if not source.is_cuda or stream_handle == 0:
        collectives._dma_all_to_all_exec(owner, send, output)
        return
    main = torch.cuda.current_stream(source.device)
    target = torch.cuda.ExternalStream(stream_handle, device=source.device)
    target.wait_stream(main)
    if wait_rs_handle >= 0:
        rs_owner = collectives._OWNERS.get(int(wait_rs_handle))
        rt = getattr(rs_owner, "runtime", None)
        p2p_ev = getattr(rt, "p2p_done_event", None)
        if p2p_ev is not None:
            target.wait_event(p2p_ev)
    with torch.cuda.stream(target):
        collectives._dma_all_to_all_exec(owner, send, output)


@_start_a2a_on_p2p.register_fake
def _fake_start_a2a_on_p2p(source, output, dependencies, handle, stream_handle, wait_rs_handle):
    pass


@torch.library.custom_op("flare::join_a2a_on_stream", mutates_args=("output",))
def _join_a2a_on_stream(
    source: torch.Tensor,
    output: torch.Tensor,
    dependencies: list[torch.Tensor],
    dependency: torch.Tensor,
    stream_handle: int,
) -> None:
    """Join disjoint-runtime AllToAll launched on a dedicated side stream."""
    del dependencies, dependency
    if source.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source.device)
        )


@_join_a2a_on_stream.register_fake
def _fake_join_a2a_on_stream(source, output, dependencies, dependency, stream_handle):
    pass


@torch.library.custom_op("flare::engram_lookup_a2a_chunk_on_stream", mutates_args=("out",))
def _engram_lookup_a2a_chunk_on_stream(
    source: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    hashes: torch.Tensor,
    count: torch.Tensor,
    rank_tensor: torch.Tensor,
    out: torch.Tensor,
    begin: int,
    chunk_rows: int,
    shard_rows: int,
    half_tokens: int,
    world: int,
    local_heads: int,
    staged_heads: int,
    table_rows: int,
    strided_rank: bool,
    stream_handle: int,
    r0: int = 0,
    r1: int = 0,
    r2: int = 0,
    wait_rs_handle: int = -1,
    signal_stream_handle: int = 0,
    signal_event_handle: int = -1,
) -> None:
    """Run Engram A2A chunk lookup on ``stream_handle`` optionally anchored on ReduceScatter ``p2p_done_event``."""
    from .engram import _run_lookup_a2a_chunk

    if not source.is_cuda or stream_handle == 0:
        _run_lookup_a2a_chunk(
            weight, scales, hashes, count, rank_tensor, out,
            begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
            r0, r1, r2,
        )
        return
    main = torch.cuda.current_stream(source.device)
    target = torch.cuda.ExternalStream(stream_handle, device=source.device)
    if wait_rs_handle >= 0:
        owner = collectives._OWNERS.get(int(wait_rs_handle))
        rt = getattr(owner, "runtime", None)
        p2p_ev = getattr(rt, "p2p_done_event", None)
        if p2p_ev is not None:
            target.wait_event(p2p_ev)
        else:
            target.wait_stream(main)
    else:
        target.wait_stream(main)
    with torch.cuda.stream(target):
        _run_lookup_a2a_chunk(
            weight, scales, hashes, count, rank_tensor, out,
            begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
            r0, r1, r2,
        )
        if signal_stream_handle != 0 and signal_event_handle >= 0:
            slot = _MLP1_EVENTS.get(int(signal_event_handle))
            if slot is not None:
                ev = slot.get()
            else:
                key = (int(source.device.index or 0), int(signal_event_handle))
                ev = _DECODER_AUX_EVENTS.get(key)
                if ev is None:
                    ev = torch.cuda.Event()
                    _DECODER_AUX_EVENTS[key] = ev
            ev.record(target)
            torch.cuda.ExternalStream(signal_stream_handle, device=source.device).wait_event(ev)


@_engram_lookup_a2a_chunk_on_stream.register_fake
def _fake_engram_lookup_a2a_chunk_on_stream(
    source, weight, scales, hashes, count, rank_tensor, out,
    begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
    stream_handle, r0=0, r1=0, r2=0, wait_rs_handle=-1, signal_stream_handle=0, signal_event_handle=-1,
):
    pass


# ---------------------------------------------------------------------------
# Dedicated Engram side streams
# ---------------------------------------------------------------------------


class _EngramLookup1Stream:
    """AOT-rebindable handle wrapper for the dedicated Engram half-1 lookup side stream."""

    def __init__(self, device) -> None:
        dev = torch.device(device)
        if dev.type == "cuda":
            from hyperflare_recipes.components import side_streams

            stream = side_streams.side_stream(dev, "ds41-engram-lookup1", high_priority=True)
            self.stream_handle = int(stream.cuda_stream)
            self.active = True
        else:
            self.stream_handle = 0
            self.active = False


class _EngramBlk2Stream:
    """AOT-rebindable handle wrapper for the Copy-Engine Block-2 weight-gather side stream."""

    def __init__(self, device) -> None:
        dev = torch.device(device)
        if dev.type == "cuda":
            from hyperflare_recipes.components import side_streams

            stream = side_streams.side_stream(dev, "ds41-engram-blk2")
            self.stream_handle = int(stream.cuda_stream)
            self.active = True
        else:
            self.stream_handle = 0
            self.active = False


class _EngramA2A1Stream:
    """AOT-rebindable handle wrapper for the dedicated Engram half-1 disjoint-runtime A2A side stream."""

    def __init__(self, device) -> None:
        dev = torch.device(device)
        if dev.type == "cuda":
            from hyperflare_recipes.components import side_streams

            stream = side_streams.side_stream(dev, "ds41-engram-a2a1")
            self.stream_handle = int(stream.cuda_stream)
            self.active = True
        else:
            self.stream_handle = 0
            self.active = False


class _ShardRankSlot:
    """AOT-rebindable rank index (``.handle`` matches ``aot.py`` unbacked_sources)."""

    def __init__(self, rank: int) -> None:
        self.handle = int(rank)


# ---------------------------------------------------------------------------
# Zero-copy DMA scratch views3 ops for compressor KV and packed FFN gathers
# ---------------------------------------------------------------------------


def _runtime_supports_scratch_views(runtime) -> bool:
    return bool(
        callable(getattr(runtime, "all_gather_to_scratch", None))
        and callable(getattr(runtime, "release_all_gather_scratch", None))
    )


_KV_VIEWS3_OPS = weakref.WeakValueDictionary()
_KV_VIEWS3_HANDLES = itertools.count()


class _KVViews3Op:
    """AOT-rebindable handle wrapper for compressor KV-pack ``all_gather_to_scratch`` + views3 split."""

    def __init__(self, gather, *, kv_cols: int, rank_splits: tuple[int, ...] | None = None):
        self.gather = gather
        self.kv_cols = int(kv_cols)
        self.rank_splits = None if rank_splits is None else tuple(int(x) for x in rank_splits)
        self.padded_shard = max(self.rank_splits) if self.rank_splits is not None else 0
        self.is_asym = bool(self.rank_splits is not None and len(set(self.rank_splits)) > 1)
        self.shard_bytes = (
            tuple(s * self.kv_cols * 2 for s in self.rank_splits) if self.is_asym else None
        )
        self.handle = next(_KV_VIEWS3_HANDLES)
        _KV_VIEWS3_OPS[self.handle] = self


def _gather_views3_any(
    g,
    source: torch.Tensor,
    *,
    cols: int,
    rank_splits: tuple[int, ...] | None,
    padded_shard: int,
    shard_bytes: tuple[int, ...] | None,
):
    del rank_splits
    if shard_bytes is not None:
        if source.shape[0] < padded_shard:
            if callable(getattr(g.runtime, "all_gather_segments_to_scratch", None)):
                return g.runtime.all_gather_segments_to_scratch(
                    (source,),
                    shard_shape=(padded_shard, cols),
                    dtype=source.dtype,
                    plan=g.plan,
                    shard_bytes_per_rank=shard_bytes,
                    local_view=source,
                )
            padded = _pad_asym_shard_input(source, padded_shard)
            return g.runtime.all_gather_to_scratch(padded, plan=g.plan, shard_bytes_per_rank=shard_bytes)
        return g.runtime.all_gather_to_scratch(source, plan=g.plan, shard_bytes_per_rank=shard_bytes)
    return g.runtime.all_gather_to_scratch(source, plan=g.plan)


def _exec_kv_views3_r2(
    op: _KVViews3Op, source: torch.Tensor, win: torch.Tensor, val: torch.Tensor, gate: torch.Tensor
) -> None:
    g = op.gather
    views = _gather_views3_any(
        g,
        source,
        cols=op.kv_cols,
        rank_splits=op.rank_splits,
        padded_shard=op.padded_shard,
        shard_bytes=op.shard_bytes,
    )
    try:
        _split_kv_pack_r2_views3(views, win, val, gate, rank_splits=op.rank_splits)
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)


def _exec_kv_views3_r1(op: _KVViews3Op, source: torch.Tensor, win: torch.Tensor, val: torch.Tensor) -> None:
    g = op.gather
    views = _gather_views3_any(
        g,
        source,
        cols=op.kv_cols,
        rank_splits=op.rank_splits,
        padded_shard=op.padded_shard,
        shard_bytes=op.shard_bytes,
    )
    try:
        _split_kv_pack_r1_views3(views, win, val, rank_splits=op.rank_splits)
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)


@torch.library.custom_op("flare::start_kv_gather_views3_r2", mutates_args=("win", "val", "gate"))
def _start_kv_gather_views3_r2(
    source: torch.Tensor,
    win: torch.Tensor,
    val: torch.Tensor,
    gate: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    stream_handle: int,
) -> None:
    del dependencies
    op = _KV_VIEWS3_OPS[op_handle]
    if not source.is_cuda or stream_handle == 0:
        _exec_kv_views3_r2(op, source, win, val, gate)
        return
    auxiliary = torch.cuda.ExternalStream(stream_handle, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        _exec_kv_views3_r2(op, source, win, val, gate)


@_start_kv_gather_views3_r2.register_fake
def _fake_start_kv_gather_views3_r2(source, win, val, gate, dependencies, op_handle, stream_handle):
    pass


@torch.library.custom_op("flare::join_kv_gather_views3_r2", mutates_args=("win", "val", "gate"))
def _join_kv_gather_views3_r2(
    source: torch.Tensor,
    win: torch.Tensor,
    val: torch.Tensor,
    gate: torch.Tensor,
    dependencies: list[torch.Tensor],
    dependency: torch.Tensor,
    stream_handle: int,
) -> None:
    del dependencies, dependency
    if source.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source.device)
        )


@_join_kv_gather_views3_r2.register_fake
def _fake_join_kv_gather_views3_r2(source, win, val, gate, dependencies, dependency, stream_handle):
    pass


@torch.library.custom_op("flare::start_kv_gather_views3_r1", mutates_args=("win", "val"))
def _start_kv_gather_views3_r1(
    source: torch.Tensor,
    win: torch.Tensor,
    val: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    stream_handle: int,
) -> None:
    del dependencies
    op = _KV_VIEWS3_OPS[op_handle]
    if not source.is_cuda or stream_handle == 0:
        _exec_kv_views3_r1(op, source, win, val)
        return
    auxiliary = torch.cuda.ExternalStream(stream_handle, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        _exec_kv_views3_r1(op, source, win, val)


@_start_kv_gather_views3_r1.register_fake
def _fake_start_kv_gather_views3_r1(source, win, val, dependencies, op_handle, stream_handle):
    pass


@torch.library.custom_op("flare::join_kv_gather_views3_r1", mutates_args=("win", "val"))
def _join_kv_gather_views3_r1(
    source: torch.Tensor,
    win: torch.Tensor,
    val: torch.Tensor,
    dependencies: list[torch.Tensor],
    dependency: torch.Tensor,
    stream_handle: int,
) -> None:
    del dependencies, dependency
    if source.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source.device)
        )


@_join_kv_gather_views3_r1.register_fake
def _fake_join_kv_gather_views3_r1(source, win, val, dependencies, dependency, stream_handle):
    pass


_FFN_VIEWS3_OPS = weakref.WeakValueDictionary()
_FFN_VIEWS3_HANDLES = itertools.count()


class _FFNPackedViews3Op:
    """AOT-rebindable handle wrapper for ``cr_ffn_packed`` ``all_gather_to_scratch`` + views3 unpack."""

    def __init__(self, gather, *, hidden: int, top_k: int, rank_splits: tuple[int, ...] | None = None):
        self.gather = gather
        self.hidden = int(hidden)
        self.top_k = int(top_k)
        self.packed_cols = self.hidden // 2 + self.hidden // 64 + 4 * self.top_k
        self.rank_splits = None if rank_splits is None else tuple(int(x) for x in rank_splits)
        self.padded_shard = max(self.rank_splits) if self.rank_splits is not None else 0
        self.is_asym = bool(self.rank_splits is not None and len(set(self.rank_splits)) > 1)
        self.shard_bytes = (
            tuple(s * self.packed_cols * 2 for s in self.rank_splits) if self.is_asym else None
        )
        self.handle = next(_FFN_VIEWS3_HANDLES)
        _FFN_VIEWS3_OPS[self.handle] = self


def _exec_ffn_packed_views3(
    op: _FFNPackedViews3Op,
    source: torch.Tensor,
    full_vals: torch.Tensor,
    full_srows: torch.Tensor,
    full_smma: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> None:
    g = op.gather
    views = _gather_views3_any(
        g,
        source,
        cols=op.packed_cols,
        rank_splits=op.rank_splits,
        padded_shard=op.padded_shard,
        shard_bytes=op.shard_bytes,
    )
    try:
        _unpack_ffn_meta_only_views3(
            views,
            full_vals,
            full_srows,
            full_smma,
            route_ids,
            route_weights,
            hidden=op.hidden,
            top_k=op.top_k,
            rank_splits=op.rank_splits,
        )
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)


@torch.library.custom_op(
    "flare::start_ffn_packed_gather_views3",
    mutates_args=("full_vals", "full_srows", "full_smma", "route_ids", "route_weights"),
)
def _start_ffn_packed_gather_views3(
    source: torch.Tensor,
    full_vals: torch.Tensor,
    full_srows: torch.Tensor,
    full_smma: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    stream_handle: int,
) -> None:
    del dependencies
    op = _FFN_VIEWS3_OPS[op_handle]
    if not source.is_cuda or stream_handle == 0:
        _exec_ffn_packed_views3(op, source, full_vals, full_srows, full_smma, route_ids, route_weights)
        return
    auxiliary = torch.cuda.ExternalStream(stream_handle, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        _exec_ffn_packed_views3(op, source, full_vals, full_srows, full_smma, route_ids, route_weights)


@_start_ffn_packed_gather_views3.register_fake
def _fake_start_ffn_packed_gather_views3(
    source, full_vals, full_srows, full_smma, route_ids, route_weights, dependencies, op_handle, stream_handle
):
    pass


@torch.library.custom_op(
    "flare::join_ffn_packed_gather_views3",
    mutates_args=("full_vals", "full_srows", "full_smma", "route_ids", "route_weights"),
)
def _join_ffn_packed_gather_views3(
    source: torch.Tensor,
    full_vals: torch.Tensor,
    full_srows: torch.Tensor,
    full_smma: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    dependencies: list[torch.Tensor],
    dependency: torch.Tensor,
    stream_handle: int,
) -> None:
    del dependencies, dependency
    if source.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source.device)
        )


@_join_ffn_packed_gather_views3.register_fake
def _fake_join_ffn_packed_gather_views3(
    source, full_vals, full_srows, full_smma, route_ids, route_weights, dependencies, dependency, stream_handle
):
    pass


def _dcp_gather_supports_rank_major_out() -> bool:
    """Return True if b12x.comm.pcie supports rank_major_out=True on DcpAllToAll.all_gather_heads."""
    try:
        from b12x.comm import pcie
    except Exception:
        return False
    return bool(getattr(pcie, "DCP_GATHER_PULL_SUPPORTS_RANK_MAJOR_OUT", False))


_KV_RM_OWNERS: dict[int, object] = {}
_KV_RM_HANDLES = itertools.count()


@torch.library.custom_op("flare::kv_rank_major_gather", mutates_args=("output",))
def _kv_rank_major_gather_op(
    source: torch.Tensor,
    output: torch.Tensor,
    dependencies: list[torch.Tensor],
    handle: int,
) -> None:
    del dependencies
    _KV_RM_OWNERS[handle].run_eager(source, output)


@_kv_rank_major_gather_op.register_fake
def _kv_rank_major_gather_fake(source, output, dependencies, handle):
    pass


class _PreparedRankMajorKVGather:
    """DcpAllToAll.all_gather_heads with rank_major_out=True writing [world * st, 512] directly."""

    rank_major_out = True
    single = False

    def __init__(self, source, output, *, runtime, session, coordinator, name):
        import torch.distributed as dist
        from b12x.comm import pcie
        from b12x.preparation import CollectiveRequirement

        self.runtime = runtime
        self.output = output
        self.output_layout = None
        local_in = source.view(source.shape[0], runtime.heads_per_rank, runtime.query_head_dim)
        out_view = output.view(runtime.world_size, source.shape[0], runtime.heads_per_rank, runtime.query_head_dim)
        call = {"local_input": local_in, "out": out_view, "rank_major_out": True}
        query = pcie.query_from_runtime(runtime, surface="DcpAllToAll.all_gather_heads", call=call)
        self.plan = pcie.plan(query, runtime=runtime)
        ranks = tuple(dist.get_process_group_ranks(runtime.exchange_group))
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(local_input=local_in, out=out_view),
                        output=output,
                        owners=(runtime,),
                    ),
                    collective=CollectiveRequirement(key=name, ranks=ranks),
                ),
            ),
            coordinator=coordinator,
        )
        self.handle = next(_KV_RM_HANDLES)
        _KV_RM_OWNERS[self.handle] = self

    def functional(self, *, session):
        del session
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def run_eager(self, source, output=None):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        rt = self.runtime
        self.runtime.all_gather_heads(
            source.view(source.shape[0], rt.heads_per_rank, rt.query_head_dim),
            out=output.view(rt.world_size, source.shape[0], rt.heads_per_rank, rt.query_head_dim),
            plan=self.plan,
        )
        return output

    def __call__(self, source, output=None, *, dependencies=()):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        _kv_rank_major_gather_op(source, output, list(dependencies), self.handle)
        return output


def _mxfp8_mm_bases_supports_strided_a() -> bool:
    """Return True if b12x.gemm.mxfp8_mm_bases accepts 16B-aligned strided A views directly."""
    try:
        from b12x import gemm
    except Exception:
        return False
    return bool(getattr(gemm, "MXFP8_MM_BASES_SUPPORTS_STRIDED_A", False))


# ---------------------------------------------------------------------------
# Scratch dataclasses with 2-, 6-, and 8-way VMM ScratchPool splitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scratch:
    """BF16 decoder activations and FP32 target vocabulary logits."""

    logits_dtype = torch.float32

    embedding: torch.Tensor
    residual: torch.Tensor
    engram_residual: torch.Tensor
    engram: EngramScratch
    pre_mix: torch.Tensor
    attn_mix: torch.Tensor
    attention_hc: MHCScratch
    ffn_hc: MHCScratch
    attention: AttentionScratch
    attention_output: torch.Tensor
    shared: MLPScratch
    router_logits: torch.Tensor
    router: RouterScratch
    routed: torch.Tensor
    mlp_partial: torch.Tensor
    mlp_output: torch.Tensor
    hidden: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    def rows(self, tokens, samples):
        def select(value, count):
            if isinstance(value, torch.Tensor):
                return value[:count]
            if is_dataclass(value):
                return type(value)(*(select(getattr(value, field.name), count) for field in fields(value)))
            raise TypeError("decoder scratch must contain tensors and tensor dataclasses")

        return type(self)(
            *(
                select(getattr(self, field.name), samples if field.name in ("hidden", "local_logits", "logits") else tokens)
                for field in fields(self)
            )
        )

    @classmethod
    def allocate(
        cls,
        tokens,
        samples,
        world,
        device,
        *,
        experts=384,
        top_k=6,
        candidate_tokens=None,
        engram_chunk_rows=0,
        share_engram_residual=False,
        engram_full_projection=False,
        engram_non_gather_rows=512,
        split_pools=None,
    ):
        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        if split_pools is not None:
            _, vocabulary = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
            # Keep tiny head output buffers (0.7 MiB) backed through catalog construction because
            # PreparedGeneration.__init__ warms Triton completion/sampling kernels against logits.
            hidden = zeros(samples, 5120)
            local_logits = zeros(samples, vocabulary, dtype=cls.logits_dtype)
            logits = zeros(samples, 129280, dtype=cls.logits_dtype)
            if len(split_pools) == 2:
                pool_a, pool_b = split_pools
                with pool_a:
                    residual = zeros(tokens, 4, 5120)
                    pre_mix = zeros(tokens, 4, dtype=torch.float32)
                    attn_mix = zeros(tokens, 4, dtype=torch.float32)
                    attention_hc = MHCScratch.allocate(tokens, 5120, device)
                    ffn_hc = MHCScratch.allocate(tokens, 5120, device)
                    engram_residual = ffn_hc.residual if share_engram_residual else zeros(tokens, 4, 5120)
                    attention_output, mlp_output = zeros(tokens, 5120), zeros(tokens, 5120)
                pool_a.release_backing()
                with pool_b:
                    attention = AttentionScratch.allocate(tokens, world, device, candidate_tokens=candidate_tokens)
                    embedding = zeros(tokens, 5120)
                    engram = EngramScratch.allocate(
                        tokens,
                        device,
                        world=world,
                        chunk_rows=engram_chunk_rows,
                        full_projection=engram_full_projection,
                        non_gather_rows=engram_non_gather_rows,
                    )
                    shared = MLPScratch.allocate(tokens, 5120, 2304 // world, device)
                    router_logits = zeros(tokens, experts, dtype=torch.float32)
                    router = RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k)
                    routed, partial = zeros(tokens, 5120), zeros(tokens, 5120)
                pool_b.release_backing()
            elif len(split_pools) == 6:
                pool_0, pool_1, pool_2, pool_3, pool_4, pool_5 = split_pools
                with pool_0:
                    residual = zeros(tokens, 4, 5120)
                    pre_mix = zeros(tokens, 4, dtype=torch.float32)
                    attn_mix = zeros(tokens, 4, dtype=torch.float32)
                    attention_output, mlp_output = zeros(tokens, 5120), zeros(tokens, 5120)
                pool_0.release_backing()
                with pool_1:
                    attention_hc = MHCScratch.allocate(tokens, 5120, device)
                pool_1.release_backing()
                with pool_2:
                    ffn_hc = MHCScratch.allocate(tokens, 5120, device)
                    engram_residual = ffn_hc.residual if share_engram_residual else zeros(tokens, 4, 5120)
                pool_2.release_backing()
                with pool_3:
                    attention = AttentionScratch.allocate(
                        tokens, world, device, candidate_tokens=candidate_tokens, candidates_pool=pool_4
                    )
                pool_3.release_backing()
                with pool_5:
                    embedding = zeros(tokens, 5120)
                    engram = EngramScratch.allocate(
                        tokens,
                        device,
                        world=world,
                        chunk_rows=engram_chunk_rows,
                        full_projection=engram_full_projection,
                        non_gather_rows=engram_non_gather_rows,
                    )
                    shared = MLPScratch.allocate(tokens, 5120, 2304 // world, device)
                    router_logits = zeros(tokens, experts, dtype=torch.float32)
                    router = RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k)
                    routed, partial = zeros(tokens, 5120), zeros(tokens, 5120)
                pool_5.release_backing()
            else:
                # Eight sequential ScratchPools isolating router_logits/router (~37 MiB) from
                # engram (~1.2 GiB) and embedding/shared/routed (~790 MiB) so retire() never
                # rematerializes a 2 GiB pool if a small tensor remains live.
                pool_0, pool_1, pool_2, pool_3, pool_4, pool_5, pool_6, pool_7 = split_pools
                with pool_0:
                    residual = zeros(tokens, 4, 5120)
                    pre_mix = zeros(tokens, 4, dtype=torch.float32)
                    attn_mix = zeros(tokens, 4, dtype=torch.float32)
                    attention_output, mlp_output = zeros(tokens, 5120), zeros(tokens, 5120)
                pool_0.release_backing()
                with pool_1:
                    attention_hc = MHCScratch.allocate(tokens, 5120, device)
                pool_1.release_backing()
                with pool_2:
                    ffn_hc = MHCScratch.allocate(tokens, 5120, device)
                    engram_residual = ffn_hc.residual if share_engram_residual else zeros(tokens, 4, 5120)
                pool_2.release_backing()
                with pool_3:
                    attention = AttentionScratch.allocate(
                        tokens, world, device, candidate_tokens=candidate_tokens, candidates_pool=pool_4
                    )
                pool_3.release_backing()
                with pool_5:
                    engram = EngramScratch.allocate(
                        tokens,
                        device,
                        world=world,
                        chunk_rows=engram_chunk_rows,
                        full_projection=engram_full_projection,
                        non_gather_rows=engram_non_gather_rows,
                    )
                pool_5.release_backing()
                with pool_6:
                    embedding = zeros(tokens, 5120)
                    shared = MLPScratch.allocate(tokens, 5120, 2304 // world, device)
                    routed, partial = zeros(tokens, 5120), zeros(tokens, 5120)
                pool_6.release_backing()
                with pool_7:
                    router_logits = zeros(tokens, experts, dtype=torch.float32)
                    router = RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k)
                pool_7.release_backing()
        else:
            residual = zeros(tokens, 4, 5120)
            pre_mix = zeros(tokens, 4, dtype=torch.float32)
            attn_mix = zeros(tokens, 4, dtype=torch.float32)
            attention_hc = MHCScratch.allocate(tokens, 5120, device)
            ffn_hc = MHCScratch.allocate(tokens, 5120, device)
            engram_residual = ffn_hc.residual if share_engram_residual else zeros(tokens, 4, 5120)
            attention = AttentionScratch.allocate(tokens, world, device, candidate_tokens=candidate_tokens)
            attention_output, mlp_output = zeros(tokens, 5120), zeros(tokens, 5120)
            _, vocabulary = TensorParallelShard(0, world).padded_partition(129280, alignment=64)
            hidden = zeros(samples, 5120)
            local_logits = zeros(samples, vocabulary, dtype=cls.logits_dtype)
            logits = zeros(samples, 129280, dtype=cls.logits_dtype)
            embedding = zeros(tokens, 5120)
            engram = EngramScratch.allocate(
                tokens,
                device,
                world=world,
                chunk_rows=engram_chunk_rows,
                full_projection=engram_full_projection,
                non_gather_rows=engram_non_gather_rows,
            )
            shared = MLPScratch.allocate(tokens, 5120, 2304 // world, device)
            router_logits = zeros(tokens, experts, dtype=torch.float32)
            router = RouterScratch.allocate(tokens, device, experts=experts, top_k=top_k)
            routed, partial = zeros(tokens, 5120), zeros(tokens, 5120)
        return cls(
            embedding,
            residual,
            engram_residual,
            engram,
            pre_mix,
            attn_mix,
            attention_hc,
            ffn_hc,
            attention,
            attention_output,
            shared,
            router_logits,
            router,
            routed,
            partial,
            mlp_output,
            hidden,
            local_logits,
            logits,
        )


class DraftScratch(Scratch):
    """Retain BF16 proposal logits independently of FP32 target logits."""

    logits_dtype = torch.bfloat16


# ---------------------------------------------------------------------------
# Runtime predicates, DMA padding & concurrent collective helpers
# ---------------------------------------------------------------------------


def _is_dma_runtime(runtime) -> bool:
    if runtime is None:
        return False
    from b12x.comm import pcie

    return isinstance(runtime, pcie.DmaAllReduce)


def _is_roce_overlap_runtime(runtime) -> bool:
    return runtime is not None and collectives._roce(runtime) and row_shard_surfaces(runtime)


def _min_roce_overlap_tokens(device) -> int:
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 1):
        return 16384
    return 1024


def _collective_reserve_sms(runtime, *, moe_reserve_sms: int | None = None) -> int:
    if moe_reserve_sms is not None:
        return int(moe_reserve_sms)
    if runtime is not None and collectives._roce(runtime):
        return _roce_reserve_sms(runtime)
    return 2


def _dma_row_align(runtime, hidden_size=5120) -> int:
    """Row alignment required by DmaAllReduce (`numel % (world_size * 8) == 0`): 3 on TP3, 1 on TP4."""
    if not _is_dma_runtime(runtime):
        return 1
    world = runtime.world_size
    return world // math.gcd(world, hidden_size // 8)


def _dma_ar_max_bytes(runtime) -> int:
    """Maximum single-pass AllReduce payload bytes for a DMA runtime (supports half-slot AR)."""
    if runtime is None:
        return 0
    ar_max = getattr(runtime, "all_reduce_max_bytes", None)
    if ar_max is not None and ar_max > 0:
        return int(ar_max)
    if not getattr(runtime, "all_reduce_capable", True):
        return 0
    return int(getattr(runtime, "max_bytes", 0))


@triton.jit
def _add_and_pad_rows_kernel(A, B, Out, SA, SB, SO, ROWS: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    out_base = Out + row * SO
    if row < ROWS:
        a_base = A + row * SA
        b_base = B + row * SB
        for off in tl.static_range(0, H, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            mask = cols < H
            va = tl.load(a_base + cols, mask=mask, other=0.0).to(tl.float32)
            vb = tl.load(b_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_base + cols, (va + vb).to(Out.dtype.element_ty), mask=mask)
    else:
        z = tl.zeros((BLOCK,), dtype=Out.dtype.element_ty)
        for off in tl.static_range(0, H, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            tl.store(out_base + cols, z, mask=cols < H)


def _add_and_pad_rows(a, b, pad_rows):
    rows, hidden = a.shape
    if pad_rows == rows:
        return a + b
    if a.is_cuda and b.is_cuda and a.stride(1) == 1 and b.stride(1) == 1 and a.dtype == b.dtype:
        out = torch.empty((pad_rows, hidden), dtype=a.dtype, device=a.device)
        torch.library.wrap_triton(_add_and_pad_rows_kernel)[(pad_rows,)](
            a, b, out, a.stride(0), b.stride(0), out.stride(0), ROWS=rows, H=hidden, BLOCK=1024, num_warps=4
        )
        return out
    return _pad_rows(a + b, pad_rows)


def _pad_rows(tensor, pad_rows):
    if tensor.shape[0] == pad_rows:
        return tensor
    return F.pad(tensor, (0, 0, 0, pad_rows - tensor.shape[0]))


def _unpad_rows(tensor, rows):
    if tensor.shape[0] == rows:
        return tensor
    return tensor[:rows]


def _runtime_accepts(runtime, tensor):
    if runtime is None:
        return True
    if _is_dma_runtime(runtime):
        return runtime.should_allreduce(tensor)
    if getattr(runtime, "algorithm", None) == "oneshot":
        accepts = getattr(runtime.for_stream(), "should_allreduce", None)
        return True if accepts is None else accepts(tensor)
    accepts = getattr(runtime, "should_allreduce", None)
    return True if accepts is None else accepts(tensor)


def _mhc_weights(weights, kind, norm):
    residual = weights.residual
    return MHCWeights(
        residual[f"hc_{kind}_fn"],
        residual[f"hc_{kind}_scale"],
        residual[f"hc_{kind}_base"],
        residual[norm + ".weight"],
    )


_CONCURRENT_INIT_NOCOPY_ARG: dict[type, tuple[str, bool] | None] = {}
_CONCURRENT_START_NOCOPY_ARG: dict[type, tuple[str, bool] | None] = {}
_CONCURRENT_START_SUPPORTS_ANCHORS: dict[type, bool] = {}


def _class_init_nocopy_arg(cls: type) -> tuple[str, bool] | None:
    if cls not in _CONCURRENT_INIT_NOCOPY_ARG:
        arg = None
        try:
            params = inspect.signature(cls.__init__).parameters
            if "clone" in params:
                arg = ("clone", False)
            elif "copy_input" in params:
                arg = ("copy_input", False)
        except (TypeError, ValueError):
            arg = None
        _CONCURRENT_INIT_NOCOPY_ARG[cls] = arg
    return _CONCURRENT_INIT_NOCOPY_ARG[cls]


def _class_start_nocopy_arg(cls: type) -> tuple[str, bool] | None:
    if cls not in _CONCURRENT_START_NOCOPY_ARG:
        start = getattr(cls, "start", None)
        arg = None
        if start is not None:
            try:
                params = inspect.signature(start).parameters
                if "clone" in params:
                    arg = ("clone", False)
                elif "copy_input" in params:
                    arg = ("copy_input", False)
                elif "own_source" in params:
                    arg = ("own_source", True)
            except (TypeError, ValueError):
                arg = None
        _CONCURRENT_START_NOCOPY_ARG[cls] = arg
    return _CONCURRENT_START_NOCOPY_ARG[cls]


def _class_start_supports_anchors(cls: type) -> bool:
    if cls not in _CONCURRENT_START_SUPPORTS_ANCHORS:
        start_fn = getattr(cls, "start", None)
        supported = False
        if start_fn is not None:
            try:
                supported = "anchors" in inspect.signature(start_fn).parameters
            except (TypeError, ValueError):
                supported = False
        _CONCURRENT_START_SUPPORTS_ANCHORS[cls] = supported
    return _CONCURRENT_START_SUPPORTS_ANCHORS[cls]


for _cr_cls in (
    ConcurrentAllGather,
    ConcurrentAllReduce,
    ConcurrentGatherShards,
    ConcurrentReduceScatter,
    ConcurrentAllToAll,
):
    _class_init_nocopy_arg(_cr_cls)
    _class_start_nocopy_arg(_cr_cls)
    _class_start_supports_anchors(_cr_cls)


def _make_concurrent(cls, collective, *, workspace, session, parallel_plans, copy_input: bool = True):
    kwargs = {"workspace": workspace, "session": session, "parallel_plans": parallel_plans}
    if not copy_input:
        arg = _class_init_nocopy_arg(cls)
        if arg is not None:
            kwargs[arg[0]] = arg[1]
    return cls(collective, **kwargs)


def _start_concurrent(collective, source, *, output=None, dependencies=(), copy_input: bool = True, anchors=()):
    kwargs = {}
    if dependencies:
        kwargs["dependencies"] = dependencies
    if output is not None:
        kwargs["output"] = output
    if not copy_input:
        arg = _class_start_nocopy_arg(type(collective))
        if arg is not None:
            kwargs[arg[0]] = arg[1]
    pass_anchors = bool(anchors) and _class_start_supports_anchors(type(collective))
    if pass_anchors:
        kwargs["anchors"] = anchors
    pending = collective.start(source, **kwargs)
    if anchors and not pass_anchors:
        pending_out = getattr(pending, "output", None)
        if isinstance(pending_out, torch.Tensor):
            for anchor in anchors:
                order_barrier(anchor, [pending_out])
    return pending


def _prepared_rs_supports_piece_slice(cls, runtime) -> bool:
    """Return True when ``PreparedReduceScatter`` + ``runtime`` support zero-copy ``piece_slice``."""
    if runtime is None:
        return False
    try:
        rs_params = inspect.signature(cls.__init__).parameters
        cr_params = inspect.signature(ConcurrentReduceScatter.start).parameters
    except (TypeError, ValueError):
        return False
    if "piece_slice" not in rs_params or "output" not in cr_params:
        return False
    supports_fn = getattr(cls, "supports_piece_slice", None)
    if callable(supports_fn):
        return bool(supports_fn(runtime))
    rs_fn = getattr(runtime, "reduce_scatter", None)
    if rs_fn is not None:
        try:
            if "piece_slice" not in inspect.signature(rs_fn).parameters:
                return False
        except (TypeError, ValueError):
            pass
    if _is_dma_runtime(runtime):
        return True
    return bool(rs_fn is not None and not hasattr(runtime, "_group"))


# ---------------------------------------------------------------------------
# Row-sharded FFN pack/unpack, asymmetric padding, and paced ReduceScatter ops
# ---------------------------------------------------------------------------


@triton.jit
def _pack_ffn_shard_kernel(
    VALS,
    SROWS,
    IDS,
    WEIGHTS,
    OUT,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Pack row-local MXFP8 values, UE8M0 row scales, and route IDs/weights into one gather row."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT + row * TOTAL_I32
    val_row = VALS + row * V_I32
    for off in tl.static_range(0, V_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < V_I32
        tl.store(out_row + idx, tl.load(val_row + idx, mask=mask), mask=mask)
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    tl.store(out_row + V_I32 + s_idx, tl.load(SROWS + row * S_I32 + s_idx, mask=s_mask), mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(out_row + V_I32 + S_I32 + k_idx, tl.load(IDS + row * K + k_idx, mask=k_mask), mask=k_mask)
    tl.store(out_row + V_I32 + S_I32 + K + k_idx, tl.load(WEIGHTS + row * K + k_idx, mask=k_mask), mask=k_mask)


@triton.jit
def _unpack_ffn_gathered_kernel(
    PACKED,
    VALS,
    SROWS,
    SMMA,
    IDS,
    WEIGHTS,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Unpack gathered FFN rows into MXFP8 values, row scales, MMA-swizzled scales, and route tensors."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    val_row = VALS + row * V_I32
    for off in tl.static_range(0, V_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < V_I32
        tl.store(val_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    s_val = tl.load(in_row + V_I32 + s_idx, mask=s_mask)
    tl.store(SROWS + row * S_I32 + s_idx, s_val, mask=s_mask)
    m_tile = row >> 7
    rem = row & 127
    r_outer = rem >> 5
    r_inner = rem & 31
    smma_off = ((m_tile * S_I32 + s_idx.to(tl.int64)) * 32 + r_inner) * 4 + r_outer
    tl.store(SMMA + smma_off, s_val, mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(IDS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + k_idx, mask=k_mask), mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + K + k_idx, mask=k_mask), mask=k_mask)


@triton.jit
def _unpack_ffn_meta_only_kernel(
    PACKED,
    SROWS,
    SMMA,
    IDS,
    WEIGHTS,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Unpack only scales (row + MMA-swizzled) and route tensors, skipping the FP8 payload copy."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED + row * TOTAL_I32
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    s_val = tl.load(in_row + V_I32 + s_idx, mask=s_mask)
    tl.store(SROWS + row * S_I32 + s_idx, s_val, mask=s_mask)
    m_tile = row >> 7
    rem = row & 127
    r_outer = rem >> 5
    r_inner = rem & 31
    smma_off = ((m_tile * S_I32 + s_idx.to(tl.int64)) * 32 + r_inner) * 4 + r_outer
    tl.store(SMMA + smma_off, s_val, mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(IDS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + k_idx, mask=k_mask), mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, tl.load(in_row + V_I32 + S_I32 + K + k_idx, mask=k_mask), mask=k_mask)


@triton.jit
def _pad_asym_rs_input_kernel(
    SRC,
    DST,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    P_ST: tl.constexpr,
    COLS_I32: tl.constexpr,
):
    """Pack [R0+R1+R2, COLS] into [3*P_ST, COLS] for asymmetric ReduceScatter."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.where(row < R0, 0, tl.where(row < R0 + R1, 1, 2))
    lrow = tl.where(rank == 0, row, tl.where(rank == 1, row - R0, row - (R0 + R1)))
    dst_row = rank.to(tl.int64) * P_ST + lrow
    src_base = row * COLS_I32
    dst_base = dst_row * COLS_I32
    for off in tl.static_range(0, COLS_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < COLS_I32
        v = tl.load(SRC + src_base + idx, mask=mask)
        tl.store(DST + dst_base + idx, v, mask=mask)


@triton.jit
def _unpad_asym_gather_output_kernel(
    SRC,
    DST,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    P_ST: tl.constexpr,
    COLS_I32: tl.constexpr,
):
    """Unpack [3*P_ST, COLS] gathered shards into contiguous [R0+R1+R2, COLS]."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.where(row < R0, 0, tl.where(row < R0 + R1, 1, 2))
    lrow = tl.where(rank == 0, row, tl.where(rank == 1, row - R0, row - (R0 + R1)))
    src_row = rank.to(tl.int64) * P_ST + lrow
    src_base = src_row * COLS_I32
    dst_base = row * COLS_I32
    for off in tl.static_range(0, COLS_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < COLS_I32
        v = tl.load(SRC + src_base + idx, mask=mask)
        tl.store(DST + dst_base + idx, v, mask=mask)


@triton.jit
def _unpad_asym_views3_kernel(
    V0,
    V1,
    V2,
    DST,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    COLS_I32: tl.constexpr,
):
    """Unpack 3 DMA scratch views directly into contiguous [R0+R1+R2, COLS]."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.where(row < R0, 0, tl.where(row < R0 + R1, 1, 2))
    lrow = tl.where(rank == 0, row, tl.where(rank == 1, row - R0, row - (R0 + R1)))
    src_base = lrow * COLS_I32
    dst_base = row * COLS_I32
    for off in tl.static_range(0, COLS_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < COLS_I32
        if rank == 0:
            v = tl.load(V0 + src_base + idx, mask=mask)
        elif rank == 1:
            v = tl.load(V1 + src_base + idx, mask=mask)
        else:
            v = tl.load(V2 + src_base + idx, mask=mask)
        tl.store(DST + dst_base + idx, v, mask=mask)


def _pad_asym_shard_input(src: torch.Tensor, padded_shard: int) -> torch.Tensor:
    if src.shape[0] == padded_shard:
        return src
    out = torch.empty((padded_shard, *src.shape[1:]), dtype=src.dtype, device=src.device)
    out[: src.shape[0]].copy_(src)
    return out


def _pad_asym_rs_input(src: torch.Tensor, rank_splits: tuple[int, ...], padded_shard: int) -> torch.Tensor:
    world = len(rank_splits)
    cols = src.shape[1]
    out = torch.empty((world * padded_shard, cols), dtype=src.dtype, device=src.device)
    row_bytes = cols * src.element_size()
    if src.is_cuda and world == 3 and src.is_contiguous() and row_bytes % 4 == 0:
        torch.library.wrap_triton(_pad_asym_rs_input_kernel)[(sum(rank_splits),)](
            src.view(torch.uint8).view(torch.int32),
            out.view(torch.uint8).view(torch.int32),
            R0=rank_splits[0],
            R1=rank_splits[1],
            R2=rank_splits[2],
            P_ST=padded_shard,
            COLS_I32=row_bytes // 4,
            num_warps=4,
        )
        return out
    cur = 0
    for r, sp in enumerate(rank_splits):
        out[r * padded_shard : r * padded_shard + sp].copy_(src[cur : cur + sp])
        cur += sp
    return out


def _unpad_asym_gather_output(
    gathered: torch.Tensor, rank_splits: tuple[int, ...], padded_shard: int
) -> torch.Tensor:
    world = len(rank_splits)
    cols = gathered.shape[1]
    total = sum(rank_splits)
    out = torch.empty((total, cols), dtype=gathered.dtype, device=gathered.device)
    row_bytes = cols * gathered.element_size()
    if gathered.is_cuda and world == 3 and gathered.is_contiguous() and row_bytes % 4 == 0:
        torch.library.wrap_triton(_unpad_asym_gather_output_kernel)[(total,)](
            gathered.view(torch.uint8).view(torch.int32),
            out.view(torch.uint8).view(torch.int32),
            R0=rank_splits[0],
            R1=rank_splits[1],
            R2=rank_splits[2],
            P_ST=padded_shard,
            COLS_I32=row_bytes // 4,
            num_warps=4,
        )
        return out
    cur = 0
    for r, sp in enumerate(rank_splits):
        out[cur : cur + sp].copy_(gathered[r * padded_shard : r * padded_shard + sp])
        cur += sp
    return out


def _unpad_asym_views3(
    rank_views: tuple[torch.Tensor, ...], dst: torch.Tensor, rank_splits: tuple[int, ...]
) -> torch.Tensor:
    world = len(rank_views)
    cols = dst.shape[1]
    total = sum(rank_splits)
    row_bytes = cols * dst.element_size()
    if (
        dst.is_cuda
        and world == 3
        and dst.is_contiguous()
        and row_bytes % 4 == 0
        and all(v.is_contiguous() for v in rank_views)
    ):
        _unpad_asym_views3_kernel[(total,)](
            rank_views[0].view(torch.uint8).view(torch.int32),
            rank_views[1].view(torch.uint8).view(torch.int32),
            rank_views[2].view(torch.uint8).view(torch.int32),
            dst.view(torch.uint8).view(torch.int32),
            R0=rank_splits[0],
            R1=rank_splits[1],
            R2=rank_splits[2],
            COLS_I32=row_bytes // 4,
            num_warps=4,
        )
        return dst
    cur = 0
    for view, sp in zip(rank_views, rank_splits, strict=True):
        dst[cur : cur + sp].copy_(view[:sp])
        cur += sp
    return dst


class _AsymGatherShards:
    """Transparent wrapper adapting equal-shard PreparedGatherShards to asymmetric rank_splits."""

    def __init__(self, inner, *, rank_splits: tuple[int, ...], padded_shard: int):
        self._inner = inner
        self.rank_splits = tuple(int(x) for x in rank_splits)
        self.padded_shard = int(padded_shard)

    @property
    def plan(self):
        return self._inner.plan

    @property
    def single(self):
        return getattr(self._inner, "single", False)

    @property
    def dma(self):
        return getattr(self._inner, "dma", False)

    @property
    def rank_major_out(self):
        return getattr(self._inner, "rank_major_out", False)

    @property
    def runtime(self):
        return getattr(self._inner, "runtime", None)

    def functional(self, *, session):
        self._inner.functional(session=session)
        return self

    def __call__(self, source, *, dependencies=()):
        padded = _pad_asym_shard_input(source, self.padded_shard)
        gathered = self._inner(padded, dependencies=dependencies) if dependencies else self._inner(padded)
        return _unpad_asym_gather_output(gathered, self.rank_splits, self.padded_shard)


class _AsymConcurrentGatherShards:
    """Transparent wrapper adapting ConcurrentGatherShards to asymmetric rank_splits."""

    def __init__(self, inner, *, rank_splits: tuple[int, ...], padded_shard: int):
        self._inner = inner
        self.rank_splits = tuple(int(x) for x in rank_splits)
        self.padded_shard = int(padded_shard)

    @property
    def stream_handle(self):
        return self._inner.stream_handle

    def functional(self, *, session):
        self._inner.functional(session=session)
        return self

    def start(self, source, *, output=None, dependencies=(), copy_input: bool = True, anchors=()):
        padded = _pad_asym_shard_input(source, self.padded_shard)
        return _start_concurrent(
            self._inner,
            padded,
            output=output,
            dependencies=dependencies,
            copy_input=copy_input,
            anchors=anchors,
        )

    def finish(self, pending, dependency):
        gathered = self._inner.finish(pending, dependency)
        return _unpad_asym_gather_output(gathered, self.rank_splits, self.padded_shard)


class _AsymConcurrentReduceScatter:
    """Transparent wrapper adapting ConcurrentReduceScatter to asymmetric rank_splits."""

    def __init__(self, inner, *, rank_splits: tuple[int, ...], local_shard: int, padded_shard: int):
        self._inner = inner
        self.rank_splits = tuple(int(x) for x in rank_splits)
        self.local_shard = int(local_shard)
        self.padded_shard = int(padded_shard)

    @property
    def reduce(self):
        return self._inner.reduce

    @property
    def stream_handle(self):
        return self._inner.stream_handle

    def functional(self, *, session):
        self._inner.functional(session=session)
        return self

    def start(self, source, *, output=None, dependencies=(), copy_input: bool = True):
        padded = _pad_asym_rs_input(source, self.rank_splits, self.padded_shard)
        return _start_concurrent(self._inner, padded, output=output, dependencies=dependencies, copy_input=copy_input)

    def finish(self, pending, dependency):
        out_padded = self._inner.finish(pending, dependency)
        if self.local_shard == self.padded_shard:
            return out_padded
        return out_padded[: self.local_shard].contiguous()


for _asym_cr_cls in (_AsymConcurrentGatherShards, _AsymConcurrentReduceScatter):
    _class_start_nocopy_arg(_asym_cr_cls)
    _class_start_supports_anchors(_asym_cr_cls)


@triton.jit
def _unpack_ffn_meta_only_views3_kernel(
    V0,
    V1,
    V2,
    VALS,
    SROWS,
    SMMA,
    IDS,
    WEIGHTS,
    S_TOK: tl.constexpr,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
    BLOCK_I32: tl.constexpr = 512,
):
    """Unpack FFN MXFP8 values, row/MMA scales, and routes directly from 3 DMA scratch views."""
    row = tl.program_id(0).to(tl.int64)
    rank = row // S_TOK
    lrow = row - rank * S_TOK
    src_off = lrow * TOTAL_I32
    val_row = VALS + row * V_I32
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    if rank == 0:
        for off in tl.static_range(0, V_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            if V_I32 % BLOCK_I32 == 0:
                tl.store(val_row + idx, tl.load(V0 + src_off + idx))
            else:
                mask = idx < V_I32
                tl.store(val_row + idx, tl.load(V0 + src_off + idx, mask=mask), mask=mask)
        s_val = tl.load(V0 + src_off + V_I32 + s_idx, mask=s_mask)
        id_val = tl.load(V0 + src_off + V_I32 + S_I32 + k_idx, mask=k_mask)
        wt_val = tl.load(V0 + src_off + V_I32 + S_I32 + K + k_idx, mask=k_mask)
    elif rank == 1:
        for off in tl.static_range(0, V_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            if V_I32 % BLOCK_I32 == 0:
                tl.store(val_row + idx, tl.load(V1 + src_off + idx))
            else:
                mask = idx < V_I32
                tl.store(val_row + idx, tl.load(V1 + src_off + idx, mask=mask), mask=mask)
        s_val = tl.load(V1 + src_off + V_I32 + s_idx, mask=s_mask)
        id_val = tl.load(V1 + src_off + V_I32 + S_I32 + k_idx, mask=k_mask)
        wt_val = tl.load(V1 + src_off + V_I32 + S_I32 + K + k_idx, mask=k_mask)
    else:
        for off in tl.static_range(0, V_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            if V_I32 % BLOCK_I32 == 0:
                tl.store(val_row + idx, tl.load(V2 + src_off + idx))
            else:
                mask = idx < V_I32
                tl.store(val_row + idx, tl.load(V2 + src_off + idx, mask=mask), mask=mask)
        s_val = tl.load(V2 + src_off + V_I32 + s_idx, mask=s_mask)
        id_val = tl.load(V2 + src_off + V_I32 + S_I32 + k_idx, mask=k_mask)
        wt_val = tl.load(V2 + src_off + V_I32 + S_I32 + K + k_idx, mask=k_mask)
    tl.store(SROWS + row * S_I32 + s_idx, s_val, mask=s_mask)
    m_tile = row >> 7
    rem = row & 127
    r_outer = rem >> 5
    r_inner = rem & 31
    smma_off = ((m_tile * S_I32 + s_idx.to(tl.int64)) * 32 + r_inner) * 4 + r_outer
    tl.store(SMMA + smma_off, s_val, mask=s_mask)
    tl.store(IDS + row * K + k_idx, id_val, mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, wt_val, mask=k_mask)


@triton.jit
def _unpack_ffn_meta_only_views3_asym_kernel(
    V0,
    V1,
    V2,
    VALS,
    SROWS,
    SMMA,
    IDS,
    WEIGHTS,
    R0: tl.constexpr,
    R1: tl.constexpr,
    R2: tl.constexpr,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    S_POW2: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Asymmetric TP3 unpack of FFN MXFP8 values, scales, and routes from 3 DMA scratch views."""
    row = tl.program_id(0).to(tl.int64)
    rank = tl.where(row < R0, 0, tl.where(row < R0 + R1, 1, 2))
    lrow = tl.where(rank == 0, row, tl.where(rank == 1, row - R0, row - (R0 + R1)))
    src_off = lrow * TOTAL_I32
    val_row = VALS + row * V_I32
    for off in tl.static_range(0, V_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < V_I32
        if rank == 0:
            v = tl.load(V0 + src_off + idx, mask=mask)
        elif rank == 1:
            v = tl.load(V1 + src_off + idx, mask=mask)
        else:
            v = tl.load(V2 + src_off + idx, mask=mask)
        tl.store(val_row + idx, v, mask=mask)
    s_idx = tl.arange(0, S_POW2)
    s_mask = s_idx < S_I32
    if rank == 0:
        s_val = tl.load(V0 + src_off + V_I32 + s_idx, mask=s_mask)
    elif rank == 1:
        s_val = tl.load(V1 + src_off + V_I32 + s_idx, mask=s_mask)
    else:
        s_val = tl.load(V2 + src_off + V_I32 + s_idx, mask=s_mask)
    tl.store(SROWS + row * S_I32 + s_idx, s_val, mask=s_mask)
    m_tile = row >> 7
    rem = row & 127
    r_outer = rem >> 5
    r_inner = rem & 31
    smma_off = ((m_tile * S_I32 + s_idx.to(tl.int64)) * 32 + r_inner) * 4 + r_outer
    tl.store(SMMA + smma_off, s_val, mask=s_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    if rank == 0:
        id_val = tl.load(V0 + src_off + V_I32 + S_I32 + k_idx, mask=k_mask)
        wt_val = tl.load(V0 + src_off + V_I32 + S_I32 + K + k_idx, mask=k_mask)
    elif rank == 1:
        id_val = tl.load(V1 + src_off + V_I32 + S_I32 + k_idx, mask=k_mask)
        wt_val = tl.load(V1 + src_off + V_I32 + S_I32 + K + k_idx, mask=k_mask)
    else:
        id_val = tl.load(V2 + src_off + V_I32 + S_I32 + k_idx, mask=k_mask)
        wt_val = tl.load(V2 + src_off + V_I32 + S_I32 + K + k_idx, mask=k_mask)
    tl.store(IDS + row * K + k_idx, id_val, mask=k_mask)
    tl.store(WEIGHTS + row * K + k_idx, wt_val, mask=k_mask)


def _unpack_ffn_meta_only_views3(
    rank_views: tuple[torch.Tensor, ...],
    full_vals: torch.Tensor,
    full_srows: torch.Tensor,
    full_smma: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    hidden: int,
    top_k: int,
    rank_splits: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack 3 rank DMA scratch views directly into FFN MXFP8 values, row/MMA scales, and routes."""
    if len(rank_views) != 3:
        raise ValueError(f"_unpack_ffn_meta_only_views3 requires 3 rank views, got {len(rank_views)}")
    splits = tuple(int(v.shape[0]) for v in rank_views) if rank_splits is None else tuple(int(s) for s in rank_splits)
    rows = sum(splits)
    if rows % 128 != 0:
        raise ValueError(f"_unpack_ffn_meta_only_views3 requires sum(rank_splits) divisible by 128, got {rows}")
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if full_vals.is_cuda:
        if splits[0] == splits[1] == splits[2]:
            _unpack_ffn_meta_only_views3_kernel[(rows,)](
                rank_views[0].view(torch.int32),
                rank_views[1].view(torch.int32),
                rank_views[2].view(torch.int32),
                full_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
                full_srows.view(rows, hidden // 32).view(torch.int32),
                full_smma.view(-1).view(torch.int32),
                route_ids,
                route_weights.view(torch.int32),
                S_TOK=splits[0],
                V_I32=v_i32,
                S_I32=s_i32,
                K=top_k,
                TOTAL_I32=total_i32,
                S_POW2=triton.next_power_of_2(s_i32),
                K_POW2=triton.next_power_of_2(top_k),
                num_warps=4,
            )
        else:
            _unpack_ffn_meta_only_views3_asym_kernel[(rows,)](
                rank_views[0].view(torch.int32),
                rank_views[1].view(torch.int32),
                rank_views[2].view(torch.int32),
                full_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
                full_srows.view(rows, hidden // 32).view(torch.int32),
                full_smma.view(-1).view(torch.int32),
                route_ids,
                route_weights.view(torch.int32),
                R0=splits[0],
                R1=splits[1],
                R2=splits[2],
                V_I32=v_i32,
                S_I32=s_i32,
                K=top_k,
                TOTAL_I32=total_i32,
                S_POW2=triton.next_power_of_2(s_i32),
                K_POW2=triton.next_power_of_2(top_k),
                num_warps=4,
            )
        return full_vals, full_srows, full_smma, route_ids, route_weights
    vals_bf16_cols = hidden // 2
    scale_bf16_cols = hidden // 64
    srows_chunks = []
    cur = 0
    for view, sp in zip(rank_views, splits, strict=True):
        r0, r1 = cur, cur + sp
        v_live = view[:sp]
        full_vals[r0:r1].copy_(v_live[:, :vals_bf16_cols].contiguous().view(torch.uint8).view(torch.float8_e4m3fn))
        sr_2d = v_live[:, vals_bf16_cols : vals_bf16_cols + scale_bf16_cols].contiguous().view(torch.uint8)
        full_srows[0, r0:r1].copy_(sr_2d)
        srows_chunks.append(sr_2d)
        rw = v_live[:, vals_bf16_cols + scale_bf16_cols :].contiguous().view(torch.int32)
        route_ids[r0:r1].copy_(rw[:, :top_k])
        route_weights[r0:r1].copy_(rw[:, top_k:].contiguous().view(torch.float32))
        cur = r1
    full_smma.copy_(pack_mxfp8_scale_mma(torch.cat(srows_chunks, dim=0), hidden))
    return full_vals, full_srows, full_smma, route_ids, route_weights


@triton.jit
def _quantize_pack_ffn_shard_kernel(
    SRC,
    IDS,
    WEIGHTS,
    OUT_FP8,
    OUT_U8,
    OUT_I32,
    SRC_ROW_STRIDE: tl.constexpr,
    HIDDEN: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    V_I32: tl.constexpr,
    S_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    TOTAL_BYTES: tl.constexpr,
    K_POW2: tl.constexpr,
    GROUPS_BLOCK: tl.constexpr,
):
    """Single-pass BF16 -> MXFP8 E4M3 + UE8M0 quantization packed with route IDs & weights."""
    row = tl.program_id(0).to(tl.int64)
    src_row = SRC + row * SRC_ROW_STRIDE
    out_fp8_row = OUT_FP8 + row * TOTAL_BYTES
    out_u8_row = OUT_U8 + row * TOTAL_BYTES
    out_i32_row = OUT_I32 + row * TOTAL_I32
    e = tl.arange(0, 32)
    inv_e4m3_max = 1.0 / 448.0
    for g_off in tl.static_range(0, NUM_GROUPS, GROUPS_BLOCK):
        g = g_off + tl.arange(0, GROUPS_BLOCK)
        g_mask = g < NUM_GROUPS
        cols = g[:, None] * 32 + e[None, :]
        x = tl.load(src_row + cols, mask=g_mask[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = (amax * inv_e4m3_max).to(tl.float32)
        bits = scale.to(tl.uint32, bitcast=True)
        mant = bits & 0x007FFFFF
        rounded = tl.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits)
        sb = tl.where(amax == 0.0, 127, (rounded >> 23) & 0xFF).to(tl.uint32)
        inv_bits = tl.where(
            sb == 0,
            0,
            tl.where(
                sb == 254,
                0x00400000,
                tl.where(sb == 255, 0x00200000, (254 - sb) << 23),
            ),
        ).to(tl.uint32)
        inv_scale = inv_bits.to(tl.float32, bitcast=True)
        q = (x * inv_scale[:, None]).to(tl.float8e4nv)
        tl.store(out_fp8_row + cols, q, mask=g_mask[:, None])
        tl.store(out_u8_row + HIDDEN + g, sb.to(tl.uint8), mask=g_mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(out_i32_row + V_I32 + S_I32 + k_idx, tl.load(IDS + row * K + k_idx, mask=k_mask), mask=k_mask)
    tl.store(out_i32_row + V_I32 + S_I32 + K + k_idx, tl.load(WEIGHTS + row * K + k_idx, mask=k_mask), mask=k_mask)


@torch.library.custom_op("flare::ds41_quantize_pack_ffn_shard", mutates_args=("out",))
def _quantize_pack_ffn_shard_op(
    normalized: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    rows, hidden = normalized.shape
    if rows == 0:
        return
    top_k = route_ids.shape[1]
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    total_bytes = total_i32 * 4
    src = normalized if normalized.stride(1) == 1 else normalized.contiguous()
    ids = route_ids.contiguous()
    weights = route_weights.contiguous().view(torch.int32)
    out_u8 = out.view(torch.uint8).view(-1)
    _quantize_pack_ffn_shard_kernel[(rows,)](
        src,
        ids,
        weights,
        out_u8.view(torch.float8_e4m3fn),
        out_u8,
        out.view(torch.int32).view(-1),
        SRC_ROW_STRIDE=src.stride(0),
        HIDDEN=hidden,
        NUM_GROUPS=hidden // 32,
        V_I32=v_i32,
        S_I32=s_i32,
        K=top_k,
        TOTAL_I32=total_i32,
        TOTAL_BYTES=total_bytes,
        K_POW2=triton.next_power_of_2(top_k),
        GROUPS_BLOCK=32,
        num_warps=4,
    )


@_quantize_pack_ffn_shard_op.register_fake
def _quantize_pack_ffn_shard_op_fake(
    normalized: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    out: torch.Tensor,
) -> None:
    pass


@triton.jit
def _split_reduce_scatter_halves_kernel(
    SRC,
    OUT0,
    OUT1,
    S_HALF: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_I32: tl.constexpr,
):
    """Single-pass split of [world, 2, s_half, hidden] into two contiguous [world*s_half, hidden] buffers."""
    dst_row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    r = dst_row // S_HALF
    i = dst_row % S_HALF
    cols = col_blk * BLOCK_I32 + tl.arange(0, BLOCK_I32)
    mask = cols < ROW_I32
    src_row0 = (r * 2) * S_HALF + i
    src_row1 = src_row0 + S_HALF
    dst_off = dst_row * ROW_I32 + cols
    tl.store(OUT0 + dst_off, tl.load(SRC + src_row0 * ROW_I32 + cols, mask=mask), mask=mask)
    tl.store(OUT1 + dst_off, tl.load(SRC + src_row1 * ROW_I32 + cols, mask=mask), mask=mask)


@torch.library.custom_op("flare::split_reduce_scatter_halves", mutates_args=("out0", "out1"))
def _split_reduce_scatter_halves_op(
    src: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    world_size: int,
    s_half: int,
) -> None:
    """Opaque custom op splitting ReduceScatter input into two paced halves."""
    hidden = src.shape[-1]
    row_bytes = hidden * src.element_size()
    if (
        src.is_cuda
        and src.is_contiguous()
        and out0.is_contiguous()
        and out1.is_contiguous()
        and row_bytes % 4 == 0
    ):
        row_i32 = row_bytes // 4
        block_i32 = 512
        grid = (world_size * s_half, triton.cdiv(row_i32, block_i32))
        _split_reduce_scatter_halves_kernel[grid](
            src.view(torch.uint8).view(torch.int32),
            out0.view(torch.uint8).view(torch.int32),
            out1.view(torch.uint8).view(torch.int32),
            S_HALF=int(s_half),
            ROW_I32=int(row_i32),
            BLOCK_I32=block_i32,
            num_warps=4,
        )
        return
    pb_view = src.view(world_size, 2, s_half, hidden)
    out0.copy_(pb_view[:, 0].reshape(world_size * s_half, hidden))
    out1.copy_(pb_view[:, 1].reshape(world_size * s_half, hidden))


@_split_reduce_scatter_halves_op.register_fake
def _split_reduce_scatter_halves_op_fake(src, out0, out1, world_size, s_half):
    pass


def _split_reduce_scatter_halves(
    partial_b: torch.Tensor,
    world_size: int,
    s_half: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    half_rows = world_size * s_half
    hidden = partial_b.shape[-1]
    out0 = torch.empty((half_rows, hidden), dtype=partial_b.dtype, device=partial_b.device)
    out1 = torch.empty((half_rows, hidden), dtype=partial_b.dtype, device=partial_b.device)
    _split_reduce_scatter_halves_op(partial_b, out0, out1, int(world_size), int(s_half))
    return out0, out1


def _pack_ffn_shard(
    local_vals: torch.Tensor,
    local_srows: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> torch.Tensor:
    """Pack [rows, hidden] FP8 values, [1, rows, hidden // 32] UE8M0 scales, and routes into BF16 rows."""
    rows, hidden = local_vals.shape
    top_k = route_ids.shape[1]
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if not local_vals.is_cuda:
        return torch.cat(
            (
                local_vals.view(torch.uint8).view(rows, hidden).view(torch.bfloat16),
                local_srows.view(rows, hidden // 32).view(torch.bfloat16),
                route_ids.contiguous().view(torch.bfloat16),
                route_weights.contiguous().view(torch.bfloat16),
            ),
            dim=1,
        )
    out = torch.empty((rows, total_i32 * 2), dtype=torch.bfloat16, device=local_vals.device)
    torch.library.wrap_triton(_pack_ffn_shard_kernel)[(rows,)](
        local_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
        local_srows.view(rows, hidden // 32).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        out.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return out


def _quantize_pack_ffn_shard(
    normalized: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> torch.Tensor:
    """Single-pass quantize [rows, hidden] BF16 to MXFP8 E4M3 + UE8M0 and pack with routes."""
    if normalized.is_cuda:
        rows, hidden = normalized.shape
        top_k = route_ids.shape[1]
        total_i32 = hidden // 4 + hidden // 128 + 2 * top_k
        out = torch.empty((rows, total_i32 * 2), dtype=torch.bfloat16, device=normalized.device)
        _quantize_pack_ffn_shard_op(normalized, route_ids, route_weights, out)
        return out
    rows, hidden = normalized.shape
    x = normalized.float().view(rows, hidden // 32, 32)
    amax = x.abs().amax(dim=-1)
    scale = (amax * (1.0 / 448.0)).to(torch.float32)
    bits = scale.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    mant = bits & 0x007FFFFF
    rounded = torch.where(mant != 0, (bits + 0x00800000) & 0x7F800000, bits)
    sb = torch.where(amax == 0.0, torch.full_like(rounded, 127), (rounded >> 23) & 0xFF)
    inv_bits = torch.where(
        sb == 0,
        torch.zeros_like(sb),
        torch.where(
            sb == 254,
            torch.full_like(sb, 0x00400000),
            torch.where(
                sb == 255,
                torch.full_like(sb, 0x00200000),
                (254 - sb) << 23,
            ),
        ),
    ).to(torch.int32)
    inv_scale = inv_bits.view(torch.float32)
    q = (x * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(rows, hidden)
    srows = sb.to(torch.uint8).view(1, rows, hidden // 32)
    return _pack_ffn_shard(q, srows, route_ids, route_weights)


def _unpack_ffn_gathered(packed_full: torch.Tensor, *, hidden: int, top_k: int):
    """Unpack gathered [rows, (hidden + hidden//32 + 8*top_k)//2] BF16 rows into FFN operands."""
    rows = packed_full.shape[0]
    if rows % 128 != 0:
        raise ValueError(f"_unpack_ffn_gathered requires rows divisible by 128, got {rows}")
    dev = packed_full.device
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    if not packed_full.is_cuda:
        vals_bf16_cols = hidden // 2
        scale_bf16_cols = hidden // 64
        full_vals = packed_full[:, :vals_bf16_cols].contiguous().view(torch.uint8).view(torch.float8_e4m3fn)
        full_srows_2d = (
            packed_full[:, vals_bf16_cols : vals_bf16_cols + scale_bf16_cols].contiguous().view(torch.uint8)
        )
        full_srows = full_srows_2d.view(1, rows, hidden // 32)
        full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
        route_words = packed_full[:, vals_bf16_cols + scale_bf16_cols :].contiguous().view(torch.int32)
        route_ids = route_words[:, :top_k].contiguous()
        route_weights = route_words[:, top_k:].contiguous().view(torch.float32)
        return full_vals, full_srows, full_smma, route_ids, route_weights
    full_vals = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=dev)
    full_srows = torch.empty((1, rows, hidden // 32), dtype=torch.uint8, device=dev)
    full_smma = torch.empty((1, rows // 128, s_i32, 32, 4, 4), dtype=torch.uint8, device=dev)
    route_ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    route_weights = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    torch.library.wrap_triton(_unpack_ffn_gathered_kernel)[(rows,)](
        packed_full.view(torch.int32),
        full_vals.view(torch.uint8).view(rows, hidden).view(torch.int32),
        full_srows.view(rows, hidden // 32).view(torch.int32),
        full_smma.view(-1).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return full_vals, full_srows, full_smma, route_ids, route_weights


def _unpack_ffn_meta_only(packed_full: torch.Tensor, *, hidden: int, top_k: int):
    """Unpack gathered FFN scales + routes while returning a zero-copy strided FP8 view of A."""
    rows = packed_full.shape[0]
    if rows % 128 != 0:
        raise ValueError(f"_unpack_ffn_meta_only requires rows divisible by 128, got {rows}")
    if not packed_full.is_contiguous():
        raise ValueError("_unpack_ffn_meta_only requires contiguous packed_full rows")
    dev = packed_full.device
    v_i32 = hidden // 4
    s_i32 = hidden // 128
    total_i32 = v_i32 + s_i32 + 2 * top_k
    total_bytes = total_i32 * 4
    if total_bytes % 16 != 0:
        raise ValueError(f"_unpack_ffn_meta_only requires 16B-aligned row stride, got {total_bytes}")
    full_vals = packed_full.view(torch.uint8)[:, :hidden].view(torch.float8_e4m3fn)
    if not packed_full.is_cuda:
        vals_bf16_cols = hidden // 2
        scale_bf16_cols = hidden // 64
        full_srows_2d = (
            packed_full[:, vals_bf16_cols : vals_bf16_cols + scale_bf16_cols].contiguous().view(torch.uint8)
        )
        full_srows = full_srows_2d.view(1, rows, hidden // 32)
        full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
        route_words = packed_full[:, vals_bf16_cols + scale_bf16_cols :].contiguous().view(torch.int32)
        route_ids = route_words[:, :top_k].contiguous()
        route_weights = route_words[:, top_k:].contiguous().view(torch.float32)
        return full_vals, full_srows, full_smma, route_ids, route_weights
    full_srows = torch.empty((1, rows, hidden // 32), dtype=torch.uint8, device=dev)
    full_smma = torch.empty((1, rows // 128, s_i32, 32, 4, 4), dtype=torch.uint8, device=dev)
    route_ids = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    route_weights = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    torch.library.wrap_triton(_unpack_ffn_meta_only_kernel)[(rows,)](
        packed_full.view(torch.int32),
        full_srows.view(rows, hidden // 32).view(torch.int32),
        full_smma.view(-1).view(torch.int32),
        route_ids,
        route_weights.view(torch.int32),
        v_i32,
        s_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(s_i32),
        triton.next_power_of_2(top_k),
        num_warps=2,
    )
    return full_vals, full_srows, full_smma, route_ids, route_weights


# ---------------------------------------------------------------------------
# mHC initial mix, fused final collapse + RMSNorm, fused verify commit
# ---------------------------------------------------------------------------


def initial_mix(rows, device, *, functional=False):
    """mHC pre-mix of the first layer: [rows, 4] float32 with column 0 one and the rest zero."""
    if not functional:
        mix = torch.zeros((rows, 4), dtype=torch.float32, device=device)
        mix[:, 0].fill_(1)
        return mix
    return (torch.arange(4, device=device) == 0).to(torch.float32).expand(rows, 4).contiguous()


@triton.jit
def _collapse_rms_norm_kernel(
    Res,
    Mix,
    Samples,
    W,
    Out,
    CollapsedOut,
    RES_ROW_STRIDE,
    RES_STREAM_STRIDE,
    MIX_STRIDE,
    OUT_STRIDE,
    COLLAPSED_STRIDE,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    INDEXED: tl.constexpr,
    SAVE_COLLAPSED: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    src_row = tl.load(Samples + pid).to(tl.int64) if INDEXED else pid
    mix_base = Mix + src_row * MIX_STRIDE
    m0 = tl.load(mix_base + 0)
    m1 = tl.load(mix_base + 1)
    m2 = tl.load(mix_base + 2)
    m3 = tl.load(mix_base + 3)
    res_base = Res + src_row * RES_ROW_STRIDE
    sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in tl.static_range(0, WIDTH, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < WIDTH
        r0 = tl.load(res_base + 0 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(res_base + 1 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(res_base + 2 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(res_base + 3 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        a0 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r0, m0], dtype=tl.float32, is_pure=True, pack=1)
        a1 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r1, m1], dtype=tl.float32, is_pure=True, pack=1)
        a2 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r2, m2], dtype=tl.float32, is_pure=True, pack=1)
        a3 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r3, m3], dtype=tl.float32, is_pure=True, pack=1)
        s01 = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a0, a1], dtype=tl.float32, is_pure=True, pack=1)
        s012 = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [s01, a2], dtype=tl.float32, is_pure=True, pack=1)
        c_bf = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [s012, a3], dtype=tl.float32, is_pure=True, pack=1).to(tl.bfloat16)
        if SAVE_COLLAPSED:
            tl.store(CollapsedOut + pid * COLLAPSED_STRIDE + cols, c_bf, mask=mask)
        c = c_bf.to(tl.float32)
        sq += c * c
    inv = tl.extra.cuda.libdevice.rsqrt(tl.sum(sq, 0) / WIDTH + EPS)
    out_base = Out + pid * OUT_STRIDE
    for start in tl.static_range(0, WIDTH, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < WIDTH
        r0 = tl.load(res_base + 0 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        r1 = tl.load(res_base + 1 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        r2 = tl.load(res_base + 2 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        r3 = tl.load(res_base + 3 * RES_STREAM_STRIDE + cols, mask=mask, other=0.0).to(tl.float32)
        a0 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r0, m0], dtype=tl.float32, is_pure=True, pack=1)
        a1 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r1, m1], dtype=tl.float32, is_pure=True, pack=1)
        a2 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r2, m2], dtype=tl.float32, is_pure=True, pack=1)
        a3 = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [r3, m3], dtype=tl.float32, is_pure=True, pack=1)
        s01 = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a0, a1], dtype=tl.float32, is_pure=True, pack=1)
        s012 = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [s01, a2], dtype=tl.float32, is_pure=True, pack=1)
        c = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [s012, a3], dtype=tl.float32, is_pure=True, pack=1).to(tl.bfloat16).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_base + cols, (c * inv * w).to(Out.dtype.element_ty), mask=mask)


def _collapse_and_normalize(residual, pre_mix, weight, eps, *, samples=None, return_collapsed=False):
    width = residual.shape[-1]
    rows = residual.shape[0] if samples is None else samples.numel()
    if (
        residual.is_cuda
        and residual.ndim == 3
        and residual.shape[1] == 4
        and residual.stride(2) == 1
        and pre_mix.stride(1) == 1
        and weight.is_contiguous()
    ):
        out = torch.empty((rows, width), dtype=torch.bfloat16, device=residual.device)
        collapsed = (
            torch.empty((rows, width), dtype=torch.bfloat16, device=residual.device)
            if return_collapsed
            else torch.empty((1, 1), dtype=torch.bfloat16, device=residual.device)
        )
        if rows > 0:
            block = min(1024, triton.next_power_of_2(width))
            idx = residual if samples is None else samples
            torch.library.wrap_triton(_collapse_rms_norm_kernel)[(rows,)](
                residual,
                pre_mix,
                idx,
                weight,
                out,
                collapsed,
                residual.stride(0),
                residual.stride(1),
                pre_mix.stride(0),
                out.stride(0),
                collapsed.stride(0),
                WIDTH=width,
                BLOCK=block,
                EPS=float(eps),
                INDEXED=samples is not None,
                SAVE_COLLAPSED=return_collapsed,
                num_warps=4,
            )
        return (out, collapsed) if return_collapsed else out
    head_residual = residual if samples is None else residual[samples]
    head_mix = pre_mix if samples is None else pre_mix[samples]
    collapsed = (head_residual.float() * head_mix[:, :, None]).sum(1).bfloat16()
    out = torch.empty_like(collapsed)
    normalize(collapsed, weight, out, eps)
    return (out, collapsed) if return_collapsed else out


@triton.jit
def _commit_hidden_and_engram_history_kernel(
    TokenIds,
    QueryStartLoc,
    RawHistory,
    Counts,
    StateRows,
    EngramHistory,
    Hidden,
    LastHidden,
    RAW_STRIDE: tl.constexpr,
    EH_STRIDE: tl.constexpr,
    HIDDEN_STRIDE: tl.constexpr,
    LAST_HIDDEN_STRIDE: tl.constexpr,
    TOKENS: tl.constexpr,
    HIDDEN_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    COMPACT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cnt = tl.load(Counts + row).to(tl.int64)
    slot = tl.load(StateRows + row).to(tl.int64)
    if (cnt <= 0) | (slot <= 0):
        return
    qsl = tl.load(QueryStartLoc + row).to(tl.int64)
    for c in tl.static_range(3):
        rel = cnt + c - 3
        tok_idx = tl.minimum(tl.maximum(qsl + rel, 0), TOKENS - 1)
        h_col = tl.minimum(tl.maximum(rel + 3, 0), 2)
        val = tl.where(
            rel >= 0,
            tl.load(TokenIds + tok_idx),
            tl.load(RawHistory + row * RAW_STRIDE + h_col),
        )
        tl.store(EngramHistory + slot * EH_STRIDE + c, val)
    if COMPACT:
        src_row = tl.minimum(tl.maximum(qsl + tl.maximum(cnt - 1, 0), 0), HIDDEN_ROWS - 1)
    else:
        src_row = row * WIDTH + tl.maximum(cnt - 1, 0)
    h_base = Hidden + src_row * HIDDEN_STRIDE
    o_base = LastHidden + slot * LAST_HIDDEN_STRIDE
    for off in tl.static_range(0, H, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < H
        tl.store(o_base + cols, tl.load(h_base + cols, mask=mask, other=0), mask=mask)


def _split_mhc_qkv_encoded(weights, source: torch.Tensor, tokens: int, session, examples):
    """Allocate pre-quantized MXFP8 bases for ``qkv_a`` when ``attention_hc`` emits them."""
    from collections.abc import Mapping

    if weights.attention is None or not isinstance(weights.attention, Mapping) or source.device.type != "cuda":
        return None
    hidden = source.shape[-1]
    if hidden % 128 != 0:
        return None
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization import mxfp8
    from hyperflare_recipes.components import sm103_projection

    if sm103_projection.is_sm103(source.device):
        return None
    qkv_weight = weights.attention.get("qkv_a")
    q_b_weight = weights.attention.get("q_b")
    if (
        not isinstance(qkv_weight, MXFP8LinearWeight)
        or not isinstance(getattr(qkv_weight, "weight", None), mxfp8.MXFP8Rows)
        or qkv_weight.padded_in_features != hidden
    ):
        return None
    paired_mxfp8 = isinstance(getattr(q_b_weight, "weight", None), mxfp8.MXFP8Rows)
    use_a16_qkv = paired_mxfp8 and tokens <= 28 and not getattr(session, "native_dense_activations", False)
    if use_a16_qkv:
        return None
    shapes = mxfp8.dense_rows_storage_shapes(tokens, hidden)
    vals = declaration_tensor(examples, "split_mhc.attn_vals", shapes[0], torch.float8_e4m3fn, source.device)
    srows = declaration_tensor(examples, "split_mhc.attn_srows", shapes[1], torch.uint8, source.device)
    smma = declaration_tensor(examples, "split_mhc.attn_smma", shapes[2], torch.uint8, source.device)
    return mxfp8.dense_rows_from_bases(vals, srows, smma)


def _mean_four_streams_bf16(residual: torch.Tensor) -> torch.Tensor:
    """Return the BF16 mean across 4 hyperconnection streams matching ATen FP32 order."""
    if residual.ndim == 3 and residual.shape[1] == 4:
        return (
            ((((0.0 + residual[:, 0].float()) + residual[:, 1].float()) + residual[:, 2].float()) + residual[:, 3].float())
            * 0.25
        ).bfloat16()
    return residual.float().mean(1).bfloat16()


class _PacedPendingMlpB:
    """Two-half paced ``cr_mlp_1`` split around ``kv_gather_0`` in PCIe CE FIFO."""

    __slots__ = ("pending_0", "partial_1", "cr_1a", "cr_1b", "zero_copy")

    def __init__(self, pending_0, partial_1: torch.Tensor, cr_1a, cr_1b, *, zero_copy: bool = False):
        self.pending_0 = pending_0
        self.partial_1 = partial_1
        self.cr_1a = cr_1a
        self.cr_1b = cr_1b
        self.zero_copy = bool(zero_copy)

    @property
    def output(self):
        return self.pending_0.output


# ---------------------------------------------------------------------------
# PreparedDecoderBoundary (supports DMA row-shard, RoCE row-shard & standard)
# ---------------------------------------------------------------------------


class PreparedDecoderBoundary:
    """Produce complete global KV, then optionally gather the decoder's bounded replay rows."""

    def __init__(
        self,
        index,
        weights,
        source,
        target,
        packing,
        pool,
        rotary,
        *,
        carry,
        session,
        name,
        workspace,
        window_metadata,
        source_indices,
        row_shard_dma=False,
        row_shard_roce=False,
        shard=None,
        runtime=None,
        coordinator=None,
        examples=None,
        deferred_mlp_reduce=None,
        deferred_mlp_reduce_paced=None,
        val_runtime=None,
        rank_row_splits=None,
        rank_row_offsets=None,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        self.packing = packing
        prefill_pol = policy.prefill if policy is not None else None
        self.boundary_unblock_val_gather = bool(prefill_pol.boundary_unblock_val_gather) if prefill_pol is not None else False
        self.boundary_overlap_cr_mlp1b = bool(prefill_pol.boundary_overlap_cr_mlp1b) if prefill_pol is not None else False
        self.row_shard_dma = bool(row_shard_dma)
        self.row_shard_roce = bool(row_shard_roce)
        if self.row_shard_dma and self.row_shard_roce:
            raise ValueError("decoder boundary cannot combine DMA and RoCE row-sharding")
        self.deferred_mlp_reduce = deferred_mlp_reduce if self.row_shard_dma else None
        self.val_uses_separate_dma = False
        text = pool.config.text
        ratio = text["compress_ratios"][index]
        self.shard_csa1 = self.row_shard_dma and ratio == 1
        self.norm_gather_0 = self.norm_gather_1 = None
        self.val_gather_0 = self.val_gather_1 = None
        self.cr_val_gather_0 = self.cr_val_gather_1 = None
        self.suffix_gather = None
        self.res_gather_0 = self.res_gather_1 = self.state_gather_0 = self.state_gather_1 = None
        self.norm_gather = self.res_gather = self.state_gather = None
        self.rank_row_splits: tuple[int, ...] = ()
        self.rank_row_offsets: tuple[int, ...] = ()
        self.is_asym_row_shard = False
        self.max_shard_tokens = 0
        global_kv_source = source.attention_hc.normalized
        global_kv_row_shard = False
        if self.row_shard_dma:
            tokens = source.attention.output.shape[0]
            h = tokens // 2
            if rank_row_splits is not None and rank_row_offsets is not None:
                self.rank_row_splits = tuple(int(x) for x in rank_row_splits)
                self.rank_row_offsets = tuple(int(x) for x in rank_row_offsets)
            else:
                s_sym = h // shard.world_size
                self.rank_row_splits = (s_sym,) * shard.world_size
                self.rank_row_offsets = tuple(r * s_sym for r in range(shard.world_size))
            s = self.rank_row_splits[shard.rank]
            p_st = max(self.rank_row_splits)
            p_h = shard.world_size * p_st
            self.world_size = shard.world_size
            self.half_tokens = h
            self.shard_tokens = s
            self.max_shard_tokens = p_st
            self.is_asym_row_shard = len(set(self.rank_row_splits)) > 1
            dev = source.residual.device
            s0 = self.rank_row_offsets[shard.rank]
            self.shard_offset_a_i64 = persistent_copy(torch.tensor([s0], dtype=torch.int64, device=dev))
            self.shard_offset_b_i64 = persistent_copy(torch.tensor([h + s0], dtype=torch.int64, device=dev))
            local_name = f"{name}.r{shard.rank}" if self.is_asym_row_shard else name
            incoming = (
                (source.mlp_output[:s], source.ffn_hc.residual[:s], source.ffn_hc.post[:s], source.ffn_hc.comb[:s])
                if carry
                else (source.residual[:s],)
            )
            self.mhc = PreparedMHC(
                incoming,
                _mhc_weights(weights, "attn", "attn_norm"),
                source.attention_hc.rows(s),
                session=session,
                name=local_name + ".attn_hc",
                workspace=workspace,
                pre_mix=source.pre_mix[:s],
                pre_out=source.attn_mix[:s],
                rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"],
                hc_eps=text["hc_eps"],
                sinkhorn_iters=text["hc_sinkhorn_iters"],
                **({"in_place_post_pre": True} if carry and s >= POST_PRE_INPLACE_MIN_TOKENS else ({"in_place_pre": True} if not carry else {})),
            ).functional()
            if not self.shard_csa1:
                if self.is_asym_row_shard:
                    n_in = declaration_tensor(
                        examples,
                        "row_shard.asym_buf_5120_shard",
                        (p_st, source.attention_hc.normalized.shape[1]),
                        source.attention_hc.normalized.dtype,
                        dev,
                    )
                    n_out_a = declaration_tensor(
                        examples,
                        "row_shard.asym_buf_5120_full",
                        (p_h, source.attention_hc.normalized.shape[1]),
                        source.attention_hc.normalized.dtype,
                        dev,
                    )
                    self.norm_gather_0 = _AsymGatherShards(
                        PreparedGatherShards(
                            n_in,
                            n_out_a,
                            runtime=runtime,
                            session=session,
                            coordinator=coordinator,
                            name=name + ".boundary_norm_gather.0",
                        ),
                        rank_splits=self.rank_row_splits,
                        padded_shard=p_st,
                    ).functional(session=session)
                    self.norm_gather_1 = _AsymGatherShards(
                        PreparedGatherShards(
                            n_in,
                            n_out_a,
                            runtime=runtime,
                            session=session,
                            coordinator=coordinator,
                            name=name + ".boundary_norm_gather.1",
                        ),
                        rank_splits=self.rank_row_splits,
                        padded_shard=p_st,
                    ).functional(session=session)
                else:
                    self.norm_gather_0 = PreparedGatherShards(
                        source.attention_hc.normalized[:s],
                        source.attention_hc.normalized[:h],
                        runtime=runtime,
                        session=session,
                        coordinator=coordinator,
                        name=name + ".boundary_norm_gather.0",
                    ).functional(session=session)
                    self.norm_gather_1 = PreparedGatherShards(
                        source.attention_hc.normalized[:s],
                        source.attention_hc.normalized[h:],
                        runtime=runtime,
                        session=session,
                        coordinator=coordinator,
                        name=name + ".boundary_norm_gather.1",
                    ).functional(session=session)
            if packing is not None:
                suffix_in = declaration_tensor(examples, "row_shard.boundary_suffix_in", (128, 25648), torch.bfloat16, dev)
                suffix_out = declaration_tensor(
                    examples, "row_shard.boundary_suffix_out", (shard.world_size * 128, 25648), torch.bfloat16, dev
                )
                self.suffix_gather = PreparedChunkedGatherShards(
                    suffix_in,
                    suffix_out,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=name + ".boundary_suffix_gather",
                    examples=examples,
                ).functional(session=session)
        elif self.row_shard_roce:
            tokens = source.attention.output.shape[0]
            s = tokens // shard.world_size
            self.shard_tokens = s
            incoming = (
                (source.mlp_output[:s], source.ffn_hc.residual[:s], source.ffn_hc.post[:s], source.ffn_hc.comb[:s])
                if carry
                else (source.residual[:s],)
            )
            self.mhc = PreparedMHC(
                incoming,
                _mhc_weights(weights, "attn", "attn_norm"),
                source.attention_hc.rows(s),
                session=session,
                name=name + ".attn_hc",
                workspace=workspace,
                pre_mix=source.pre_mix[:s],
                pre_out=source.attn_mix[:s],
                rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"],
                hc_eps=text["hc_eps"],
                sinkhorn_iters=text["hc_sinkhorn_iters"],
                **({"in_place_post_pre": True} if carry and s >= POST_PRE_INPLACE_MIN_TOKENS else ({"in_place_pre": True} if not carry else {})),
            ).functional()
            if packing is None:
                global_kv_source = source.attention_hc.normalized[:s]
                global_kv_row_shard = True
            else:
                self.norm_gather = PreparedGatherShards(
                    source.attention_hc.normalized[:s],
                    source.attention_hc.normalized,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=name + ".boundary_norm_gather",
                ).functional(session=session)
                self.res_gather = PreparedChunkedGatherShards(
                    source.attention_hc.residual[:s],
                    source.attention_hc.residual,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=name + ".boundary_res_gather",
                    examples=examples,
                ).functional(session=session)
                dev = source.residual.device
                state_in = declaration_tensor(examples, "row_shard_roce.boundary_state_in", (s, 48), torch.bfloat16, dev)
                state_out = declaration_tensor(
                    examples, "row_shard_roce.boundary_state_out", (tokens, 48), torch.bfloat16, dev
                )
                self.state_gather = PreparedGatherShards(
                    state_in,
                    state_out,
                    runtime=runtime,
                    session=session,
                    coordinator=coordinator,
                    name=name + ".boundary_state_gather",
                ).functional(session=session)
        else:
            incoming = (
                (source.mlp_output, source.ffn_hc.residual, source.ffn_hc.post, source.ffn_hc.comb)
                if carry
                else (source.residual,)
            )
            self.mhc = PreparedMHC(
                incoming,
                _mhc_weights(weights, "attn", "attn_norm"),
                source.attention_hc,
                session=session,
                name=name + ".attn_hc",
                workspace=workspace,
                pre_mix=source.pre_mix,
                pre_out=source.attn_mix,
                rms_eps=text["rms_norm_eps"],
                norm_eps=text["rms_norm_eps"],
                hc_eps=text["hc_eps"],
                sinkhorn_iters=text["hc_sinkhorn_iters"],
                **({"in_place_post_pre": True} if carry and source.residual.shape[0] >= POST_PRE_INPLACE_MIN_TOKENS else ({"in_place_pre": True} if not carry else {})),
            ).functional()
        gkv_name = f"{name}.r{shard.rank}.global_kv" if self.is_asym_row_shard else name + ".global_kv"
        self.global_kv = PreparedGlobalKV(
            index,
            weights.attention,
            global_kv_source,
            source.attention,
            source_indices.metadata,
            pool,
            rotary,
            session=session,
            name=gkv_name,
            indices=source_indices,
            examples=examples,
            proj_tokens=self.shard_tokens if self.shard_csa1 else None,
            compress_tokens=self.half_tokens if self.shard_csa1 else None,
            row_shard=global_kv_row_shard,
            runtime=runtime,
            coordinator=coordinator,
            workspace=workspace,
        )
        if self.shard_csa1:
            dev = source.residual.device
            h = self.half_tokens
            p_st = self.max_shard_tokens if self.is_asym_row_shard else self.shard_tokens
            p_h = self.world_size * p_st if self.is_asym_row_shard else h
            val_in = declaration_tensor(examples, "row_shard.boundary_val_in", (p_st, 512), torch.bfloat16, dev)
            val_out_a = declaration_tensor(examples, "row_shard.boundary_val_out_a", (p_h, 512), torch.bfloat16, dev)
            val_out_b = declaration_tensor(examples, "row_shard.boundary_val_out_b", (p_h, 512), torch.bfloat16, dev)
            eff_val_rt = (
                val_runtime
                if (
                    val_runtime is not None
                    and _is_dma_runtime(val_runtime)
                    and val_runtime is not runtime
                    and PreparedGatherShards.fits(val_runtime, val_in, val_out_a)
                )
                else runtime
            )
            self.val_uses_separate_dma = bool(eff_val_rt is not runtime)
            raw_val_0 = PreparedGatherShards(
                val_in,
                val_out_a,
                runtime=eff_val_rt,
                session=session,
                coordinator=coordinator,
                name=name + ".boundary_val_gather.0",
            )
            raw_val_1 = PreparedGatherShards(
                val_in,
                val_out_b,
                runtime=eff_val_rt,
                session=session,
                coordinator=coordinator,
                name=name + ".boundary_val_gather.1",
            )
            self.val_gather_0 = (
                _AsymGatherShards(raw_val_0, rank_splits=self.rank_row_splits, padded_shard=p_st)
                if self.is_asym_row_shard
                else raw_val_0
            )
            self.val_gather_1 = (
                _AsymGatherShards(raw_val_1, rank_splits=self.rank_row_splits, padded_shard=p_st)
                if self.is_asym_row_shard
                else raw_val_1
            )
            prep_plans = tuple(
                p
                for p in (
                    getattr(self.mhc, "plan", None),
                    self.global_kv.compressor.project_values.plan,
                )
                if p is not None
            )
            kv_plans = self.global_kv.plans()
            if (
                isinstance(workspace, ScratchArena)
                and workspace.overlap
                and not raw_val_0.single
                and raw_val_0.dma
                and prep_plans
                and kv_plans
            ):
                raw_cr_0 = _make_concurrent(
                    ConcurrentGatherShards,
                    raw_val_0,
                    workspace=workspace,
                    session=session,
                    parallel_plans=prep_plans,
                    copy_input=False,
                )
                raw_cr_1 = _make_concurrent(
                    ConcurrentGatherShards,
                    raw_val_1,
                    workspace=workspace,
                    session=session,
                    parallel_plans=kv_plans,
                    copy_input=False,
                )
                self.cr_val_gather_0 = (
                    _AsymConcurrentGatherShards(raw_cr_0, rank_splits=self.rank_row_splits, padded_shard=p_st)
                    if self.is_asym_row_shard
                    else raw_cr_0
                ).functional(session=session)
                self.cr_val_gather_1 = (
                    _AsymConcurrentGatherShards(raw_cr_1, rank_splits=self.rank_row_splits, padded_shard=p_st)
                    if self.is_asym_row_shard
                    else raw_cr_1
                ).functional(session=session)
            else:
                self.val_gather_0.functional(session=session)
                self.val_gather_1.functional(session=session)
        self.indexer = None
        if packing is None:
            from hyperflare_recipes.components.mxfp4_indexer import PreparedMXFP4Indexer

            query_rows = min(source.attention.index_query.shape[0], 128)
            geometry = source_indices.compressed(self.global_kv.ratio)
            candidates = {}
            if index == text.get("candidate_source_layer_id") and source.attention.candidates.shape[0] >= query_rows:
                candidates = dict(
                    candidates_out=source.attention.candidates[:query_rows],
                    counts_out=source.attention.candidate_counts[:query_rows],
                )
            self.indexer = PreparedMXFP4Indexer(
                source.attention.index_query[:query_rows],
                source.attention.index_weights[:query_rows],
                pool.pages[f"layer{index}.index_page"],
                source_indices.metadata.token_page_table[:query_rows],
                geometry.lengths[:query_rows],
                geometry.active_width,
                source.attention.selected[:query_rows],
                page_size=128 // self.global_kv.ratio,
                session=session,
                name=name + ".index0",
                workspace=workspace,
                mode="prefill",
                examples=examples,
                example_role="attention.mxfp4_indexer",
                **candidates,
            ).functional(session=session)
            if self.cr_val_gather_1 is not None and self.indexer.plan is not None:
                workspace.register_parallel(
                    self.val_gather_1.plan,
                    self.indexer.plan,
                    reserve_sms=collectives._collective_reserve_sms(getattr(self.val_gather_1, "runtime", None)),
                )
        prev_mlp_crs = []
        if self.deferred_mlp_reduce is not None:
            prev_mlp_crs.append(self.deferred_mlp_reduce)
        if self.row_shard_dma and deferred_mlp_reduce_paced is not None:
            for cr in deferred_mlp_reduce_paced:
                if cr is not None:
                    prev_mlp_crs.append(cr)
        if prev_mlp_crs and isinstance(workspace, ScratchArena) and workspace.overlap:
            for cr in prev_mlp_crs:
                prev_plan = cr.reduce.plan
                if getattr(self.mhc, "plan", None) is not None:
                    workspace.register_parallel(prev_plan, self.mhc.plan)
                if getattr(self.global_kv.compressor.project_values, "plan", None) is not None:
                    workspace.register_parallel(prev_plan, self.global_kv.compressor.project_values.plan)
                if self.val_uses_separate_dma and self.shard_csa1:
                    for kv_p in self.global_kv.plans():
                        workspace.register_parallel(prev_plan, kv_p)
                    if getattr(self.val_gather_0, "plan", None) is not None:
                        workspace.register_parallel(prev_plan, self.val_gather_0.plan)

    def __call__(self, incoming, pre_mix, metadata, indices, indexer=None):
        suffix = None if self.packing is None else self.packing.begin(metadata)
        active_indexer = getattr(self, "indexer", None) if indexer is None else indexer
        angles_map = getattr(indices, "angles", None)
        kv_angles = None if angles_map is None else angles_map[(True, self.global_kv.ratio)]
        if getattr(self, "row_shard_dma", False):
            pre_mix_a, pre_mix_b = pre_mix
            deferred_mlp = getattr(self, "deferred_mlp_reduce", None)
            p_mlp_b = None
            if len(incoming) == 8:
                inc_a = incoming[:4]
                if deferred_mlp is not None:
                    p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming[4:]
                    inc_b = None
                else:
                    inc_b = incoming[4:]
            else:
                inc_a = (incoming[0],)
                inc_b = (incoming[1],)
            attn_mix_a = torch.empty_like(pre_mix_a)
            r_a, p_a, c_a, norm_a_sh = self.mhc(*inc_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
            geometry = indices.compressed(self.global_kv.ratio)

            def _finish_boundary_mlp(pending_mlp, dep):
                if isinstance(pending_mlp, _PacedPendingMlpB):
                    m0_loc = pending_mlp.cr_1a.finish(pending_mlp.pending_0, dep)
                    p1_loc = _start_concurrent(
                        pending_mlp.cr_1b,
                        pending_mlp.partial_1,
                        output=m0_loc if pending_mlp.zero_copy else None,
                        dependencies=(dep,) if pending_mlp.zero_copy else (m0_loc, dep),
                        copy_input=False,
                    )
                    m1_loc = pending_mlp.cr_1b.finish(p1_loc, dep)
                    return m1_loc if pending_mlp.zero_copy else torch.cat((m0_loc, m1_loc), dim=0)
                return deferred_mlp.finish(pending_mlp, dep)

            if getattr(self, "shard_csa1", False):
                val_a_sh, _ = self.global_kv.compressor.project_shard(norm_a_sh)
                if (
                    isinstance(p_mlp_b, _PacedPendingMlpB)
                    and getattr(self, "val_uses_separate_dma", False)
                    and self.cr_val_gather_0 is not None
                    and self.val_gather_1 is not None
                ):
                    if getattr(self, "boundary_overlap_cr_mlp1b", False) and self.val_gather_0 is not None:
                        m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, val_a_sh)
                        p_mlp_b_1 = _start_concurrent(
                            p_mlp_b.cr_1b,
                            p_mlp_b.partial_1,
                            output=m0 if p_mlp_b.zero_copy else None,
                            dependencies=(val_a_sh,) if p_mlp_b.zero_copy else (m0, val_a_sh),
                            copy_input=False,
                        )
                        val_a = self.val_gather_0(val_a_sh, dependencies=(p_mlp_b_1.output,))
                    else:
                        if getattr(self, "boundary_unblock_val_gather", False) and self.val_gather_0 is not None:
                            val_a = self.val_gather_0(val_a_sh)
                            m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, val_a)
                        else:
                            p_val_a = _start_concurrent(
                                self.cr_val_gather_0,
                                val_a_sh,
                                dependencies=(val_a_sh, p_mlp_b.pending_0.output),
                                copy_input=False,
                            )
                            m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, p_val_a.output)
                            val_a = self.cr_val_gather_0.finish(p_val_a, m0)
                        p_mlp_b_1 = _start_concurrent(
                            p_mlp_b.cr_1b,
                            p_mlp_b.partial_1,
                            output=m0 if p_mlp_b.zero_copy else None,
                            dependencies=(val_a,) if p_mlp_b.zero_copy else (m0, val_a),
                            copy_input=False,
                        )
                    latent_a = self.global_kv.run_half(
                        val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles
                    )
                    m1 = p_mlp_b.cr_1b.finish(p_mlp_b_1, latent_a)
                    mlp_b = m1 if p_mlp_b.zero_copy else torch.cat((m0, m1), dim=0)
                    inc_b = (mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    val_b_sh, _ = self.global_kv.compressor.project_shard(norm_b_sh)
                    val_b = self.val_gather_1(val_b_sh, dependencies=(latent_a,))
                    kv_dep = self.global_kv.run_half(
                        val_b, None, active_indexer, metadata, geometry, half_idx=1, angles=kv_angles
                    )
                else:
                    if p_mlp_b is not None:
                        mlp_b = _finish_boundary_mlp(p_mlp_b, val_a_sh)
                        inc_b = (mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                        val_a_deps = (val_a_sh, mlp_b)
                    else:
                        val_a_deps = (val_a_sh,)
                    p_val_a = None
                    if self.cr_val_gather_0 is not None:
                        p_val_a = _start_concurrent(
                            self.cr_val_gather_0,
                            val_a_sh,
                            dependencies=val_a_deps,
                            copy_input=False,
                            anchors=(inc_b[0],),
                        )
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    val_b_sh, _ = self.global_kv.compressor.project_shard(norm_b_sh)
                    if p_val_a is not None:
                        val_a = self.cr_val_gather_0.finish(p_val_a, val_b_sh)
                        p_val_b = _start_concurrent(
                            self.cr_val_gather_1,
                            val_b_sh,
                            dependencies=(val_a,),
                            copy_input=False,
                            anchors=(val_a,),
                        )
                        latent_a = self.global_kv.run_half(
                            val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles
                        )
                        val_b = self.cr_val_gather_1.finish(p_val_b, latent_a)
                    else:
                        val_a = self.val_gather_0(val_a_sh)
                        val_b = self.val_gather_1(val_b_sh, dependencies=(val_a,))
                        self.global_kv.run_half(
                            val_a, None, active_indexer, metadata, geometry, half_idx=0, angles=kv_angles
                        )
                    kv_dep = self.global_kv.run_half(
                        val_b, None, active_indexer, metadata, geometry, half_idx=1, angles=kv_angles
                    )
            else:
                if p_mlp_b is not None:
                    mlp_b = _finish_boundary_mlp(p_mlp_b, norm_a_sh)
                    inc_b = (mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                attn_mix_b = torch.empty_like(pre_mix_b)
                r_b, p_b, c_b, norm_b_sh = self.mhc(*inc_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                norm_a = self.norm_gather_0(norm_a_sh)
                norm_b = self.norm_gather_1(norm_b_sh, dependencies=(norm_a,))
                normalized = torch.cat((norm_a, norm_b), dim=0)
                self.global_kv(normalized, active_indexer, metadata, geometry, angles=kv_angles)
                kv_dep = normalized
            if suffix is None:
                return None, None, None
            h, s = self.half_tokens, self.shard_tokens
            idx = suffix.indices
            in_a = suffix.live & (idx >= self.shard_offset_a_i64) & (idx < self.shard_offset_a_i64 + s)
            in_b = suffix.live & (idx >= self.shard_offset_b_i64) & (idx < self.shard_offset_b_i64 + s)
            loc_a = (idx - self.shard_offset_a_i64).clamp(0, s - 1)
            loc_b = (idx - self.shard_offset_b_i64).clamp(0, s - 1)

            def _select_local_i16(val_a, val_b):
                fa = val_a.view(s, -1).view(torch.int16)
                fb = val_b.view(s, -1).view(torch.int16)
                sa = fa.index_select(0, loc_a)
                sb = fb.index_select(0, loc_b)
                return torch.where(in_a[:, None], sa, torch.where(in_b[:, None], sb, torch.zeros_like(sa)))

            st_a = torch.cat((p_a, c_a.view(s, 16), attn_mix_a), dim=1)
            st_b = torch.cat((p_b, c_b.view(s, 16), attn_mix_b), dim=1)
            local_128 = torch.cat(
                (_select_local_i16(r_a, r_b), _select_local_i16(norm_a_sh, norm_b_sh), _select_local_i16(st_a, st_b)),
                dim=1,
            ).view(torch.bfloat16)
            gathered_i16 = self.suffix_gather(local_128, dependencies=(kv_dep,)).view(
                self.world_size, 128, 25648
            ).view(torch.int16)
            if getattr(self, "is_asym_row_shard", False):
                in_half = torch.where(idx < h, idx, idx - h)
                owner = torch.zeros_like(in_half, dtype=torch.int64)
                for off in self.rank_row_offsets[1:]:
                    owner = owner + (in_half >= off).to(torch.int64)
                owner = owner.clamp(0, self.world_size - 1)
            else:
                owner = torch.where(idx < h, idx // s, (idx - h) // s).clamp(0, self.world_size - 1)
            selected_i16 = gathered_i16[owner, torch.arange(128, device=idx.device)]
            selected_i16 = torch.where(suffix.live[:, None], selected_i16, 0)
            selected_128 = selected_i16.view(torch.bfloat16)
            residual_128 = selected_128[:, :20480].contiguous().view(128, 4, 5120)
            norm_128 = selected_128[:, 20480:25600].contiguous()
            state_f32 = selected_i16[:, 25600:].contiguous().view(torch.float32)
            post_128 = state_f32[:, :4].contiguous()
            comb_128 = state_f32[:, 4:20].contiguous().view(128, 4, 4)
            attn_mix_128 = state_f32[:, 20:24].contiguous()
            return suffix, (residual_128, post_128, comb_128, norm_128), attn_mix_128
        if getattr(self, "row_shard_roce", False):
            attn_mix_sh = torch.empty_like(pre_mix)
            r_sh, p_sh, c_sh, norm_sh = self.mhc(*incoming, pre_mix=pre_mix, pre_out=attn_mix_sh)
            kv_kwargs = {} if kv_angles is None else {"angles": kv_angles}
            if suffix is None:
                self.global_kv(norm_sh, active_indexer, metadata, indices.compressed(self.global_kv.ratio), **kv_kwargs)
                return None, None, None
            normalized = self.norm_gather(norm_sh)
            self.global_kv(normalized, active_indexer, metadata, indices.compressed(self.global_kv.ratio), **kv_kwargs)
            residual = self.res_gather(r_sh)
            s = self.shard_tokens
            st_sh = torch.cat((p_sh, c_sh.view(s, 16), attn_mix_sh), dim=1).view(torch.bfloat16)
            g = self.state_gather(st_sh).view(torch.float32)
            post = g[:, :4].contiguous()
            comb = g[:, 4:20].contiguous().view(g.shape[0], 4, 4)
            attn_mix = g[:, 20:24].contiguous()
            return (
                suffix,
                tuple(suffix.gather(value) for value in (residual, post, comb, normalized)),
                suffix.gather(attn_mix),
            )
        attn_mix = torch.empty_like(pre_mix)
        residual, post, comb, normalized = self.mhc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
        kv_kwargs = {} if kv_angles is None else {"angles": kv_angles}
        self.global_kv(normalized, active_indexer, metadata, indices.compressed(self.global_kv.ratio), **kv_kwargs)
        if suffix is None:
            return None, None, None
        return (
            suffix,
            tuple(suffix.gather(value) for value in (residual, post, comb, normalized)),
            suffix.gather(attn_mix),
        )


def _roce_split_mhc_max_tokens(compile_fn=None) -> int:
    if compile_fn is None:
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn

        compile_fn = compile_readonly_fn_sinkhorn
    try:
        params = inspect.signature(compile_fn).parameters
    except (TypeError, ValueError):
        return 48
    if "wide_grid_ctas" in params:
        from b12x.norm.mhc import SPLIT_LAGGED_MAX_TOKENS

        return max(128, int(SPLIT_LAGGED_MAX_TOKENS))
    return 48


# ---------------------------------------------------------------------------
# PreparedLayer
# ---------------------------------------------------------------------------


class PreparedLayer:
    hot_map = None
    cute_megakernel = None
    cute_megakernel_full_layer = False
    mega_post_norm_hc = None
    mega_post_norm_fused = False
    steering = None
    has_valid_tokens = False
    incoming_post = None
    ffn_packed_gather = False
    engram_side = None
    engram_side_consumer = None
    engram_side_post_megakernel = None
    engram_side_post_megakernel_consumer = None
    engram_side_stage1 = None
    engram_side_stage1_consumer = None
    engram_side_stage2 = None
    engram_side_stage2_consumer = None
    _mlp1_event_slot = None
    _ffn_a_event_slot = None
    _eng1_done_event_slot = None
    # Policy-driven defaults so tests using PreparedLayer.__new__ work cleanly.
    defer_qb_half_b = False
    engram_prefetch_blk0_mode_val = 0
    wg_decouple_wob = False
    phased_wg_l1_19 = False
    split_wo_wait = False
    overlap_l1_engram_w4a8 = False
    comp_pre_qb_half_b = False
    comp_early_kva = False
    defer_ffna_behind_kvb = False
    early_woa_ffnb = False
    early_woa_ffnb_nonrep = False
    hide_wob_8k = False
    fused_post_engram_halfa = False
    defer_post_a_to_engram = False
    engram_overlap_cr_mlp1 = False
    hoist_kv_engram_dma = False
    l0_decouple_qb = False
    l0_decouple_h2d_wob = False
    pace_cr_mlp1 = False
    pace_mlp_b = False
    defer_cr_mlp1_zero_copy = False
    prefill_reuse_w1_scales = False
    prefill_async_csf_decode = False
    prefill_shared_preinit_scatter = False
    prefill_strided_ffn_a = False
    ffn_packed_views3 = False
    comp_views3 = False
    kv_split_gather = False
    dsa_r2_hoist_kva = False
    engram_low_prio_mode = "off"
    overlap_engram_lookup = False
    decouple_engram_dma = False
    packed_stream_engram_wg = False
    decollide_engram1_mlp0 = False
    pace_engram_cr_mlp1 = 0
    fix_l14_engram_overlap = False
    decollide_l0_qb_h2d = False
    hide_wob_before_qb = False
    defer_l0_engram_blk0 = False
    _rs_supports_p2p_done_event = False
    _engram_wg_disjoint_from_prev_mlp = False
    _prev_mlp_rs_handle = -1
    _prev_mlp_1b_rs_handle = -1

    def __init__(
        self,
        index,
        weights,
        tables,
        scratch,
        metadata,
        pool,
        rotary,
        *,
        shard,
        mode,
        runtime,
        coordinator,
        session,
        name,
        workspace,
        carry,
        defer_post,
        boundary=None,
        replay_start=None,
        window_staging=None,
        mla_compute_mode="auto",
        window_metadata=None,
        examples=None,
        pipelined_ffn=False,
        pipelined_attn_hc=False,
        defer_mlp_b=False,
        defer_engram_reduce=False,
        pipelined_attn=None,
        row_shard_dma=False,
        row_shard_roce=False,
        row_shard_attn=False,
        shard_rows=None,
        replicated_attention=None,
        rank_row_splits=None,
        rank_row_offsets=None,
        runtime_weights=False,
        reserve_sms=None,
        kv_runtime=None,
        engram_min_gather_chunks=1,
        incoming_post=None,
        dfly_target_layer=None,
        shard_attention_scratch=None,
        window_target=None,
        steering: LayerSteering | None = None,
        policy: DeepSeek41TP3Policy | None = None,
        engram_gather_runtime=None,
        pace_mlp_b=False,
        encoder_only=False,
        push_v2_peer_ptrs=None,
        prev_full_layer_mega=False,
        next_is_engram=False,
    ):
        s, text = scratch, pool.config.text
        tokens = s.attention.output.shape[0]
        self.policy = _default_policy(
            policy,
            world_size=shard.world_size,
            tokens=tokens,
            row_shard_prefill=bool(row_shard_dma),
            row_shard_attention=bool(replicated_attention is not None),
        )
        prefill_pol = self.policy.prefill
        decode_pol = self.policy.decode
        self.scratch, self.carry = s, carry
        self.index = int(index)
        self.mode = mode
        self._mlp1_event_slot = _Mlp1EventSlot()
        self._ffn_a_event_slot = _Mlp1EventSlot()
        self._eng1_done_event_slot = _Mlp1EventSlot()
        self.has_valid_tokens = False
        self.metadata = metadata
        self.steering = steering
        if steering is not None and steering.has_fold:
            if defer_post:
                raise ValueError("fold-steered DeepSeek V4.1 layer requires defer_post=False")
            if defer_mlp_b:
                raise ValueError("fold-steered DeepSeek V4.1 layer requires defer_mlp_b=False")
        self.image_mask = (
            torch.zeros(metadata.token_ids.shape, dtype=torch.bool, device=metadata.token_ids.device)
            if mode == "prefill" and weights.experts.vision_correction is not None
            else None
        )
        self.boundary = boundary
        self.pipelined_ffn = bool(pipelined_ffn)
        self.pipelined_attn_hc = bool(pipelined_attn_hc)
        self.pipelined_attn = pipelined_attn
        self.defer_mlp_b = bool(defer_mlp_b)
        self.pace_mlp_b = bool(pace_mlp_b)
        self.mlp_reduce_1a = self.mlp_reduce_1b = None
        self.cr_mlp_1a = self.cr_mlp_1b = None
        self.pace_mlp_b_zero_copy = False
        self.defer_post_a_to_engram = False

        # Precompute policy-driven dispatch booleans in __init__ (never inspect env/runtime in forward).
        self.wg_decouple_wob = bool(prefill_pol.wg_decouple_wob)
        self.engram_overlap_cr_mlp1 = bool(prefill_pol.engram_overlap_cr_mlp1)
        self.dsa_r2_hoist_kva_opt = bool(decode_pol.dsa_r2_hoist_kva)
        self.dsa_r2_hoist_kva = False
        self.overlap_engram_lookup = bool(prefill_pol.overlap_engram_lookup)
        self.decouple_engram_dma = bool(prefill_pol.decouple_engram_dma)
        self.packed_stream_engram_wg = bool(prefill_pol.packed_stream_engram_wg)
        self.decollide_engram1_mlp0 = bool(prefill_pol.decollide_engram1_mlp0)
        self.pace_engram_cr_mlp1 = int(prefill_pol.pace_engram_cr_mlp1)
        self.fix_l14_engram_overlap = bool(prefill_pol.fix_l14_engram_overlap)
        self.decollide_l0_qb_h2d = bool(prefill_pol.decollide_l0_qb_h2d)
        self.hide_wob_before_qb = bool(prefill_pol.hide_wob_before_qb)
        self.defer_l0_engram_blk0 = bool(prefill_pol.defer_l0_engram_blk0 and index == 0)
        try:
            from b12x.comm.pcie.pcie_dma import PCIE_DMA_RS_SUPPORTS_P2P_DONE_EVENT as _rs_p2p_ev_ok
        except ImportError:
            _rs_p2p_ev_ok = False
        self._rs_supports_p2p_done_event = bool(_rs_p2p_ev_ok)
        self.overlap_l1_engram_w4a8 = bool(
            prefill_pol.overlap_l1_engram_w4a8
            and (
                index == 0
                or (
                    self.overlap_engram_lookup
                    and (
                        (next_is_engram or index == 14)
                        if self.fix_l14_engram_overlap
                        else (index == 13)
                    )
                )
            )
        )
        if self.overlap_engram_lookup and row_shard_dma and s.residual.device.type == "cuda":
            self._eng1_lookup_stream_holder = _EngramLookup1Stream(s.residual.device)
        else:
            self._eng1_lookup_stream_holder = None
        if self.decollide_engram1_mlp0 and row_shard_dma and s.residual.device.type == "cuda":
            self._eng1_a2a_stream_holder = _EngramA2A1Stream(s.residual.device)
        else:
            self._eng1_a2a_stream_holder = None
        if self.decouple_engram_dma and row_shard_dma and weights.engram is not None and s.residual.device.type == "cuda":
            self._eng_blk2_stream_holder = _EngramBlk2Stream(s.residual.device)
        else:
            self._eng_blk2_stream_holder = None
        self._engram_wg_disjoint_from_prev_mlp = False
        self._prev_mlp_rs_handle = -1
        self._prev_mlp_1b_rs_handle = -1
        self.hoist_kv_engram_dma = bool(prefill_pol.hoist_kv_engram_dma)
        self.engram_early_kconcat_prefetch = bool(prefill_pol.engram_early_kconcat_prefetch)
        self.engram_dma_opt = bool(prefill_pol.engram_dma_opt)
        self.engram_prefetch_blk0_mode_val = int(prefill_pol.engram_prefetch_blk0)
        self.defer_qb_half_b = bool(prefill_pol.defer_qb_half_b)
        self.hide_wob_8k_opt = bool(prefill_pol.hide_wob_8k)
        self.hide_wob_max_h = int(prefill_pol.hide_wob_max_h)
        self.defer_ffna_behind_kvb = bool(prefill_pol.defer_ffna_behind_kvb)
        self.comp_early_kva = bool(prefill_pol.comp_early_kva)
        self.comp_pre_qb_half_b = bool(prefill_pol.comp_pre_qb_half_b)
        self.pace_comp_crmlp1 = bool(prefill_pol.pace_comp_crmlp1)
        self.defer_cr_mlp1_enabled = prefill_pol.defer_cr_mlp1_mode in ("512", "all")
        self.defer_cr_mlp1_include_compressors = prefill_pol.defer_cr_mlp1_mode == "all"
        self.phased_wg_l1_19 = bool(prefill_pol.phased_wg_l1_19)
        self.early_woa_ffnb = bool(prefill_pol.early_woa_ffnb)
        self.early_woa_ffnb_nonrep = bool(prefill_pol.early_woa_ffnb_nonrep)
        self.split_wo_wait = bool(prefill_pol.split_wo_wait)
        self.l0_decouple_qb = bool(prefill_pol.l0_decouple_qb)
        self.l0_decouple_h2d_wob = bool(prefill_pol.l0_decouple_h2d_wob)
        self.fused_post_engram_halfa = bool(prefill_pol.fused_post_engram_halfa)
        self.engram_low_prio_mode = str(decode_pol.engram_low_prio_mode)

        self.incoming_post = incoming_post
        self.row_shard_dma = bool(row_shard_dma)
        self.row_shard_roce = bool(row_shard_roce)
        self.row_shard_attn = bool(row_shard_attn) and self.row_shard_roce
        if self.row_shard_dma and self.row_shard_roce:
            raise ValueError("decoder layer cannot combine DMA and RoCE row-sharding")
        self.world_size = shard.world_size
        h = tokens // 2
        self.tokens = tokens
        self.half_tokens = h
        if self.row_shard_dma:
            if rank_row_splits is not None and rank_row_offsets is not None:
                self.rank_row_splits = tuple(int(x) for x in rank_row_splits)
                self.rank_row_offsets = tuple(int(x) for x in rank_row_offsets)
            else:
                s_sym = h // shard.world_size
                self.rank_row_splits = (s_sym,) * shard.world_size
                self.rank_row_offsets = tuple(r * s_sym for r in range(shard.world_size))
            self.shard_tokens = self.rank_row_splits[getattr(shard, "rank", 0)]
            self.max_shard_tokens = max(self.rank_row_splits)
            self.is_asym_row_shard = len(set(self.rank_row_splits)) > 1
        elif self.row_shard_roce:
            self.rank_row_splits = ()
            self.rank_row_offsets = ()
            self.shard_tokens = tokens // shard.world_size
            self.max_shard_tokens = self.shard_tokens
            self.is_asym_row_shard = False
        else:
            self.rank_row_splits = ()
            self.rank_row_offsets = ()
            self.shard_tokens = 0
            self.max_shard_tokens = 0
            self.is_asym_row_shard = False
        local_name = f"{name}.r{shard.rank}" if self.is_asym_row_shard else name
        if self.row_shard_dma:
            if shard_rows is None:
                dev = s.residual.device
                s0 = self.rank_row_offsets[shard.rank]
                self.shard_rows_a = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_rows_b = persistent_copy(
                    torch.arange(h + s0, h + s0 + self.shard_tokens, dtype=torch.int64, device=dev)
                )
                self.shard_offset_a = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
                self.shard_offset_b = persistent_copy(torch.tensor([h + s0], dtype=torch.int32, device=dev))
            else:
                self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b = shard_rows
            self.shard_rows = self.shard_offset = None
        elif self.row_shard_roce:
            if shard_rows is None:
                dev = s.residual.device
                s0 = shard.rank * self.shard_tokens
                self.shard_rows = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
                self.shard_offset = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            else:
                self.shard_rows, self.shard_offset = shard_rows
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
        else:
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            self.shard_rows = self.shard_offset = None
        self.attn_quantizer_plan = None
        self.attn_local_shapes = None
        self.attn_vals_bf16_cols = 0
        self.ffn_quantizer_plan = None
        self.ffn_local_shapes = None
        self.ffn_meta_scale_cols = 0
        self.ffn_packed_gather = False
        self.ffn_vals_bf16_cols = 0
        self.ffn_top_k = 0
        self.attn_gather_0 = self.attn_gather_1 = None
        self.cr_attn_gather_0 = self.cr_attn_gather_1 = None
        self.kv_gather_0 = self.kv_gather_1 = None
        self.cr_kv_gather_0 = self.cr_kv_gather_1 = None
        self.kv_comp_views3 = False
        self._kv_views3_op_0 = self._kv_views3_op_1 = None
        if replicated_attention is not None and not (
            (self.row_shard_dma and self.pipelined_attn in ("full", "mla_wo"))
            or (self.row_shard_roce and self.row_shard_attn)
        ):
            raise ValueError("replicated attention weights require a row-sharded encoder layer")
        self.row_shard_attention = bool(
            self.row_shard_dma and self.pipelined_attn in ("full", "mla_wo") and replicated_attention is not None
        )
        self.p2p_kv_gather = False
        self.shard_prep_plans = ()
        self.ffn_compute_plans = ()
        self.ffn_packed_0 = self.ffn_packed_1 = None
        self.cr_ffn_packed_0 = self.cr_ffn_packed_1 = None
        self.ffn_packed_views3 = False
        self._ffn_views3_op_0 = self._ffn_views3_op_1 = None
        self.ffn_vals_0 = self.ffn_vals_1 = self.ffn_meta_0 = self.ffn_meta_1 = None
        self.cr_ffn_vals_0 = self.cr_ffn_vals_1 = self.cr_ffn_meta_0 = self.cr_ffn_meta_1 = None
        row_align = _dma_row_align(runtime, 5120)
        self.half_pad_tokens = ((h + row_align - 1) // row_align) * row_align if self.pipelined_ffn else h
        self.full_pad_tokens = tokens
        engram_deferred_carry = self.row_shard_dma and weights.engram is not None and self.incoming_post is not None
        if self.pipelined_attn_hc and (not self.pipelined_ffn or (not carry and not engram_deferred_carry) or boundary is not None):
            raise ValueError("pipelined attention mHC requires a pipelined carry layer without a boundary")
        if self.pipelined_attn is not None and (not self.pipelined_ffn or boundary is not None):
            raise ValueError("pipelined attention requires a pipelined FFN layer without a boundary")
        if self.defer_mlp_b and (not self.pipelined_ffn or (not defer_post and not self.row_shard_dma)):
            raise ValueError("deferred mlp_B overlap requires pipelined FFN with deferred post or row-sharded Engram carry")
        if self.row_shard_dma and (
            not self.pipelined_ffn
            or boundary is not None
            or self.pipelined_attn not in ("full", "mla_wo")
            or h % shard.world_size != 0
        ):
            raise ValueError("DMA row-sharded prefill requires pipelined attention/FFN with divisible half-chunks")
        if self.row_shard_roce and (self.pipelined_ffn or boundary is not None or tokens % shard.world_size != 0):
            raise ValueError("RoCE row-sharded prefill requires non-pipelined encoder layers with divisible token counts")
        self.engram = None
        if weights.engram is not None:
            if self.row_shard_dma:
                engram_row_shard = (
                    (shard.rank, h, self.shard_tokens, self.rank_row_splits, self.rank_row_offsets)
                    if self.is_asym_row_shard
                    else (shard.rank, h, self.shard_tokens)
                )
            elif self.row_shard_roce:
                engram_row_shard = (shard.rank, self.shard_tokens)
            else:
                engram_row_shard = None
            self.engram = PreparedEngram(
                index,
                weights.engram,
                tables,
                s.residual,
                s.engram_residual,
                metadata,
                pool,
                scratch=s.engram,
                session=session,
                name=name + ".engram",
                workspace=workspace,
                runtime=runtime,
                coordinator=coordinator,
                examples=examples,
                defer_reduce_functional=defer_engram_reduce,
                row_shard=engram_row_shard,
                min_gather_chunks=engram_min_gather_chunks,
                policy=self.policy,
                **({} if engram_gather_runtime is None else {"gather_runtime": engram_gather_runtime}),
            )
            if (self.row_shard_dma or self.row_shard_roce) and self.engram.row_shard is None:
                raise ValueError("row-sharded prefill requires full-projection Engram all-gather")
        source = s.engram_residual if self.engram is not None else s.residual
        options = dict(
            rms_eps=text["rms_norm_eps"],
            norm_eps=text["rms_norm_eps"],
            hc_eps=text["hc_eps"],
            sinkhorn_iters=text["hc_sinkhorn_iters"],
        )
        from b12x.norm.mhc import compile_readonly_fn_sinkhorn, supports_split_lagged

        self.split_mhc = (
            mode in ("decode", "verify", "draft")
            and not self.pipelined_ffn
            and not self.pipelined_attn_hc
            and self.pipelined_attn is None
            and not self.row_shard_roce
            and boundary is None
            and runtime is not None
            and shard.world_size > 1
            and isinstance(workspace, ScratchArena)
            and workspace.overlap
            and (not collectives._roce(runtime) or tokens <= _roce_split_mhc_max_tokens(compile_readonly_fn_sinkhorn))
            and supports_split_lagged(source.device, tokens, source.shape[-1], weights.residual["attn_norm.weight"].dtype)
            and supports_split_lagged(source.device, tokens, source.shape[-1], weights.residual["ffn_norm.weight"].dtype)
        )
        self.attn_fused_mhc = None
        self.ffn_fused_mhc = None
        self.defer_mlp_reduce = False
        self.fused_mhc_runtime = None
        self.attn_hc_emit_mxfp8 = False
        _mega_max_rows = int(decode_pol.cute_megakernel_max_rows)
        _mega_prefill_ok = bool(
            mode == "prefill"
            and boundary is None
            and tokens <= _mega_max_rows
        )
        _mega_enabled = bool(
            decode_pol.use_cute_megakernel
            and (
                decode_pol.cute_megakernel_draft
                if mode == "draft"
                else (mode in ("decode", "verify") or _mega_prefill_ok)
            )
            and not (self.row_shard_dma or self.row_shard_roce or self.pipelined_ffn)
            and steering is None
        )
        _mega_fits_full_layer = (
            _mega_enabled
            and bool(decode_pol.cute_megakernel_full_layer)
            and boundary is None
            and PreparedDS41FullLayerMegakernel.fits(
                s.ffn_hc.normalized,
                weights,
                top_k=s.router.ids.shape[1],
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                swiglu_limit=text["swiglu_limit"],
                world_size=shard.world_size,
                allreduce_peer_ptrs=push_v2_peer_ptrs,
                enabled=True,
                max_rows=_mega_max_rows,
            )
        )
        _mega_fits_trellis_layer = (
            _mega_enabled
            and not _mega_fits_full_layer
            and bool(decode_pol.cute_megakernel_full_layer)
            and boundary is None
            and mode != "draft"
            and PreparedDS41TrellisMXLayerMegakernel.fits(
                s.ffn_hc.normalized,
                weights,
                top_k=s.router.ids.shape[1],
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                swiglu_limit=text["swiglu_limit"],
                world_size=shard.world_size,
                allreduce_peer_ptrs=push_v2_peer_ptrs,
                enabled=True,
                max_rows=_mega_max_rows,
            )
        )
        _mega_fits_ffn = (
            _mega_enabled
            and not _mega_fits_full_layer
            and not _mega_fits_trellis_layer
            and PreparedDS41Mxfp4Megakernel.fits(
                s.ffn_hc.normalized,
                weights.experts,
                top_k=s.router.ids.shape[1],
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                swiglu_limit=text["swiglu_limit"],
                enabled=True,
                max_rows=_mega_max_rows,
            )
        )
        self.attn_fused_mhc_deferred_mega = False
        self.cute_megakernel = None
        self.cute_megakernel_full_layer = False
        self.mega_post_norm_hc = None
        self.mega_post_norm_fused = False
        if self.row_shard_dma or self.row_shard_roce:
            st = self.shard_tokens
            attn_incoming = (
                (s.mlp_output[:st], s.ffn_hc.residual[:st], s.ffn_hc.post[:st], s.ffn_hc.comb[:st])
                if carry
                else (source[:st],)
            )
            attn_hc_mxfp8_kw = {}
            if (
                carry
                and self.row_shard_attention
                and st >= POST_PRE_INPLACE_MIN_TOKENS
                and s.attention_hc.normalized.device.type == "cuda"
                and s.attention_hc.normalized.shape[1] % 128 == 0
                and isinstance(weights.attention, dict)
                and supports_finalize_mxfp8()
            ):
                from b12x.quantization import mxfp8 as _b12x_mxfp8
                from hyperflare_recipes.components import sm103_projection as _sm103_proj

                if (
                    not _sm103_proj.is_sm103(s.attention_hc.normalized.device)
                    and isinstance(getattr(weights.attention.get("qkv_a"), "weight", None), _b12x_mxfp8.MXFP8Rows)
                    and isinstance(getattr(weights.attention.get("q_b"), "weight", None), _b12x_mxfp8.MXFP8Rows)
                ):
                    self.attn_hc_emit_mxfp8 = True
                    _needs_bf16 = bool(("compressor" in weights.attention) or ("index_q" in weights.attention))
                    attn_hc_mxfp8_kw = dict(emit_mxfp8=True, write_bf16=_needs_bf16, mxfp8_min_amax=1e-4)
            self.attention_hc = PreparedMHC(
                attn_incoming,
                _mhc_weights(weights, "attn", "attn_norm"),
                s.attention_hc.rows(st),
                session=session,
                name=local_name + ".attn_hc",
                workspace=workspace,
                pre_mix=s.pre_mix[:st],
                pre_out=s.attn_mix[:st],
                **({"in_place_post_pre": True} if carry and st >= POST_PRE_INPLACE_MIN_TOKENS else ({"in_place_pre": True} if not carry else {})),
                **attn_hc_mxfp8_kw,
                **options,
            )
        elif self.pipelined_attn_hc or self.pipelined_attn == "full":
            attn_incoming = (
                (s.mlp_output[:h], s.ffn_hc.residual[:h], s.ffn_hc.post[:h], s.ffn_hc.comb[:h])
                if carry
                else (source[:h],)
            )
            self.attention_hc = PreparedMHC(
                attn_incoming,
                _mhc_weights(weights, "attn", "attn_norm"),
                s.attention_hc.rows(h),
                session=session,
                name=name + ".attn_hc",
                workspace=workspace,
                pre_mix=s.pre_mix[:h],
                pre_out=s.attn_mix[:h],
                **({"in_place_post_pre": True} if carry and h >= POST_PRE_INPLACE_MIN_TOKENS else ({"in_place_pre": True} if not carry else {})),
                **options,
            )
        elif self.split_mhc:
            incoming = (s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (source,)
            self.attention_hc = SplitLaggedMHC(
                incoming, _mhc_weights(weights, "attn", "attn_norm"), session=session, workspace=workspace, **options
            )
            if carry and not prev_full_layer_mega and PreparedFusedMhcAllReducePostYNorm.fits(
                runtime, tokens, source.shape[-1], weights.residual["attn_norm.weight"].dtype, device=source.device
            ):
                self.attn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                    incoming,
                    _mhc_weights(weights, "attn", "attn_norm"),
                    runtime=runtime,
                    session=session,
                    norm_eps=text["rms_norm_eps"],
                    has_addend=(not _mega_fits_ffn),
                    release_dependents=True,
                )
        else:
            incoming = (s.mlp_output, s.ffn_hc.residual, s.ffn_hc.post, s.ffn_hc.comb) if carry else (source,)
            self.attention_hc = (
                None
                if boundary is not None
                else PreparedMHC(
                    incoming,
                    _mhc_weights(weights, "attn", "attn_norm"),
                    s.attention_hc,
                    session=session,
                    name=name + ".attn_hc",
                    workspace=workspace,
                    pre_mix=s.pre_mix,
                    pre_out=s.attn_mix,
                    **({"in_place_post_pre": True} if carry and tokens >= POST_PRE_INPLACE_MIN_TOKENS else ({"in_place_pre": True} if not carry else {})),
                    **options,
                )
            )
        attn_qkv_encoded = None
        attn_gather_in = None
        attn_gather_out = None
        if self.row_shard_dma and self.pipelined_attn == "full" and not self.row_shard_attention:
            st = self.shard_tokens
            dev = s.attention_hc.normalized.device
            hidden = s.attention_hc.normalized.shape[1]
            if dev.type == "cuda" and st % 128 == 0 and h % 128 == 0 and h > 28 and hidden % 128 == 0:
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from b12x.quantization import mxfp8
                from hyperflare_recipes.components import sm103_projection

                qkv_weight = weights.attention["qkv_a"]
                if (
                    not sm103_projection.is_sm103(dev)
                    and isinstance(qkv_weight, MXFP8LinearWeight)
                    and qkv_weight.padded_in_features == hidden
                ):
                    local_shapes = mxfp8.dense_rows_storage_shapes(st, hidden)
                    full_shapes = mxfp8.dense_rows_storage_shapes(h, hidden)
                    local_vals = declaration_tensor(examples, "row_shard.attn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard.attn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard.attn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard.attn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard.attn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard.attn_full_smma", full_shapes[2], torch.uint8, dev)
                    vals_bf16_cols = hidden // 2
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    local_packed = declaration_tensor(
                        examples, "row_shard.attn_local_packed", (st, vals_bf16_cols + scale_bf16_cols), torch.bfloat16, dev
                    )
                    full_packed = declaration_tensor(
                        examples, "row_shard.attn_full_packed", (h, vals_bf16_cols + scale_bf16_cols), torch.bfloat16, dev
                    )
                    if PreparedGatherShards.fits(runtime, local_packed, full_packed):
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.attn_local_shapes = local_shapes
                        self.attn_vals_bf16_cols = vals_bf16_cols
                        src_attn_norm = s.attention_hc.normalized[:st]
                        self.attn_quantizer_plan = mxfp8.plan(
                            mxfp8.query_from_call(
                                src_attn_norm,
                                local_encoded.values,
                                local_encoded.scale_rows,
                                local_encoded.scale_mma,
                                min_amax=1e-4,
                            )
                        )
                        declare(
                            session,
                            (
                                self.attn_quantizer_plan.request(
                                    name=local_name + ".attn_quant",
                                    prepare_call=lambda state, src=src_attn_norm, enc=local_encoded: PreparedCall(
                                        run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma),
                                        owners=(src, enc),
                                    ),
                                ),
                            ),
                        )
                        attn_qkv_encoded = full_encoded
                        attn_gather_in = local_packed
                        attn_gather_out = full_packed
        attn_source = s.attention_hc.normalized[: self.shard_tokens] if self.row_shard_attn else s.attention_hc.normalized
        attn_scratch = shard_attention_scratch if (self.row_shard_attn and shard_attention_scratch is not None) else s.attention
        attn_rep_weights = replicated_attention if (self.row_shard_attention or self.row_shard_attn) else None
        attn_window_target = (
            window_target
            if self.row_shard_attn and window_target is not None
            else (
                declaration_tensor(
                    examples, "row_shard_roce.window_full", (tokens, 512), torch.bfloat16, s.attention_hc.normalized.device
                )
                if self.row_shard_attn
                else None
            )
        )
        self.attention = PreparedAttention(
            index,
            weights.attention,
            attn_source,
            attn_scratch,
            metadata,
            pool,
            rotary,
            mode=mode,
            world=shard.world_size,
            session=session,
            name=local_name + ".attention",
            workspace=workspace,
            replay_start=replay_start,
            window_staging=window_staging,
            mla_compute_mode=mla_compute_mode,
            window_metadata=window_metadata,
            examples=examples,
            pipelined_mode=self.pipelined_attn,
            qkv_encoded=attn_qkv_encoded,
            shard_tokens=self.shard_tokens if self.row_shard_attention else None,
            replicated_weights=attn_rep_weights,
            rank_row_splits=self.rank_row_splits if self.is_asym_row_shard else None,
            runtime_weights=bool(runtime_weights and self.row_shard_attention),
            shard_rows=self.shard_rows if self.row_shard_attn else None,
            runtime=runtime if self.row_shard_attn else None,
            coordinator=coordinator if self.row_shard_attn else None,
            window_target=attn_window_target,
            dfly_target_layer=dfly_target_layer,
            policy=self.policy,
            index_side_stream=bool(decode_pol.index_side_stream),
            index_side_prefill=bool(prefill_pol.index_side_prefill),
            glue_pass2=bool(decode_pol.glue_pass2 and mode != "prefill"),
            pin_small_qproj=bool(decode_pol.pin_small_qproj and mode != "prefill"),
            pin_mid_qkv_norm=bool(decode_pol.pin_mid_qkv_norm and mode != "prefill"),
            a16_qkv=bool(decode_pol.a16_qkv),
            external_tail=bool(_mega_fits_full_layer or _mega_fits_trellis_layer),
        )
        if self.split_mhc and hasattr(self.attention, "projections") and "qkv_a" in self.attention.projections:
            if self.attention_hc is not None:
                self.attention_hc.dense_projection = self.attention.projections["qkv_a"]
            if self.attn_fused_mhc is not None:
                self.attn_fused_mhc.dense_projection = self.attention.projections["qkv_a"]
        self.hot_map = getattr(weights.experts, "hot_map", None)
        device = s.attention.output.device
        dtype = s.attention.output.dtype
        if self.row_shard_dma:
            st = self.shard_tokens
            p_st = self.max_shard_tokens if self.is_asym_row_shard else st
            p_h = shard.world_size * p_st if self.is_asym_row_shard else h
            self.attention_reduce = None
            if self.row_shard_attention:
                self.att_reduce_0 = self.att_reduce_1 = None
                self.cr_att_0 = self.cr_att_1 = None
                kv_cols = self.attention.kv_pack_cols
                kv_factor = kv_cols // 512
                kv_is_separate_dma = bool(kv_runtime is not None and _is_dma_runtime(kv_runtime) and kv_runtime is not runtime)
                kv_separate_dma_fits = False
                if kv_is_separate_dma and self.pipelined_attn in ("full", "mla_wo") and self.pipelined_attn_hc:
                    if kv_cols == 512:
                        dev = s.attention.window_values.device
                        kv_chk_in = (
                            declaration_tensor(examples, "row_shard.kv_dma_chk_in.512", (p_st, 512), torch.bfloat16, dev)
                            if self.is_asym_row_shard
                            else s.attention.window_values[:st]
                        )
                        kv_chk_out = (
                            declaration_tensor(examples, "row_shard.kv_dma_chk_out.512", (p_h, 512), torch.bfloat16, dev)
                            if self.is_asym_row_shard
                            else s.attention.window_values[:h]
                        )
                        kv_separate_dma_fits = PreparedGatherShards.fits(kv_runtime, kv_chk_in, kv_chk_out)
                    elif self.pipelined_attn == "mla_wo" and self.attention.global_kv is not None:
                        if self.defer_cr_mlp1_include_compressors:
                            dev = s.attention.window_values.device
                            max_part_cols = 1024 if self.attention.ratio == 2 else 512
                            part_in_chk = declaration_tensor(
                                examples, f"row_shard.kv_dma_chk_in.{max_part_cols}", (p_st, max_part_cols), torch.bfloat16, dev
                            )
                            part_out_chk = declaration_tensor(
                                examples, f"row_shard.kv_dma_chk_out.{max_part_cols}", (p_h, max_part_cols), torch.bfloat16, dev
                            )
                            kv_separate_dma_fits = PreparedGatherShards.fits(kv_runtime, part_in_chk, part_out_chk)
                self.p2p_kv_gather = bool(
                    self.pipelined_attn in ("full", "mla_wo")
                    and self.pipelined_attn_hc
                    and kv_runtime is not None
                    and (
                        kv_separate_dma_fits
                        or (
                            not self.is_asym_row_shard
                            and kv_cols % 512 == 0
                            and 0 < st * kv_factor <= getattr(kv_runtime, "max_batch_size", 0)
                            and getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) == 512
                        )
                    )
                )
                self.kv_uses_separate_dma = bool(self.p2p_kv_gather and kv_separate_dma_fits)
                self.kv_split_gather = False
                self.kv_p2p_task_0 = self.kv_p2p_task_1 = None
                self.kv_p2p_rank_major = False
                if self.p2p_kv_gather and self.kv_uses_separate_dma:
                    dev = s.attention.window_values.device
                    if kv_cols == 512:
                        if self.is_asym_row_shard:
                            kv_in = declaration_tensor(examples, "row_shard.kv_dma_in.512", (p_st, 512), torch.bfloat16, dev)
                            kv_out_a = declaration_tensor(examples, "row_shard.kv_dma_out_a.512", (p_h, 512), torch.bfloat16, dev)
                            kv_out_b = declaration_tensor(examples, "row_shard.kv_dma_out_b.512", (p_h, 512), torch.bfloat16, dev)
                        else:
                            kv_in = s.attention.window_values[:st]
                            kv_out_a = s.attention.window_values[:h]
                            kv_out_b = s.attention.window_values[h:]
                        raw_kv_0 = PreparedGatherShards(
                            kv_in,
                            kv_out_a,
                            runtime=kv_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".kv_gather.0",
                        )
                        raw_kv_1 = PreparedGatherShards(
                            kv_in,
                            kv_out_b,
                            runtime=kv_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".kv_gather.1",
                        )
                        self.kv_gather_0 = (
                            _AsymGatherShards(raw_kv_0, rank_splits=self.rank_row_splits, padded_shard=p_st)
                            if self.is_asym_row_shard
                            else raw_kv_0
                        )
                        self.kv_gather_1 = (
                            _AsymGatherShards(raw_kv_1, rank_splits=self.rank_row_splits, padded_shard=p_st)
                            if self.is_asym_row_shard
                            else raw_kv_1
                        )
                        self.kv_p2p_rank_major = True
                        if (
                            dev.type == "cuda"
                            and not getattr(raw_kv_0, "single", False)
                            and isinstance(workspace, ScratchArena)
                            and workspace.overlap
                        ):
                            from hyperflare_recipes.components import side_streams

                            if self.is_asym_row_shard and _runtime_supports_scratch_views(kv_runtime):
                                _splits = self.rank_row_splits
                                _sbytes = tuple(s_r * 512 * 2 for s_r in _splits)
                                _p_st = p_st

                                def _make_kv_dma_task(gather_op):
                                    def _run(inputs, outputs):
                                        views = _gather_views3_any(
                                            gather_op,
                                            inputs[0],
                                            cols=512,
                                            rank_splits=_splits,
                                            padded_shard=_p_st,
                                            shard_bytes=_sbytes,
                                        )
                                        try:
                                            _unpad_asym_views3(views, outputs[0], _splits)
                                        finally:
                                            gather_op.runtime.release_all_gather_scratch(plan=gather_op.plan)

                                    return side_streams.register(_run, "ds41-kv-p2p", dev)

                                self.kv_p2p_task_0 = _make_kv_dma_task(raw_kv_0)
                                self.kv_p2p_task_1 = _make_kv_dma_task(raw_kv_1)
                                for plan in self.attention.plans():
                                    workspace.register_parallel(raw_kv_0.plan, plan)
                                    workspace.register_parallel(raw_kv_1.plan, plan)
                            elif not self.is_asym_row_shard:

                                def _make_kv_dma_task(gather_op):
                                    w_sz = shard.world_size

                                    def _run(inputs, outputs):
                                        gather_op.runtime.all_gather(
                                            inputs[0], out=outputs[0].view(w_sz, *inputs[0].shape), plan=gather_op.plan
                                        )

                                    return side_streams.register(_run, "ds41-kv-p2p", dev)

                                self.kv_p2p_task_0 = _make_kv_dma_task(raw_kv_0)
                                self.kv_p2p_task_1 = _make_kv_dma_task(raw_kv_1)
                                for plan in self.attention.plans():
                                    workspace.register_parallel(raw_kv_0.plan, plan)
                                    workspace.register_parallel(raw_kv_1.plan, plan)
                    else:
                        part_cols = (512, 1024, 1024) if self.attention.ratio == 2 else (512, 512)
                        parts_0, parts_1 = [], []
                        for p_idx, p_cols in enumerate(part_cols):
                            if p_idx == 0 and not self.is_asym_row_shard:
                                p_in = s.attention.window_values[:st]
                                p_out_a = s.attention.window_values[:h]
                                p_out_b = s.attention.window_values[h:]
                            else:
                                p_in = declaration_tensor(
                                    examples, f"row_shard.kv_part_in.{p_idx}.{p_cols}", (p_st, p_cols), torch.bfloat16, dev
                                )
                                p_out_a = declaration_tensor(
                                    examples, f"row_shard.kv_part_out_a.{p_idx}.{p_cols}", (p_h, p_cols), torch.bfloat16, dev
                                )
                                p_out_b = declaration_tensor(
                                    examples, f"row_shard.kv_part_out_b.{p_idx}.{p_cols}", (p_h, p_cols), torch.bfloat16, dev
                                )
                            g0 = PreparedGatherShards(
                                p_in,
                                p_out_a,
                                runtime=kv_runtime,
                                coordinator=coordinator,
                                session=session,
                                name=f"{name}.kv_gather.0.p{p_idx}",
                            )
                            g1 = PreparedGatherShards(
                                p_in,
                                p_out_b,
                                runtime=kv_runtime,
                                coordinator=coordinator,
                                session=session,
                                name=f"{name}.kv_gather.1.p{p_idx}",
                            )
                            parts_0.append(
                                _AsymGatherShards(g0, rank_splits=self.rank_row_splits, padded_shard=p_st)
                                if self.is_asym_row_shard
                                else g0
                            )
                            parts_1.append(
                                _AsymGatherShards(g1, rank_splits=self.rank_row_splits, padded_shard=p_st)
                                if self.is_asym_row_shard
                                else g1
                            )
                        self.kv_split_gather = True
                        self.kv_gather_parts_0 = tuple(parts_0)
                        self.kv_gather_parts_1 = tuple(parts_1)
                        self.kv_gather_0 = parts_0[0]
                        self.kv_gather_1 = parts_1[0]
                elif self.p2p_kv_gather:
                    kv_rows = st * kv_factor
                    dev = s.attention.window_values.device
                    kv_in = (
                        s.attention.window_values[:st]
                        if kv_factor == 1
                        else declaration_tensor(
                            examples, f"row_shard.kv_p2p_in.{kv_factor}", (kv_rows, 512), torch.bfloat16, dev
                        )
                    )
                    use_rank_major = bool(
                        kv_factor == 1
                        and _dcp_gather_supports_rank_major_out()
                        and getattr(kv_runtime, "world_size", 1) == shard.world_size
                        and getattr(kv_runtime, "exchange_group", None) is not None
                    )
                    if use_rank_major:
                        kv_full_out = declaration_tensor(examples, "row_shard.kv_full_out.1", (h, 512), torch.bfloat16, dev)
                        self.kv_gather_0 = _PreparedRankMajorKVGather(
                            kv_in,
                            kv_full_out,
                            runtime=kv_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".kv_gather.0",
                        )
                        self.kv_gather_1 = _PreparedRankMajorKVGather(
                            kv_in,
                            kv_full_out,
                            runtime=kv_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".kv_gather.1",
                        )
                        self.kv_p2p_rank_major = True
                    else:
                        kv_cols_out = declaration_tensor(
                            examples,
                            f"row_shard.kv_cols_out.{kv_factor}",
                            (kv_rows, 512 * shard.world_size),
                            torch.bfloat16,
                            dev,
                        )
                        self.kv_gather_0 = PreparedAllGather(
                            kv_in,
                            kv_cols_out,
                            runtime=kv_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".kv_gather.0",
                        )
                        self.kv_gather_1 = PreparedAllGather(
                            kv_in,
                            kv_cols_out,
                            runtime=kv_runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".kv_gather.1",
                        )
                    if (
                        kv_factor == 1
                        and dev.type == "cuda"
                        and not getattr(self.kv_gather_0, "single", False)
                        and isinstance(workspace, ScratchArena)
                        and workspace.overlap
                    ):
                        from hyperflare_recipes.components import side_streams

                        if self.kv_p2p_rank_major:

                            def _make_kv_p2p_task(gather_op):
                                def _run(inputs, outputs):
                                    gather_op.run_eager(inputs[0], outputs[0])

                                return side_streams.register(_run, "ds41-kv-p2p", dev)

                        else:

                            def _make_kv_p2p_task(gather_op):
                                w_sz = shard.world_size
                                st_r = st

                                def _run(inputs, outputs):
                                    wv_cols, wv_full = outputs[0], outputs[1]
                                    gather_op.run_eager(inputs[0], wv_cols)
                                    wv_full.view(w_sz, st_r, 512).copy_(
                                        wv_cols.view(st_r, w_sz, 512).permute(1, 0, 2)
                                    )

                                return side_streams.register(_run, "ds41-kv-p2p", dev)

                        self.kv_p2p_task_0 = _make_kv_p2p_task(self.kv_gather_0)
                        self.kv_p2p_task_1 = _make_kv_p2p_task(self.kv_gather_1)
                        for plan in self.attention.plans():
                            workspace.register_parallel(self.kv_gather_0.plan, plan)
                            workspace.register_parallel(self.kv_gather_1.plan, plan)
                else:
                    self.kv_split_gather = False
                    dev = s.attention.window_values.device
                    if kv_cols == 512:
                        if self.is_asym_row_shard:
                            kv_in = declaration_tensor(examples, "row_shard.kv_pack_in.512", (p_st, 512), torch.bfloat16, dev)
                            kv_out_a = declaration_tensor(
                                examples, "row_shard.kv_pack_out_a.512", (p_h, 512), torch.bfloat16, dev
                            )
                            kv_out_b = declaration_tensor(
                                examples, "row_shard.kv_pack_out_b.512", (p_h, 512), torch.bfloat16, dev
                            )
                        else:
                            kv_in = s.attention.window_values[:st]
                            kv_out_a = s.attention.window_values[:h]
                            kv_out_b = s.attention.window_values[h:]
                    else:
                        kv_in = declaration_tensor(
                            examples, f"row_shard.kv_pack_in.{kv_cols}", (p_st, kv_cols), torch.bfloat16, dev
                        )
                        kv_out_a = declaration_tensor(
                            examples, f"row_shard.kv_pack_out_a.{kv_cols}", (p_h, kv_cols), torch.bfloat16, dev
                        )
                        kv_out_b = declaration_tensor(
                            examples, f"row_shard.kv_pack_out_b.{kv_cols}", (p_h, kv_cols), torch.bfloat16, dev
                        )
                    self.kv_gather_0 = PreparedGatherShards(
                        kv_in,
                        kv_out_a,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".kv_gather.0",
                    )
                    self.kv_gather_1 = PreparedGatherShards(
                        kv_in,
                        kv_out_b,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".kv_gather.1",
                    )
            else:
                self.attn_gather_0 = PreparedGatherShards(
                    s.attention_hc.normalized[:st] if attn_gather_in is None else attn_gather_in,
                    s.attention_hc.normalized[:h] if attn_gather_out is None else attn_gather_out,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attn_gather.0",
                )
                self.attn_gather_1 = PreparedGatherShards(
                    s.attention_hc.normalized[:st] if attn_gather_in is None else attn_gather_in,
                    s.attention_hc.normalized[h:] if attn_gather_out is None else attn_gather_out,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attn_gather.1",
                )
                self.att_reduce_0 = PreparedReduceScatter(
                    s.attention.output[:h],
                    s.attention_output[:st],
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attention_rs.0",
                )
                self.att_reduce_1 = PreparedReduceScatter(
                    s.attention.output[h:],
                    s.attention_output[:st],
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attention_rs.1",
                )
            ffn_hc_scratch = s.ffn_hc.rows(st)
            self.ffn_hc = PreparedMHC(
                (s.attention_output[:st], s.attention_hc.residual[:st], s.attention_hc.post[:st], s.attention_hc.comb[:st]),
                _mhc_weights(weights, "ffn", "ffn_norm"),
                ffn_hc_scratch,
                session=session,
                name=local_name + ".ffn_hc",
                workspace=workspace,
                pre_mix=s.attn_mix[:st],
                pre_out=s.pre_mix[:st],
                **({"in_place_post_pre": True} if st >= POST_PRE_INPLACE_MIN_TOKENS else {}),
                **options,
            )
            self.router_projection = UnquantizedProjection(
                ffn_hc_scratch.normalized, weights.experts.router, s.router_logits[:st], session=session, name=local_name + ".router"
            )
            router_scratch = s.router.rows(st)
            self.router = PreparedRouter(
                s.router_logits[:st],
                router_scratch,
                session=session,
                name=local_name + ".topk",
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"],
                correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:st],
                num_valid_tokens=metadata.live_counts[:1],
            )
            dev = ffn_hc_scratch.normalized.device
            top_k = router_scratch.ids.shape[1]
            route_bf16_cols = 4 * top_k
            use_mxfp8_gather = False
            ffn_experts_source = s.ffn_hc.normalized[:h]
            ffn_experts_scales = None
            ffn_shared_encoded = None
            if dev.type == "cuda" and st % 128 == 0 and h % 128 == 0 and ffn_hc_scratch.normalized.shape[1] % 128 == 0:
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from hyperflare_recipes.components import sm103_projection

                experts_plan = getattr(weights.experts.experts, "plan", None)
                quant_modes = getattr(getattr(experts_plan, "_impl", None), "quant_modes", ())
                if (
                    not sm103_projection.is_sm103(dev)
                    and isinstance(weights.experts.shared.gate_up, MXFP8LinearWeight)
                    and "w4a8_mx" in quant_modes
                    and not has_trellismx_p8_attachment(weights.experts.experts)
                ):
                    from b12x.quantization import mxfp8

                    local_shapes = mxfp8.dense_rows_storage_shapes(st, ffn_hc_scratch.normalized.shape[1])
                    full_shapes = mxfp8.dense_rows_storage_shapes(h, s.ffn_hc.normalized.shape[1])
                    local_vals = declaration_tensor(examples, "row_shard.ffn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard.ffn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard.ffn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard.ffn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard.ffn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard.ffn_full_smma", full_shapes[2], torch.uint8, dev)
                    vals_bf16_cols = ffn_hc_scratch.normalized.shape[1] // 2
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    packed_bf16_cols = vals_bf16_cols + scale_bf16_cols + route_bf16_cols
                    local_packed = declaration_tensor(
                        examples, "row_shard.ffn_local_packed", (p_st, packed_bf16_cols), torch.bfloat16, dev
                    )
                    full_packed = declaration_tensor(
                        examples, "row_shard.ffn_full_packed", (p_h, packed_bf16_cols), torch.bfloat16, dev
                    )
                    packed_fits = PreparedGatherShards.fits(runtime, local_packed, full_packed)
                    local_meta = declaration_tensor(
                        examples, "row_shard.ffn_local_meta", (p_st, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev
                    )
                    full_meta = declaration_tensor(
                        examples, "row_shard.ffn_full_meta", (p_h, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev
                    )
                    split_fits = (
                        not self.is_asym_row_shard
                        and PreparedGatherShards.fits(runtime, local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16))
                        and PreparedGatherShards.fits(runtime, local_meta, full_meta)
                    )
                    if packed_fits or split_fits:
                        use_mxfp8_gather = True
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.ffn_local_shapes = local_shapes
                        self.ffn_meta_scale_cols = scale_bf16_cols
                        self.ffn_vals_bf16_cols = vals_bf16_cols
                        self.ffn_top_k = top_k
                        if packed_fits:
                            self.ffn_packed_gather = True
                            self.ffn_packed_0 = PreparedGatherShards(
                                local_packed,
                                full_packed,
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=name + ".ffn_packed.0",
                            )
                            self.ffn_packed_1 = PreparedGatherShards(
                                local_packed,
                                full_packed,
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=name + ".ffn_packed.1",
                            )
                        else:
                            self.ffn_quantizer_plan = mxfp8.plan(
                                mxfp8.query_from_call(
                                    ffn_hc_scratch.normalized,
                                    local_encoded.values,
                                    local_encoded.scale_rows,
                                    local_encoded.scale_mma,
                                    min_amax=0.0,
                                )
                            )
                            src_norm = ffn_hc_scratch.normalized
                            declare(
                                session,
                                (
                                    self.ffn_quantizer_plan.request(
                                        name=local_name + ".ffn_quant",
                                        prepare_call=lambda state, src=src_norm, enc=local_encoded: PreparedCall(
                                            run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma),
                                            owners=(src, enc),
                                        ),
                                    ),
                                ),
                            )
                            self.ffn_vals_0 = PreparedGatherShards(
                                local_vals.view(torch.bfloat16),
                                full_vals.view(torch.bfloat16),
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=name + ".ffn_vals.0",
                            )
                            self.ffn_vals_1 = PreparedGatherShards(
                                local_vals.view(torch.bfloat16),
                                full_vals.view(torch.bfloat16),
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=name + ".ffn_vals.1",
                            )
                            self.ffn_meta_0 = PreparedGatherShards(
                                local_meta,
                                full_meta,
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=name + ".ffn_meta.0",
                            )
                            self.ffn_meta_1 = PreparedGatherShards(
                                local_meta,
                                full_meta,
                                runtime=runtime,
                                coordinator=coordinator,
                                session=session,
                                name=name + ".ffn_meta.1",
                            )
                        ffn_experts_source = full_vals
                        ffn_experts_scales = full_srows
                        ffn_shared_encoded = full_encoded
            if not use_mxfp8_gather:
                local_meta = declaration_tensor(examples, "row_shard.ffn_route_local_meta", (st, route_bf16_cols), torch.bfloat16, dev)
                full_meta = declaration_tensor(examples, "row_shard.ffn_route_full_meta", (h, route_bf16_cols), torch.bfloat16, dev)
                self.ffn_vals_0 = PreparedGatherShards(
                    ffn_hc_scratch.normalized,
                    s.ffn_hc.normalized[:h],
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".ffn_vals.0",
                )
                self.ffn_vals_1 = PreparedGatherShards(
                    ffn_hc_scratch.normalized,
                    s.ffn_hc.normalized[h:],
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".ffn_vals.1",
                )
                self.ffn_meta_0 = PreparedGatherShards(
                    local_meta,
                    full_meta,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".ffn_meta.0",
                )
                self.ffn_meta_1 = PreparedGatherShards(
                    local_meta,
                    full_meta,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".ffn_meta.1",
                )
            shared_overlap_active = bool(
                prefill_pol.prefill_shared_overlap
                and mode == "prefill"
                and device.type == "cuda"
                and isinstance(workspace, ScratchArena)
                and workspace.overlap
            )
            self._preinit_scatter_requested = bool(
                prefill_pol.prefill_shared_preinit_scatter and self.row_shard_dma and shared_overlap_active
            )
            shared_native_strided_a = _mxfp8_mm_bases_supports_strided_a()
            self._shared_native_strided_a = shared_native_strided_a
            self._strided_ffn_a_requested = bool(
                prefill_pol.prefill_strided_ffn_a
                and self.ffn_packed_gather
                and mode == "prefill"
                and device.type == "cuda"
                and (shared_overlap_active or shared_native_strided_a)
            )
            self.prefill_shared_preinit_scatter = False
            self.ffn_strided_a = False
            dma_reserve_sms = (
                _collective_reserve_sms(runtime, moe_reserve_sms=prefill_pol.moe_reserve_sms)
                if reserve_sms is None
                else reserve_sms
            )
            self.experts = PreparedRoutedExperts(
                ffn_experts_source,
                weights.experts.experts,
                s.router.ids[:h],
                s.router.weights[:h],
                s.routed[:h],
                session=session,
                name=name + ".experts",
                workspace=workspace,
                router_plan=self.router.plan,
                a_scales=ffn_experts_scales,
                reserve_sms=dma_reserve_sms,
                skip_zero_scatter=self._preinit_scatter_requested,
                async_csf_decode=bool(prefill_pol.async_csf_decode),
            )
            shared_scratch = s.shared.rows(h)
            self.shared = PreparedMLP(
                s.ffn_hc.normalized[:h],
                weights.experts.shared,
                shared_scratch.gate_up,
                shared_scratch.intermediate,
                shared_scratch.output,
                session=session,
                name=name + ".shared",
                workspace=workspace,
                swiglu_limit=text["swiglu_limit"],
                round_silu=False,
                activation_mode="auto",
                encoded=ffn_shared_encoded,
                strided_a=bool(self._strided_ffn_a_requested and shared_native_strided_a),
            )
            self.concurrent_shared = None
            if shared_overlap_active:
                from hyperflare_recipes.components import side_streams

                shared_parallel = tuple(
                    p for p in (self.experts.plan, getattr(self.experts, "scale_plan", None)) if p is not None
                )
                if shared_parallel:
                    self.concurrent_shared = ConcurrentSharedExpert(
                        self.shared,
                        parallel_plans=shared_parallel,
                        session=session,
                        workspace=workspace,
                        defer_launch=False,
                        stream=side_streams.side_stream(device, "ds41-prefill-shared"),
                        accept_external_encoded=ffn_shared_encoded is not None,
                        stage_strided_external_a=bool(self._strided_ffn_a_requested and not shared_native_strided_a),
                    )
            self.mlp_reduce = None
            if self.is_asym_row_shard:
                rs_in_0 = (
                    s.mlp_partial[:p_h]
                    if p_h <= s.mlp_partial.shape[0]
                    else declaration_tensor(
                        examples, "row_shard.asym_buf_5120_full", (p_h, s.mlp_partial.shape[1]), s.mlp_partial.dtype, device
                    )
                )
                rs_out = (
                    s.mlp_output[:p_st]
                    if p_st <= s.mlp_output.shape[0]
                    else declaration_tensor(
                        examples, "row_shard.asym_buf_5120_shard", (p_st, s.mlp_output.shape[1]), s.mlp_output.dtype, device
                    )
                )
                self.mlp_reduce_0 = PreparedReduceScatter(
                    rs_in_0, rs_out, runtime=runtime, coordinator=coordinator, session=session, name=name + ".mlp_rs.0"
                )
                self.mlp_reduce_1 = PreparedReduceScatter(
                    rs_in_0, rs_out, runtime=runtime, coordinator=coordinator, session=session, name=name + ".mlp_rs.1"
                )
            else:
                self.mlp_reduce_0 = PreparedReduceScatter(
                    s.mlp_partial[:h],
                    s.mlp_output[:st],
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".mlp_rs.0",
                )
                self.mlp_reduce_1 = PreparedReduceScatter(
                    s.mlp_partial[h:],
                    s.mlp_output[:st],
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".mlp_rs.1",
                )
            if self.pace_mlp_b and not self.is_asym_row_shard and st % 2 == 0 and h % 2 == 0:
                if prefill_pol.defer_cr_mlp1_zero_copy and _prepared_rs_supports_piece_slice(PreparedReduceScatter, runtime):
                    self.mlp_reduce_1a = PreparedReduceScatter(
                        s.mlp_partial[h:],
                        s.mlp_output[:st],
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".mlp_rs.1a",
                        piece_slice=(0, 2),
                    )
                    self.mlp_reduce_1b = PreparedReduceScatter(
                        s.mlp_partial[h:],
                        s.mlp_output[:st],
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".mlp_rs.1b",
                        piece_slice=(1, 2),
                    )
                    self.pace_mlp_b_zero_copy = True
                else:
                    h_half, st_half = h // 2, st // 2
                    self.mlp_reduce_1a = PreparedReduceScatter(
                        s.mlp_partial[h : h + h_half],
                        s.mlp_output[:st_half],
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".mlp_rs.1a",
                    )
                    self.mlp_reduce_1b = PreparedReduceScatter(
                        s.mlp_partial[h + h_half :],
                        s.mlp_output[:st_half],
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".mlp_rs.1b",
                    )
            self.post = (
                None
                if defer_post
                else PreparedMHCPost(
                    s.mlp_output[:st],
                    ffn_hc_scratch.residual,
                    ffn_hc_scratch.post,
                    ffn_hc_scratch.comb,
                    s.residual[:st],
                    session=session,
                    name=local_name + ".post",
                )
            )
            shard_prep_plans = tuple(
                p
                for p in (
                    getattr(self.ffn_hc, "plan", None),
                    self.router_projection.plan,
                    self.router.plan,
                    self.ffn_quantizer_plan,
                )
                if p is not None
            )
            self.shard_prep_plans = shard_prep_plans
            ffn_compute_plans = tuple(
                p
                for p in (
                    self.experts.plan,
                    getattr(self.experts, "scale_plan", None),
                    self.shared.up_projection.plan,
                    getattr(self.shared.up_projection, "quantizer_plan", None),
                    self.shared.activation_plan,
                    self.shared.down_projection.plan,
                    getattr(self.shared.down_projection, "quantizer_plan", None),
                )
                if p is not None
            )
            self.ffn_compute_plans = ffn_compute_plans
            attn_parallel = list(self.attention.plans())
            if getattr(self.attention_hc, "plan", None) is not None:
                attn_parallel.append(self.attention_hc.plan)
            if self.attn_quantizer_plan is not None:
                attn_parallel.append(self.attn_quantizer_plan)
            if self.incoming_post is not None and getattr(self.incoming_post, "plan", None) is not None:
                attn_parallel.append(self.incoming_post.plan)
            if self.engram is not None and getattr(self.engram, "mix_plan", None) is not None:
                attn_parallel.append(self.engram.mix_plan)
            if self.engram is not None and getattr(self.engram, "mix_blocks4_plan", None) is not None:
                attn_parallel.append(self.engram.mix_blocks4_plan)
            if self.engram is not None and getattr(self.engram, "projection_half", None) is not None:
                attn_parallel.extend(self.engram.projection_plans(half=True))
            if self.row_shard_attention:
                if self.p2p_kv_gather:
                    kv1_plans = (
                        tuple(g.plan for g in self.kv_gather_parts_1)
                        if getattr(self, "kv_split_gather", False)
                        else (self.kv_gather_1.plan,)
                    )
                    if isinstance(workspace, ScratchArena) and workspace.overlap:
                        for kv1_p in kv1_plans:
                            for sp in shard_prep_plans:
                                workspace.register_parallel(kv1_p, sp)
                    ffn0_parallel = (*attn_parallel, *kv1_plans, *shard_prep_plans)
                else:
                    raw_cr_kv0 = _make_concurrent(
                        ConcurrentGatherShards,
                        self.kv_gather_0,
                        workspace=workspace,
                        session=session,
                        parallel_plans=attn_parallel,
                        copy_input=False,
                    )
                    raw_cr_kv1 = _make_concurrent(
                        ConcurrentGatherShards,
                        self.kv_gather_1,
                        workspace=workspace,
                        session=session,
                        parallel_plans=(*attn_parallel, *shard_prep_plans),
                        copy_input=False,
                    )
                    self.cr_kv_gather_0 = (
                        _AsymConcurrentGatherShards(raw_cr_kv0, rank_splits=self.rank_row_splits, padded_shard=p_st)
                        if self.is_asym_row_shard
                        else raw_cr_kv0
                    )
                    self.cr_kv_gather_1 = (
                        _AsymConcurrentGatherShards(raw_cr_kv1, rank_splits=self.rank_row_splits, padded_shard=p_st)
                        if self.is_asym_row_shard
                        else raw_cr_kv1
                    )
                    kv_ratio = getattr(self.attention, "ratio", 0)
                    if (
                        prefill_pol.comp_views3
                        and shard.world_size == 3
                        and self.pipelined_attn == "mla_wo"
                        and self.attention.global_kv is not None
                        and ((kv_ratio == 2 and kv_cols == 2560) or (kv_ratio > 0 and kv_cols == 1024))
                        and getattr(self.kv_gather_0, "dma", False)
                        and _runtime_supports_scratch_views(self.kv_gather_0.runtime)
                    ):
                        self._kv_views3_op_0 = _KVViews3Op(
                            self.kv_gather_0,
                            kv_cols=kv_cols,
                            rank_splits=self.rank_row_splits if self.is_asym_row_shard else None,
                        )
                        self._kv_views3_op_1 = _KVViews3Op(
                            self.kv_gather_1,
                            kv_cols=kv_cols,
                            rank_splits=self.rank_row_splits if self.is_asym_row_shard else None,
                        )
                        self.kv_comp_views3 = True
                    ffn0_parallel = (*attn_parallel, *shard_prep_plans)
            else:
                engram_half_plans = (
                    self.engram.projection_plans(half=True)
                    if self.engram is not None and getattr(self.engram, "projection_half", None) is not None
                    else ()
                )
                self.cr_attn_gather_0 = _make_concurrent(
                    ConcurrentGatherShards,
                    self.attn_gather_0,
                    workspace=workspace,
                    session=session,
                    parallel_plans=tuple(
                        p for p in (self.attention_hc.plan, self.attn_quantizer_plan, *engram_half_plans) if p is not None
                    ),
                    copy_input=False,
                )
                if self.pipelined_attn == "full":
                    self.cr_attn_gather_1 = _make_concurrent(
                        ConcurrentGatherShards,
                        self.attn_gather_1,
                        workspace=workspace,
                        session=session,
                        parallel_plans=attn_parallel,
                        copy_input=False,
                    )
                self.cr_att_0 = _make_concurrent(
                    ConcurrentReduceScatter,
                    self.att_reduce_0,
                    workspace=workspace,
                    session=session,
                    parallel_plans=attn_parallel,
                    copy_input=False,
                )
                self.cr_att_1 = _make_concurrent(
                    ConcurrentReduceScatter,
                    self.att_reduce_1,
                    workspace=workspace,
                    session=session,
                    parallel_plans=shard_prep_plans,
                    copy_input=False,
                )
                ffn0_parallel = shard_prep_plans
            if self.ffn_packed_gather:
                raw_cr_fp0 = _make_concurrent(
                    ConcurrentGatherShards,
                    self.ffn_packed_0,
                    workspace=workspace,
                    session=session,
                    parallel_plans=ffn0_parallel,
                    copy_input=False,
                )
                raw_cr_fp1 = _make_concurrent(
                    ConcurrentGatherShards,
                    self.ffn_packed_1,
                    workspace=workspace,
                    session=session,
                    parallel_plans=ffn_compute_plans,
                    copy_input=False,
                )
                self.cr_ffn_packed_0 = (
                    _AsymConcurrentGatherShards(raw_cr_fp0, rank_splits=self.rank_row_splits, padded_shard=p_st)
                    if self.is_asym_row_shard
                    else raw_cr_fp0
                )
                self.cr_ffn_packed_1 = (
                    _AsymConcurrentGatherShards(raw_cr_fp1, rank_splits=self.rank_row_splits, padded_shard=p_st)
                    if self.is_asym_row_shard
                    else raw_cr_fp1
                )
                if (
                    prefill_pol.ffn_packed_views3
                    and shard.world_size == 3
                    and h % 128 == 0
                    and getattr(self.ffn_packed_0, "dma", False)
                    and _runtime_supports_scratch_views(self.ffn_packed_0.runtime)
                ):
                    self._ffn_views3_op_0 = _FFNPackedViews3Op(
                        self.ffn_packed_0,
                        hidden=2 * self.ffn_vals_bf16_cols,
                        top_k=self.ffn_top_k,
                        rank_splits=self.rank_row_splits if self.is_asym_row_shard else None,
                    )
                    self._ffn_views3_op_1 = _FFNPackedViews3Op(
                        self.ffn_packed_1,
                        hidden=2 * self.ffn_vals_bf16_cols,
                        top_k=self.ffn_top_k,
                        rank_splits=self.rank_row_splits if self.is_asym_row_shard else None,
                    )
                    self.ffn_packed_views3 = True
            else:
                self.cr_ffn_vals_0 = _make_concurrent(
                    ConcurrentGatherShards,
                    self.ffn_vals_0,
                    workspace=workspace,
                    session=session,
                    parallel_plans=ffn0_parallel,
                    copy_input=False,
                )
                self.cr_ffn_meta_0 = _make_concurrent(
                    ConcurrentGatherShards,
                    self.ffn_meta_0,
                    workspace=workspace,
                    session=session,
                    parallel_plans=ffn0_parallel,
                    copy_input=False,
                )
                self.cr_ffn_vals_1 = _make_concurrent(
                    ConcurrentGatherShards,
                    self.ffn_vals_1,
                    workspace=workspace,
                    session=session,
                    parallel_plans=ffn_compute_plans,
                    copy_input=False,
                )
                self.cr_ffn_meta_1 = _make_concurrent(
                    ConcurrentGatherShards,
                    self.ffn_meta_1,
                    workspace=workspace,
                    session=session,
                    parallel_plans=ffn_compute_plans,
                    copy_input=False,
                )
            raw_cr_mlp0 = _make_concurrent(
                ConcurrentReduceScatter,
                self.mlp_reduce_0,
                workspace=workspace,
                session=session,
                parallel_plans=ffn_compute_plans,
                copy_input=False,
            )
            raw_cr_mlp1 = _make_concurrent(
                ConcurrentReduceScatter,
                self.mlp_reduce_1,
                workspace=workspace,
                session=session,
                parallel_plans=(self.post.plan,) if self.post is not None else ffn_compute_plans,
                copy_input=False,
            )
            self.cr_mlp_0 = (
                _AsymConcurrentReduceScatter(raw_cr_mlp0, rank_splits=self.rank_row_splits, local_shard=st, padded_shard=p_st)
                if self.is_asym_row_shard
                else raw_cr_mlp0
            )
            self.cr_mlp_1 = (
                _AsymConcurrentReduceScatter(raw_cr_mlp1, rank_splits=self.rank_row_splits, local_shard=st, padded_shard=p_st)
                if self.is_asym_row_shard
                else raw_cr_mlp1
            )
            self.kv_sep_from_mlp = bool(
                getattr(self, "kv_gather_0", None) is not None
                and getattr(self, "cr_mlp_1", None) is not None
                and getattr(self.kv_gather_0, "runtime", None) is not getattr(getattr(self.cr_mlp_1, "reduce", None), "runtime", None)
            )
            if self.mlp_reduce_1a is not None and self.mlp_reduce_1b is not None:
                mlp1_parallel = (self.post.plan,) if self.post is not None else ffn_compute_plans
                self.cr_mlp_1a = _make_concurrent(
                    ConcurrentReduceScatter,
                    self.mlp_reduce_1a,
                    workspace=workspace,
                    session=session,
                    parallel_plans=mlp1_parallel,
                    copy_input=False,
                )
                self.cr_mlp_1b = _make_concurrent(
                    ConcurrentReduceScatter,
                    self.mlp_reduce_1b,
                    workspace=workspace,
                    session=session,
                    parallel_plans=mlp1_parallel,
                    copy_input=False,
                )
        elif self.row_shard_roce:
            st = self.shard_tokens
            self.att_reduce_0 = self.att_reduce_1 = self.mlp_reduce_0 = self.mlp_reduce_1 = None
            self.cr_att_0 = self.cr_att_1 = self.cr_mlp_0 = self.cr_mlp_1 = None
            if self.row_shard_attn:
                self.attn_gather = None
                self.attention_reduce = None
            else:
                self.attn_gather = PreparedGatherShards(
                    s.attention_hc.normalized[:st],
                    s.attention_hc.normalized,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attn_gather",
                )
                self.attention_reduce = PreparedReduceScatter(
                    s.attention.output,
                    s.attention_output[:st],
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".attention_rs",
                )
            ffn_hc_scratch = s.ffn_hc.rows(st)
            self.ffn_hc = PreparedMHC(
                (s.attention_output[:st], s.attention_hc.residual[:st], s.attention_hc.post[:st], s.attention_hc.comb[:st]),
                _mhc_weights(weights, "ffn", "ffn_norm"),
                ffn_hc_scratch,
                session=session,
                name=name + ".ffn_hc",
                workspace=workspace,
                pre_mix=s.attn_mix[:st],
                pre_out=s.pre_mix[:st],
                **({"in_place_post_pre": True} if st >= POST_PRE_INPLACE_MIN_TOKENS else {}),
                **options,
            )
            self.router_projection = UnquantizedProjection(
                ffn_hc_scratch.normalized, weights.experts.router, s.router_logits[:st], session=session, name=name + ".router"
            )
            router_scratch = s.router.rows(st)
            self.router = PreparedRouter(
                s.router_logits[:st],
                router_scratch,
                session=session,
                name=name + ".topk",
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"],
                correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:st],
                num_valid_tokens=metadata.live_counts[:1],
            )
            dev = ffn_hc_scratch.normalized.device
            top_k = router_scratch.ids.shape[1]
            route_bf16_cols = 4 * top_k
            use_mxfp8_gather = False
            ffn_experts_source = s.ffn_hc.normalized
            ffn_experts_scales = None
            ffn_shared_encoded = None
            if dev.type == "cuda" and st % 128 == 0 and tokens % 128 == 0 and ffn_hc_scratch.normalized.shape[1] % 128 == 0:
                from b12x.gemm.blockscaled import MXFP8LinearWeight
                from hyperflare_recipes.components import sm103_projection

                experts_plan = getattr(weights.experts.experts, "plan", None)
                quant_modes = getattr(getattr(experts_plan, "_impl", None), "quant_modes", ())
                if (
                    not sm103_projection.is_sm103(dev)
                    and isinstance(weights.experts.shared.gate_up, MXFP8LinearWeight)
                    and "w4a8_mx" in quant_modes
                    and not has_trellismx_p8_attachment(weights.experts.experts)
                ):
                    from b12x.quantization import mxfp8

                    local_shapes = mxfp8.dense_rows_storage_shapes(st, ffn_hc_scratch.normalized.shape[1])
                    full_shapes = mxfp8.dense_rows_storage_shapes(tokens, s.ffn_hc.normalized.shape[1])
                    local_vals = declaration_tensor(examples, "row_shard_roce.ffn_local_vals", local_shapes[0], torch.float8_e4m3fn, dev)
                    local_srows = declaration_tensor(examples, "row_shard_roce.ffn_local_srows", local_shapes[1], torch.uint8, dev)
                    local_smma = declaration_tensor(examples, "row_shard_roce.ffn_local_smma", local_shapes[2], torch.uint8, dev)
                    full_vals = declaration_tensor(examples, "row_shard_roce.ffn_full_vals", full_shapes[0], torch.float8_e4m3fn, dev)
                    full_srows = declaration_tensor(examples, "row_shard_roce.ffn_full_srows", full_shapes[1], torch.uint8, dev)
                    full_smma = declaration_tensor(examples, "row_shard_roce.ffn_full_smma", full_shapes[2], torch.uint8, dev)
                    scale_bf16_cols = local_srows.view(st, -1).view(torch.bfloat16).shape[1]
                    local_meta = declaration_tensor(
                        examples, "row_shard_roce.ffn_local_meta", (st, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev
                    )
                    full_meta = declaration_tensor(
                        examples, "row_shard_roce.ffn_full_meta", (tokens, scale_bf16_cols + route_bf16_cols), torch.bfloat16, dev
                    )
                    if (
                        PreparedGatherShards.fits(runtime, local_vals.view(torch.bfloat16), full_vals.view(torch.bfloat16))
                        and PreparedGatherShards.fits(runtime, local_meta, full_meta)
                    ):
                        use_mxfp8_gather = True
                        local_encoded = mxfp8.dense_rows_from_bases(local_vals, local_srows, local_smma)
                        full_encoded = mxfp8.dense_rows_from_bases(full_vals, full_srows, full_smma)
                        self.ffn_local_shapes = local_shapes
                        self.ffn_meta_scale_cols = scale_bf16_cols
                        self.ffn_quantizer_plan = mxfp8.plan(
                            mxfp8.query_from_call(
                                ffn_hc_scratch.normalized,
                                local_encoded.values,
                                local_encoded.scale_rows,
                                local_encoded.scale_mma,
                                min_amax=0.0,
                            )
                        )
                        src_norm = ffn_hc_scratch.normalized
                        declare(
                            session,
                            (
                                self.ffn_quantizer_plan.request(
                                    name=name + ".ffn_quant",
                                    prepare_call=lambda state, src=src_norm, enc=local_encoded: PreparedCall(
                                        run=lambda: state.run(src, enc.values, enc.scale_rows, enc.scale_mma),
                                        owners=(src, enc),
                                    ),
                                ),
                            ),
                        )
                        self.ffn_vals_gather = PreparedGatherShards(
                            local_vals.view(torch.bfloat16),
                            full_vals.view(torch.bfloat16),
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".ffn_vals",
                        )
                        self.ffn_meta_gather = PreparedGatherShards(
                            local_meta,
                            full_meta,
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".ffn_meta",
                        )
                        ffn_experts_source = full_vals
                        ffn_experts_scales = full_srows
                        ffn_shared_encoded = full_encoded
            if not use_mxfp8_gather:
                local_meta = declaration_tensor(examples, "row_shard_roce.ffn_route_local_meta", (st, route_bf16_cols), torch.bfloat16, dev)
                full_meta = declaration_tensor(examples, "row_shard_roce.ffn_route_full_meta", (tokens, route_bf16_cols), torch.bfloat16, dev)
                self.ffn_vals_gather = PreparedGatherShards(
                    ffn_hc_scratch.normalized,
                    s.ffn_hc.normalized,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".ffn_vals",
                )
                self.ffn_meta_gather = PreparedGatherShards(
                    local_meta,
                    full_meta,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name + ".ffn_meta",
                )
            roce_reserve_sms = _roce_reserve_sms(runtime) if workspace.overlap else 0
            self.experts = PreparedRoutedExperts(
                ffn_experts_source,
                weights.experts.experts,
                s.router.ids,
                s.router.weights,
                s.routed,
                session=session,
                name=name + ".experts",
                workspace=workspace,
                router_plan=self.router.plan,
                a_scales=ffn_experts_scales,
                reserve_sms=roce_reserve_sms,
            )
            self.shared = PreparedMLP(
                s.ffn_hc.normalized,
                weights.experts.shared,
                s.shared.gate_up,
                s.shared.intermediate,
                s.shared.output,
                session=session,
                name=name + ".shared",
                workspace=workspace,
                swiglu_limit=text["swiglu_limit"],
                round_silu=False,
                activation_mode="auto",
                encoded=ffn_shared_encoded,
            )
            self.concurrent_shared = None
            self.ffn_compute_plans = tuple(
                p
                for p in (
                    self.experts.plan,
                    getattr(self.experts, "scale_plan", None),
                    self.shared.up_projection.plan,
                    getattr(self.shared.up_projection, "quantizer_plan", None),
                    self.shared.activation_plan,
                    self.shared.down_projection.plan,
                    getattr(self.shared.down_projection, "quantizer_plan", None),
                )
                if p is not None
            )
            self.cr_ffn_vals = None
            if isinstance(workspace, ScratchArena) and workspace.overlap and not self.ffn_vals_gather.single:
                router_plans = tuple(p for p in (self.router_projection.plan, self.router.plan) if p is not None)
                if router_plans:
                    self.cr_ffn_vals = _make_concurrent(
                        ConcurrentGatherShards,
                        self.ffn_vals_gather,
                        workspace=workspace,
                        session=session,
                        parallel_plans=router_plans,
                        copy_input=False,
                    )
            self.mlp_reduce = PreparedReduceScatter(
                s.mlp_partial, s.mlp_output[:st], runtime=runtime, coordinator=coordinator, session=session, name=name + ".mlp_rs"
            )
            self.post = (
                None
                if defer_post
                else PreparedMHCPost(
                    s.mlp_output[:st],
                    ffn_hc_scratch.residual,
                    ffn_hc_scratch.post,
                    ffn_hc_scratch.comb,
                    s.residual[:st],
                    session=session,
                    name=name + ".post",
                )
            )
        elif self.pipelined_ffn:
            self.attention_reduce = None
            h_pad = self.half_pad_tokens
            if h_pad == h:
                att_in_0, att_out_0 = s.attention.output[:h], s.attention_output[:h]
                att_in_1, att_out_1 = s.attention.output[h:], s.attention_output[h:]
                mlp_in_0, mlp_out_0 = s.mlp_partial[:h], s.mlp_output[:h]
                mlp_in_1, mlp_out_1 = s.mlp_partial[h:], s.mlp_output[h:]
            else:
                att_in_0, att_out_0 = s.attention.output[:h_pad], s.attention_output[:h_pad]
                att_in_1, att_out_1 = att_in_0, att_out_0
                mlp_in_0, mlp_out_0 = s.mlp_partial[:h_pad], s.mlp_output[:h_pad]
                mlp_in_1, mlp_out_1 = mlp_in_0, mlp_out_0
            self.att_reduce_0 = PreparedAllReduce(
                att_in_0, att_out_0, runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_reduce.0"
            )
            self.att_reduce_1 = PreparedAllReduce(
                att_in_1, att_out_1, runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_reduce.1"
            )
            ffn_hc_scratch = s.ffn_hc.rows(h)
            self.ffn_hc = PreparedMHC(
                (s.attention_output[:h], s.attention_hc.residual[:h], s.attention_hc.post[:h], s.attention_hc.comb[:h]),
                _mhc_weights(weights, "ffn", "ffn_norm"),
                ffn_hc_scratch,
                session=session,
                name=name + ".ffn_hc",
                workspace=workspace,
                pre_mix=s.attn_mix[:h],
                pre_out=s.pre_mix[:h],
                **({"in_place_post_pre": True} if h >= POST_PRE_INPLACE_MIN_TOKENS else {}),
                **options,
            )
            self.router_projection = UnquantizedProjection(
                ffn_hc_scratch.normalized, weights.experts.router, s.router_logits[:h], session=session, name=name + ".router"
            )
            router_scratch = s.router.rows(h)
            self.has_valid_tokens = getattr(metadata, "live_counts", None) is not None
            self.router = PreparedRouter(
                s.router_logits[:h],
                router_scratch,
                session=session,
                name=name + ".topk",
                score_func=text["scoring_func"],
                renormalize=text["norm_topk_prob"],
                routed_scaling_factor=text["routed_scaling_factor"],
                correction_bias=weights.experts.correction,
                image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                image_mask=None if self.image_mask is None else self.image_mask[:h],
                num_valid_tokens=metadata.live_counts[:1] if self.has_valid_tokens else None,
            )
            pipelined_reserve_sms = (
                _collective_reserve_sms(runtime, moe_reserve_sms=prefill_pol.moe_reserve_sms)
                if reserve_sms is None
                else reserve_sms
            )
            self.experts = PreparedRoutedExperts(
                ffn_hc_scratch.normalized,
                weights.experts.experts,
                router_scratch.ids,
                router_scratch.weights,
                s.routed[:h],
                session=session,
                name=name + ".experts",
                workspace=workspace,
                router_plan=self.router.plan,
                reserve_sms=pipelined_reserve_sms,
            )
            shared_scratch = s.shared.rows(h)
            self.shared = PreparedMLP(
                ffn_hc_scratch.normalized,
                weights.experts.shared,
                shared_scratch.gate_up,
                shared_scratch.intermediate,
                shared_scratch.output,
                session=session,
                name=name + ".shared",
                workspace=workspace,
                swiglu_limit=text["swiglu_limit"],
                round_silu=False,
                activation_mode="auto",
            )
            self.concurrent_shared = None
            self.mlp_reduce = None
            self.mlp_reduce_0 = PreparedAllReduce(
                mlp_in_0, mlp_out_0, runtime=runtime, coordinator=coordinator, session=session, name=name + ".mlp_reduce.0"
            )
            self.mlp_reduce_1 = PreparedAllReduce(
                mlp_in_1, mlp_out_1, runtime=runtime, coordinator=coordinator, session=session, name=name + ".mlp_reduce.1"
            )
            self.post = (
                None
                if defer_post
                else PreparedMHCPost(
                    s.mlp_output[:h],
                    ffn_hc_scratch.residual,
                    ffn_hc_scratch.post,
                    ffn_hc_scratch.comb,
                    s.residual[:h],
                    session=session,
                    name=name + ".post",
                )
            )
            ffn_plans = tuple(
                p
                for p in (
                    getattr(self.ffn_hc, "plan", None),
                    self.router_projection.plan,
                    self.router.plan,
                    self.experts.plan,
                    getattr(self.experts, "scale_plan", None),
                    self.shared.up_projection.plan,
                    getattr(self.shared.up_projection, "quantizer_plan", None),
                    self.shared.activation_plan,
                    self.shared.down_projection.plan,
                    getattr(self.shared.down_projection, "quantizer_plan", None),
                )
                if p is not None
            )
            if self.pipelined_attn is not None:
                attn_parallel = list(self.attention.plans())
                if getattr(self.attention_hc, "plan", None) is not None:
                    attn_parallel.append(self.attention_hc.plan)
                self.cr_att_0 = _make_concurrent(
                    ConcurrentAllReduce,
                    self.att_reduce_0,
                    workspace=workspace,
                    session=session,
                    parallel_plans=attn_parallel,
                    copy_input=False,
                )
            else:
                self.cr_att_0 = None
            self.cr_att_1 = _make_concurrent(
                ConcurrentAllReduce,
                self.att_reduce_1,
                workspace=workspace,
                session=session,
                parallel_plans=ffn_plans,
                copy_input=False,
            )
            self.cr_mlp_0 = _make_concurrent(
                ConcurrentAllReduce,
                self.mlp_reduce_0,
                workspace=workspace,
                session=session,
                parallel_plans=ffn_plans,
                copy_input=False,
            )
            self.cr_mlp_1 = _make_concurrent(
                ConcurrentAllReduce,
                self.mlp_reduce_1,
                workspace=workspace,
                session=session,
                parallel_plans=(self.post.plan,) if self.post is not None else ffn_plans,
                copy_input=False,
            )
        else:
            self.att_reduce_0 = self.att_reduce_1 = self.mlp_reduce_0 = self.mlp_reduce_1 = None
            self.cr_att_0 = self.cr_att_1 = self.cr_mlp_0 = self.cr_mlp_1 = None
            tokens_pad = ((tokens + row_align - 1) // row_align) * row_align
            use_padded_dma = _is_dma_runtime(runtime) and tokens_pad > tokens and tokens_pad * 5120 * 2 <= _dma_ar_max_bytes(runtime)
            use_plain_reduce = use_padded_dma or _runtime_accepts(runtime, s.attention.output)
            use_ffn_fused_mhc = (
                self.split_mhc
                and use_plain_reduce
                and not use_padded_dma
                and PreparedFusedMhcAllReducePostYNorm.fits(
                    runtime, tokens, source.shape[-1], weights.residual["ffn_norm.weight"].dtype, device=source.device
                )
            )
            use_dynamic_live_rows = (
                mode == "prefill"
                and tokens <= 128
                and use_plain_reduce
                and not use_padded_dma
                and not use_ffn_fused_mhc
                and getattr(metadata, "live_counts", None) is not None
            )
            use_chunked_live_rows = (
                mode == "prefill"
                and not use_plain_reduce
                and not use_padded_dma
                and not use_ffn_fused_mhc
                and getattr(metadata, "live_counts", None) is not None
                and bool(prefill_pol.chunked_live_rows_ar)
            )
            self.dynamic_live_rows = use_dynamic_live_rows
            self.has_valid_tokens = getattr(metadata, "live_counts", None) is not None
            if _mega_fits_full_layer:
                self.attention_reduce = None
                self.router_projection = None
                self.router = None
                self.experts = None
                record_routed_expert_tensors(weights.experts.experts)
                if getattr(weights.experts.experts, "has_csf_blocks", False) and isinstance(workspace, ScratchArena):
                    workspace.register_preparation_release(
                        partial(release_unused_csf_scale_templates, weights.experts.experts)
                    )
                self.cute_megakernel = PreparedDS41FullLayerMegakernel(
                    s.ffn_hc.normalized,
                    weights,
                    session=session,
                    top_k=s.router.ids.shape[1],
                    routed_scaling_factor=text["routed_scaling_factor"],
                    swiglu_limit=text["swiglu_limit"],
                    has_image_mask=(self.image_mask is not None),
                    has_valid_tokens=self.has_valid_tokens,
                    rank=getattr(shard, "rank", 0),
                    world_size=shard.world_size,
                    allreduce_peer_ptrs=push_v2_peer_ptrs,
                    norm_eps=text["rms_norm_eps"],
                    hc_eps=text["hc_eps"],
                    score_func=text["scoring_func"],
                    use_pdl=True,
                )
                self.cute_megakernel_full_layer = True
                self.ffn_hc = None
                self.shared = None
                self.concurrent_shared = None
                self.mlp_reduce = None
            elif _mega_fits_trellis_layer:
                self.attention_reduce = None
                self.router_projection = None
                self.router = None
                self.experts = PreparedRoutedExperts(
                    s.ffn_hc.normalized,
                    weights.experts.experts,
                    s.router.ids,
                    s.router.weights,
                    s.routed,
                    session=session,
                    name=name + ".experts",
                    workspace=workspace,
                    router_plan=None,
                    reserve_sms=0 if reserve_sms is None else reserve_sms,
                )
                self.cute_megakernel = PreparedDS41TrellisMXLayerMegakernel(
                    s.ffn_hc.normalized,
                    weights,
                    routed_experts=self.experts,
                    session=session,
                    top_k=s.router.ids.shape[1],
                    routed_scaling_factor=text["routed_scaling_factor"],
                    swiglu_limit=text["swiglu_limit"],
                    has_image_mask=(self.image_mask is not None),
                    has_valid_tokens=self.has_valid_tokens,
                    rank=getattr(shard, "rank", 0),
                    world_size=shard.world_size,
                    allreduce_peer_ptrs=push_v2_peer_ptrs,
                    norm_eps=text["rms_norm_eps"],
                    hc_eps=text["hc_eps"],
                    score_func=text["scoring_func"],
                    use_pdl=True,
                )
                self.cute_megakernel_full_layer = True
                self.ffn_hc = None
                self.shared = None
                self.concurrent_shared = None
                self.mlp_reduce = None
            else:
                if use_ffn_fused_mhc:
                    self.attention_reduce = None
                elif use_padded_dma:
                    self.full_pad_tokens = tokens_pad
                    att_in = declaration_tensor(examples, "decoder.dma_pad_in", (tokens_pad, 5120), dtype, device)
                    att_out = declaration_tensor(examples, "decoder.dma_pad_out", (tokens_pad, 5120), dtype, device)
                    mlp_in, mlp_out = att_in, att_out
                    self.attention_reduce = PreparedAllReduce(
                        att_in, att_out, runtime=runtime, coordinator=coordinator, session=session, name=name + ".attention_reduce"
                    )
                elif use_plain_reduce:
                    self.attention_reduce = PreparedAllReduce(
                        s.attention.output,
                        s.attention_output,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".attention_reduce",
                        has_live_rows=use_dynamic_live_rows,
                    )
                else:
                    self.attention_reduce = PreparedChunkedAllReduce(
                        s.attention.output,
                        s.attention_output,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".attention_reduce",
                        has_live_rows=use_chunked_live_rows,
                    )
                    if getattr(self.attention_reduce, "dynamic_live_rows", False):
                        self.dynamic_live_rows = True
                if _mega_fits_ffn:
                    self.router_projection = None
                    self.router = None
                    self.experts = None
                    record_routed_expert_tensors(weights.experts.experts)
                    if getattr(weights.experts.experts, "has_csf_blocks", False) and isinstance(workspace, ScratchArena):
                        workspace.register_preparation_release(
                            partial(release_unused_csf_scale_templates, weights.experts.experts)
                        )
                    self.cute_megakernel = PreparedDS41Mxfp4Megakernel(
                        s.ffn_hc.normalized,
                        weights.experts,
                        session=session,
                        top_k=s.router.ids.shape[1],
                        routed_scaling_factor=text["routed_scaling_factor"],
                        swiglu_limit=text["swiglu_limit"],
                        has_image_mask=(self.image_mask is not None),
                        has_valid_tokens=self.has_valid_tokens,
                        score_func=text["scoring_func"],
                        use_pdl=True,
                    )
                else:
                    self.router_projection = UnquantizedProjection(
                        s.ffn_hc.normalized, weights.experts.router, s.router_logits, session=session, name=name + ".router"
                    )
                    self.router = PreparedRouter(
                        s.router_logits,
                        s.router,
                        session=session,
                        name=name + ".topk",
                        score_func=text["scoring_func"],
                        renormalize=text["norm_topk_prob"],
                        routed_scaling_factor=text["routed_scaling_factor"],
                        correction_bias=weights.experts.correction,
                        image_correction_bias=weights.experts.vision_correction if self.image_mask is not None else None,
                        image_mask=self.image_mask,
                        num_valid_tokens=metadata.live_counts[:1] if self.has_valid_tokens else None,
                    )
                    self.experts = PreparedRoutedExperts(
                        s.ffn_hc.normalized,
                        weights.experts.experts,
                        s.router.ids,
                        s.router.weights,
                        s.routed,
                        session=session,
                        name=name + ".experts",
                        workspace=workspace,
                        router_plan=self.router.plan,
                        reserve_sms=0 if reserve_sms is None else reserve_sms,
                        prequant_mxfp8=self.split_mhc,
                    )
                if self.split_mhc:
                    ffn_weights = _mhc_weights(weights, "ffn", "ffn_norm")
                    self.ffn_hc = SplitLaggedMHC(
                        (s.attention_output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                        ffn_weights,
                        session=session,
                        workspace=workspace,
                        experts=None if (use_ffn_fused_mhc or self.cute_megakernel is not None) else self.experts,
                        compile_post_y=not use_ffn_fused_mhc,
                        **options,
                    )
                    if use_ffn_fused_mhc:
                        self.ffn_fused_mhc = PreparedFusedMhcAllReducePostYNorm(
                            (s.attention.output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                            ffn_weights,
                            runtime=runtime,
                            session=session,
                            norm_eps=text["rms_norm_eps"],
                            has_addend=False,
                            release_dependents=True,
                            early_release_dependents=(self.cute_megakernel is not None),
                            experts=None if self.cute_megakernel is not None else self.experts,
                        )
                        self.attention_reduce = self.ffn_fused_mhc
                        self.fused_mhc_runtime = runtime
                else:
                    self.ffn_hc = PreparedMHC(
                        (s.attention_output, s.attention_hc.residual, s.attention_hc.post, s.attention_hc.comb),
                        _mhc_weights(weights, "ffn", "ffn_norm"),
                        s.ffn_hc,
                        session=session,
                        name=name + ".ffn_hc",
                        workspace=workspace,
                        pre_mix=s.attn_mix,
                        pre_out=s.pre_mix,
                        **({"in_place_post_pre": True} if tokens >= POST_PRE_INPLACE_MIN_TOKENS else {}),
                        **options,
                    )
                if _mega_fits_ffn:
                    self.shared = None
                    self.concurrent_shared = None
                else:
                    self.shared = PreparedMLP(
                        s.ffn_hc.normalized,
                        weights.experts.shared,
                        s.shared.gate_up,
                        s.shared.intermediate,
                        s.shared.output,
                        session=session,
                        name=name + ".shared",
                        workspace=workspace,
                        swiglu_limit=text["swiglu_limit"],
                        round_silu=False,
                        activation_mode="auto",
                    )
                    self.concurrent_shared = None
                    if (
                        mode in ("decode", "verify", "draft")
                        and s.ffn_hc.normalized.shape[0] <= 128
                        and workspace.overlap
                    ):
                        rows = s.ffn_hc.normalized.shape[0]
                        self.concurrent_shared = ConcurrentSharedExpert(
                            self.shared,
                            parallel_plans=(self.router.plan, self.experts.plan),
                            session=session,
                            workspace=workspace,
                            defer_launch=(rows <= 4) or (rows > 64),
                        )
                    elif (
                        mode == "prefill"
                        and device.type == "cuda"
                        and prefill_pol.prefill_shared_overlap
                        and s.ffn_hc.normalized.shape[0] <= 128
                        and isinstance(workspace, ScratchArena)
                        and workspace.overlap
                    ):
                        from hyperflare_recipes.components import side_streams

                        m128_shared_parallel = tuple(
                            p
                            for p in (
                                getattr(self.ffn_hc, "plan", None),
                                self.router_projection.plan,
                                self.router.plan,
                                self.experts.plan,
                                getattr(self.experts, "scale_plan", None),
                            )
                            if p is not None
                        )
                        self.concurrent_shared = ConcurrentSharedExpert(
                            self.shared,
                            parallel_plans=m128_shared_parallel,
                            session=session,
                            workspace=workspace,
                            defer_launch=False,
                            stream=side_streams.side_stream(device, "ds41-prefill-shared"),
                        )
                if use_padded_dma:
                    self.mlp_reduce = PreparedAllReduce(
                        mlp_in, mlp_out, runtime=runtime, coordinator=coordinator, session=session, name=name + ".mlp_reduce"
                    )
                elif use_plain_reduce:
                    self.mlp_reduce = PreparedAllReduce(
                        s.mlp_partial,
                        s.mlp_output,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".mlp_reduce",
                        has_addend=(self.cute_megakernel is None),
                        has_live_rows=use_dynamic_live_rows,
                    )
                else:
                    self.mlp_reduce = PreparedChunkedAllReduce(
                        s.mlp_partial,
                        s.mlp_output,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=name + ".mlp_reduce",
                        has_live_rows=use_chunked_live_rows,
                    )
                    if getattr(self.mlp_reduce, "dynamic_live_rows", False):
                        self.dynamic_live_rows = True
            self.post = (
                None
                if defer_post
                else PreparedMHCPost(
                    s.mlp_output,
                    s.ffn_hc.residual,
                    s.ffn_hc.post,
                    s.ffn_hc.comb,
                    s.residual,
                    session=session,
                    name=name + ".post",
                )
            )

        if self.attention_hc is not None:
            self.attention_hc.functional()
        if self.attn_fused_mhc is not None:
            self.attn_fused_mhc.functional(session=session)
        if self.row_shard_dma:
            if self.row_shard_attention:
                if self.p2p_kv_gather:
                    if getattr(self, "kv_split_gather", False):
                        for g in (*self.kv_gather_parts_0, *self.kv_gather_parts_1):
                            g.functional(session=session)
                    else:
                        self.kv_gather_0.functional(session=session)
                        self.kv_gather_1.functional(session=session)
                else:
                    self.cr_kv_gather_0.functional(session=session)
                    self.cr_kv_gather_1.functional(session=session)
            else:
                self.cr_attn_gather_0.functional(session=session)
                if self.cr_attn_gather_1 is not None:
                    self.cr_attn_gather_1.functional(session=session)
                else:
                    self.attn_gather_1.functional(session=session)
                self.cr_att_0.functional(session=session)
                self.cr_att_1.functional(session=session)
            if self.ffn_packed_gather:
                self.cr_ffn_packed_0.functional(session=session)
                self.cr_ffn_packed_1.functional(session=session)
            else:
                self.cr_ffn_vals_0.functional(session=session)
                self.cr_ffn_meta_0.functional(session=session)
                self.cr_ffn_vals_1.functional(session=session)
                self.cr_ffn_meta_1.functional(session=session)
            self.cr_mlp_0.functional(session=session)
            self.cr_mlp_1.functional(session=session)
            if self.cr_mlp_1a is not None and self.cr_mlp_1b is not None:
                self.cr_mlp_1a.functional(session=session)
                self.cr_mlp_1b.functional(session=session)
        elif self.row_shard_roce:
            if self.attn_gather is not None:
                self.attn_gather.functional(session=session)
            if self.attention_reduce is not None:
                self.attention_reduce.functional(session=session)
            if self.cr_ffn_vals is not None:
                self.cr_ffn_vals.functional(session=session)
            else:
                self.ffn_vals_gather.functional(session=session)
            self.ffn_meta_gather.functional(session=session)
            self.mlp_reduce.functional(session=session)
        elif self.pipelined_ffn:
            if self.cr_att_0 is not None:
                self.cr_att_0.functional(session=session)
            else:
                self.att_reduce_0.functional(session=session)
            self.cr_att_1.functional(session=session)
            self.cr_mlp_0.functional(session=session)
            self.cr_mlp_1.functional(session=session)
        else:
            if self.attention_reduce is not None:
                self.attention_reduce.functional(session=session)
            if self.mlp_reduce is not None:
                self.mlp_reduce.functional(session=session)
        if self.ffn_hc is not None:
            self.ffn_hc.functional()
        if self.router_projection is not None:
            self.router_projection.functional(session=session)
        if self.router is not None:
            self.router.functional(session=session)
        if self.experts is not None:
            self.experts.functional(session=session)
        if self.concurrent_shared is None:
            if self.shared is not None:
                self.shared.functional(session=session)
        else:
            self.concurrent_shared.functional(session=session)
        if self.post is not None:
            self.post.functional()
        self.has_image_mask = self.image_mask is not None
        register_finalizer(session, self.release_examples)

    def release_examples(self):
        self.prefill_shared_preinit_scatter = bool(
            getattr(self, "_preinit_scatter_requested", False)
            and self.concurrent_shared is not None
            and not self.concurrent_shared.defer_launch
            and self.experts is not None
            and getattr(self.experts, "supports_preinit_scatter", False)
            and getattr(self.concurrent_shared, "output_layouts", None) is not None
            and len(self.concurrent_shared.output_layouts) >= 3
            and self.concurrent_shared.output_layouts[2] == self.experts.output_layout
        )
        self.ffn_strided_a = bool(
            getattr(self, "_strided_ffn_a_requested", False)
            and getattr(self, "ffn_packed_gather", False)
            and self.experts is not None
            and getattr(self.experts, "supports_strided_a", False)
            and (
                getattr(self, "_shared_native_strided_a", False)
                or (
                    self.concurrent_shared is not None
                    and getattr(self.concurrent_shared, "stage_strided_external_a", False)
                )
            )
        )
        self.prefill_reuse_w1_scales = bool(
            getattr(getattr(self, "policy", None), "prefill", None) is not None
            and self.policy.prefill.async_csf_decode
            and self.row_shard_dma
            and self.experts is not None
            and getattr(self.experts, "supports_w1_scale_reuse", False)
        )
        self.prefill_async_csf_decode = bool(
            getattr(getattr(self, "policy", None), "prefill", None) is not None
            and self.policy.prefill.async_csf_decode
            and self.row_shard_dma
            and self.experts is not None
            and getattr(self.experts, "supports_async_csf_decode", False)
        )
        self.dsa_r2_hoist_kva = bool(
            getattr(self, "dsa_r2_hoist_kva_opt", False)
            and self.attention is not None
            and getattr(self.attention, "ratio", 0) == 2
            and getattr(self.attention, "global_kv", None) is not None
        )
        self.scratch = self.metadata = self.image_mask = None
        if self.concurrent_shared is not None:
            self.shared = None

    def __call__(
        self,
        incoming,
        pre_mix,
        metadata,
        indices,
        selection,
        *,
        boundary=None,
        window_cache=None,
        image_mask=None,
        engram_projected=None,
        engram_gathered=None,
        engram_proj_weight_chunks=None,
        engram_prefetched_blk0=None,
        engram_prefetched_blk1=None,
        engram_overlap=None,
        engram_project=None,
        ffn_engram_overlaps=None,
        ffn_proj_weight_overlaps=None,
        ffn_engram_blk0_prefetches=None,
        shard_inputs=None,
        engram_handoff=None,
        engram_partial=None,
        engram_stage1_handoff=None,
        mma_pads=None,
        token_scale=None,
        weight_gather=None,
        attn_weights=None,
        pending_attn_weights=None,
        next_layer_index=None,
        weight_channel_token=None,
        weight_handoff=None,
        out_next_qb=None,
        out_next_woa=None,
        out_mlp_a=None,
        out_mlp_b_src=None,
        out_mlp_b_dst=None,
        deferred_src_b=None,
        prelaunched_engram_side=None,
        residual_handoff=None,
        has_draft_ctx: bool = False,
        mega_out=None,
        mega_post_norm_out=None,
        packed_engram_blk0_prefetch=None,
    ):
        run_fn = getattr(self, "_run", None)
        incoming, next_mix, records, selection, _ = (
            run_fn
            if run_fn is not None
            else (lambda *args, **kwargs: PreparedLayer._run(self, *args, **kwargs))
        )(
            incoming,
            pre_mix,
            metadata,
            indices,
            selection,
            boundary=boundary,
            window_cache=window_cache,
            image_mask=image_mask,
            engram_projected=engram_projected,
            engram_gathered=engram_gathered,
            engram_proj_weight_chunks=engram_proj_weight_chunks,
            engram_prefetched_blk0=engram_prefetched_blk0,
            engram_prefetched_blk1=engram_prefetched_blk1,
            engram_overlap=engram_overlap,
            engram_project=engram_project,
            ffn_engram_overlaps=ffn_engram_overlaps,
            ffn_proj_weight_overlaps=ffn_proj_weight_overlaps,
            ffn_engram_blk0_prefetches=ffn_engram_blk0_prefetches,
            shard_inputs=shard_inputs,
            engram_handoff=engram_handoff,
            engram_partial=engram_partial,
            engram_stage1_handoff=engram_stage1_handoff,
            mma_pads=mma_pads,
            token_scale=token_scale,
            weight_gather=weight_gather,
            attn_weights=attn_weights,
            pending_attn_weights=pending_attn_weights,
            next_layer_index=next_layer_index,
            weight_channel_token=weight_channel_token,
            weight_handoff=weight_handoff,
            out_next_qb=out_next_qb,
            out_next_woa=out_next_woa,
            out_mlp_a=out_mlp_a,
            out_mlp_b_src=out_mlp_b_src,
            out_mlp_b_dst=out_mlp_b_dst,
            deferred_src_b=deferred_src_b,
            prelaunched_engram_side=prelaunched_engram_side,
            residual_handoff=residual_handoff,
            has_draft_ctx=has_draft_ctx,
            mega_out=mega_out,
            mega_post_norm_out=mega_post_norm_out,
            packed_engram_blk0_prefetch=packed_engram_blk0_prefetch,
        )
        return incoming, next_mix, records, selection

    def _prepare_attn_shard(self, normalized):
        if self.attn_quantizer_plan is None:
            return normalized
        from b12x.quantization import mxfp8

        local_vals = torch.empty(self.attn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
        local_srows = torch.empty(self.attn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
        local_smma = torch.empty(self.attn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
        mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.attn_quantizer_plan)
        return torch.cat(
            (local_vals.view(torch.bfloat16), local_srows.view(normalized.shape[0], -1).view(torch.bfloat16)),
            dim=1,
        )

    def _unpack_attn_gathered(self, packed_full):
        if self.attn_quantizer_plan is None:
            return packed_full, None
        full_rows = packed_full.shape[0]
        full_vals = packed_full[:, : self.attn_vals_bf16_cols].contiguous().view(torch.float8_e4m3fn)
        hidden = full_vals.shape[1]
        full_srows_2d = packed_full[:, self.attn_vals_bf16_cols :].contiguous().view(torch.uint8)
        full_srows = full_srows_2d.view(1, full_rows, hidden // 32)
        full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
        return full_vals, (full_vals, full_srows, full_smma)

    def _prepare_ffn_shard(self, normalized, mask, num_valid_tokens):
        logits = self.router_projection(normalized)
        route = self.router(logits, image_mask=mask, num_valid_tokens=num_valid_tokens)
        ids = route.ids
        if getattr(self, "hot_map", None) is not None:
            safe = ids.clamp_min(0)
            mapped = torch.index_select(self.hot_map, 0, safe.reshape(-1)).view(ids.shape)
            ids = torch.where(ids >= 0, mapped, ids)
        if getattr(self, "ffn_packed_gather", False):
            return _quantize_pack_ffn_shard(normalized, ids, route.weights)
        ids_bf16 = ids.contiguous().view(torch.bfloat16)
        weights_bf16 = route.weights.contiguous().view(torch.bfloat16)
        if self.ffn_quantizer_plan is not None:
            from b12x.quantization import mxfp8

            local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=normalized.device)
            local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=normalized.device)
            local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=normalized.device)
            mxfp8.quantize_dense_rows(normalized, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
            local_meta = torch.cat(
                (local_srows.view(normalized.shape[0], -1).view(torch.bfloat16), ids_bf16, weights_bf16),
                dim=1,
            )
            return local_vals.view(torch.bfloat16), local_meta
        return normalized, torch.cat((ids_bf16, weights_bf16), dim=1)

    def _gather_kv_shard(self, gather, kv_sh, *, dependencies=()):
        s_tok, kv_cols = kv_sh.shape
        factor = kv_cols // 512
        send = kv_sh if factor == 1 else kv_sh.view(s_tok * factor, 512)
        wv_cols = gather(send, dependencies=dependencies)
        if getattr(gather, "single", False):
            return wv_cols if factor == 1 else wv_cols.view(s_tok, kv_cols)
        if getattr(gather, "rank_major_out", False) or getattr(gather, "dma", False):
            return wv_cols.view(self.half_tokens, kv_cols)
        if factor == 1:
            return wv_cols.view(s_tok, self.world_size, 512).permute(1, 0, 2).contiguous().view(self.half_tokens, 512)
        return (
            wv_cols.view(s_tok, factor, self.world_size, 512)
            .permute(2, 0, 1, 3)
            .contiguous()
            .view(self.half_tokens, kv_cols)
        )

    def _run_ffn_gathered(
        self,
        vals_full_bf16,
        meta_full=None,
        *,
        token_scale=None,
        half_scale=None,
        reuse_w1_storage=None,
        capture_w1_storage: bool = False,
        pending_csf=None,
        return_csf_storage: bool = False,
        out_partial=None,
    ):
        if token_scale is None:
            token_scale = half_scale
        steering = getattr(self, "steering", None)
        has_shared = bool(steering is not None and steering.has_shared)
        if has_shared and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        concurrent_shared = getattr(self, "concurrent_shared", None)
        preinit_scatter = bool(getattr(self, "prefill_shared_preinit_scatter", False) and not has_shared)
        csf_kw = {}
        joined_csf_storage = reuse_w1_storage
        if reuse_w1_storage is not None:
            csf_kw["scale_storage"] = reuse_w1_storage
            csf_kw["skip_w1_csf_decode"] = True
        if capture_w1_storage:
            csf_kw["return_scale_storage"] = True
        captured_storage = None

        def _join_pending_csf(dep_tensor):
            nonlocal pending_csf, joined_csf_storage
            if pending_csf is not None:
                joined_csf_storage = self.experts.join_async_csf_w1(pending_csf, dep_tensor)
                pending_csf = None
                csf_kw["scale_storage"] = joined_csf_storage
                csf_kw["skip_w1_csf_decode"] = True

        def _call_experts(*args, **kwargs):
            nonlocal captured_storage
            if pending_csf is not None:
                _join_pending_csf(args[0])
            res = self.experts(*args, **kwargs, **csf_kw)
            if capture_w1_storage:
                routed_out, captured_storage = res
                return routed_out
            return res

        def _ret(out_tensor, r_ids):
            if capture_w1_storage:
                return (out_tensor, r_ids, captured_storage)
            if return_csf_storage:
                return (out_tensor, r_ids, joined_csf_storage)
            return (out_tensor, r_ids)

        def _combine(routed_out, shared_out):
            if has_shared:
                return routed_out + steer_shared_expert(shared_out, steering, token_scale)
            return routed_out + shared_out

        if getattr(self, "ffn_packed_gather", False):
            if isinstance(vals_full_bf16, tuple):
                full_vals, full_srows, full_smma, route_ids, route_weights = vals_full_bf16
            else:
                hidden = 2 * self.ffn_vals_bf16_cols
                if getattr(self, "ffn_strided_a", False):
                    full_vals, full_srows, full_smma, route_ids, route_weights = _unpack_ffn_meta_only(
                        vals_full_bf16, hidden=hidden, top_k=self.ffn_top_k
                    )
                else:
                    full_vals, full_srows, full_smma, route_ids, route_weights = _unpack_ffn_gathered(
                        vals_full_bf16, hidden=hidden, top_k=self.ffn_top_k
                    )
            ffn_encoded_bases = (full_vals, full_srows, full_smma)
            if concurrent_shared is not None:
                out_proj_kw = {"out_projected": out_partial} if (preinit_scatter and out_partial is not None) else {}
                pending_shared = concurrent_shared.start(
                    full_vals, encoded_bases=ffn_encoded_bases, anchors=(route_ids,), **out_proj_kw
                )
                if preinit_scatter:
                    _join_pending_csf(pending_shared.outputs[2])
                    routed = _call_experts(
                        full_vals,
                        route_ids,
                        route_weights,
                        a_scales=full_srows,
                        router_logits=None,
                        selected_logits=None,
                        image_mask=None,
                        output=pending_shared.outputs[2],
                        skip_zero_scatter=True,
                        pre_phase2_stream=concurrent_shared.stream_handle,
                    )
                    concurrent_shared.release_preinit(pending_shared, routed)
                    return _ret(routed, route_ids)
                _join_pending_csf(pending_shared.outputs[0])
                routed = _call_experts(
                    full_vals,
                    route_ids,
                    route_weights,
                    a_scales=full_srows,
                    router_logits=None,
                    selected_logits=None,
                    image_mask=None,
                )
                shared = concurrent_shared.finish(pending_shared, routed)
                return _ret(_combine(routed, shared), route_ids)
            routed = _call_experts(
                full_vals,
                route_ids,
                route_weights,
                a_scales=full_srows,
                router_logits=None,
                selected_logits=None,
                image_mask=None,
            )
            if not has_shared and getattr(self.shared, "supports_residual", False):
                return _ret(self.shared(full_vals, encoded_bases=ffn_encoded_bases, residual=routed), route_ids)
            shared = self.shared(full_vals, encoded_bases=ffn_encoded_bases)
            return _ret(_combine(routed, shared), route_ids)
        full_rows = vals_full_bf16.shape[0]
        if self.ffn_quantizer_plan is not None:
            full_vals = vals_full_bf16.view(torch.float8_e4m3fn)
            hidden = full_vals.shape[1]
            full_srows_2d = meta_full[:, : self.ffn_meta_scale_cols].contiguous().view(torch.uint8)
            full_srows = full_srows_2d.view(1, full_rows, hidden // 32)
            full_smma = pack_mxfp8_scale_mma(full_srows_2d, hidden)
            ffn_encoded_bases = (full_vals, full_srows, full_smma)
            route_bf16 = meta_full[:, self.ffn_meta_scale_cols :]
            top_k = route_bf16.shape[1] // 4
            route_ids = route_bf16[:, : 2 * top_k].contiguous().view(torch.int32)
            route_weights = route_bf16[:, 2 * top_k :].contiguous().view(torch.float32)
            if concurrent_shared is not None:
                out_proj_kw = {"out_projected": out_partial} if (preinit_scatter and out_partial is not None) else {}
                pending_shared = concurrent_shared.start(
                    full_vals, encoded_bases=ffn_encoded_bases, anchors=(route_ids,), **out_proj_kw
                )
                if preinit_scatter:
                    routed = _call_experts(
                        full_vals,
                        route_ids,
                        route_weights,
                        a_scales=full_srows,
                        router_logits=None,
                        selected_logits=None,
                        image_mask=None,
                        output=pending_shared.outputs[2],
                        skip_zero_scatter=True,
                        pre_phase2_stream=concurrent_shared.stream_handle,
                    )
                    concurrent_shared.release_preinit(pending_shared, routed)
                    return _ret(routed, route_ids)
                routed = _call_experts(
                    full_vals,
                    route_ids,
                    route_weights,
                    a_scales=full_srows,
                    router_logits=None,
                    selected_logits=None,
                    image_mask=None,
                )
                shared = concurrent_shared.finish(pending_shared, routed)
                return _ret(_combine(routed, shared), route_ids)
            routed = _call_experts(
                full_vals,
                route_ids,
                route_weights,
                a_scales=full_srows,
                router_logits=None,
                selected_logits=None,
                image_mask=None,
            )
            if not has_shared and getattr(self.shared, "supports_residual", False):
                return _ret(self.shared(full_vals, encoded_bases=ffn_encoded_bases, residual=routed), route_ids)
            shared = self.shared(full_vals, encoded_bases=ffn_encoded_bases)
            return _ret(_combine(routed, shared), route_ids)
        route_words = meta_full.contiguous().view(torch.int32)
        top_k = route_words.shape[1] // 2
        route_ids = route_words[:, :top_k].contiguous()
        route_weights = route_words[:, top_k:].contiguous().view(torch.float32)
        if concurrent_shared is not None:
            out_proj_kw = {"out_projected": out_partial} if (preinit_scatter and out_partial is not None) else {}
            pending_shared = concurrent_shared.start(vals_full_bf16, anchors=(route_ids,), **out_proj_kw)
            if preinit_scatter:
                routed = _call_experts(
                    vals_full_bf16,
                    route_ids,
                    route_weights,
                    router_logits=None,
                    selected_logits=None,
                    image_mask=None,
                    output=pending_shared.outputs[2],
                    skip_zero_scatter=True,
                    pre_phase2_stream=concurrent_shared.stream_handle,
                )
                concurrent_shared.release_preinit(pending_shared, routed)
                return _ret(routed, route_ids)
            routed = _call_experts(
                vals_full_bf16, route_ids, route_weights, router_logits=None, selected_logits=None, image_mask=None
            )
            shared = concurrent_shared.finish(pending_shared, routed)
            return _ret(_combine(routed, shared), route_ids)
        routed = _call_experts(
            vals_full_bf16, route_ids, route_weights, router_logits=None, selected_logits=None, image_mask=None
        )
        if not has_shared and getattr(self.shared, "supports_residual", False):
            return _ret(self.shared(vals_full_bf16, residual=routed), route_ids)
        shared = self.shared(vals_full_bf16)
        return _ret(_combine(routed, shared), route_ids)

    def _run_row_shard_roce(
        self,
        incoming,
        pre_mix,
        metadata,
        indices,
        selection,
        *,
        window_cache=None,
        image_mask=None,
        engram_projected=None,
        engram_gathered=None,
        ffn_engram_overlaps=None,
        shard_inputs=None,
        token_scale=None,
    ):
        s_tok = self.shard_tokens
        steering = getattr(self, "steering", None)
        has_attn = bool(steering is not None and steering.has_attention)
        has_shared = bool(steering is not None and steering.has_shared)
        has_fold = bool(steering is not None and steering.has_fold)
        if token_scale is None:
            token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        if self.engram is not None:
            if engram_gathered is not None:
                incoming = (self.engram.mix(incoming[0], self.engram.project_gathered(engram_gathered), metadata),)
            elif engram_projected is not None:
                incoming = (self.engram.mix(incoming[0], engram_projected, metadata),)
            else:
                incoming = (self.engram(incoming[0], metadata),)
        attn_mix = torch.empty_like(pre_mix)
        residual, post, comb, norm_sh = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
        if self.row_shard_attn:
            attn_kw = {} if shard_inputs is None else {"shard_inputs": shard_inputs}
            attention_output, records, selection = self.attention(
                norm_sh, metadata, selection, indices=indices, window_cache=window_cache, **attn_kw
            )
        else:
            norm_full = self.attn_gather(norm_sh)
            attended, records, selection = self.attention(
                norm_full, metadata, selection, indices=indices, window_cache=window_cache
            )
            attention_output = self.attention_reduce(attended)
        if has_attn:
            scale_sh = torch.index_select(token_scale, 0, self.shard_rows)
            attention_output = steer_attention(attention_output, steering, scale_sh)
        next_mix = torch.empty_like(attn_mix)
        residual, post, comb, ffn_norm_sh = self.ffn_hc(
            attention_output, residual, post, comb, pre_mix=attn_mix, pre_out=next_mix
        )
        if self.has_image_mask:
            if image_mask is None:
                image_mask = metadata.token_ids >= 129280
            mask_sh = image_mask if image_mask.shape[0] == s_tok else torch.index_select(image_mask, 0, self.shard_rows)
        else:
            mask_sh = None
        valid_sh = (metadata.live_counts[:1] - self.shard_offset).clamp(0, s_tok).to(torch.int32)
        if getattr(self, "cr_ffn_vals", None) is not None and not getattr(self, "ffn_packed_gather", False):
            if self.ffn_quantizer_plan is not None:
                from b12x.quantization import mxfp8

                local_vals = torch.empty(self.ffn_local_shapes[0], dtype=torch.float8_e4m3fn, device=ffn_norm_sh.device)
                local_srows = torch.empty(self.ffn_local_shapes[1], dtype=torch.uint8, device=ffn_norm_sh.device)
                local_smma = torch.empty(self.ffn_local_shapes[2], dtype=torch.uint8, device=ffn_norm_sh.device)
                mxfp8.quantize_dense_rows(ffn_norm_sh, local_vals, local_srows, local_smma, plan=self.ffn_quantizer_plan)
                vals_sh = local_vals.view(torch.bfloat16)
                p_vals = _start_concurrent(self.cr_ffn_vals, vals_sh, copy_input=False, anchors=(ffn_norm_sh,))
            else:
                p_vals = _start_concurrent(self.cr_ffn_vals, ffn_norm_sh, copy_input=False, anchors=(ffn_norm_sh,))
            logits = self.router_projection(ffn_norm_sh)
            route = self.router(logits, image_mask=mask_sh, num_valid_tokens=valid_sh)
            packed_routes = RouteRecord.empty(route.ids.shape[0], route.ids.shape[1], route.ids.device)
            packed_routes.write(route.ids, route.weights)
            if self.ffn_quantizer_plan is not None:
                meta_sh = torch.cat(
                    (local_srows.view(ffn_norm_sh.shape[0], -1).view(torch.bfloat16), packed_routes.packed), dim=1
                )
            else:
                meta_sh = packed_routes.packed
            vals_full = self.cr_ffn_vals.finish(p_vals, meta_sh)
            meta_full = self.ffn_meta_gather(meta_sh)
        else:
            vals_sh, meta_sh = self._prepare_ffn_shard(ffn_norm_sh, mask_sh, valid_sh)
            vals_full = self.ffn_vals_gather(vals_sh)
            meta_full = self.ffn_meta_gather(meta_sh)
        pending_engrams = []
        if ffn_engram_overlaps:
            for prep_e, cr_e, _, st_e, use_g in ffn_engram_overlaps:
                if prep_e is not None:
                    st_e["engram"] = prep_e
                    st_e["partial"] = (
                        prep_e.lookup_local(meta_full, metadata)
                        if use_g
                        else prep_e.project(meta_full, metadata).view(-1, 5120)
                    )
            eng_dep = meta_full
            last_eng = len(ffn_engram_overlaps) - 1
            for eng_idx, (_, cr_e, (b_e, e_e), st_e, _) in enumerate(ffn_engram_overlaps):
                slice_fn = getattr(st_e.get("engram"), "slice_exchange_chunk", None)
                eng_src = slice_fn(st_e["partial"], b_e, e_e) if slice_fn is not None else st_e["partial"][b_e:e_e]
                p_eng = _start_concurrent(
                    cr_e,
                    eng_src,
                    dependencies=(eng_dep,),
                    copy_input=False,
                    anchors=(vals_full,) if eng_idx == last_eng else (),
                )
                pending_engrams.append((cr_e, p_eng, st_e))
                eng_dep = p_eng.output
        partial, route_ids = self._run_ffn_gathered(
            vals_full, meta_full, **({} if not has_shared else {"token_scale": token_scale})
        )
        if pending_engrams:
            mlp_dep = partial
            for cr_e, p_eng, st_e in pending_engrams:
                eng_chunk = cr_e.finish(p_eng, mlp_dep)
                st_e["chunks"].append(eng_chunk)
                mlp_dep = eng_chunk
            mlp_sh = self.mlp_reduce(partial, dependencies=(mlp_dep,))
        else:
            mlp_sh = self.mlp_reduce(partial)
        if self.post is not None:
            folded = self.post(mlp_sh, residual, post, comb)
            if has_fold:
                scale_sh = torch.index_select(token_scale, 0, self.shard_rows)
                folded = steer_hc_fold(folded, steering, scale_sh)
            incoming = (folded,)
        else:
            if has_fold:
                raise ValueError("fold-steered decoder layer requires materialized post fold (defer_post=False)")
            incoming = (mlp_sh, residual, post, comb)
        return incoming, next_mix, records, selection

    def _run_row_shard_dma(
        self,
        incoming,
        pre_mix,
        metadata,
        indices,
        selection,
        *,
        window_cache=None,
        image_mask=None,
        engram_projected=None,
        engram_gathered=None,
        engram_proj_weight_chunks=None,
        engram_prefetched_blk0=None,
        engram_prefetched_blk1=None,
        engram_overlap=None,
        engram_project=None,
        ffn_engram_overlaps=None,
        ffn_proj_weight_overlaps=None,
        ffn_engram_blk0_prefetches=None,
        shard_inputs=None,
        token_scale=None,
        weight_gather=None,
        attn_weights=None,
        pending_attn_weights=None,
        next_layer_index=None,
        weight_channel_token=None,
        weight_handoff=None,
        out_next_qb=None,
        out_next_woa=None,
        out_mlp_a=None,
        out_mlp_b_src=None,
        out_mlp_b_dst=None,
        deferred_src_b=None,
    ):
        s_tok = self.shard_tokens
        h = self.half_tokens
        steering = getattr(self, "steering", None)
        has_attn = bool(steering is not None and steering.has_attention)
        has_fold = bool(steering is not None and steering.has_fold)
        if token_scale is None:
            token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        incoming_post = getattr(self, "incoming_post", None)
        deferred_engram = False
        engram_proj = None
        engram_gathered_a = engram_gathered_b = None

        if isinstance(deferred_src_b, tuple) and len(deferred_src_b) == 2:
            deferred_src_b_start, deferred_src_b_finish = deferred_src_b
        else:
            deferred_src_b_start, deferred_src_b_finish = None, deferred_src_b

        def _kick_src_b(anchor_tensor):
            nonlocal deferred_src_b_start
            if deferred_src_b_start is not None:
                fn = deferred_src_b_start
                deferred_src_b_start = None
                fn(anchor_tensor)

        def _resolve_src_b(cur_src_b, dep_tensor):
            nonlocal deferred_src_b_finish
            if cur_src_b is None and deferred_src_b_finish is not None:
                _kick_src_b(dep_tensor)
                fn = deferred_src_b_finish
                deferred_src_b_finish = None
                return fn(dep_tensor)
            return cur_src_b

        async_csf_enabled = bool(
            getattr(self, "prefill_async_csf_decode", False)
            and self.experts is not None
            and callable(getattr(self.experts, "start_async_csf_w1", None))
        )
        pending_csf_a = None

        def _maybe_start_csf_a(anchor_tensor):
            nonlocal pending_csf_a
            if async_csf_enabled and pending_csf_a is None:
                pending_csf_a = self.experts.start_async_csf_w1(anchor_tensor)

        if self.engram is not None:
            if incoming_post is not None and self.pipelined_attn_hc:
                if len(incoming) == 8:
                    prev_mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    out_a = None
                    out_a_dep = prev_mlp_a
                    deferred_post_a = True
                else:
                    out_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    prev_mlp_a = prev_res_a = prev_post_a = prev_comb_a = None
                    out_a_dep = out_a
                    deferred_post_a = False

                def _ensure_out_a():
                    nonlocal out_a, prev_mlp_a, prev_res_a, prev_post_a, prev_comb_a, deferred_post_a
                    if out_a is None:
                        out_a = incoming_post(prev_mlp_a, prev_res_a, prev_post_a, prev_comb_a)
                        prev_mlp_a = prev_res_a = prev_post_a = prev_comb_a = None
                        deferred_post_a = False
                    return out_a

                def _finish_engram_mlp_b(pending_mlp, dep):
                    if isinstance(pending_mlp, _PacedPendingMlpB):
                        m0 = pending_mlp.cr_1a.finish(pending_mlp.pending_0, dep)
                        p1 = _start_concurrent(
                            pending_mlp.cr_1b,
                            pending_mlp.partial_1,
                            output=m0 if pending_mlp.zero_copy else None,
                            dependencies=(dep,) if pending_mlp.zero_copy else (m0, dep),
                            copy_input=False,
                        )
                        m1 = pending_mlp.cr_1b.finish(p1, dep)
                        return m1 if pending_mlp.zero_copy else torch.cat((m0, m1), dim=0)
                    return self.cr_mlp_1.finish(pending_mlp, dep)

                if engram_projected is not None:
                    out_a = _ensure_out_a()
                    engram_proj = engram_projected
                    deferred_engram = True
                elif engram_gathered is not None:
                    if (
                        getattr(self.engram, "use_projection_gather", False)
                        and getattr(self.engram, "projection_half", None) is not None
                        and not engram_proj_weight_chunks
                    ):
                        if getattr(self.engram, "has_stream_dual_block_projection", False):
                            overlap_engram_mlp1 = bool(
                                self.engram_overlap_cr_mlp1
                                and engram_prefetched_blk0 is not None
                                and getattr(self.engram, "cr_proj_block_packed", None) is not None
                            )
                            if overlap_engram_mlp1:
                                full = self.engram.assemble_gathered(engram_gathered)
                                out_b_holder = [None]
                                paced_eng_mlp = isinstance(p_mlp_b, _PacedPendingMlpB)
                                eng_mlp_half0 = [None]
                                eng_mlp_p1 = [None]
                                mlp_b_ready_holder = [None]
                                dual_prefetched = engram_prefetched_blk1 is not None

                                decouple_dma = bool(
                                    getattr(self, "decouple_engram_dma", False)
                                    and getattr(self.engram, "has_stream_dual_k6144_seg", False)
                                )
                                blk2_disjoint = bool(
                                    decouple_dma
                                    and dual_prefetched
                                    and not paced_eng_mlp
                                    and getattr(self, "_engram_wg_disjoint_from_prev_mlp", False)
                                    and getattr(self, "_eng_blk2_stream_holder", None) is not None
                                    and self._eng_blk2_stream_holder.active
                                    and getattr(self, "_prev_mlp_rs_handle", -1) >= 0
                                )
                                decouple_shared_slab = bool(
                                    decouple_dma
                                    and dual_prefetched
                                    and not paced_eng_mlp
                                    and not blk2_disjoint
                                )
                                pace_engram_mode = int(getattr(self, "pace_engram_cr_mlp1", 0))
                                paced_dual_active = bool(
                                    dual_prefetched
                                    and paced_eng_mlp
                                    and pace_engram_mode > 0
                                )
                                paced_dual_m2 = bool(
                                    paced_dual_active
                                    and pace_engram_mode == 2
                                    and getattr(self.engram, "proj_stream_k", 1) >= 3
                                )
                                paced_dual_m1 = bool(paced_dual_active and not paced_dual_m2)

                                if dual_prefetched:
                                    def _eng_prefetch_dep(k, cur_dep):
                                        if paced_dual_m1:
                                            if k == 1 and eng_mlp_p1[0] is not None:
                                                return (cur_dep, eng_mlp_p1[0].output)
                                            if k == 2 and mlp_b_ready_holder[0] is not None:
                                                return (cur_dep, mlp_b_ready_holder[0])
                                            return (cur_dep,)
                                        if paced_dual_m2:
                                            if k == 1 and eng_mlp_half0[0] is not None:
                                                return (cur_dep, eng_mlp_half0[0])
                                            return (cur_dep,)
                                        if decouple_shared_slab:
                                            if k == 1 and mlp_b_ready_holder[0] is not None:
                                                return (cur_dep, mlp_b_ready_holder[0])
                                            return (cur_dep,)
                                        if k == 0:
                                            p0_out = p_mlp_b.pending_0.output if paced_eng_mlp else p_mlp_b.output
                                            return (cur_dep, p0_out)
                                        if k == 2 and mlp_b_ready_holder[0] is not None:
                                            return (cur_dep, mlp_b_ready_holder[0])
                                        return (cur_dep,)

                                    def _eng_after_block(k, dep):
                                        if out_b_holder[0] is not None or mlp_b_ready_holder[0] is not None:
                                            return
                                        if paced_dual_m1:
                                            if k == 0:
                                                m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, dep)
                                                eng_mlp_half0[0] = m0
                                                eng_mlp_p1[0] = _start_concurrent(
                                                    p_mlp_b.cr_1b,
                                                    p_mlp_b.partial_1,
                                                    output=m0 if p_mlp_b.zero_copy else None,
                                                    dependencies=(dep,) if p_mlp_b.zero_copy else (m0, dep),
                                                    copy_input=False,
                                                )
                                            elif k == 1 and eng_mlp_p1[0] is not None:
                                                m1 = p_mlp_b.cr_1b.finish(eng_mlp_p1[0], dep)
                                                eng_mlp_p1[0] = None
                                                mlp_b_loc = (
                                                    m1 if p_mlp_b.zero_copy
                                                    else torch.cat((eng_mlp_half0[0], m1), dim=0)
                                                )
                                                eng_mlp_half0[0] = None
                                                mlp_b_ready_holder[0] = mlp_b_loc
                                        elif paced_dual_m2:
                                            if k == 0:
                                                eng_mlp_half0[0] = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, dep)
                                            elif k == 2 and eng_mlp_p1[0] is None and eng_mlp_half0[0] is not None:
                                                m0 = eng_mlp_half0[0]
                                                eng_mlp_p1[0] = _start_concurrent(
                                                    p_mlp_b.cr_1b,
                                                    p_mlp_b.partial_1,
                                                    output=m0 if p_mlp_b.zero_copy else None,
                                                    dependencies=(dep,) if p_mlp_b.zero_copy else (m0, dep),
                                                    copy_input=False,
                                                )
                                        elif decouple_shared_slab:
                                            if k == 0:
                                                mlp_b_ready_holder[0] = _finish_engram_mlp_b(p_mlp_b, dep)
                                        elif k == 1:
                                            mlp_b_ready_holder[0] = _finish_engram_mlp_b(p_mlp_b, dep)

                                    use_fused_post_engram = bool(getattr(self.engram, "supports_fused_post_mix_half", False))

                                    def _eng_after_prefetch_started(k, pending_dep):
                                        if (
                                            not use_fused_post_engram
                                            and k == 2
                                            and mlp_b_ready_holder[0] is not None
                                            and out_b_holder[0] is None
                                        ):
                                            mlp_b_loc = mlp_b_ready_holder[0]
                                            mlp_b_ready_holder[0] = None
                                            _engram_order_after([mlp_b_loc], [pending_dep])
                                            out_b_holder[0] = incoming_post(
                                                mlp_b_loc, prev_res_b, prev_post_b, prev_comb_b
                                            )
                                else:
                                    def _eng_prefetch_dep(k, cur_dep):
                                        if k == 0:
                                            p0_out = p_mlp_b.pending_0.output if paced_eng_mlp else p_mlp_b.output
                                            return (cur_dep, p0_out)
                                        if k == 1 and eng_mlp_p1[0] is not None:
                                            return (cur_dep, eng_mlp_p1[0].output)
                                        return (cur_dep,)

                                    def _eng_after_block(k, dep):
                                        if out_b_holder[0] is not None:
                                            return
                                        if paced_eng_mlp:
                                            if k == 0:
                                                m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, dep)
                                                eng_mlp_half0[0] = m0
                                                eng_mlp_p1[0] = _start_concurrent(
                                                    p_mlp_b.cr_1b,
                                                    p_mlp_b.partial_1,
                                                    output=m0 if p_mlp_b.zero_copy else None,
                                                    dependencies=(dep,) if p_mlp_b.zero_copy else (m0, dep),
                                                    copy_input=False,
                                                )
                                            elif k == 1 and eng_mlp_p1[0] is not None:
                                                m1 = p_mlp_b.cr_1b.finish(eng_mlp_p1[0], dep)
                                                eng_mlp_p1[0] = None
                                                mlp_b_loc = (
                                                    m1 if p_mlp_b.zero_copy else torch.cat((eng_mlp_half0[0], m1), dim=0)
                                                )
                                                eng_mlp_half0[0] = None
                                                out_b_holder[0] = incoming_post(
                                                    mlp_b_loc, prev_res_b, prev_post_b, prev_comb_b
                                                )
                                        elif k == 0:
                                            mlp_b_loc = _finish_engram_mlp_b(p_mlp_b, dep)
                                            out_b_holder[0] = incoming_post(
                                                mlp_b_loc, prev_res_b, prev_post_b, prev_comb_b
                                            )

                                    _eng_after_prefetch_started = None

                                stream_kw = {
                                    "prefetched_blk0": engram_prefetched_blk0,
                                    "on_block_prefetch_dep": _eng_prefetch_dep,
                                    "on_after_block_done": _eng_after_block,
                                }
                                if decouple_dma:
                                    stream_kw["prefetch_dma_only"] = True
                                if dual_prefetched:
                                    stream_kw["prefetched_blk1"] = engram_prefetched_blk1
                                    stream_kw["on_after_prefetch_started"] = _eng_after_prefetch_started
                                    if decouple_shared_slab or paced_dual_active:
                                        stream_kw["defer_blk2_to_k1"] = True
                                    elif blk2_disjoint:
                                        stream_kw["blk2_wait_rs_handle"] = self._prev_mlp_rs_handle
                                        stream_kw["blk2_stream_handle"] = self._eng_blk2_stream_holder.stream_handle

                                proj_a, proj_b = self.engram.stream_project_dual(full, **stream_kw)
                                engram_prefetched_blk0 = engram_prefetched_blk1 = None
                                full = None
                                if deferred_post_a and getattr(self.engram, "supports_fused_post_mix_half", False):
                                    src_a = self.engram.mix_half_from_post(
                                        prev_mlp_a,
                                        prev_res_a,
                                        prev_post_a,
                                        prev_comb_a,
                                        proj_a,
                                        metadata,
                                        0,
                                        fallback_post=incoming_post,
                                    )
                                    prev_mlp_a = prev_res_a = prev_post_a = prev_comb_a = None
                                    deferred_post_a = False
                                else:
                                    out_a = _ensure_out_a()
                                    src_a = self.engram.mix_half(out_a, proj_a, metadata, 0)
                                proj_a = None
                                out_a = None
                                out_b = out_b_holder[0]
                                if out_b is None:
                                    if mlp_b_ready_holder[0] is not None:
                                        mlp_b_loc = mlp_b_ready_holder[0]
                                        mlp_b_ready_holder[0] = None
                                    elif eng_mlp_p1[0] is not None:
                                        m1 = p_mlp_b.cr_1b.finish(eng_mlp_p1[0], src_a)
                                        mlp_b_loc = (
                                            m1 if p_mlp_b.zero_copy else torch.cat((eng_mlp_half0[0], m1), dim=0)
                                        )
                                    else:
                                        mlp_b_loc = _finish_engram_mlp_b(p_mlp_b, src_a)
                                    if getattr(self.engram, "supports_fused_post_mix_half", False):
                                        src_b = self.engram.mix_half_from_post(
                                            mlp_b_loc,
                                            prev_res_b,
                                            prev_post_b,
                                            prev_comb_b,
                                            proj_b,
                                            metadata,
                                            1,
                                            fallback_post=incoming_post,
                                        )
                                    else:
                                        out_b = incoming_post(mlp_b_loc, prev_res_b, prev_post_b, prev_comb_b)
                                        src_b = self.engram.mix_half(out_b, proj_b, metadata, 1)
                                else:
                                    src_b = self.engram.mix_half(out_b, proj_b, metadata, 1)
                                proj_b = None
                                out_b = None
                                incoming = (src_a, src_b)
                            else:
                                if (
                                    engram_prefetched_blk0 is None
                                    and self.engram_prefetch_blk0_mode_val == 2
                                    and getattr(self.engram, "cr_proj_block_packed", None) is not None
                                ):
                                    mlp_b = _finish_engram_mlp_b(p_mlp_b, out_a_dep)
                                    p_blk0_late = self.engram.start_proj_block_prefetch(0, dependencies=(mlp_b,))
                                    full = self.engram.assemble_gathered(engram_gathered)
                                    out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                                    engram_prefetched_blk0 = self.engram.finish_proj_block_prefetch(p_blk0_late, out_b)
                                else:
                                    full = self.engram.assemble_gathered(engram_gathered)
                                    full_dep = full[-1] if isinstance(full, tuple) else full
                                    mlp_b = _finish_engram_mlp_b(p_mlp_b, full_dep)
                                    out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                                stream_plain_kw = {"prefetched_blk0": engram_prefetched_blk0}
                                if engram_prefetched_blk1 is not None:
                                    stream_plain_kw["prefetched_blk1"] = engram_prefetched_blk1
                                proj_a, proj_b = self.engram.stream_project_dual(full, **stream_plain_kw)
                                engram_prefetched_blk0 = engram_prefetched_blk1 = None
                                full = None
                                if deferred_post_a and getattr(self.engram, "supports_fused_post_mix_half", False):
                                    src_a = self.engram.mix_half_from_post(
                                        prev_mlp_a,
                                        prev_res_a,
                                        prev_post_a,
                                        prev_comb_a,
                                        proj_a,
                                        metadata,
                                        0,
                                        fallback_post=incoming_post,
                                    )
                                    prev_mlp_a = prev_res_a = prev_post_a = prev_comb_a = None
                                    deferred_post_a = False
                                else:
                                    out_a = _ensure_out_a()
                                    src_a = self.engram.mix_half(out_a, proj_a, metadata, 0)
                                proj_a = None
                                out_a = None
                                src_b = self.engram.mix_half(out_b, proj_b, metadata, 1)
                                proj_b = None
                                out_b = None
                                incoming = (src_a, src_b)
                        else:
                            out_a = _ensure_out_a()
                            ga, gb = self.engram.split_gathered_halves(engram_gathered)
                            mlp_b = _finish_engram_mlp_b(p_mlp_b, gb)
                            out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                            if getattr(self.engram, "has_stream_block_projection", False):
                                proj_a = self.engram.stream_project_half(ga)
                                ga = None
                                src_a = self.engram.mix_half(out_a, proj_a, metadata, 0)
                                proj_a = None
                                out_a = None
                                proj_b = self.engram.stream_project_half(gb)
                                gb = None
                                src_b = self.engram.mix_half(out_b, proj_b, metadata, 1)
                                proj_b = None
                                out_b = None
                                incoming = (src_a, src_b)
                            else:
                                rank_bufs = self.engram.gather_projection_rank_blocks()
                                proj_a = self.engram.project_gathered_half(ga, rank_bufs=rank_bufs)
                                ga = None
                                src_a = self.engram.mix_half(out_a, proj_a, metadata, 0)
                                proj_a = None
                                out_a = None
                                proj_b = self.engram.project_gathered_half(gb, rank_bufs=rank_bufs)
                                gb = None
                                rank_bufs = None
                                src_b = self.engram.mix_half(out_b, proj_b, metadata, 1)
                                proj_b = None
                                out_b = None
                                incoming = (src_a, src_b)
                        deferred_engram = False
                    elif getattr(self.engram, "projection_half", None) is not None:
                        out_a = _ensure_out_a()
                        engram_gathered_a, engram_gathered_b = self.engram.split_gathered_halves(engram_gathered)
                        deferred_engram = True
                    else:
                        out_a = _ensure_out_a()
                        engram_proj = self.engram.project_gathered(
                            engram_gathered, proj_weight_chunks=engram_proj_weight_chunks
                        )
                        deferred_engram = True
                else:
                    out_a = _ensure_out_a()
                    mlp_b = _finish_engram_mlp_b(p_mlp_b, out_a)
                    out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                    mixed = self.engram(torch.cat((out_a, out_b), dim=0), metadata)
                    incoming = (mixed[:s_tok], mixed[s_tok:])
            else:
                if len(incoming) == 2 and incoming[1] is None and deferred_src_b is not None:
                    incoming = (incoming[0], _resolve_src_b(None, incoming[0]))
                res_cat = torch.cat(incoming, dim=0)
                if engram_gathered is not None:
                    mixed = self.engram.mix(
                        res_cat,
                        self.engram.project_gathered(engram_gathered, proj_weight_chunks=engram_proj_weight_chunks),
                        metadata,
                    )
                elif engram_projected is not None:
                    mixed = self.engram.mix(res_cat, engram_projected, metadata)
                else:
                    mixed = self.engram(res_cat, metadata)
                incoming = (mixed[:s_tok], mixed[s_tok:])

        pre_mix_a, pre_mix_b = pre_mix
        if self.has_image_mask:
            if isinstance(image_mask, tuple):
                if len(image_mask) != 2 or any(
                    half_mask is not None and (half_mask.ndim != 1 or half_mask.shape[0] != s_tok)
                    for half_mask in image_mask
                ):
                    raise ValueError(
                        f"pre-sharded row_shard_dma image_mask must be a 2-tuple of 1D length-{s_tok} tensors or None"
                    )
                mask_a, mask_b = image_mask
            else:
                if image_mask is None:
                    image_mask = metadata.token_ids >= 129280
                mask_a = torch.index_select(image_mask, 0, self.shard_rows_a)
                mask_b = torch.index_select(image_mask, 0, self.shard_rows_b)
        else:
            mask_a = mask_b = None
        valid_a = (metadata.live_counts[:1] - self.shard_offset_a).clamp(0, s_tok).to(torch.int32)
        valid_b = (metadata.live_counts[:1] - self.shard_offset_b).clamp(0, s_tok).to(torch.int32)
        ffn_packed = getattr(self, "ffn_packed_gather", False)
        ffn_views3 = bool(ffn_packed and getattr(self, "ffn_packed_views3", False))

        def _start_ffn_gather(half_idx, shard_data, *, dep):
            if ffn_views3:
                cr_packed = self.cr_ffn_packed_0 if half_idx == 0 else self.cr_ffn_packed_1
                op = self._ffn_views3_op_0 if half_idx == 0 else self._ffn_views3_op_1
                dev = shard_data.device
                hidden = op.hidden
                top_k = op.top_k
                full_vals = torch.empty((h, hidden), dtype=torch.float8_e4m3fn, device=dev)
                full_srows = torch.empty((1, h, hidden // 32), dtype=torch.uint8, device=dev)
                full_smma = torch.empty((1, h // 128, hidden // 128, 32, 4, 4), dtype=torch.uint8, device=dev)
                route_ids = torch.empty((h, top_k), dtype=torch.int32, device=dev)
                route_weights = torch.empty((h, top_k), dtype=torch.float32, device=dev)
                dep_list = [dep]
                _start_ffn_packed_gather_views3(
                    shard_data,
                    full_vals,
                    full_srows,
                    full_smma,
                    route_ids,
                    route_weights,
                    dep_list,
                    op.handle,
                    cr_packed.stream_handle,
                )
                return ("views3", shard_data, full_vals, full_srows, full_smma, route_ids, route_weights, dep_list, cr_packed.stream_handle)
            if ffn_packed:
                cr_packed = self.cr_ffn_packed_0 if half_idx == 0 else self.cr_ffn_packed_1
                return _start_concurrent(cr_packed, shard_data, dependencies=(dep,), copy_input=False)
            vals_sh, meta_sh = shard_data
            cr_vals = self.cr_ffn_vals_0 if half_idx == 0 else self.cr_ffn_vals_1
            cr_meta = self.cr_ffn_meta_0 if half_idx == 0 else self.cr_ffn_meta_1
            p_vals = _start_concurrent(cr_vals, vals_sh, dependencies=(dep,), copy_input=False)
            p_meta = _start_concurrent(cr_meta, meta_sh, dependencies=(p_vals.output,), copy_input=False)
            return p_vals, p_meta

        def _finish_ffn_gather(half_idx, pending, dep):
            if ffn_views3:
                _, shard_data, full_vals, full_srows, full_smma, route_ids, route_weights, dep_list, stream_h = pending
                _join_ffn_packed_gather_views3(
                    shard_data, full_vals, full_srows, full_smma, route_ids, route_weights, dep_list, dep, stream_h
                )
                return (full_vals, full_srows, full_smma, route_ids, route_weights), None, route_weights
            if ffn_packed:
                cr_packed = self.cr_ffn_packed_0 if half_idx == 0 else self.cr_ffn_packed_1
                full_packed = cr_packed.finish(pending, dep)
                return full_packed, None, full_packed
            p_vals, p_meta = pending
            cr_vals = self.cr_ffn_vals_0 if half_idx == 0 else self.cr_ffn_vals_1
            cr_meta = self.cr_ffn_meta_0 if half_idx == 0 else self.cr_ffn_meta_1
            vals_full = cr_vals.finish(p_vals, dep)
            meta_full = cr_meta.finish(p_meta, vals_full)
            return vals_full, meta_full, meta_full

        def _ffn_shard_dep(shard_data):
            return shard_data if ffn_packed else shard_data[1]

        def _ffn_pending_output(pending):
            if ffn_views3:
                return pending[6]
            return pending.output if ffn_packed else pending[1].output

        blk0_in_mla_b = bool(
            ffn_engram_blk0_prefetches is not None
            and len(ffn_engram_blk0_prefetches) > 0
            and self.engram_early_kconcat_prefetch
            and self.engram_dma_opt
            and getattr(self, "row_shard_attention", False)
        )
        pending_blk0_mla = []

        def _maybe_start_blk0_mla(deps):
            if not blk0_in_mla_b:
                return
            cur_deps = deps if isinstance(deps, tuple) else (deps,)
            for eng_b0, st_b0 in ffn_engram_blk0_prefetches:
                p_b0 = eng_b0.start_proj_block_prefetch(0, dependencies=cur_deps, dma_only=False)
                if p_b0 is not None:
                    pending_blk0_mla.append((eng_b0, p_b0, st_b0))
                    cur_deps = (eng_b0.pending_proj_block_dep(p_b0),)

        def _maybe_finish_blk0_mla(dep):
            cur_dep = dep
            for eng_b0, p_b0, st_b0 in pending_blk0_mla:
                blk0 = eng_b0.finish_proj_block_prefetch(p_b0, cur_dep)
                st_b0["prefetched_blk0"] = blk0
                cur_dep = eng_b0.proj_block_dep(blk0)
            pending_blk0_mla.clear()
            return cur_dep

        def _mix_engram_half(out_half, half_idx):
            nonlocal engram_gathered_a, engram_gathered_b
            proj_kw = {"proj_weight_chunks": engram_proj_weight_chunks} if engram_proj_weight_chunks else {}
            if engram_proj is not None:
                proj = engram_proj[:s_tok] if half_idx == 0 else engram_proj[s_tok:]
            elif half_idx == 0:
                proj = self.engram.project_gathered_half(engram_gathered_a, **proj_kw)
                engram_gathered_a = None
            else:
                proj = self.engram.project_gathered_half(engram_gathered_b, **proj_kw)
                engram_gathered_b = None
            return self.engram.mix_half(out_half, proj, metadata, half_idx)

        _attn_hc_emit = bool(getattr(self, "attn_hc_emit_mxfp8", False))
        _attn_hc_enc = []

        def _call_attn_hc(*hc_args, **hc_kw):
            hc_out = self.attention_hc(*hc_args, **hc_kw)
            if _attn_hc_emit:
                res_o, post_o, comb_o, norm_bf16_o, fp8_vals_o, fp8_smma_o = hc_out
                tok_o = norm_bf16_o if norm_bf16_o is not None else fp8_vals_o
                _attn_hc_enc.append((tok_o, (fp8_vals_o, None, fp8_smma_o)))
                return res_o, post_o, comb_o, tok_o
            return hc_out

        def _pop_attn_qkv_enc(tok):
            if not _attn_hc_emit:
                return None
            for idx_e in range(len(_attn_hc_enc) - 1, -1, -1):
                if _attn_hc_enc[idx_e][0] is tok:
                    return _attn_hc_enc.pop(idx_e)[1]
            return None

        def _run_shard_qkv_q(source_shard, *q_args, **q_kw):
            enc = _pop_attn_qkv_enc(source_shard)
            if enc is not None:
                q_kw["qkv_encoded"] = enc
            return self.attention.run_shard_qkv_q(source_shard, *q_args, **q_kw)

        def _run_shard_mla_wo_local(source_shard, *m_args, **m_kw):
            enc = _pop_attn_qkv_enc(source_shard)
            if enc is not None:
                m_kw["qkv_encoded"] = enc
            return self.attention.run_shard_mla_wo_local(source_shard, *m_args, **m_kw)

        def _run_attn_hc_half_b(mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b):
            if deferred_engram:
                out_b = incoming_post(mlp_b, prev_res_b, prev_post_b, prev_comb_b)
                src_b = _mix_engram_half(out_b, 1)
                return _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
            return _call_attn_hc(mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)

        def _finish_mlp_b_any(pending_mlp, dep):
            if isinstance(pending_mlp, _PacedPendingMlpB):
                m0 = pending_mlp.cr_1a.finish(pending_mlp.pending_0, dep)
                p1 = _start_concurrent(
                    pending_mlp.cr_1b,
                    pending_mlp.partial_1,
                    output=m0 if pending_mlp.zero_copy else None,
                    dependencies=(dep,) if pending_mlp.zero_copy else (m0, dep),
                    copy_input=False,
                )
                m1 = pending_mlp.cr_1b.finish(p1, dep)
                return m1 if pending_mlp.zero_copy else torch.cat((m0, m1), dim=0)
            return self.cr_mlp_1.finish(pending_mlp, dep)

        if getattr(self, "row_shard_attention", False):
            sh_kw_a = {"half_idx": 0, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
            sh_kw_b = {"half_idx": 1, "shard_inputs": shard_inputs} if shard_inputs is not None else {}
            mla_kw = {"shard_inputs": shard_inputs} if shard_inputs is not None else {}
            phased_cur_qb = attn_weights if isinstance(attn_weights, PhasedDS41Qb) else None
            cur_weights = None if phased_cur_qb is not None else attn_weights

            def _ensure_cur_weights(dep_tensor):
                nonlocal cur_weights
                if cur_weights is None and pending_attn_weights is not None and weight_gather is not None:
                    cur_weights = weight_gather.finish_all(pending_attn_weights, [dep_tensor])
                    qb_anchor = getattr(getattr(getattr(cur_weights, "q_b", None), "weight", None), "values", dep_tensor)
                    _kick_src_b(qb_anchor)
                else:
                    _kick_src_b(dep_tensor)
                qb_kw = {} if cur_weights is None else {"q_b_weight": cur_weights.q_b}
                wo_kw = {} if cur_weights is None else {"output_weight": cur_weights.output}
                return qb_kw, wo_kw

            def _start_phased_wo_b(lidx, deps):
                if getattr(weight_gather, "_supports_phased_start_wo_b_only", False):
                    return weight_gather.start_wo_b_only(lidx, deps, channel_token=weight_channel_token, phased=True)
                return weight_gather.start_wo_b_only(lidx, deps, channel_token=weight_channel_token)

            use_split_wo_base = bool(
                getattr(self, "split_wo_wait", False)
                and weight_gather is not None
                and hasattr(weight_gather, "finish_wo_a_only")
                and hasattr(self.attention, "supports_split_wo_wait")
                and self.attention.supports_split_wo_wait()
            )

            if self.pipelined_attn == "mla_wo" and getattr(self, "p2p_kv_gather", False):
                has_index_side = getattr(self.attention, "index_side", None) is not None
                kv_split = getattr(self, "kv_split_gather", False)
                local_kw = {"return_quantized": True} if has_index_side else {}
                if kv_split:
                    local_kw["pack_kv"] = False
                iq_quant_a = iq_quant_b = None
                attn_mix_a = torch.empty_like(pre_mix_a)
                has_p_mlp_b = deferred_engram or len(incoming) > 2
                if deferred_engram:
                    src_a = _mix_engram_half(out_a, 0)
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                elif len(incoming) == 2:
                    src_a, src_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                    )
                if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                    qb_kw, wo_kw = {"q_b_weight": phased_cur_qb.q_b}, {}
                else:
                    qb_kw, wo_kw = _ensure_cur_weights(norm_a_sh)
                mlp_b_ready = None
                mlp_b_half0 = None
                p_mlp_b_half1 = None
                kv_a_gathered_holder = []
                early_mla_cr_1b = bool(
                    self.wg_decouple_wob
                    and self.dsa_r2_hoist_kva
                    and phased_cur_qb is not None
                    and weight_gather is not None
                    and weight_channel_token is not None
                    and has_p_mlp_b
                    and isinstance(p_mlp_b, _PacedPendingMlpB)
                    and self.defer_cr_mlp1_include_compressors
                    and getattr(self, "kv_uses_separate_dma", False)
                )
                if early_mla_cr_1b:
                    def _on_mla_kv_a_ready(_q_low, kv_sh):
                        nonlocal mlp_b_half0, p_mlp_b_half1
                        if kv_split:
                            gathered = tuple(g(part) for g, part in zip(self.kv_gather_parts_0, kv_sh, strict=True))
                            dep = gathered[-1]
                        else:
                            gathered = self._gather_kv_shard(self.kv_gather_0, kv_sh)
                            dep = gathered
                        kv_a_gathered_holder.append((gathered, dep))
                        mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, dep)
                        p_mlp_b_half1 = _start_concurrent(
                            p_mlp_b.cr_1b,
                            p_mlp_b.partial_1,
                            output=mlp_b_half0 if p_mlp_b.zero_copy else None,
                            dependencies=(dep,) if p_mlp_b.zero_copy else (mlp_b_half0, dep),
                            copy_input=False,
                        )

                    local_a = _run_shard_mla_wo_local(
                        norm_a_sh,
                        indices=indices,
                        shard_rows=self.shard_rows_a,
                        on_kv_ready=_on_mla_kv_a_ready,
                        hoist_kva=True,
                        **sh_kw_a,
                        **local_kw,
                        **qb_kw,
                    )
                else:
                    local_a = _run_shard_mla_wo_local(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a, **local_kw, **qb_kw
                    )
                if has_index_side:
                    q_a, kv_a_sh, iq_a, iw_a, angles_a, iq_quant_a = local_a
                else:
                    q_a, kv_a_sh, iq_a, iw_a, angles_a = local_a
                if kv_a_gathered_holder:
                    kv_a_full, kv_a_dep = kv_a_gathered_holder[0]
                elif kv_split:
                    kv_a_full = tuple(g(part) for g, part in zip(self.kv_gather_parts_0, kv_a_sh, strict=True))
                    kv_a_dep = kv_a_full[-1]
                else:
                    kv_a_full = self._gather_kv_shard(self.kv_gather_0, kv_a_sh)
                    kv_a_dep = kv_a_full
                ph_wo_holder = []
                wo_fn_kw = {}
                if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                    defer_mlp1 = bool(
                        has_p_mlp_b and self.defer_cr_mlp1_include_compressors and getattr(self, "kv_uses_separate_dma", False)
                    )
                    paced_mlp1 = bool(has_p_mlp_b and isinstance(p_mlp_b, _PacedPendingMlpB))
                    if paced_mlp1 and p_mlp_b_half1 is not None:
                        wo_deps = [p_mlp_b_half1.output, kv_a_dep]
                    elif paced_mlp1:
                        mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, kv_a_dep)
                        p_mlp_b_half1 = _start_concurrent(
                            p_mlp_b.cr_1b,
                            p_mlp_b.partial_1,
                            output=mlp_b_half0 if p_mlp_b.zero_copy else None,
                            dependencies=(kv_a_dep,) if p_mlp_b.zero_copy else (mlp_b_half0, kv_a_dep),
                            copy_input=False,
                        )
                        if defer_mlp1:
                            wo_deps = [p_mlp_b_half1.output, kv_a_dep]
                        else:
                            mlp_b_half1 = p_mlp_b.cr_1b.finish(p_mlp_b_half1, kv_a_dep)
                            mlp_b_ready = mlp_b_half1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, mlp_b_half1), dim=0)
                            p_mlp_b_half1 = None
                            wo_deps = [mlp_b_ready, kv_a_dep]
                    elif has_p_mlp_b and not defer_mlp1:
                        mlp_b_ready = _finish_mlp_b_any(p_mlp_b, kv_a_dep)
                        wo_deps = [mlp_b_ready, kv_a_dep]
                    elif defer_mlp1:
                        wo_deps = [p_mlp_b.output, kv_a_dep]
                    else:
                        wo_deps = [kv_a_dep]
                    p_ph_wo_early = getattr(phased_cur_qb, "pending_wo", None)
                    p_ph_woa_early = getattr(phased_cur_qb, "pending_woa", None)

                    def _finish_deferred_mlp1(dep_t, _defer=defer_mlp1, _paced=paced_mlp1):
                        nonlocal mlp_b_ready, p_mlp_b_half1
                        if not _defer or mlp_b_ready is not None:
                            return
                        if _paced and p_mlp_b_half1 is not None:
                            m1 = p_mlp_b.cr_1b.finish(p_mlp_b_half1, dep_t)
                            mlp_b_ready = m1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, m1), dim=0)
                            p_mlp_b_half1 = None
                        else:
                            mlp_b_ready = _finish_mlp_b_any(p_mlp_b, dep_t)

                    if p_ph_woa_early is not None:
                        p_ph_wob = _start_phased_wo_b(phased_cur_qb.layer_index, wo_deps)
                        if use_split_wo_base:
                            wo_a_holder = []

                            def _finish_ph_wo_a(att_t, _pa=p_ph_woa_early):
                                wo_a = weight_gather.assemble_wo_a_from_pending(_pa)
                                wo_a_holder.append(wo_a)
                                return wo_a

                            def _finish_ph_wo_b(wo_a_dep, _pb=p_ph_wob):
                                wo_b = weight_gather.finish_wo_b_only(_pb, [wo_a_dep])
                                _finish_deferred_mlp1(wo_a_dep if getattr(_pb, "static_wob", None) is not None else wo_b.values)
                                ph_wo_holder.append(weight_gather.assemble_wo_weights(wo_a_holder[0], wo_b))
                                return wo_b

                            wo_fn_kw = {"split_output_weight_fns": (_finish_ph_wo_a, _finish_ph_wo_b, lambda: ph_wo_holder[0])}
                        else:

                            def _finish_ph_wo(att_t, _pa=p_ph_woa_early, _pb=p_ph_wob):
                                wo_a = weight_gather.assemble_wo_a_from_pending(_pa)
                                wo_b = weight_gather.finish_wo_b_only(_pb, [att_t])
                                _finish_deferred_mlp1(wo_a.values if getattr(_pb, "static_wob", None) is not None else wo_b.values)
                                wo = weight_gather.assemble_wo_weights(wo_a, wo_b)
                                ph_wo_holder.append(wo)
                                return wo

                            wo_fn_kw = {"output_weight_fn": _finish_ph_wo}
                    else:
                        p_ph_wo = (
                            p_ph_wo_early
                            if p_ph_wo_early is not None
                            else weight_gather.start_wo(
                                phased_cur_qb.layer_index, wo_deps, channel_token=weight_channel_token
                            )
                        )
                        if use_split_wo_base:
                            wo_a_holder = []

                            def _finish_ph_wo_a(att_t, _p=p_ph_wo):
                                wo_a = weight_gather.finish_wo_a_only(_p, [att_t])
                                wo_a_holder.append(wo_a)
                                return wo_a

                            def _finish_ph_wo_b(wo_a_dep, _p=p_ph_wo):
                                wo_b = weight_gather.finish_wo_b_only(_p, [wo_a_dep])
                                _finish_deferred_mlp1(wo_a_dep if getattr(_p, "static_wob", None) is not None else wo_b.values)
                                ph_wo_holder.append(weight_gather.assemble_wo_weights(wo_a_holder[0], wo_b))
                                return wo_b

                            wo_fn_kw = {"split_output_weight_fns": (_finish_ph_wo_a, _finish_ph_wo_b, lambda: ph_wo_holder[0])}
                        else:

                            def _finish_ph_wo(att_t, _p=p_ph_wo):
                                wo = weight_gather.finish_wo_only(_p, [att_t])
                                _finish_deferred_mlp1(wo.wo_a.values if getattr(_p, "static_wob", None) is not None else wo.wo_b.values)
                                ph_wo_holder.append(wo)
                                return wo

                            wo_fn_kw = {"output_weight_fn": _finish_ph_wo}
                wc = self.attention.init_window_cache(metadata, kv_a_dep.device) if window_cache is None else window_cache
                pending_compress = (
                    self.attention.global_kv.compressor.init_pending(metadata, kv_a_dep.device)
                    if getattr(self.attention, "global_kv", None) is not None
                    else None
                )
                src_kw_a = {**mla_kw, **wo_kw, **wo_fn_kw, **({"iq_quant": iq_quant_a} if iq_quant_a is not None else {})}
                att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                    q_a,
                    kv_a_full,
                    iq_a,
                    iw_a,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=wc,
                    half_idx=0,
                    shard_rows=self.shard_rows_a,
                    layer_angles=angles_a,
                    pending_compress=pending_compress,
                    **src_kw_a,
                )
                if ph_wo_holder:
                    wo_kw = {"output_weight": ph_wo_holder[0]}
                if has_attn:
                    att_a = steer_attention(att_a, steering, torch.index_select(token_scale, 0, self.shard_rows_a))
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a
                )
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                defer_ffn_a = self.defer_ffna_behind_kvb
                attn_mix_b = torch.empty_like(pre_mix_b)
                if not has_p_mlp_b:
                    if not defer_ffn_a:
                        p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=_ffn_shard_dep(ffn_a_sh))
                        src_b = _resolve_src_b(src_b, _ffn_pending_output(p_ffn_a))
                    else:
                        src_b = _resolve_src_b(src_b, _ffn_shard_dep(ffn_a_sh))
                    res_b, post_b, comb_b, norm_b_sh = _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                else:
                    if mlp_b_ready is not None:
                        mlp_b = mlp_b_ready
                        if not defer_ffn_a:
                            p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=_ffn_shard_dep(ffn_a_sh))
                    elif p_mlp_b_half1 is not None:
                        ffn_a_anchor = _ffn_shard_dep(ffn_a_sh)
                        if mlp_b_half0 is None:
                            mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, ffn_a_anchor)
                        m1 = p_mlp_b.cr_1b.finish(p_mlp_b_half1, ffn_a_anchor)
                        mlp_b = m1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, m1), dim=0)
                        if not defer_ffn_a:
                            p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b)
                    else:
                        mlp_b = _finish_mlp_b_any(p_mlp_b, _ffn_shard_dep(ffn_a_sh))
                        if not defer_ffn_a:
                            p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b)
                    res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                        mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b
                    )
                local_b = _run_shard_mla_wo_local(
                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **local_kw, **qb_kw
                )
                if has_index_side:
                    q_b, kv_b_sh, iq_b, iw_b, angles_b, iq_quant_b = local_b
                else:
                    q_b, kv_b_sh, iq_b, iw_b, angles_b = local_b
                if kv_split:
                    kv_b_full = tuple(
                        g(part, dependencies=(kv_a_dep,)) for g, part in zip(self.kv_gather_parts_1, kv_b_sh, strict=True)
                    )
                    kv_b_dep = kv_b_full[-1]
                else:
                    kv_b_full = self._gather_kv_shard(self.kv_gather_1, kv_b_sh, dependencies=(kv_a_dep,))
                    kv_b_dep = kv_b_full
                if defer_ffn_a:
                    p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=kv_b_dep)
                _maybe_start_blk0_mla((_ffn_pending_output(p_ffn_a), kv_b_dep))
                src_kw_b = {**mla_kw, **wo_kw, **({"iq_quant": iq_quant_b} if iq_quant_b is not None else {})}
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b,
                    kv_b_full,
                    iq_b,
                    iw_b,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=wc,
                    half_idx=1,
                    shard_rows=self.shard_rows_b,
                    layer_angles=angles_b,
                    pending_compress=pending_compress,
                    **src_kw_b,
                )
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                if has_attn:
                    att_b = steer_attention(att_b, steering, torch.index_select(token_scale, 0, self.shard_rows_b))
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b
                )
                _maybe_start_csf_a(ffn_norm_b_sh)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                ffn_a_dep = _maybe_finish_blk0_mla(ffn_a_dep)
                ffn_a_sh = p_ffn_a = None
            elif self.pipelined_attn == "mla_wo":
                has_index_side = getattr(self.attention, "index_side", None) is not None
                kv_views3 = bool(getattr(self, "kv_comp_views3", False))
                local_kw = {"return_quantized": True} if has_index_side else {}

                def _start_kv(half_idx, kv_sh, deps):
                    cr = self.cr_kv_gather_0 if half_idx == 0 else self.cr_kv_gather_1
                    if kv_views3:
                        op = self._kv_views3_op_0 if half_idx == 0 else self._kv_views3_op_1
                        dev, dt = kv_sh.device, kv_sh.dtype
                        dep_list = list(deps)
                        if op.kv_cols == 2560:
                            win = torch.empty((h, 512), dtype=dt, device=dev)
                            val = torch.empty((h, 1024), dtype=dt, device=dev)
                            gate = torch.empty((h, 1024), dtype=dt, device=dev)
                            _start_kv_gather_views3_r2(kv_sh, win, val, gate, dep_list, op.handle, cr.stream_handle)
                            return ("views3_r2", kv_sh, win, val, gate, dep_list, cr.stream_handle)
                        win = torch.empty((h, 512), dtype=dt, device=dev)
                        val = torch.empty((h, 512), dtype=dt, device=dev)
                        _start_kv_gather_views3_r1(kv_sh, win, val, dep_list, op.handle, cr.stream_handle)
                        return ("views3_r1", kv_sh, win, val, dep_list, cr.stream_handle)
                    return _start_concurrent(cr, kv_sh, dependencies=deps, copy_input=False)

                def _finish_kv(half_idx, pending, dep):
                    if kv_views3:
                        if pending[0] == "views3_r2":
                            _, kv_sh, win, val, gate, dep_list, stream_h = pending
                            _join_kv_gather_views3_r2(kv_sh, win, val, gate, dep_list, dep, stream_h)
                            return (win, val, gate), gate
                        _, kv_sh, win, val, dep_list, stream_h = pending
                        _join_kv_gather_views3_r1(kv_sh, win, val, dep_list, dep, stream_h)
                        return (win, val), val
                    cr = self.cr_kv_gather_0 if half_idx == 0 else self.cr_kv_gather_1
                    out = cr.finish(pending, dep)
                    ratio = getattr(self.attention, "ratio", 0)
                    if self.attention.global_kv is not None and out.ndim == 2:
                        if ratio == 2 and out.shape[1] == 2560:
                            win, val_f32, gate_f32 = _split_kv_pack_r2(out)
                            val_bf16 = val_f32.view(torch.bfloat16)
                            gate_bf16 = gate_f32.view(torch.bfloat16)
                            return (win, val_bf16, gate_bf16), gate_bf16
                        if ratio > 0 and out.shape[1] == 1024:
                            win = out[:, :512].contiguous()
                            val = out[:, 512:1024].contiguous()
                            return (win, val), val
                    return out, out

                def _kv_t(kv_val):
                    return kv_val[-1] if isinstance(kv_val, tuple) else kv_val

                iq_quant_a = iq_quant_b = None
                defer_qb = self.defer_qb_half_b
                hoist_kv_dma = self.hoist_kv_engram_dma
                dsa_r2_hoist_kva = self.dsa_r2_hoist_kva
                if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    if deferred_engram:
                        src_a = _mix_engram_half(out_a, 0)
                        res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    else:
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                        res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(
                            mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                        )
                    if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                        qb_kw, wo_kw = {"q_b_weight": phased_cur_qb.q_b}, {}
                        _kick_src_b(phased_cur_qb.q_b.weight.values)
                    else:
                        qb_kw, wo_kw = _ensure_cur_weights(norm_a_sh)
                    kv_sep_from_mlp = bool(getattr(self, "kv_sep_from_mlp", False))
                    p_kv_a_hoisted = []
                    mlp_b_holder = [None]
                    paced_comp_mlp1 = bool(isinstance(p_mlp_b, _PacedPendingMlpB) and self.pace_comp_crmlp1)
                    comp_mlp_b_half0 = [None]
                    comp_p_mlp_b_half1 = [None]
                    pre_qb_b = None
                    pre_qb_b_dep = None
                    if dsa_r2_hoist_kva:
                        on_qb_ready_r2 = None
                        if paced_comp_mlp1:
                            # FC29-3b STRICTLY PRESERVED: finish cr_mlp_1b and free partial_b (90 MiB)
                            # strictly BEFORE allocating kv_a_full (45 MiB).
                            def _on_kv_a_hoist_r2(_q_low, kv_sh):
                                kv_t = _kv_t(kv_sh)
                                m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, kv_t)
                                comp_mlp_b_half0[0] = m0
                                comp_p_mlp_b_half1[0] = _start_concurrent(
                                    p_mlp_b.cr_1b,
                                    p_mlp_b.partial_1,
                                    output=m0 if p_mlp_b.zero_copy else None,
                                    dependencies=(kv_t,) if p_mlp_b.zero_copy else (m0, kv_t),
                                    copy_input=False,
                                )

                            if self.comp_early_kva and not getattr(self.attention, "use_attn_micro_tiling", False):
                                def on_qb_ready_r2(q_dep, kv_sh):
                                    if comp_p_mlp_b_half1[0] is not None:
                                        m1 = p_mlp_b.cr_1b.finish(comp_p_mlp_b_half1[0], q_dep)
                                        comp_p_mlp_b_half1[0] = None
                                        mlp_b_loc = (
                                            m1 if p_mlp_b.zero_copy else torch.cat((comp_mlp_b_half0[0], m1), dim=0)
                                        )
                                        mlp_b_holder[0] = mlp_b_loc
                                        kv_deps = (mlp_b_loc, _kv_t(kv_sh), q_dep)
                                        p_kv_a_hoisted.append(_start_kv(0, kv_sh, kv_deps))
                        else:
                            def _on_kv_a_hoist_r2(_q_low, kv_sh):
                                kv_t = _kv_t(kv_sh)
                                mlp_b_loc = _finish_mlp_b_any(p_mlp_b, kv_t)
                                mlp_b_holder[0] = mlp_b_loc
                                p_kv_a_hoisted.append(_start_kv(0, kv_sh, (mlp_b_loc, kv_t)))

                        local_a = _run_shard_mla_wo_local(
                            norm_a_sh,
                            indices=indices,
                            shard_rows=self.shard_rows_a,
                            on_kv_ready=_on_kv_a_hoist_r2,
                            **({} if on_qb_ready_r2 is None else {"on_qb_ready": on_qb_ready_r2}),
                            hoist_kva=True,
                            **sh_kw_a,
                            **local_kw,
                            **qb_kw,
                        )
                    elif hoist_kv_dma and kv_sep_from_mlp:
                        if paced_comp_mlp1:
                            m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, norm_a_sh)
                            comp_mlp_b_half0[0] = m0
                            comp_p_mlp_b_half1[0] = _start_concurrent(
                                p_mlp_b.cr_1b,
                                p_mlp_b.partial_1,
                                output=m0 if p_mlp_b.zero_copy else None,
                                dependencies=(norm_a_sh,) if p_mlp_b.zero_copy else (m0, norm_a_sh),
                                copy_input=False,
                            )

                        def _on_kv_a_hoist(q_t, kv_sh):
                            kv_t = _kv_t(kv_sh)
                            if comp_p_mlp_b_half1[0] is not None:
                                m1 = p_mlp_b.cr_1b.finish(comp_p_mlp_b_half1[0], kv_t)
                                comp_p_mlp_b_half1[0] = None
                                mlp_b_loc = m1 if p_mlp_b.zero_copy else torch.cat((comp_mlp_b_half0[0], m1), dim=0)
                            else:
                                mlp_b_loc = _finish_mlp_b_any(p_mlp_b, kv_t)
                            mlp_b_holder[0] = mlp_b_loc
                            kv_deps = (
                                (mlp_b_loc, kv_t, q_t)
                                if (cur_weights is not None or phased_cur_qb is not None)
                                else (mlp_b_loc, kv_t)
                            )
                            p_kv_a_hoisted.append(_start_kv(0, kv_sh, kv_deps))

                        local_a = _run_shard_mla_wo_local(
                            norm_a_sh,
                            indices=indices,
                            shard_rows=self.shard_rows_a,
                            on_kv_ready=_on_kv_a_hoist,
                            **sh_kw_a,
                            **local_kw,
                            **qb_kw,
                        )
                    else:
                        if paced_comp_mlp1:
                            m0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, norm_a_sh)
                            comp_mlp_b_half0[0] = m0
                            comp_p_mlp_b_half1[0] = _start_concurrent(
                                p_mlp_b.cr_1b,
                                p_mlp_b.partial_1,
                                output=m0 if p_mlp_b.zero_copy else None,
                                dependencies=(norm_a_sh,) if p_mlp_b.zero_copy else (m0, norm_a_sh),
                                copy_input=False,
                            )
                        local_a = _run_shard_mla_wo_local(
                            norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a, **local_kw, **qb_kw
                        )
                    if has_index_side:
                        q_a, kv_a_sh, iq_a, iw_a, angles_a, iq_quant_a = local_a
                    else:
                        q_a, kv_a_sh, iq_a, iw_a, angles_a = local_a
                    kv_a_t = _kv_t(kv_a_sh)
                    wc = self.attention.init_window_cache(metadata, kv_a_t.device) if window_cache is None else window_cache
                    pending_compress = (
                        self.attention.global_kv.compressor.init_pending(metadata, kv_a_t.device)
                        if getattr(self.attention, "global_kv", None) is not None
                        else None
                    )
                    finish_dep = (
                        pending_compress["pending_position"]
                        if isinstance(pending_compress, dict)
                        and isinstance(pending_compress.get("pending_position"), torch.Tensor)
                        else (wc if isinstance(wc, torch.Tensor) else kv_a_t)
                    )
                    if mlp_b_holder[0] is not None:
                        mlp_b = mlp_b_holder[0]
                    elif comp_p_mlp_b_half1[0] is not None:
                        m1 = p_mlp_b.cr_1b.finish(comp_p_mlp_b_half1[0], finish_dep)
                        comp_p_mlp_b_half1[0] = None
                        mlp_b = m1 if p_mlp_b.zero_copy else torch.cat((comp_mlp_b_half0[0], m1), dim=0)
                    else:
                        mlp_b = _finish_mlp_b_any(p_mlp_b, finish_dep)
                    if p_kv_a_hoisted:
                        p_kv_a = p_kv_a_hoisted[0]
                    else:
                        kv_a_deps = (
                            (mlp_b, query_dep_tensor(q_a))
                            if (cur_weights is not None or phased_cur_qb is not None)
                            else (mlp_b,)
                        )
                        p_kv_a = _start_kv(0, kv_a_sh, kv_a_deps)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                        mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b
                    )
                    if not defer_qb:
                        local_b = _run_shard_mla_wo_local(
                            norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **local_kw, **qb_kw
                        )
                        if has_index_side:
                            q_b, kv_b_sh, iq_b, iw_b, angles_b, iq_quant_b = local_b
                        else:
                            q_b, kv_b_sh, iq_b, iw_b, angles_b = local_b
                    elif (
                        dsa_r2_hoist_kva
                        and paced_comp_mlp1
                        and self.comp_early_kva
                        and self.comp_pre_qb_half_b
                        and not getattr(self.attention, "use_attn_micro_tiling", False)
                        and hasattr(self.attention, "run_shard_mla_wo_local_pre_qb")
                        and hasattr(self.attention, "finish_shard_mla_wo_local_qb")
                    ):
                        pre_b_kw = {**sh_kw_b, **local_kw}
                        enc_b = _pop_attn_qkv_enc(norm_b_sh)
                        if enc_b is not None:
                            pre_b_kw["qkv_encoded"] = enc_b
                        pre_qb_b = self.attention.run_shard_mla_wo_local_pre_qb(
                            norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **pre_b_kw
                        )
                        norm_b_sh = None
                        kv_b_sh_pre = pre_qb_b[2]
                        iw_b_pre = pre_qb_b[4]
                        iq_quant_b_pre = pre_qb_b[7]
                        pre_qb_b_dep = (
                            iq_quant_b_pre[-1][1]
                            if iq_quant_b_pre
                            else (iw_b_pre if iw_b_pre is not None else _kv_t(kv_b_sh_pre))
                        )
                else:
                    pre_qb_b = None
                    pre_qb_b_dep = None
                    src_a, src_b = incoming
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                        qb_kw, wo_kw = {"q_b_weight": phased_cur_qb.q_b}, {}
                        _kick_src_b(phased_cur_qb.q_b.weight.values)
                    else:
                        qb_kw, wo_kw = _ensure_cur_weights(norm_a_sh)
                    p_kv_a_hoisted = []
                    if dsa_r2_hoist_kva or hoist_kv_dma:
                        def _on_kv_a_hoist_plain(q_t, kv_sh):
                            kv_t = _kv_t(kv_sh)
                            kv_deps = (kv_t, q_t, cur_weights.output.wo_b.values) if cur_weights is not None else (kv_t,)
                            p_kv_a_hoisted.append(_start_kv(0, kv_sh, kv_deps))

                        local_a = _run_shard_mla_wo_local(
                            norm_a_sh,
                            indices=indices,
                            shard_rows=self.shard_rows_a,
                            on_kv_ready=_on_kv_a_hoist_plain,
                            hoist_kva=dsa_r2_hoist_kva,
                            **sh_kw_a,
                            **local_kw,
                            **qb_kw,
                        )
                    else:
                        local_a = _run_shard_mla_wo_local(
                            norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a, **local_kw, **qb_kw
                        )
                    if has_index_side:
                        q_a, kv_a_sh, iq_a, iw_a, angles_a, iq_quant_a = local_a
                    else:
                        q_a, kv_a_sh, iq_a, iw_a, angles_a = local_a
                    kv_a_t = _kv_t(kv_a_sh)
                    if p_kv_a_hoisted:
                        p_kv_a = p_kv_a_hoisted[0]
                    else:
                        kv_a_deps = (
                            (kv_a_t, query_dep_tensor(q_a), cur_weights.output.wo_b.values)
                            if cur_weights is not None
                            else (kv_a_t,)
                        )
                        p_kv_a = _start_kv(0, kv_a_sh, kv_a_deps)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    src_b = _resolve_src_b(src_b, query_dep_tensor(q_a))
                    res_b, post_b, comb_b, norm_b_sh = _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    if not defer_qb:
                        local_b = _run_shard_mla_wo_local(
                            norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **local_kw, **qb_kw
                        )
                        if has_index_side:
                            q_b, kv_b_sh, iq_b, iw_b, angles_b, iq_quant_b = local_b
                        else:
                            q_b, kv_b_sh, iq_b, iw_b, angles_b = local_b
                    wc = self.attention.init_window_cache(metadata, kv_a_t.device) if window_cache is None else window_cache
                    pending_compress = (
                        self.attention.global_kv.compressor.init_pending(metadata, kv_a_t.device)
                        if getattr(self.attention, "global_kv", None) is not None
                        else None
                    )
                kv_a_join_dep = (
                    pre_qb_b_dep if pre_qb_b is not None else (norm_b_sh if defer_qb else _kv_t(kv_b_sh))
                )
                kv_a_full, kv_a_done = _finish_kv(0, p_kv_a, kv_a_join_dep)
                kv_a_sh = p_kv_a = None
                if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                    p_ph_wo_early = getattr(phased_cur_qb, "pending_wo", None)
                    p_ph_woa_early = getattr(phased_cur_qb, "pending_woa", None)
                    ph_wo_holder = []
                    if p_ph_woa_early is not None:
                        p_ph_wob = _start_phased_wo_b(phased_cur_qb.layer_index, [kv_a_done])
                        if use_split_wo_base:
                            wo_a_holder = []

                            def _finish_ph_wo_a(att_t, _pa=p_ph_woa_early):
                                wo_a = weight_gather.assemble_wo_a_from_pending(_pa)
                                wo_a_holder.append(wo_a)
                                return wo_a

                            def _finish_ph_wo_b(wo_a_dep, _pb=p_ph_wob):
                                wo_b = weight_gather.finish_wo_b_only(_pb, [wo_a_dep])
                                ph_wo_holder.append(weight_gather.assemble_wo_weights(wo_a_holder[0], wo_b))
                                return wo_b

                            wo_dispatch_kw = {"split_output_weight_fns": (_finish_ph_wo_a, _finish_ph_wo_b, lambda: ph_wo_holder[0])}
                        else:

                            def _finish_ph_wo(att_t, _pa=p_ph_woa_early, _pb=p_ph_wob):
                                wo_a = weight_gather.assemble_wo_a_from_pending(_pa)
                                wo_b = weight_gather.finish_wo_b_only(_pb, [att_t])
                                wo = weight_gather.assemble_wo_weights(wo_a, wo_b)
                                ph_wo_holder.append(wo)
                                return wo

                            wo_dispatch_kw = {"output_weight_fn": _finish_ph_wo}
                    else:
                        p_ph_wo = (
                            p_ph_wo_early
                            if p_ph_wo_early is not None
                            else weight_gather.start_wo(
                                phased_cur_qb.layer_index, [kv_a_done], channel_token=weight_channel_token
                            )
                        )
                        if use_split_wo_base:
                            wo_a_holder = []

                            def _finish_ph_wo_a(att_t, _p=p_ph_wo):
                                wo_a = weight_gather.finish_wo_a_only(_p, [att_t])
                                wo_a_holder.append(wo_a)
                                return wo_a

                            def _finish_ph_wo_b(wo_a_dep, _p=p_ph_wo):
                                wo_b = weight_gather.finish_wo_b_only(_p, [wo_a_dep])
                                ph_wo_holder.append(weight_gather.assemble_wo_weights(wo_a_holder[0], wo_b))
                                return wo_b

                            wo_dispatch_kw = {"split_output_weight_fns": (_finish_ph_wo_a, _finish_ph_wo_b, lambda: ph_wo_holder[0])}
                        else:

                            def _finish_ph_wo(att_t, _p=p_ph_wo):
                                wo = weight_gather.finish_wo_only(_p, [att_t])
                                ph_wo_holder.append(wo)
                                return wo

                            wo_dispatch_kw = {"output_weight_fn": _finish_ph_wo}
                    src_kw_a = {**mla_kw, **wo_dispatch_kw, **({"iq_quant": iq_quant_a} if iq_quant_a is not None else {})}
                    att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                        q_a,
                        kv_a_full,
                        iq_a,
                        iw_a,
                        metadata,
                        selection,
                        indices=indices,
                        window_cache=wc,
                        half_idx=0,
                        shard_rows=self.shard_rows_a,
                        layer_angles=angles_a,
                        pending_compress=pending_compress,
                        **src_kw_a,
                    )
                    wo_kw = {"output_weight": ph_wo_holder[0]}
                    if defer_qb:
                        kv_b_base_deps = (att_a,)
                        if pre_qb_b is not None:
                            kv_b_sh = pre_qb_b[2]
                            p_kv_b = _start_kv(1, kv_b_sh, (*kv_b_base_deps, _kv_t(kv_b_sh)))
                            local_b = self.attention.finish_shard_mla_wo_local_qb(
                                pre_qb_b, return_quantized=has_index_side, **qb_kw
                            )
                            pre_qb_b = None
                            if has_index_side:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b, iq_quant_b = local_b
                            else:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b = local_b
                        else:
                            p_kv_b_hoisted = []
                            if dsa_r2_hoist_kva or hoist_kv_dma:
                                def _on_kv_b_hoist(_q_t, kv_sh):
                                    p_kv_b_hoisted.append(_start_kv(1, kv_sh, (*kv_b_base_deps, _kv_t(kv_sh))))

                                local_b = _run_shard_mla_wo_local(
                                    norm_b_sh,
                                    indices=indices,
                                    shard_rows=self.shard_rows_b,
                                    on_kv_ready=_on_kv_b_hoist,
                                    hoist_kva=dsa_r2_hoist_kva,
                                    **sh_kw_b,
                                    **local_kw,
                                    **qb_kw,
                                )
                            else:
                                local_b = _run_shard_mla_wo_local(
                                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **local_kw, **qb_kw
                                )
                            if has_index_side:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b, iq_quant_b = local_b
                            else:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b = local_b
                            p_kv_b = (
                                p_kv_b_hoisted[0]
                                if p_kv_b_hoisted
                                else _start_kv(1, kv_b_sh, (*kv_b_base_deps, _kv_t(kv_b_sh)))
                            )
                    else:
                        p_kv_b = _start_kv(1, kv_b_sh, (kv_a_done,))
                    src_kw_b = {**mla_kw, **wo_kw, **({"iq_quant": iq_quant_b} if iq_quant_b is not None else {})}
                else:
                    src_kw_a = {**mla_kw, **wo_kw, **({"iq_quant": iq_quant_a} if iq_quant_a is not None else {})}
                    if not defer_qb:
                        p_kv_b = _start_kv(1, kv_b_sh, (kv_a_done,))
                        src_kw_b = {**mla_kw, **wo_kw, **({"iq_quant": iq_quant_b} if iq_quant_b is not None else {})}
                    att_a, sel_a_sh = self.attention.run_shard_mla_wo_source(
                        q_a,
                        kv_a_full,
                        iq_a,
                        iw_a,
                        metadata,
                        selection,
                        indices=indices,
                        window_cache=wc,
                        half_idx=0,
                        shard_rows=self.shard_rows_a,
                        layer_angles=angles_a,
                        pending_compress=pending_compress,
                        **src_kw_a,
                    )
                    if defer_qb:
                        kv_b_base_deps = (att_a,)
                        if pre_qb_b is not None:
                            kv_b_sh = pre_qb_b[2]
                            p_kv_b = _start_kv(1, kv_b_sh, (*kv_b_base_deps, _kv_t(kv_b_sh)))
                            local_b = self.attention.finish_shard_mla_wo_local_qb(
                                pre_qb_b, return_quantized=has_index_side, **qb_kw
                            )
                            pre_qb_b = None
                            if has_index_side:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b, iq_quant_b = local_b
                            else:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b = local_b
                        else:
                            p_kv_b_hoisted = []
                            if dsa_r2_hoist_kva or hoist_kv_dma:
                                def _on_kv_b_hoist_plain(_q_t, kv_sh):
                                    p_kv_b_hoisted.append(_start_kv(1, kv_sh, (*kv_b_base_deps, _kv_t(kv_sh))))

                                local_b = _run_shard_mla_wo_local(
                                    norm_b_sh,
                                    indices=indices,
                                    shard_rows=self.shard_rows_b,
                                    on_kv_ready=_on_kv_b_hoist_plain,
                                    hoist_kva=dsa_r2_hoist_kva,
                                    **sh_kw_b,
                                    **local_kw,
                                    **qb_kw,
                                )
                            else:
                                local_b = _run_shard_mla_wo_local(
                                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **local_kw, **qb_kw
                                )
                            if has_index_side:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b, iq_quant_b = local_b
                            else:
                                q_b, kv_b_sh, iq_b, iw_b, angles_b = local_b
                            p_kv_b = (
                                p_kv_b_hoisted[0]
                                if p_kv_b_hoisted
                                else _start_kv(1, kv_b_sh, (*kv_b_base_deps, _kv_t(kv_b_sh)))
                            )
                        src_kw_b = {**mla_kw, **wo_kw, **({"iq_quant": iq_quant_b} if iq_quant_b is not None else {})}
                if has_attn:
                    att_a = steer_attention(att_a, steering, torch.index_select(token_scale, 0, self.shard_rows_a))
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a
                )
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                kv_b_full, kv_b_done = _finish_kv(1, p_kv_b, _ffn_shard_dep(ffn_a_sh))
                kv_b_sh = p_kv_b = None
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=kv_b_done)
                _maybe_start_blk0_mla((_ffn_pending_output(p_ffn_a),))
                att_b, sel_b_sh = self.attention.run_shard_mla_wo_source(
                    q_b,
                    kv_b_full,
                    iq_b,
                    iw_b,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=wc,
                    half_idx=1,
                    shard_rows=self.shard_rows_b,
                    layer_angles=angles_b,
                    pending_compress=pending_compress,
                    **src_kw_b,
                )
                if sel_a_sh is not None:
                    selection = ((sel_a_sh, sel_b_sh), selection[1], selection[2])
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                if has_attn:
                    att_b = steer_attention(att_b, steering, torch.index_select(token_scale, 0, self.shard_rows_b))
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b
                )
                _maybe_start_csf_a(ffn_norm_b_sh)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                ffn_a_dep = _maybe_finish_blk0_mla(ffn_a_dep)
                ffn_a_sh = p_ffn_a = None
            elif getattr(self, "p2p_kv_gather", False):
                attn_mix_a = torch.empty_like(pre_mix_a)
                has_p_mlp_b = deferred_engram or len(incoming) > 2
                if deferred_engram:
                    src_a = _mix_engram_half(out_a, 0)
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                elif len(incoming) == 2:
                    src_a, src_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                    )
                if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                    qb_kw, wo_kw = {"q_b_weight": phased_cur_qb.q_b}, {}
                else:
                    qb_kw, wo_kw = _ensure_cur_weights(norm_a_sh)
                kv_task_0 = getattr(self, "kv_p2p_task_0", None)
                mlp_b_ready = None
                mlp_b_half0 = None
                p_mlp_b_half1 = None
                early_cr_1b_started = False
                can_early_cr_1b = bool(
                    self.wg_decouple_wob
                    and phased_cur_qb is not None
                    and weight_gather is not None
                    and weight_channel_token is not None
                    and has_p_mlp_b
                    and isinstance(p_mlp_b, _PacedPendingMlpB)
                    and self.defer_cr_mlp1_enabled
                    and getattr(self, "kv_uses_separate_dma", False)
                )
                if kv_task_0 is not None:
                    pending_kv_a = None
                    kv_rm = getattr(self, "kv_p2p_rank_major", False)

                    def _start_kv_a(q_low, wv_sh):
                        nonlocal pending_kv_a, p_mlp_b_half1, early_cr_1b_started
                        wv_full = torch.empty((h, 512), dtype=wv_sh.dtype, device=wv_sh.device)
                        if kv_rm:
                            kv_task_0.launch(q_low, [wv_sh], [wv_full])
                            pending_kv_a = (wv_sh, None, wv_full)
                        else:
                            wv_cols = torch.empty((s_tok, 512 * self.world_size), dtype=wv_sh.dtype, device=wv_sh.device)
                            kv_task_0.launch(q_low, [wv_sh], [wv_cols, wv_full])
                            pending_kv_a = (wv_sh, wv_cols, wv_full)
                        if can_early_cr_1b:
                            kv_task_0.wait_on(p_mlp_b.cr_1b.stream_handle, q_low, [wv_full])
                            p_mlp_b_half1 = _start_concurrent(
                                p_mlp_b.cr_1b,
                                p_mlp_b.partial_1,
                                output=p_mlp_b.pending_0.output if p_mlp_b.zero_copy else None,
                                dependencies=(wv_full,) if p_mlp_b.zero_copy else (p_mlp_b.pending_0.output, wv_full),
                                copy_input=False,
                            )
                            early_cr_1b_started = True

                    q_a, wv_a_sh, angles_a = _run_shard_qkv_q(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, on_kv_ready=_start_kv_a, **sh_kw_a, **qb_kw
                    )
                    wc = self.attention.init_window_cache(metadata, wv_a_sh.device) if window_cache is None else window_cache
                    wv_sh_0, wv_cols_0, wv_a_full = pending_kv_a
                    kv_task_0.join(query_dep_tensor(q_a), [wv_sh_0], [wv_a_full] if kv_rm else [wv_cols_0, wv_a_full])
                else:
                    q_a, wv_a_sh, angles_a = _run_shard_qkv_q(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a, **qb_kw
                    )
                    wv_a_full = self._gather_kv_shard(self.kv_gather_0, wv_a_sh)
                    wc = self.attention.init_window_cache(metadata, wv_a_full.device) if window_cache is None else window_cache
                ph_wo_holder = []
                wo_fn_kw = {}
                half_b_prepped = False
                half_b_pre_qb_prepped = False
                pre_qb_half_b = None
                pending_kv_b_early = None
                wv_b_sh = None
                kv_task_1 = getattr(self, "kv_p2p_task_1", None)
                kv_rm_1 = getattr(self, "kv_p2p_rank_major", False)
                if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                    defer_mlp1 = bool(has_p_mlp_b and self.defer_cr_mlp1_enabled and getattr(self, "kv_uses_separate_dma", False))
                    paced_mlp1 = bool(has_p_mlp_b and isinstance(p_mlp_b, _PacedPendingMlpB))
                    kv_done_dep = wv_a_full
                    if paced_mlp1 and early_cr_1b_started and p_mlp_b_half1 is not None:
                        wo_deps = [p_mlp_b_half1.output, kv_done_dep]
                    elif paced_mlp1:
                        mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, kv_done_dep)
                        p_mlp_b_half1 = _start_concurrent(
                            p_mlp_b.cr_1b,
                            p_mlp_b.partial_1,
                            output=mlp_b_half0 if p_mlp_b.zero_copy else None,
                            dependencies=(kv_done_dep,) if p_mlp_b.zero_copy else (mlp_b_half0, kv_done_dep),
                            copy_input=False,
                        )
                        if defer_mlp1:
                            wo_deps = [p_mlp_b_half1.output, query_dep_tensor(q_a)]
                        else:
                            mlp_b_half1 = p_mlp_b.cr_1b.finish(p_mlp_b_half1, kv_done_dep)
                            mlp_b_ready = mlp_b_half1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, mlp_b_half1), dim=0)
                            p_mlp_b_half1 = None
                            wo_deps = [mlp_b_ready, query_dep_tensor(q_a)]
                    elif has_p_mlp_b and not defer_mlp1:
                        mlp_b_ready = _finish_mlp_b_any(p_mlp_b, query_dep_tensor(q_a))
                        wo_deps = [mlp_b_ready, query_dep_tensor(q_a)]
                    elif defer_mlp1:
                        wo_deps = [p_mlp_b.output, query_dep_tensor(q_a)]
                    else:
                        wo_deps = [query_dep_tensor(q_a)]
                    p_ph_wo_early = getattr(phased_cur_qb, "pending_wo", None)
                    p_ph_woa_early = getattr(phased_cur_qb, "pending_woa", None)
                    is_static_wob = phased_cur_qb.layer_index in getattr(weight_gather, "replicated_wob", ())
                    # Strict peak-pool0 guard: hide_wob_8k only when h <= hide_wob_max_h (7680 -> OFF at 18432 h=9216).
                    hide_wob_8k = bool(
                        self.hide_wob_8k_opt
                        and h <= self.hide_wob_max_h
                        and use_split_wo_base
                        and not is_static_wob
                        and not getattr(self.attention, "use_attn_micro_tiling", False)
                        and getattr(getattr(self.attention, "output_projection", None), "scratch", None) is None
                        and (p_ph_woa_early is not None or p_ph_wo_early is None)
                    )
                    hide_wob_pre_qb = bool(
                        not hide_wob_8k
                        and getattr(self, "hide_wob_before_qb", False)
                        and use_split_wo_base
                        and not is_static_wob
                        and not getattr(self.attention, "use_attn_micro_tiling", False)
                        and getattr(getattr(self.attention, "output_projection", None), "scratch", None) is None
                        and (p_ph_woa_early is not None or p_ph_wo_early is None)
                        and hasattr(self.attention, "_run_shard_qkv_norm")
                        and hasattr(self.attention, "_project_q_b_with_rope")
                    )
                    hide_wob_any = hide_wob_8k or hide_wob_pre_qb
                    mlp1_ev_recorded = False
                    mlp1_ev_slot = self._mlp1_event_slot
                    if mlp1_ev_slot is None:
                        mlp1_ev_slot = _Mlp1EventSlot()
                        self._mlp1_event_slot = mlp1_ev_slot
                    mlp1_ev_handle = mlp1_ev_slot.handle
                    if hide_wob_any and has_p_mlp_b and defer_mlp1 and mlp_b_ready is None:
                        if paced_mlp1 and p_mlp_b_half1 is not None:
                            _aux_sh = getattr(p_mlp_b.cr_1b, "stream_handle", None)
                            if p_mlp_b_half1.output.is_cuda and _aux_sh is not None:
                                _record_aux_mlp1_event(p_mlp_b_half1.output, weight_channel_token, _aux_sh, mlp1_ev_handle)
                                mlp1_ev_recorded = True
                        elif isinstance(getattr(p_mlp_b, "output", None), torch.Tensor):
                            _aux_sh = getattr(self.cr_mlp_1, "stream_handle", None)
                            if p_mlp_b.output.is_cuda and _aux_sh is not None:
                                _record_aux_mlp1_event(p_mlp_b.output, weight_channel_token, _aux_sh, mlp1_ev_handle)
                                mlp1_ev_recorded = True

                    def _finish_deferred_mlp1(dep_t, _defer=defer_mlp1, _paced=paced_mlp1):
                        nonlocal mlp_b_ready, mlp_b_half0, p_mlp_b_half1
                        if not _defer or mlp_b_ready is not None:
                            return
                        if _paced and p_mlp_b_half1 is not None:
                            if mlp_b_half0 is None:
                                mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, dep_t)
                            m1 = p_mlp_b.cr_1b.finish(p_mlp_b_half1, dep_t)
                            mlp_b_ready = m1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, m1), dim=0)
                            p_mlp_b_half1 = None
                        else:
                            mlp_b_ready = _finish_mlp_b_any(p_mlp_b, dep_t)

                    def _prep_half_b_before_wob(wo_a_dep):
                        nonlocal half_b_prepped, half_b_pre_qb_prepped, pre_qb_half_b
                        nonlocal src_b, mlp_b_ready, mlp_b_half0, p_mlp_b_half1
                        nonlocal attn_mix_b, res_b, post_b, comb_b, norm_b_sh, q_b, wv_b_sh, angles_b
                        if half_b_prepped:
                            return query_dep_tensor(q_b)
                        if half_b_pre_qb_prepped and pre_qb_half_b is not None:
                            return pre_qb_half_b[0]
                        attn_mix_b = torch.empty_like(pre_mix_b)
                        if not has_p_mlp_b:
                            src_b = _resolve_src_b(src_b, wo_a_dep)
                            if isinstance(src_b, torch.Tensor) and isinstance(wo_a_dep, torch.Tensor):
                                _engram_order_after([src_b], [wo_a_dep])
                            res_b, post_b, comb_b, norm_b_sh = _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                        else:
                            if mlp_b_ready is not None:
                                if isinstance(mlp_b_ready, torch.Tensor) and isinstance(wo_a_dep, torch.Tensor):
                                    _engram_order_after([mlp_b_ready], [wo_a_dep])
                            elif mlp1_ev_recorded:
                                if paced_mlp1 and p_mlp_b_half1 is not None:
                                    keep_alive = [p_mlp_b_half1.source, *p_mlp_b_half1.dependencies]
                                    if mlp_b_half0 is None:
                                        keep_alive.extend(
                                            [
                                                p_mlp_b.pending_0.source,
                                                p_mlp_b.pending_0.output,
                                                *p_mlp_b.pending_0.dependencies,
                                            ]
                                        )
                                        mlp_b_half0 = p_mlp_b.pending_0.output
                                    _wait_aux_mlp1_event(p_mlp_b_half1.output, keep_alive, wo_a_dep, mlp1_ev_handle)
                                    m1 = p_mlp_b_half1.output
                                    mlp_b_ready = m1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, m1), dim=0)
                                    if self.is_asym_row_shard and mlp_b_ready.shape[0] != self.shard_tokens:
                                        mlp_b_ready = mlp_b_ready[: self.shard_tokens].contiguous()
                                    p_mlp_b_half1 = None
                                else:
                                    keep_alive = [p_mlp_b.source, *p_mlp_b.dependencies]
                                    _wait_aux_mlp1_event(p_mlp_b.output, keep_alive, wo_a_dep, mlp1_ev_handle)
                                    mlp_b_ready = (
                                        p_mlp_b.output[: self.shard_tokens].contiguous()
                                        if self.is_asym_row_shard and p_mlp_b.output.shape[0] != self.shard_tokens
                                        else p_mlp_b.output
                                    )
                            else:
                                _finish_deferred_mlp1(wo_a_dep)
                                if mlp_b_ready is None:
                                    if p_mlp_b_half1 is not None:
                                        if mlp_b_half0 is None:
                                            mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, wo_a_dep)
                                        m1 = p_mlp_b.cr_1b.finish(p_mlp_b_half1, wo_a_dep)
                                        mlp_b_ready = m1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, m1), dim=0)
                                        p_mlp_b_half1 = None
                                    else:
                                        mlp_b_ready = _finish_mlp_b_any(p_mlp_b, wo_a_dep)
                            res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                                mlp_b_ready, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b
                            )
                        if hide_wob_pre_qb:
                            enc_b = _pop_attn_qkv_enc(norm_b_sh)
                            norm_kw_b = {**sh_kw_b}
                            if enc_b is not None:
                                norm_kw_b["qkv_encoded"] = enc_b
                            q_low_b, wv_b_sh, angles_b, q_enc_b = self.attention._run_shard_qkv_norm(
                                norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **norm_kw_b
                            )
                            norm_b_sh = None
                            pre_qb_half_b = (q_low_b, wv_b_sh, angles_b, q_enc_b)
                            half_b_pre_qb_prepped = True
                            return q_low_b
                        q_b, wv_b_sh, angles_b = _run_shard_qkv_q(
                            norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **qb_kw
                        )
                        half_b_prepped = True
                        return query_dep_tensor(q_b)

                    def _maybe_launch_kv_b_after_wob(wob_dep):
                        nonlocal pending_kv_b_early
                        if (half_b_prepped or half_b_pre_qb_prepped) and kv_task_1 is not None and pending_kv_b_early is None:
                            wv_full = torch.empty((h, 512), dtype=wv_b_sh.dtype, device=wv_b_sh.device)
                            if kv_rm_1:
                                kv_task_1.launch(wob_dep, [wv_b_sh], [wv_full])
                                pending_kv_b_early = (wv_b_sh, None, wv_full)
                            else:
                                wv_cols = torch.empty((s_tok, 512 * self.world_size), dtype=wv_b_sh.dtype, device=wv_b_sh.device)
                                kv_task_1.launch(wob_dep, [wv_b_sh], [wv_cols, wv_full])
                                pending_kv_b_early = (wv_b_sh, wv_cols, wv_full)

                    if p_ph_woa_early is not None:
                        p_ph_wob = _start_phased_wo_b(phased_cur_qb.layer_index, wo_deps)
                        if use_split_wo_base:
                            wo_a_holder = []

                            def _finish_ph_wo_a(att_t, _pa=p_ph_woa_early):
                                wo_a = weight_gather.assemble_wo_a_from_pending(_pa)
                                wo_a_holder.append(wo_a)
                                return wo_a

                            def _finish_ph_wo_b(wo_a_dep, _pb=p_ph_wob):
                                use_hide = hide_wob_any and getattr(_pb, "static_wob", None) is None
                                wob_wait_dep = _prep_half_b_before_wob(wo_a_dep) if use_hide else wo_a_dep
                                wo_b = weight_gather.finish_wo_b_only(_pb, [wob_wait_dep])
                                if use_hide:
                                    _maybe_launch_kv_b_after_wob(wo_b.values)
                                else:
                                    _finish_deferred_mlp1(
                                        wo_a_dep if getattr(_pb, "static_wob", None) is not None else wo_b.values
                                    )
                                ph_wo_holder.append(weight_gather.assemble_wo_weights(wo_a_holder[0], wo_b))
                                return wo_b

                            wo_fn_kw = {"split_output_weight_fns": (_finish_ph_wo_a, _finish_ph_wo_b, lambda: ph_wo_holder[0])}
                        else:

                            def _finish_ph_wo(att_t, _pa=p_ph_woa_early, _pb=p_ph_wob):
                                wo_a = weight_gather.assemble_wo_a_from_pending(_pa)
                                wo_b = weight_gather.finish_wo_b_only(_pb, [att_t])
                                _finish_deferred_mlp1(wo_a.values if getattr(_pb, "static_wob", None) is not None else wo_b.values)
                                wo = weight_gather.assemble_wo_weights(wo_a, wo_b)
                                ph_wo_holder.append(wo)
                                return wo

                            wo_fn_kw = {"output_weight_fn": _finish_ph_wo}
                    else:
                        p_ph_wo = (
                            p_ph_wo_early
                            if p_ph_wo_early is not None
                            else weight_gather.start_wo(
                                phased_cur_qb.layer_index, wo_deps, channel_token=weight_channel_token
                            )
                        )
                        if use_split_wo_base:
                            wo_a_holder = []

                            def _finish_ph_wo_a(att_t, _p=p_ph_wo):
                                wo_a = weight_gather.finish_wo_a_only(_p, [att_t])
                                wo_a_holder.append(wo_a)
                                return wo_a

                            def _finish_ph_wo_b(wo_a_dep, _p=p_ph_wo):
                                use_hide = hide_wob_any and getattr(_p, "static_wob", None) is None
                                wob_wait_dep = _prep_half_b_before_wob(wo_a_dep) if use_hide else wo_a_dep
                                wo_b = weight_gather.finish_wo_b_only(_p, [wob_wait_dep])
                                if use_hide:
                                    _maybe_launch_kv_b_after_wob(wo_b.values)
                                else:
                                    _finish_deferred_mlp1(
                                        wo_a_dep if getattr(_p, "static_wob", None) is not None else wo_b.values
                                    )
                                ph_wo_holder.append(weight_gather.assemble_wo_weights(wo_a_holder[0], wo_b))
                                return wo_b

                            wo_fn_kw = {"split_output_weight_fns": (_finish_ph_wo_a, _finish_ph_wo_b, lambda: ph_wo_holder[0])}
                        else:

                            def _finish_ph_wo(att_t, _p=p_ph_wo):
                                wo = weight_gather.finish_wo_only(_p, [att_t])
                                _finish_deferred_mlp1(wo.wo_a.values if getattr(_p, "static_wob", None) is not None else wo.wo_b.values)
                                ph_wo_holder.append(wo)
                                return wo

                            wo_fn_kw = {"output_weight_fn": _finish_ph_wo}
                elif has_p_mlp_b and isinstance(p_mlp_b, _PacedPendingMlpB) and p_mlp_b_half1 is None:
                    mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, wv_a_full)
                    p_mlp_b_half1 = _start_concurrent(
                        p_mlp_b.cr_1b,
                        p_mlp_b.partial_1,
                        output=mlp_b_half0 if p_mlp_b.zero_copy else None,
                        dependencies=(wv_a_full,) if p_mlp_b.zero_copy else (mlp_b_half0, wv_a_full),
                        copy_input=False,
                    )
                att_a = self.attention.run_shard_mla_wo(
                    q_a,
                    wv_a_full,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=wc,
                    half_idx=0,
                    shard_rows=self.shard_rows_a,
                    layer_angles=angles_a,
                    **mla_kw,
                    **wo_kw,
                    **wo_fn_kw,
                )
                if ph_wo_holder:
                    wo_kw = {"output_weight": ph_wo_holder[0]}
                if has_attn:
                    att_a = steer_attention(att_a, steering, torch.index_select(token_scale, 0, self.shard_rows_a))
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a
                )
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                defer_ffn_a = self.defer_ffna_behind_kvb
                if half_b_prepped:
                    if pending_kv_b_early is not None:
                        wv_sh_1, wv_cols_1, wv_b_full = pending_kv_b_early
                        kv_task_1.join(
                            _ffn_shard_dep(ffn_a_sh), [wv_sh_1], [wv_b_full] if kv_rm_1 else [wv_cols_1, wv_b_full]
                        )
                    else:
                        wv_b_full = self._gather_kv_shard(
                            self.kv_gather_1, wv_b_sh, dependencies=(wv_a_full, _ffn_shard_dep(ffn_a_sh))
                        )
                    p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=wv_b_full)
                elif half_b_pre_qb_prepped:
                    q_low_b, wv_b_sh, angles_b, q_enc_b = pre_qb_half_b
                    pre_qb_half_b = None
                    pre_qb_pin_targets = [q_low_b]
                    if isinstance(q_enc_b, tuple):
                        for _t in q_enc_b:
                            if isinstance(_t, torch.Tensor):
                                pre_qb_pin_targets.append(_t)
                    _engram_order_after(pre_qb_pin_targets, [_ffn_shard_dep(ffn_a_sh)])
                    q_b = self.attention._project_q_b_with_rope(
                        q_low_b, angles_b, encoded_bases=q_enc_b, weight=qb_kw.get("q_b_weight")
                    )
                    q_low_b = q_enc_b = None
                    if pending_kv_b_early is not None:
                        wv_sh_1, wv_cols_1, wv_b_full = pending_kv_b_early
                        kv_task_1.join(
                            query_dep_tensor(q_b),
                            [wv_sh_1],
                            [wv_b_full] if kv_rm_1 else [wv_cols_1, wv_b_full],
                        )
                    else:
                        wv_b_full = self._gather_kv_shard(
                            self.kv_gather_1, wv_b_sh, dependencies=(wv_a_full, query_dep_tensor(q_b))
                        )
                    p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=wv_b_full)
                else:
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    if not has_p_mlp_b:
                        if not defer_ffn_a:
                            p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=_ffn_shard_dep(ffn_a_sh))
                            src_b = _resolve_src_b(src_b, _ffn_pending_output(p_ffn_a))
                        else:
                            src_b = _resolve_src_b(src_b, _ffn_shard_dep(ffn_a_sh))
                        res_b, post_b, comb_b, norm_b_sh = _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    else:
                        if mlp_b_ready is not None:
                            mlp_b = mlp_b_ready
                            if not defer_ffn_a:
                                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=_ffn_shard_dep(ffn_a_sh))
                        elif p_mlp_b_half1 is not None:
                            ffn_a_anchor = _ffn_shard_dep(ffn_a_sh)
                            if mlp_b_half0 is None:
                                mlp_b_half0 = p_mlp_b.cr_1a.finish(p_mlp_b.pending_0, ffn_a_anchor)
                            m1 = p_mlp_b.cr_1b.finish(p_mlp_b_half1, ffn_a_anchor)
                            mlp_b = m1 if p_mlp_b.zero_copy else torch.cat((mlp_b_half0, m1), dim=0)
                            if not defer_ffn_a:
                                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b)
                        else:
                            mlp_b = _finish_mlp_b_any(p_mlp_b, _ffn_shard_dep(ffn_a_sh))
                            if not defer_ffn_a:
                                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=mlp_b)
                        res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                            mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b
                        )
                    if kv_task_1 is not None:
                        pending_kv_b = None
                        kv_rm = kv_rm_1

                        def _start_kv_b(q_low, wv_sh):
                            nonlocal pending_kv_b
                            wv_full = torch.empty((h, 512), dtype=wv_sh.dtype, device=wv_sh.device)
                            if kv_rm:
                                kv_task_1.launch(q_low, [wv_sh], [wv_full])
                                pending_kv_b = (wv_sh, None, wv_full)
                            else:
                                wv_cols = torch.empty((s_tok, 512 * self.world_size), dtype=wv_sh.dtype, device=wv_sh.device)
                                kv_task_1.launch(q_low, [wv_sh], [wv_cols, wv_full])
                                pending_kv_b = (wv_sh, wv_cols, wv_full)

                        q_b, wv_b_sh, angles_b = _run_shard_qkv_q(
                            norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, on_kv_ready=_start_kv_b, **sh_kw_b, **qb_kw
                        )
                        wv_sh_1, wv_cols_1, wv_b_full = pending_kv_b
                        kv_task_1.join(query_dep_tensor(q_b), [wv_sh_1], [wv_b_full] if kv_rm else [wv_cols_1, wv_b_full])
                    else:
                        q_b, wv_b_sh, angles_b = _run_shard_qkv_q(
                            norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **qb_kw
                        )
                        wv_b_full = self._gather_kv_shard(self.kv_gather_1, wv_b_sh, dependencies=(wv_a_full,))
                    if defer_ffn_a:
                        p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=wv_b_full)
                _maybe_start_blk0_mla((_ffn_pending_output(p_ffn_a), wv_b_full))
                att_b = self.attention.run_shard_mla_wo(
                    q_b,
                    wv_b_full,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=wc,
                    half_idx=1,
                    shard_rows=self.shard_rows_b,
                    layer_angles=angles_b,
                    **mla_kw,
                    **wo_kw,
                )
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                if has_attn:
                    att_b = steer_attention(att_b, steering, torch.index_select(token_scale, 0, self.shard_rows_b))
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b
                )
                _maybe_start_csf_a(ffn_norm_b_sh)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                ffn_a_dep = _maybe_finish_blk0_mla(ffn_a_dep)
                ffn_a_sh = p_ffn_a = None
            else:
                split_l0_wo = None
                defer_qb = getattr(self, "defer_qb_half_b", False)
                l0_src_b_deferred = False
                if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    if deferred_engram:
                        src_a = _mix_engram_half(out_a, 0)
                        res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    else:
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                        res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(
                            mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                        )
                    if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                        qb_kw, wo_kw = {"q_b_weight": phased_cur_qb.q_b}, {}
                        split_l0_wo = (
                            "phased_wo",
                            phased_cur_qb.layer_index,
                            getattr(phased_cur_qb, "pending_wo", None),
                            getattr(phased_cur_qb, "pending_woa", None),
                        )
                    else:
                        qb_kw, wo_kw = _ensure_cur_weights(norm_a_sh)
                    q_a, wv_a_sh, angles_a = _run_shard_qkv_q(
                        norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a, **qb_kw
                    )
                    mlp_b = _finish_mlp_b_any(p_mlp_b, query_dep_tensor(q_a))
                    kv_a_deps = (
                        (mlp_b, wv_a_sh, query_dep_tensor(q_a), cur_weights.output.wo_b.values)
                        if cur_weights is not None
                        else (mlp_b, wv_a_sh, query_dep_tensor(q_a))
                    )
                    p_kv_a = _start_concurrent(self.cr_kv_gather_0, wv_a_sh, dependencies=kv_a_deps, copy_input=False)
                    attn_mix_b = torch.empty_like(pre_mix_b)
                    res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                        mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b
                    )
                    if not defer_qb:
                        q_b, wv_b_sh, angles_b = _run_shard_qkv_q(
                            norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **qb_kw
                        )
                else:
                    src_a, src_b = incoming
                    attn_mix_a = torch.empty_like(pre_mix_a)
                    res_a, post_a, comb_a, norm_a_sh = _call_attn_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                    if (
                        cur_weights is None
                        and isinstance(pending_attn_weights, PendingDS41QbGather)
                        and weight_gather is not None
                        and weight_channel_token is not None
                    ):
                        if (
                            getattr(self, "decollide_l0_qb_h2d", False)
                            and not getattr(self.attention, "use_attn_micro_tiling", False)
                            and hasattr(self.attention, "_run_shard_qkv_norm")
                            and hasattr(self.attention, "_project_q_b_with_rope")
                        ):
                            enc_a = _pop_attn_qkv_enc(norm_a_sh)
                            norm_kw_a = {**sh_kw_a}
                            if enc_a is not None:
                                norm_kw_a["qkv_encoded"] = enc_a
                            q_low_a, wv_a_sh, angles_a, q_enc_a = self.attention._run_shard_qkv_norm(
                                norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **norm_kw_a
                            )
                            qb_wait_deps = [q_low_a, wv_a_sh]
                            if isinstance(q_enc_a, tuple):
                                for _t in q_enc_a:
                                    if isinstance(_t, torch.Tensor):
                                        qb_wait_deps.append(_t)
                                        break
                            l0_qb = weight_gather.finish_qb(pending_attn_weights, qb_wait_deps)
                            qb_kw, wo_kw = {"q_b_weight": l0_qb}, {}
                            p_l0_woa = weight_gather.start_wo_a(
                                pending_attn_weights.layer_index,
                                [l0_qb.weight.values],
                                channel_token=weight_channel_token,
                            )
                            q_a = self.attention._project_q_b_with_rope(
                                q_low_a, angles_a, encoded_bases=q_enc_a, weight=l0_qb
                            )
                            q_low_a = q_enc_a = None
                        else:
                            l0_qb = weight_gather.finish_qb(pending_attn_weights, [norm_a_sh])
                            qb_kw, wo_kw = {"q_b_weight": l0_qb}, {}
                            p_l0_woa = weight_gather.start_wo_a(
                                pending_attn_weights.layer_index,
                                [l0_qb.weight.values],
                                channel_token=weight_channel_token,
                            )
                            q_a, wv_a_sh, angles_a = _run_shard_qkv_q(
                                norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a, **qb_kw
                            )
                        woa_deps = weight_gather.wait_wo_a(p_l0_woa, [wv_a_sh, query_dep_tensor(q_a)])
                        l0_src_b_deferred = bool(
                            defer_qb and self.l0_decouple_qb and src_b is None and deferred_src_b_finish is not None
                        )
                        if not l0_src_b_deferred:
                            _kick_src_b(woa_deps[-1] if woa_deps else query_dep_tensor(q_a))
                        p_kv_a = _start_concurrent(
                            self.cr_kv_gather_0,
                            wv_a_sh,
                            dependencies=(wv_a_sh, query_dep_tensor(q_a), *woa_deps),
                            copy_input=False,
                        )
                        if defer_qb:
                            split_l0_wo = ("l0_wo_deferred", p_l0_woa, pending_attn_weights.layer_index)
                        else:
                            p_l0_wob = weight_gather.start_wo_b_only(
                                pending_attn_weights.layer_index, [p_kv_a.output], channel_token=weight_channel_token
                            )
                            split_l0_wo = (p_l0_woa, p_l0_wob)
                        if not l0_src_b_deferred:
                            attn_mix_b = torch.empty_like(pre_mix_b)
                            src_b = _resolve_src_b(src_b, p_kv_a.output)
                            res_b, post_b, comb_b, norm_b_sh = _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                            if not defer_qb:
                                q_b, wv_b_sh, angles_b = _run_shard_qkv_q(
                                    norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **qb_kw
                                )
                    else:
                        if phased_cur_qb is not None and weight_gather is not None and weight_channel_token is not None:
                            qb_kw, wo_kw = {"q_b_weight": phased_cur_qb.q_b}, {}
                            split_l0_wo = (
                                "phased_wo",
                                phased_cur_qb.layer_index,
                                getattr(phased_cur_qb, "pending_wo", None),
                                getattr(phased_cur_qb, "pending_woa", None),
                            )
                        else:
                            qb_kw, wo_kw = _ensure_cur_weights(norm_a_sh)
                        if defer_qb:
                            p_kv_a_holder = []

                            def _start_kv_a_plain(_q_low, wv_sh):
                                deps = (wv_sh, cur_weights.output.wo_b.values) if cur_weights is not None else (wv_sh,)
                                p_kv_a_holder.append(
                                    _start_concurrent(self.cr_kv_gather_0, wv_sh, dependencies=deps, copy_input=False)
                                )

                            q_a, wv_a_sh, angles_a = _run_shard_qkv_q(
                                norm_a_sh,
                                indices=indices,
                                shard_rows=self.shard_rows_a,
                                on_kv_ready=_start_kv_a_plain,
                                **sh_kw_a,
                                **qb_kw,
                            )
                            if not p_kv_a_holder:
                                _start_kv_a_plain(None, wv_a_sh)
                            p_kv_a = p_kv_a_holder[0]
                        else:
                            q_a, wv_a_sh, angles_a = _run_shard_qkv_q(
                                norm_a_sh, indices=indices, shard_rows=self.shard_rows_a, **sh_kw_a, **qb_kw
                            )
                            kv_a_deps = (
                                (wv_a_sh, query_dep_tensor(q_a), cur_weights.output.wo_b.values)
                                if cur_weights is not None
                                else (wv_a_sh,)
                            )
                            p_kv_a = _start_concurrent(self.cr_kv_gather_0, wv_a_sh, dependencies=kv_a_deps, copy_input=False)
                        attn_mix_b = torch.empty_like(pre_mix_b)
                        src_b = _resolve_src_b(src_b, p_kv_a.output)
                        res_b, post_b, comb_b, norm_b_sh = _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                        if not defer_qb:
                            q_b, wv_b_sh, angles_b = _run_shard_qkv_q(
                                norm_b_sh, indices=indices, shard_rows=self.shard_rows_b, **sh_kw_b, **qb_kw
                            )
                kv0_join_dep = query_dep_tensor(q_a) if l0_src_b_deferred else (norm_b_sh if defer_qb else wv_b_sh)
                wv_a_full = self.cr_kv_gather_0.finish(p_kv_a, kv0_join_dep)
                l0_decouple_h2d_wob = bool(
                    l0_src_b_deferred
                    and self.l0_decouple_h2d_wob
                    and split_l0_wo is not None
                    and split_l0_wo[0] == "l0_wo_deferred"
                )
                if l0_src_b_deferred and not l0_decouple_h2d_wob:
                    _kick_src_b(wv_a_full)
                wc = self.attention.init_window_cache(metadata, wv_a_full.device) if window_cache is None else window_cache
                if split_l0_wo is not None:
                    use_split_l0 = use_split_wo_base
                    if split_l0_wo[0] == "phased_wo":
                        p_ph_wo_early = split_l0_wo[2] if len(split_l0_wo) > 2 else None
                        p_ph_woa_early = split_l0_wo[3] if len(split_l0_wo) > 3 else None
                        if p_ph_woa_early is not None:
                            p_ph_wob = _start_phased_wo_b(split_l0_wo[1], [wv_a_full])
                            if getattr(self.attention, "use_attn_micro_tiling", False):
                                l0_wo_holder = []
                                if use_split_l0:
                                    l0_woa_holder = []

                                    def _finish_l0_woa(att_t, _pa=p_ph_woa_early):
                                        wa = weight_gather.assemble_wo_a_from_pending(_pa)
                                        l0_woa_holder.append(wa)
                                        return wa

                                    def _finish_l0_wob(wo_a_dep, _pb=p_ph_wob):
                                        wo_b = weight_gather.finish_wo_b_only(_pb, [wo_a_dep])
                                        l0_wo_holder.append(weight_gather.assemble_wo_weights(l0_woa_holder[0], wo_b))
                                        return wo_b

                                    att_a = self.attention.run_shard_mla_wo(
                                        q_a,
                                        wv_a_full,
                                        metadata,
                                        selection,
                                        indices=indices,
                                        window_cache=wc,
                                        half_idx=0,
                                        shard_rows=self.shard_rows_a,
                                        layer_angles=angles_a,
                                        split_output_weight_fns=(_finish_l0_woa, _finish_l0_wob, lambda: l0_wo_holder[0]),
                                        **mla_kw,
                                    )
                                else:

                                    def _finish_l0_wo(att_t, _pa=p_ph_woa_early, _pb=p_ph_wob):
                                        wa = weight_gather.assemble_wo_a_from_pending(_pa)
                                        wo_b = weight_gather.finish_wo_b_only(_pb, [att_t])
                                        wo = weight_gather.assemble_wo_weights(wa, wo_b)
                                        l0_wo_holder.append(wo)
                                        return wo

                                    att_a = self.attention.run_shard_mla_wo(
                                        q_a,
                                        wv_a_full,
                                        metadata,
                                        selection,
                                        indices=indices,
                                        window_cache=wc,
                                        half_idx=0,
                                        shard_rows=self.shard_rows_a,
                                        layer_angles=angles_a,
                                        output_weight_fn=_finish_l0_wo,
                                        **mla_kw,
                                    )
                                l0_wo = l0_wo_holder[0]
                            else:
                                att_a_mla = self.attention.run_shard_mla_only(
                                    q_a,
                                    wv_a_full,
                                    metadata,
                                    selection,
                                    indices=indices,
                                    window_cache=wc,
                                    half_idx=0,
                                    shard_rows=self.shard_rows_a,
                                    layer_angles=angles_a,
                                    **mla_kw,
                                )
                                if use_split_l0:
                                    l0_wo_holder = []
                                    l0_wo_a = weight_gather.assemble_wo_a_from_pending(p_ph_woa_early)

                                    def _finish_l0_wob(wo_a_dep, _pb=p_ph_wob):
                                        wo_b = weight_gather.finish_wo_b_only(_pb, [wo_a_dep])
                                        l0_wo_holder.append(weight_gather.assemble_wo_weights(l0_wo_a, wo_b))
                                        return wo_b

                                    att_a = self.attention.run_output_projection_split(
                                        att_a_mla,
                                        wo_a=l0_wo_a,
                                        finish_wo_b_fn=_finish_l0_wob,
                                        positions=self.attention.token_offsets[: self.shard_tokens],
                                        cos_sin_cache=angles_a,
                                    )
                                    l0_wo = l0_wo_holder[0]
                                else:
                                    l0_wo_a = weight_gather.assemble_wo_a_from_pending(p_ph_woa_early)
                                    l0_wo_b = weight_gather.finish_wo_b_only(p_ph_wob, [att_a_mla])
                                    l0_wo = weight_gather.assemble_wo_weights(l0_wo_a, l0_wo_b)
                                    att_a = self.attention.run_output_projection(
                                        att_a_mla,
                                        positions=self.attention.token_offsets[: self.shard_tokens],
                                        cos_sin_cache=angles_a,
                                        weights=l0_wo,
                                    )
                            wo_kw = {"output_weight": l0_wo}
                            if not defer_qb:
                                wo_kv_dep = (
                                    l0_wo.wo_a.values if getattr(p_ph_wob, "static_wob", None) is not None else l0_wo.wo_b.values
                                )
                                p_kv_b = _start_concurrent(
                                    self.cr_kv_gather_1, wv_b_sh, dependencies=(wv_a_full, wo_kv_dep), copy_input=False
                                )
                        else:
                            p_ph_wo = (
                                p_ph_wo_early
                                if p_ph_wo_early is not None
                                else weight_gather.start_wo(split_l0_wo[1], [wv_a_full], channel_token=weight_channel_token)
                            )
                            if getattr(self.attention, "use_attn_micro_tiling", False):
                                l0_wo_holder = []
                                if use_split_l0:
                                    l0_woa_holder = []

                                    def _finish_l0_woa(att_t, _p=p_ph_wo):
                                        wa = weight_gather.finish_wo_a_only(_p, [att_t])
                                        l0_woa_holder.append(wa)
                                        return wa

                                    def _finish_l0_wob(wo_a_dep, _p=p_ph_wo):
                                        wo_b = weight_gather.finish_wo_b_only(_p, [wo_a_dep])
                                        l0_wo_holder.append(weight_gather.assemble_wo_weights(l0_woa_holder[0], wo_b))
                                        return wo_b

                                    att_a = self.attention.run_shard_mla_wo(
                                        q_a,
                                        wv_a_full,
                                        metadata,
                                        selection,
                                        indices=indices,
                                        window_cache=wc,
                                        half_idx=0,
                                        shard_rows=self.shard_rows_a,
                                        layer_angles=angles_a,
                                        split_output_weight_fns=(_finish_l0_woa, _finish_l0_wob, lambda: l0_wo_holder[0]),
                                        **mla_kw,
                                    )
                                else:

                                    def _finish_l0_wo(att_t, _p=p_ph_wo):
                                        wo = weight_gather.finish_wo_only(_p, [att_t])
                                        l0_wo_holder.append(wo)
                                        return wo

                                    att_a = self.attention.run_shard_mla_wo(
                                        q_a,
                                        wv_a_full,
                                        metadata,
                                        selection,
                                        indices=indices,
                                        window_cache=wc,
                                        half_idx=0,
                                        shard_rows=self.shard_rows_a,
                                        layer_angles=angles_a,
                                        output_weight_fn=_finish_l0_wo,
                                        **mla_kw,
                                    )
                                l0_wo = l0_wo_holder[0]
                            else:
                                att_a_mla = self.attention.run_shard_mla_only(
                                    q_a,
                                    wv_a_full,
                                    metadata,
                                    selection,
                                    indices=indices,
                                    window_cache=wc,
                                    half_idx=0,
                                    shard_rows=self.shard_rows_a,
                                    layer_angles=angles_a,
                                    **mla_kw,
                                )
                                if use_split_l0:
                                    l0_wo_holder = []
                                    l0_wo_a = weight_gather.finish_wo_a_only(p_ph_wo, [att_a_mla])

                                    def _finish_l0_wob(wo_a_dep, _p=p_ph_wo):
                                        wo_b = weight_gather.finish_wo_b_only(_p, [wo_a_dep])
                                        l0_wo_holder.append(weight_gather.assemble_wo_weights(l0_wo_a, wo_b))
                                        return wo_b

                                    att_a = self.attention.run_output_projection_split(
                                        att_a_mla,
                                        wo_a=l0_wo_a,
                                        finish_wo_b_fn=_finish_l0_wob,
                                        positions=self.attention.token_offsets[: self.shard_tokens],
                                        cos_sin_cache=angles_a,
                                    )
                                    l0_wo = l0_wo_holder[0]
                                else:
                                    l0_wo = weight_gather.finish_wo_only(p_ph_wo, [att_a_mla])
                                    att_a = self.attention.run_output_projection(
                                        att_a_mla,
                                        positions=self.attention.token_offsets[: self.shard_tokens],
                                        cos_sin_cache=angles_a,
                                        weights=l0_wo,
                                    )
                            wo_kw = {"output_weight": l0_wo}
                            if not defer_qb:
                                wo_kv_dep = (
                                    l0_wo.wo_a.values if getattr(p_ph_wo, "static_wob", None) is not None else l0_wo.wo_b.values
                                )
                                p_kv_b = _start_concurrent(
                                    self.cr_kv_gather_1, wv_b_sh, dependencies=(wv_a_full, wo_kv_dep), copy_input=False
                                )
                    else:
                        if split_l0_wo[0] == "l0_wo_deferred":
                            _, p_l0_woa, l0_idx = split_l0_wo
                            p_l0_wob = weight_gather.start_wo_b_only(
                                l0_idx, [wv_a_full], channel_token=weight_channel_token
                            )
                        else:
                            p_l0_woa, p_l0_wob = split_l0_wo
                        if getattr(self.attention, "use_attn_micro_tiling", False):
                            l0_wo_holder = []
                            if use_split_l0 and hasattr(weight_gather, "assemble_wo_a_from_pending"):
                                l0_wo_a = weight_gather.assemble_wo_a_from_pending(p_l0_woa)

                                def _finish_l0_wob(wo_a_dep, _p=p_l0_wob):
                                    wo_b = weight_gather.finish_wo_b_only(_p, [wo_a_dep])
                                    if l0_decouple_h2d_wob:
                                        _kick_src_b(wo_a_dep if getattr(_p, "static_wob", None) is not None else wo_b.values)
                                    l0_wo_holder.append(weight_gather.assemble_wo_weights(l0_wo_a, wo_b))
                                    return wo_b

                                att_a = self.attention.run_shard_mla_wo(
                                    q_a,
                                    wv_a_full,
                                    metadata,
                                    selection,
                                    indices=indices,
                                    window_cache=wc,
                                    half_idx=0,
                                    shard_rows=self.shard_rows_a,
                                    layer_angles=angles_a,
                                    split_output_weight_fns=(lambda _att: l0_wo_a, _finish_l0_wob, lambda: l0_wo_holder[0]),
                                    **mla_kw,
                                )
                            else:

                                def _finish_l0_wo(att_t, _pa=p_l0_woa, _pb=p_l0_wob):
                                    wo = weight_gather.finish_wo(_pa, _pb, [att_t])
                                    if l0_decouple_h2d_wob:
                                        _kick_src_b(att_t if getattr(_pb, "static_wob", None) is not None else wo.wo_b.values)
                                    l0_wo_holder.append(wo)
                                    return wo

                                att_a = self.attention.run_shard_mla_wo(
                                    q_a,
                                    wv_a_full,
                                    metadata,
                                    selection,
                                    indices=indices,
                                    window_cache=wc,
                                    half_idx=0,
                                    shard_rows=self.shard_rows_a,
                                    layer_angles=angles_a,
                                    output_weight_fn=_finish_l0_wo,
                                    **mla_kw,
                                )
                            l0_wo = l0_wo_holder[0]
                        else:
                            att_a_mla = self.attention.run_shard_mla_only(
                                q_a,
                                wv_a_full,
                                metadata,
                                selection,
                                indices=indices,
                                window_cache=wc,
                                half_idx=0,
                                shard_rows=self.shard_rows_a,
                                layer_angles=angles_a,
                                **mla_kw,
                            )
                            if use_split_l0 and hasattr(weight_gather, "assemble_wo_a_from_pending"):
                                l0_wo_holder = []
                                l0_wo_a = weight_gather.assemble_wo_a_from_pending(p_l0_woa)

                                def _finish_l0_wob(wo_a_dep, _p=p_l0_wob):
                                    wo_b = weight_gather.finish_wo_b_only(_p, [wo_a_dep])
                                    if l0_decouple_h2d_wob:
                                        _kick_src_b(wo_a_dep if getattr(_p, "static_wob", None) is not None else wo_b.values)
                                    l0_wo_holder.append(weight_gather.assemble_wo_weights(l0_wo_a, wo_b))
                                    return wo_b

                                att_a = self.attention.run_output_projection_split(
                                    att_a_mla,
                                    wo_a=l0_wo_a,
                                    finish_wo_b_fn=_finish_l0_wob,
                                    positions=self.attention.token_offsets[: self.shard_tokens],
                                    cos_sin_cache=angles_a,
                                )
                                l0_wo = l0_wo_holder[0]
                            else:
                                l0_wo = weight_gather.finish_wo(p_l0_woa, p_l0_wob, [att_a_mla])
                                if l0_decouple_h2d_wob:
                                    _kick_src_b(att_a_mla if getattr(p_l0_wob, "static_wob", None) is not None else l0_wo.wo_b.values)
                                att_a = self.attention.run_output_projection(
                                    att_a_mla,
                                    positions=self.attention.token_offsets[: self.shard_tokens],
                                    cos_sin_cache=angles_a,
                                    weights=l0_wo,
                                )
                        wo_kw = {"output_weight": l0_wo}
                        if not defer_qb:
                            p_kv_b = _start_concurrent(
                                self.cr_kv_gather_1, wv_b_sh, dependencies=(wv_a_full, l0_wo.wo_b.values), copy_input=False
                            )
                else:
                    if not defer_qb:
                        p_kv_b = _start_concurrent(self.cr_kv_gather_1, wv_b_sh, dependencies=(wv_a_full,), copy_input=False)
                    att_a = self.attention.run_shard_mla_wo(
                        q_a,
                        wv_a_full,
                        metadata,
                        selection,
                        indices=indices,
                        window_cache=wc,
                        half_idx=0,
                        shard_rows=self.shard_rows_a,
                        layer_angles=angles_a,
                        **mla_kw,
                        **wo_kw,
                    )
                if l0_decouple_h2d_wob:
                    _kick_src_b(wo_kw["output_weight"].wo_b.values if "output_weight" in wo_kw else att_a)
                if has_attn:
                    att_a = steer_attention(att_a, steering, torch.index_select(token_scale, 0, self.shard_rows_a))
                next_mix_a = torch.empty_like(attn_mix_a)
                res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                    att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a
                )
                ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
                if defer_qb:
                    if l0_src_b_deferred:
                        attn_mix_b = torch.empty_like(pre_mix_b)
                        src_b = _resolve_src_b(src_b, _ffn_shard_dep(ffn_a_sh))
                        res_b, post_b, comb_b, norm_b_sh = _call_attn_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                    p_kv_b_holder = []
                    kv_b_extra = (
                        (_ffn_shard_dep(ffn_a_sh), wo_kw["output_weight"].wo_b.values)
                        if "output_weight" in wo_kw
                        else (_ffn_shard_dep(ffn_a_sh),)
                    )

                    def _start_kv_b_deferred(_q_low, wv_sh):
                        p_kv_b_holder.append(
                            _start_concurrent(
                                self.cr_kv_gather_1, wv_sh, dependencies=(wv_sh, *kv_b_extra), copy_input=False
                            )
                        )

                    q_b, wv_b_sh, angles_b = _run_shard_qkv_q(
                        norm_b_sh,
                        indices=indices,
                        shard_rows=self.shard_rows_b,
                        on_kv_ready=_start_kv_b_deferred,
                        **sh_kw_b,
                        **qb_kw,
                    )
                    if not p_kv_b_holder:
                        _start_kv_b_deferred(None, wv_b_sh)
                    wv_b_full = self.cr_kv_gather_1.finish(p_kv_b_holder[0], query_dep_tensor(q_b))
                else:
                    wv_b_full = self.cr_kv_gather_1.finish(p_kv_b, _ffn_shard_dep(ffn_a_sh))
                p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=wv_b_full)
                defer_l0_blk0_active = bool(
                    getattr(self, "defer_l0_engram_blk0", False)
                    and blk0_in_mla_b
                    and ffn_views3
                )
                ffn_a_ev_handle = None
                if defer_l0_blk0_active:
                    ffn_a_ev_slot = getattr(self, "_ffn_a_event_slot", None)
                    if ffn_a_ev_slot is None:
                        ffn_a_ev_slot = _Mlp1EventSlot()
                        self._ffn_a_event_slot = ffn_a_ev_slot
                    ffn_a_ev_handle = ffn_a_ev_slot.handle
                    _record_aux_event(_ffn_pending_output(p_ffn_a), p_ffn_a[8], ffn_a_ev_handle)
                _maybe_start_blk0_mla((_ffn_pending_output(p_ffn_a),))
                att_b = self.attention.run_shard_mla_wo(
                    q_b,
                    wv_b_full,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=wc,
                    half_idx=1,
                    shard_rows=self.shard_rows_b,
                    layer_angles=angles_b,
                    **mla_kw,
                    **wo_kw,
                )
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                if has_attn:
                    att_b = steer_attention(att_b, steering, torch.index_select(token_scale, 0, self.shard_rows_b))
                next_mix_b = torch.empty_like(attn_mix_b)
                res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                    att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b
                )
                _maybe_start_csf_a(ffn_norm_b_sh)
                ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
                if defer_l0_blk0_active and ffn_a_ev_handle is not None:
                    _, _sd_a, _fv_a, _fs_a, _fm_a, _ri_a, _rw_a, _dl_a, _sh_a = p_ffn_a
                    _join_ffn_packed_gather_views3_event(
                        _sd_a, _fv_a, _fs_a, _fm_a, _ri_a, _rw_a,
                        _dl_a, _ffn_shard_dep(ffn_b_sh), ffn_a_ev_handle,
                    )
                    vals_a_full, meta_a_full, ffn_a_dep = (_fv_a, _fs_a, _fm_a, _ri_a, _rw_a), None, _rw_a
                else:
                    vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
                    ffn_a_dep = _maybe_finish_blk0_mla(ffn_a_dep)
                ffn_a_sh = p_ffn_a = None
        else:
            if deferred_engram or (self.pipelined_attn_hc and incoming_post is None):
                attn_mix_a = torch.empty_like(pre_mix_a)
                if deferred_engram:
                    src_a = _mix_engram_half(out_a, 0)
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                else:
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                    res_a, post_a, comb_a, norm_a_sh = self.attention_hc(
                        mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                    )
                attn_a_sh = self._prepare_attn_shard(norm_a_sh)
                mlp_b = _finish_mlp_b_any(p_mlp_b, attn_a_sh)
                p_ag_a = _start_concurrent(self.cr_attn_gather_0, attn_a_sh, dependencies=(mlp_b,), copy_input=False)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b_sh = _run_attn_hc_half_b(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, attn_mix_b
                )
                attn_b_sh = self._prepare_attn_shard(norm_b_sh)
            else:
                src_a, src_b = incoming
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a_sh = self.attention_hc(src_a, pre_mix=pre_mix_a, pre_out=attn_mix_a)
                attn_a_sh = self._prepare_attn_shard(norm_a_sh)
                p_ag_a = _start_concurrent(self.cr_attn_gather_0, attn_a_sh, dependencies=(attn_a_sh,), copy_input=False)
                attn_mix_b = torch.empty_like(pre_mix_b)
                src_b = _resolve_src_b(src_b, p_ag_a.output)
                res_b, post_b, comb_b, norm_b_sh = self.attention_hc(src_b, pre_mix=pre_mix_b, pre_out=attn_mix_b)
                attn_b_sh = self._prepare_attn_shard(norm_b_sh)
            norm_a = self.cr_attn_gather_0.finish(p_ag_a, attn_b_sh)
            if self.pipelined_attn == "full":
                p_ag_b = _start_concurrent(self.cr_attn_gather_1, attn_b_sh, dependencies=(norm_a,), copy_input=False)
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                src_a_att, enc_a_att = self._unpack_attn_gathered(norm_a)
                out_a = self.attention.run_half(
                    src_a_att, metadata, selection, indices=indices, window_cache=wc, half_idx=0, qkv_encoded_bases=enc_a_att
                )
                norm_b = self.cr_attn_gather_1.finish(p_ag_b, out_a)
                p_att_a = _start_concurrent(self.cr_att_0, out_a, dependencies=(norm_b,), copy_input=False)
                src_b_att, enc_b_att = self._unpack_attn_gathered(norm_b)
                out_b = self.attention.run_half(
                    src_b_att, metadata, selection, indices=indices, window_cache=wc, half_idx=1, qkv_encoded_bases=enc_b_att
                )
                records = (wc, None)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                att_a = self.cr_att_0.finish(p_att_a, out_b)
            else:
                norm_b = self.attn_gather_1(attn_b_sh, dependencies=(norm_a,))
                normalized = torch.cat((norm_a, norm_b), dim=0)
                pending_engram = None
                if engram_overlap is not None:
                    prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                    if prepare_engram is not None:
                        engram_state["engram"] = prepare_engram
                        engram_state["partial"] = (
                            prepare_engram.lookup_local(normalized, metadata)
                            if use_gather
                            else prepare_engram.project(normalized, metadata).view(-1, 5120)
                        )
                    begin, end = bounds
                    slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                    eng_src = (
                        slice_fn(engram_state["partial"], begin, end)
                        if slice_fn is not None
                        else engram_state["partial"][begin:end]
                    )
                    pending_engram = _start_concurrent(cr_engram, eng_src, dependencies=(normalized,), copy_input=False)
                prefix_state = self.attention.run_prefix(normalized, metadata, selection, indices=indices, window_cache=window_cache)
                _, wc, kv_records, selection, _, _ = prefix_state
                out_a = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=0)
                att0_deps = ()
                if pending_engram is not None:
                    engram_chunk = cr_engram.finish(pending_engram, out_a)
                    engram_state["chunks"].append(engram_chunk)
                    att0_deps = (engram_chunk,)
                p_att_a = _start_concurrent(self.cr_att_0, out_a, dependencies=att0_deps, copy_input=False)
                out_b = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=1)
                records = (wc, kv_records)
                if self.attention.mode == "prefill":
                    self.attention.commit(metadata.lengths, records, metadata)
                att_a = self.cr_att_0.finish(p_att_a, out_b)
            p_att_b = _start_concurrent(self.cr_att_1, out_b, dependencies=(att_a,), copy_input=False)
            if has_attn:
                att_a = steer_attention(att_a, steering, torch.index_select(token_scale, 0, self.shard_rows_a))
            next_mix_a = torch.empty_like(attn_mix_a)
            res_a, post_a, comb_a, ffn_norm_a_sh = self.ffn_hc(
                att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a
            )
            ffn_a_sh = self._prepare_ffn_shard(ffn_norm_a_sh, mask_a, valid_a)
            att_b = self.cr_att_1.finish(p_att_b, _ffn_shard_dep(ffn_a_sh))
            p_ffn_a = _start_ffn_gather(0, ffn_a_sh, dep=att_b)
            if has_attn:
                att_b = steer_attention(att_b, steering, torch.index_select(token_scale, 0, self.shard_rows_b))
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, ffn_norm_b_sh = self.ffn_hc(
                att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b
            )
            _maybe_start_csf_a(ffn_norm_b_sh)
            ffn_b_sh = self._prepare_ffn_shard(ffn_norm_b_sh, mask_b, valid_b)
            vals_a_full, meta_a_full, ffn_a_dep = _finish_ffn_gather(0, p_ffn_a, _ffn_shard_dep(ffn_b_sh))
            ffn_a_sh = p_ffn_a = None

        if not ffn_engram_overlaps:
            eng_half0 = eng_half1 = ()
        elif len(ffn_engram_overlaps) == 1:
            eng_half0, eng_half1 = tuple(ffn_engram_overlaps), ()
        else:
            split_eng = len(ffn_engram_overlaps) // 2
            eng_half0 = tuple(ffn_engram_overlaps[:split_eng])
            eng_half1 = tuple(ffn_engram_overlaps[split_eng:])
        pw_half0 = [item for item in (ffn_proj_weight_overlaps or ()) if item[0] == 0]
        pw_half1 = [item for item in (ffn_proj_weight_overlaps or ()) if item[0] == 1]

        def _prepare_eng_srcs(
            items,
            anchor_dep,
            *,
            stream_handle=None,
            record_ready_ev: bool = False,
            wait_ready_ev: bool = False,
            extra_dep=None,
            wait_rs_handle: int = -1,
            signal_stream_handle: int = 0,
            signal_event_handle: int = -1,
        ):
            prepared = []
            cur_dep = anchor_dep
            for item_idx, (prep_e, cr_e, (be, ee), st_e, use_g) in enumerate(items):
                if prep_e is not None:
                    st_e["engram"] = prep_e
                eng_obj = st_e.get("engram")
                supports_split = (
                    use_g
                    and eng_obj is not None
                    and callable(getattr(eng_obj, "supports_a2a_chunk_lookup", None))
                    and eng_obj.supports_a2a_chunk_lookup()
                )
                if supports_split:
                    wait_ready = not st_e.get("readiness_waited", False)
                    if not wait_ready and stream_handle is not None:
                        lookup = eng_obj.lookup
                        chunk_rows = int(ee) - int(be)
                        local_heads = 24 // eng_obj.world_size
                        strided_rank = False
                        staged_heads = int(lookup.hashes.shape[1])
                        count = metadata.live_counts[:1]
                        rank_tensor = count
                        eng_src = torch.empty(
                            (eng_obj.world_size, chunk_rows, eng_obj.local_cols),
                            dtype=torch.bfloat16,
                            device=cur_dep.device,
                        )
                        a2a_st = int(eng_obj.a2a_shard_rows or eng_obj.shard_rows)
                        asym_r = (
                            (
                                int(eng_obj.rank_row_splits[0]),
                                int(eng_obj.rank_row_splits[1]),
                                int(eng_obj.rank_row_splits[2]),
                            )
                            if (getattr(eng_obj, "is_asym_row_shard", False) and eng_obj.world_size == 3)
                            else (0, 0, 0)
                        )
                        _engram_lookup_a2a_chunk_on_stream(
                            cur_dep, lookup.weights, lookup.scales, lookup.hashes, count, rank_tensor,
                            eng_src, int(be), chunk_rows, a2a_st, int(eng_obj.half_tokens),
                            int(eng_obj.world_size), local_heads, staged_heads, int(lookup.table_rows),
                            strided_rank, stream_handle, asym_r[0], asym_r[1], asym_r[2],
                            wait_rs_handle if item_idx == 0 else -1,
                            signal_stream_handle if item_idx == len(items) - 1 else 0,
                            signal_event_handle if item_idx == len(items) - 1 else -1,
                        )
                    else:
                        ev_kw = {}
                        if getattr(eng_obj, "_lookup_ready_ev", None) is not None:
                            if record_ready_ev and wait_ready and stream_handle is not None:
                                ev_kw["record_ready_ev"] = True
                            elif wait_ready_ev and not wait_ready:
                                ev_kw["wait_ready_ev"] = True
                            if extra_dep is not None and not wait_ready:
                                ev_kw["extra_dep"] = extra_dep
                        eng_src = eng_obj.lookup_local_a2a_chunk(
                            cur_dep, metadata, be, ee, wait_ready=wait_ready, stream_handle=stream_handle, **ev_kw,
                        )
                    if wait_ready:
                        st_e["readiness_waited"] = True
                    cur_dep = eng_src
                else:
                    if prep_e is not None:
                        st_e["partial"] = (
                            prep_e.lookup_local(cur_dep, metadata)
                            if use_g
                            else prep_e.project(cur_dep, metadata).view(-1, 5120)
                        )
                    slice_fn = getattr(eng_obj, "slice_exchange_chunk", None)
                    eng_src = slice_fn(st_e["partial"], be, ee) if slice_fn is not None else st_e["partial"][be:ee]
                prepared.append((cr_e, eng_src, st_e))
            return prepared

        prefetch_next = weight_gather is not None and next_layer_index is not None and weight_channel_token is not None
        phased_next = (
            prefetch_next
            and self.phased_wg_l1_19
            and hasattr(weight_gather, "start_qb")
            and hasattr(weight_gather, "start_wo")
        )
        overlap_l1_w4a8 = bool(
            getattr(self, "overlap_l1_engram_w4a8", False)
            and eng_half0
            and all(
                use_g
                and (prep_e if prep_e is not None else st_e.get("engram")) is not None
                and callable(getattr(prep_e if prep_e is not None else st_e.get("engram"), "supports_a2a_chunk_lookup", None))
                and (prep_e if prep_e is not None else st_e.get("engram")).supports_a2a_chunk_lookup()
                for prep_e, _cr_e, _b, st_e, use_g in eng_half0
            )
        )
        pending_eng_0 = []
        pending_pw_0 = []
        pending_blk0_early = []
        early_blk0 = bool(
            ffn_engram_blk0_prefetches is not None
            and len(ffn_engram_blk0_prefetches) > 0
            and getattr(self, "engram_early_kconcat_prefetch", False)
            and not blk0_in_mla_b
        )
        early_blk0_dma_only = getattr(self, "engram_prefetch_blk0_mode_val", 0) == 3 and not (
            prefetch_next and not phased_next
        )
        pending_next_qb_woa = None
        pending_next_qb = None
        if pending_blk0_mla:
            _blk0_pending_deps = [
                eng_b0.pending_proj_block_dep(p_b0) for eng_b0, p_b0, _ in pending_blk0_mla
            ]
            _engram_order_after([_ffn_shard_dep(ffn_b_sh)], _blk0_pending_deps)
            ffn_b_start_dep = _ffn_shard_dep(ffn_b_sh)
        else:
            ffn_b_start_dep = ffn_a_dep
        if overlap_l1_w4a8:
            p_ffn_b = _start_ffn_gather(1, ffn_b_sh, dep=ffn_b_start_dep)
            aux_tail = _ffn_pending_output(p_ffn_b)
            if phased_next:
                pending_next_qb = weight_gather.start_qb(
                    next_layer_index,
                    [aux_tail],
                    channel_token=weight_channel_token,
                    **({} if out_next_qb is None else {"out_qb": out_next_qb}),
                )
                aux_tail = pending_next_qb.all_buffers[-1]
            elif prefetch_next:
                pending_next_qb_woa = weight_gather.start_qb_woa(
                    next_layer_index,
                    [aux_tail],
                    channel_token=weight_channel_token,
                    **({} if out_next_qb is None else {"out_qb": out_next_qb}),
                )
                aux_tail = pending_next_qb_woa.all_buffers[-1]
            eng0_stream_h = getattr(eng_half0[0][1], "stream_handle", None)
            eng_srcs_0 = _prepare_eng_srcs(eng_half0, aux_tail, stream_handle=eng0_stream_h)
            eng0_dep = aux_tail
            for cr_e, eng_src, st_e in eng_srcs_0:
                p_e = _start_concurrent(cr_e, eng_src, dependencies=(eng0_dep,), copy_input=False)
                pending_eng_0.append((cr_e, p_e, st_e))
                eng0_dep = p_e.output
            pw0_dep = eng0_dep
            for _, cr_pw, eng_pw, (pb, pe), st_pw in pw_half0:
                p_pw = _start_concurrent(cr_pw, eng_pw.proj_packed_bf16[pb:pe], dependencies=(pw0_dep,), copy_input=False)
                pending_pw_0.append((cr_pw, p_pw, st_pw))
                pw0_dep = p_pw.output
            if early_blk0:
                b0_dep = pw0_dep
                for eng_b0, st_b0 in ffn_engram_blk0_prefetches:
                    p_b0 = eng_b0.start_proj_block_prefetch(0, dependencies=(b0_dep,), dma_only=early_blk0_dma_only)
                    if p_b0 is not None:
                        pending_blk0_early.append((eng_b0, p_b0, st_b0))
                        b0_dep = eng_b0.pending_proj_block_dep(p_b0)
        else:
            eng_srcs_0 = _prepare_eng_srcs(eng_half0, ffn_a_dep)
            p_ffn_b = _start_ffn_gather(1, ffn_b_sh, dep=ffn_b_start_dep)
            eng0_dep = _ffn_pending_output(p_ffn_b)
            for cr_e, eng_src, st_e in eng_srcs_0:
                p_e = _start_concurrent(cr_e, eng_src, dependencies=(eng0_dep,), copy_input=False)
                pending_eng_0.append((cr_e, p_e, st_e))
                eng0_dep = p_e.output
            pw0_dep = eng0_dep
            for _, cr_pw, eng_pw, (pb, pe), st_pw in pw_half0:
                p_pw = _start_concurrent(cr_pw, eng_pw.proj_packed_bf16[pb:pe], dependencies=(pw0_dep,), copy_input=False)
                pending_pw_0.append((cr_pw, p_pw, st_pw))
                pw0_dep = p_pw.output
            b0_dep = pw0_dep
            if phased_next:
                pending_next_qb = weight_gather.start_qb(
                    next_layer_index,
                    [pw0_dep],
                    channel_token=weight_channel_token,
                    **({} if out_next_qb is None else {"out_qb": out_next_qb}),
                )
                b0_dep = pending_next_qb.all_buffers[-1]
            elif prefetch_next:
                pending_next_qb_woa = weight_gather.start_qb_woa(
                    next_layer_index,
                    [pw0_dep],
                    channel_token=weight_channel_token,
                    **({} if out_next_qb is None else {"out_qb": out_next_qb}),
                )
                b0_dep = pending_next_qb_woa.all_buffers[-1]
            if early_blk0:
                for eng_b0, st_b0 in ffn_engram_blk0_prefetches:
                    p_b0 = eng_b0.start_proj_block_prefetch(0, dependencies=(b0_dep,), dma_only=early_blk0_dma_only)
                    if p_b0 is not None:
                        pending_blk0_early.append((eng_b0, p_b0, st_b0))
                        b0_dep = eng_b0.pending_proj_block_dep(p_b0)

        reuse_w1_scales = bool(getattr(self, "prefill_reuse_w1_scales", False))
        w1_scale_storage = None
        if pending_csf_a is not None:
            reuse_across = bool(getattr(self.experts, "async_csf_reuses_across_halves", False))
            if reuse_across:
                partial_a, route_ids_a, w1_scale_storage = self._run_ffn_gathered(
                    vals_a_full,
                    meta_a_full,
                    pending_csf=pending_csf_a,
                    return_csf_storage=True,
                    **({} if token_scale is None else {"token_scale": token_scale[:h]}),
                )
            else:
                partial_a, route_ids_a = self._run_ffn_gathered(
                    vals_a_full,
                    meta_a_full,
                    pending_csf=pending_csf_a,
                    **({} if token_scale is None else {"token_scale": token_scale[:h]}),
                )
            pending_csf_a = None
        elif reuse_w1_scales:
            partial_a, route_ids_a, w1_scale_storage = self._run_ffn_gathered(
                vals_a_full,
                meta_a_full,
                capture_w1_storage=True,
                **({} if token_scale is None else {"token_scale": token_scale[:h]}),
            )
        else:
            partial_a, route_ids_a = self._run_ffn_gathered(
                vals_a_full, meta_a_full, **({} if token_scale is None else {"token_scale": token_scale[:h]})
            )
        # FC29-3b: Drop Half-A gathered inputs immediately before Half-B joins & staging.
        vals_a_full = meta_a_full = None
        vals_b_full, meta_b_full, mlp0_dep = _finish_ffn_gather(1, p_ffn_b, partial_a)
        if pending_blk0_mla:
            mlp0_dep = _maybe_finish_blk0_mla(mlp0_dep)
        ffn_b_sh = p_ffn_b = None
        next_phased_qb = None
        if overlap_l1_w4a8:
            if pending_next_qb is not None:
                next_qb = weight_gather.finish_qb(pending_next_qb, [mlp0_dep, partial_a])
                next_phased_qb = PhasedDS41Qb(next_layer_index, next_qb)
                mlp0_dep = next_qb.weight.values
            elif pending_next_qb_woa is not None:
                waited_qb = weight_gather.wait_qb_woa(pending_next_qb_woa, [mlp0_dep, partial_a])
                if waited_qb:
                    mlp0_dep = waited_qb[-1]
            for cr_e, p_e, st_e in pending_eng_0:
                eng_chunk = cr_e.finish(p_e, mlp0_dep)
                st_e["chunks"].append(eng_chunk)
                if st_e.get("expected_chunks") and len(st_e["chunks"]) >= st_e["expected_chunks"]:
                    st_e.pop("partial", None)
                mlp0_dep = eng_chunk
            for cr_pw, p_pw, st_pw in pending_pw_0:
                pw_chunk = cr_pw.finish(p_pw, mlp0_dep)
                st_pw["proj_weight_chunks"].append(pw_chunk)
                mlp0_dep = pw_chunk
            mlp0_deps = [mlp0_dep]
        else:
            for cr_e, p_e, st_e in pending_eng_0:
                eng_chunk = cr_e.finish(p_e, mlp0_dep)
                st_e["chunks"].append(eng_chunk)
                if st_e.get("expected_chunks") and len(st_e["chunks"]) >= st_e["expected_chunks"]:
                    st_e.pop("partial", None)
                mlp0_dep = eng_chunk
            for cr_pw, p_pw, st_pw in pending_pw_0:
                pw_chunk = cr_pw.finish(p_pw, mlp0_dep)
                st_pw["proj_weight_chunks"].append(pw_chunk)
                mlp0_dep = pw_chunk
            mlp0_deps = [mlp0_dep]
            if pending_next_qb is not None:
                next_qb = weight_gather.finish_qb(pending_next_qb, [mlp0_dep, partial_a])
                next_phased_qb = PhasedDS41Qb(next_layer_index, next_qb)
                mlp0_deps.append(next_qb.weight.values)
            elif pending_next_qb_woa is not None:
                mlp0_deps.extend(weight_gather.wait_qb_woa(pending_next_qb_woa, [mlp0_dep, partial_a]))
        eng_srcs_0 = pending_eng_0 = pending_pw_0 = None
        for eng_b0, p_b0, st_b0 in pending_blk0_early:
            blk0 = eng_b0.finish_proj_block_prefetch(p_b0, mlp0_deps[-1])
            st_b0["prefetched_blk0"] = blk0
            mlp0_deps.append(eng_b0.proj_block_dep(blk0))
        pending_blk0_early = None

        decollide_eng1 = bool(getattr(self, "decollide_engram1_mlp0", False))
        decouple_eng1 = bool(getattr(self, "decouple_engram_dma", False))
        overlap_eng1_w4a8 = bool(
            not decouple_eng1
            and not decollide_eng1
            and getattr(self, "overlap_engram_lookup", False)
            and eng_half1
            and all(
                use_g
                and st_e.get("readiness_waited", False)
                and (prep_e if prep_e is not None else st_e.get("engram")) is not None
                and callable(getattr(prep_e if prep_e is not None else st_e.get("engram"), "supports_a2a_chunk_lookup", None))
                and (prep_e if prep_e is not None else st_e.get("engram")).supports_a2a_chunk_lookup()
                for prep_e, _cr_e, _b, st_e, use_g in eng_half1
            )
        )
        if decollide_eng1 or (not overlap_eng1_w4a8 and not decouple_eng1):
            eng_srcs_1 = _prepare_eng_srcs(eng_half1, mlp0_deps[-1])
            if eng_srcs_1:
                mlp0_deps.append(eng_srcs_1[-1][1])
        else:
            eng_srcs_1 = []
        # Never add +33 MiB early wo_a on Engram-producing layers (L0, L13) to protect peak pool0.
        _early_woa_engram_ok = (
            (ffn_engram_overlaps is None or len(ffn_engram_overlaps) == 0)
            and (ffn_proj_weight_overlaps is None or len(ffn_proj_weight_overlaps) == 0)
            and (ffn_engram_blk0_prefetches is None or len(ffn_engram_blk0_prefetches) == 0)
        )
        early_woa_rep = bool(
            phased_next
            and next_phased_qb is not None
            and getattr(self, "early_woa_ffnb", False)
            and hasattr(weight_gather, "wait_wob")
            and next_layer_index in getattr(weight_gather, "replicated_wob", ())
            and _early_woa_engram_ok
        )
        early_woa_nonrep = bool(
            phased_next
            and next_phased_qb is not None
            and not early_woa_rep
            and getattr(self, "early_woa_ffnb", False)
            and getattr(self, "early_woa_ffnb_nonrep", False)
            and hasattr(weight_gather, "start_wo_a")
            and hasattr(weight_gather, "wait_wo_a")
            and hasattr(weight_gather, "assemble_wo_a_from_pending")
            and hasattr(weight_gather, "start_wo_b_only")
            and hasattr(weight_gather, "finish_wo_b_only")
            and hasattr(weight_gather, "assemble_wo_weights")
            and _early_woa_engram_ok
        )
        early_woa_next = early_woa_rep or early_woa_nonrep
        pending_next_wob = None
        pending_next_wo = None
        pending_next_woa = None
        p_mlp_a = _start_concurrent(
            self.cr_mlp_0,
            partial_a,
            **({} if out_mlp_a is None else {"output": out_mlp_a}),
            dependencies=tuple(mlp0_deps),
            copy_input=False,
        )
        hoist_eng_dma = bool(getattr(self, "hoist_kv_engram_dma", False))
        pending_eng_1 = []
        pending_pw_1 = []
        pending_blk0 = []
        pending_blk1 = []
        blk0_dma_only = (
            getattr(self, "engram_prefetch_blk0_mode_val", 0) == 3
            and not (prefetch_next and not phased_next)
            and not early_woa_next
        )
        blk1_in_ffnb = bool(
            blk0_in_mla_b
            and blk0_dma_only
            and not early_woa_next
            and (ffn_engram_blk0_prefetches is not None and len(ffn_engram_blk0_prefetches) > 0)
        )
        has_eng_half1 = len(eng_half1) > 0
        eng1_all_sep_rt = bool(
            has_eng_half1
            and hoist_eng_dma
            and all(getattr(item[1], "_separate_from_mlp_rt", False) for item in eng_half1)
        )
        hoist_blk1_first = bool(
            decouple_eng1
            and blk1_in_ffnb
            and (not blk0_dma_only or eng1_all_sep_rt or not has_eng_half1)
        )
        eng1_dep = p_mlp_a.output
        if hoist_blk1_first:
            for eng_b0, st_b0 in ffn_engram_blk0_prefetches:
                if getattr(eng_b0, "proj_stream_k", 1) >= 2:
                    p_b1 = eng_b0.start_proj_block_prefetch(
                        1, dependencies=(eng1_dep,), dma_only=blk0_dma_only,
                    )
                    if p_b1 is not None:
                        pending_blk1.append((eng_b0, p_b1, st_b0))
                        eng1_dep = eng_b0.pending_proj_block_dep(p_b1)
        if decouple_eng1 and not decollide_eng1 and has_eng_half1:
            eng_srcs_1 = _prepare_eng_srcs(eng_half1, mlp0_deps[-1])
        elif overlap_eng1_w4a8:
            eng1_cr = eng_half1[0][1]
            eng1_aux_h = getattr(eng1_cr, "stream_handle", None)
            has_eng1_aux = eng1_aux_h is not None
            lookup_holder = getattr(self, "_eng1_lookup_stream_holder", None)
            use_p2p_lookup_stream = bool(
                lookup_holder is not None
                and lookup_holder.active
                and has_eng1_aux
            )
            eng1_stream_h = lookup_holder.stream_handle if use_p2p_lookup_stream else eng1_aux_h
            rs_obj = getattr(self.cr_mlp_0, "reduce", None) if use_p2p_lookup_stream else None
            rs_handle = rs_obj.handle if rs_obj is not None else -1
            ev_slot = getattr(self, "_eng1_done_event_slot", None) if use_p2p_lookup_stream else None
            sig_ev_h = ev_slot.handle if ev_slot is not None else -1
            eng_srcs_1 = _prepare_eng_srcs(
                eng_half1,
                p_mlp_a.output,
                stream_handle=eng1_stream_h,
                wait_rs_handle=rs_handle,
                signal_stream_handle=eng1_aux_h if use_p2p_lookup_stream else 0,
                signal_event_handle=sig_ev_h,
            )
            if eng_srcs_1:
                eng1_dep = eng_srcs_1[-1][1]
        eng1_shares_mlp_rt = False
        a2a1_holder = getattr(self, "_eng1_a2a_stream_holder", None)
        can_a2a1_p2p = bool(
            decollide_eng1
            and getattr(self, "_rs_supports_p2p_done_event", False)
            and a2a1_holder is not None
            and a2a1_holder.active
        )
        mlp0_rs_obj = getattr(self.cr_mlp_0, "reduce", None) if can_a2a1_p2p else None
        mlp0_rs_handle = getattr(mlp0_rs_obj, "handle", None) if mlp0_rs_obj is not None else None
        for cr_e, eng_src, st_e in eng_srcs_1:
            sep_rt = bool(hoist_eng_dma and getattr(cr_e, "_separate_from_mlp_rt", False))
            if not sep_rt:
                eng1_shares_mlp_rt = True
            if (
                can_a2a1_p2p
                and sep_rt
                and mlp0_rs_handle is not None
                and getattr(cr_e, "all_to_all", None) is not None
            ):
                a2a_owner = cr_e.all_to_all
                out_e = a2a_owner.output
                if out_e is None:
                    e_shape, e_stride, e_dtype = a2a_owner.output_layout
                    out_e = torch.empty_strided(e_shape, e_stride, dtype=e_dtype, device=eng_src.device)
                deps_e = [eng_src, p_mlp_a.output] if not pending_eng_1 else [eng_src, pending_eng_1[-1][1].output]
                _start_a2a_on_p2p(
                    eng_src,
                    out_e,
                    deps_e,
                    a2a_owner.handle,
                    a2a1_holder.stream_handle,
                    mlp0_rs_handle if not pending_eng_1 else -1,
                )
                p_e = _PendingA2AOnStream(eng_src, out_e, deps_e, a2a1_holder.stream_handle)
                pending_eng_1.append((None, p_e, st_e))
            else:
                dep_e = mlp0_deps[-1] if (sep_rt and not pending_eng_1) else eng1_dep
                p_e = _start_concurrent(cr_e, eng_src, dependencies=(dep_e,), copy_input=False)
                pending_eng_1.append((cr_e, p_e, st_e))
                eng1_dep = p_e.output
        pw1_dep = eng1_dep if (eng1_shares_mlp_rt or not hoist_eng_dma or hoist_blk1_first) else p_mlp_a.output
        for _, cr_pw, eng_pw, (pb, pe), st_pw in pw_half1:
            p_pw = _start_concurrent(cr_pw, eng_pw.proj_packed_bf16[pb:pe], dependencies=(pw1_dep,), copy_input=False)
            pending_pw_1.append((cr_pw, p_pw, st_pw))
            pw1_dep = p_pw.output
        if not early_blk0 and not blk0_in_mla_b:
            for eng_b0, st_b0 in ffn_engram_blk0_prefetches or ():
                p_b0 = eng_b0.start_proj_block_prefetch(0, dependencies=(pw1_dep,), dma_only=blk0_dma_only)
                if p_b0 is not None:
                    pending_blk0.append((eng_b0, p_b0, st_b0))
                    pw1_dep = eng_b0.pending_proj_block_dep(p_b0)
        elif blk1_in_ffnb and not hoist_blk1_first:
            for eng_b0, st_b0 in ffn_engram_blk0_prefetches:
                if getattr(eng_b0, "proj_stream_k", 1) >= 2:
                    p_b1 = eng_b0.start_proj_block_prefetch(1, dependencies=(pw1_dep,), dma_only=blk0_dma_only)
                    if p_b1 is not None:
                        pending_blk1.append((eng_b0, p_b1, st_b0))
                        pw1_dep = eng_b0.pending_proj_block_dep(p_b1)
        if prefetch_next and not phased_next:
            pending_next_wob = weight_gather.start_wob(
                next_layer_index,
                [pw1_dep],
                channel_token=weight_channel_token,
                pending_qb_woa=pending_next_qb_woa,
                **({} if out_next_woa is None else {"out_woa": out_next_woa}),
            )
        elif early_woa_rep:
            pending_next_wo = weight_gather.start_wo(
                next_layer_index,
                [pw1_dep],
                channel_token=weight_channel_token,
                **({} if out_next_woa is None else {"out_woa": out_next_woa}),
            )
        elif early_woa_nonrep:
            pending_next_woa = weight_gather.start_wo_a(
                next_layer_index,
                [pw1_dep],
                channel_token=weight_channel_token,
                **({} if out_next_woa is None else {"out_woa": out_next_woa}),
            )
        partial_b_out = out_mlp_b_src if isinstance(out_mlp_b_src, torch.Tensor) else None
        partial_b, route_ids_b = self._run_ffn_gathered(
            vals_b_full,
            meta_b_full,
            **({} if w1_scale_storage is None else {"reuse_w1_storage": w1_scale_storage}),
            **({} if token_scale is None else {"token_scale": token_scale[h:]}),
            **({} if partial_b_out is None else {"out_partial": partial_b_out}),
        )
        vals_b_full = meta_b_full = w1_scale_storage = None
        mlp_a = self.cr_mlp_0.finish(p_mlp_a, partial_b)
        mlp1_dep = mlp_a
        if hoist_blk1_first:
            for eng_b0, p_b1, st_b0 in pending_blk1:
                blk1 = eng_b0.finish_proj_block_prefetch(p_b1, mlp1_dep)
                st_b0["prefetched_blk1"] = blk1
                mlp1_dep = eng_b0.proj_block_dep(blk1)
        for cr_e, p_e, st_e in pending_eng_1:
            if isinstance(p_e, _PendingA2AOnStream):
                _join_a2a_on_stream(p_e.source, p_e.output, p_e.dependencies, mlp1_dep, p_e.stream_handle)
                eng_chunk = p_e.output
            else:
                eng_chunk = cr_e.finish(p_e, mlp1_dep)
            st_e["chunks"].append(eng_chunk)
            if st_e.get("expected_chunks") and len(st_e["chunks"]) >= st_e["expected_chunks"]:
                st_e.pop("partial", None)
            mlp1_dep = eng_chunk
        eng_srcs_1 = pending_eng_1 = None
        for cr_pw, p_pw, st_pw in pending_pw_1:
            pw_chunk = cr_pw.finish(p_pw, mlp1_dep)
            st_pw["proj_weight_chunks"].append(pw_chunk)
            mlp1_dep = pw_chunk
        for eng_b0, p_b0, st_b0 in pending_blk0:
            blk0 = eng_b0.finish_proj_block_prefetch(p_b0, mlp1_dep)
            st_b0["prefetched_blk0"] = blk0
            mlp1_dep = eng_b0.proj_block_dep(blk0)
        if not hoist_blk1_first:
            for eng_b0, p_b1, st_b0 in pending_blk1:
                blk1 = eng_b0.finish_proj_block_prefetch(p_b1, mlp1_dep)
                st_b0["prefetched_blk1"] = blk1
                mlp1_dep = eng_b0.proj_block_dep(blk1)
        mlp1_deps = [mlp1_dep]
        if pending_next_wob is not None:
            mlp1_deps.extend(weight_gather.wait_wob(pending_next_wob, [mlp1_dep, partial_b]))
        elif pending_next_wo is not None:
            mlp1_deps.extend(weight_gather.wait_wob(pending_next_wo, [mlp1_dep, partial_b]))
            if is_dataclass(pending_next_wo) and hasattr(pending_next_wo, "woa_waited"):
                pending_next_wo = replace(
                    pending_next_wo, woa_vals_bufs=(), woa_sc_bufs=(), woa_pack_bufs=(), woa_waited=True
                )
        elif pending_next_woa is not None:
            mlp1_deps.extend(weight_gather.wait_wo_a(pending_next_woa, [mlp1_dep, partial_b]))
            if is_dataclass(pending_next_woa) and hasattr(pending_next_woa, "pack_bufs"):
                if (
                    getattr(pending_next_woa, "woa_vals_out", None) is not None
                    and getattr(pending_next_woa, "woa_sc_out", None) is not None
                ):
                    pending_next_woa = replace(pending_next_woa, woa_vals_bufs=(), woa_sc_bufs=(), pack_bufs=())
                else:
                    pending_next_woa = replace(pending_next_woa, pack_bufs=())

        if (
            getattr(self, "pace_mlp_b", False)
            and self.defer_mlp_b
            and getattr(self, "cr_mlp_1a", None) is not None
            and getattr(self, "cr_mlp_1b", None) is not None
        ):
            if self.pace_mlp_b_zero_copy:
                if isinstance(out_mlp_b_src, torch.Tensor) and partial_b is not out_mlp_b_src:
                    out_mlp_b_src.copy_(partial_b)
                    partial_b = out_mlp_b_src
                mlp_b_out = (
                    torch.empty((s_tok, partial_b.shape[-1]), dtype=partial_b.dtype, device=partial_b.device)
                    if out_mlp_b_dst is None
                    else out_mlp_b_dst
                )
                p_mlp_b_0 = _start_concurrent(
                    self.cr_mlp_1a, partial_b, output=mlp_b_out, dependencies=tuple(mlp1_deps), copy_input=False
                )
                p_mlp_b = _PacedPendingMlpB(p_mlp_b_0, partial_b, self.cr_mlp_1a, self.cr_mlp_1b, zero_copy=True)
            else:
                s_half = s_tok // 2
                partial_b_0, partial_b_1 = _split_reduce_scatter_halves(partial_b, self.world_size, s_half)
                if isinstance(out_mlp_b_src, tuple) and len(out_mlp_b_src) == 2:
                    out_mlp_b_src[0].copy_(partial_b_0)
                    out_mlp_b_src[1].copy_(partial_b_1)
                    partial_b_0, partial_b_1 = out_mlp_b_src
                p_mlp_b_0 = _start_concurrent(
                    self.cr_mlp_1a,
                    partial_b_0,
                    **({} if out_mlp_b_dst is None else {"output": out_mlp_b_dst}),
                    dependencies=tuple(mlp1_deps),
                    copy_input=False,
                )
                p_mlp_b = _PacedPendingMlpB(p_mlp_b_0, partial_b_1, self.cr_mlp_1a, self.cr_mlp_1b)
        else:
            if isinstance(out_mlp_b_src, torch.Tensor) and partial_b is not out_mlp_b_src:
                out_mlp_b_src.copy_(partial_b)
                partial_b = out_mlp_b_src
            p_mlp_b = _start_concurrent(
                self.cr_mlp_1,
                partial_b,
                **({} if out_mlp_b_dst is None else {"output": out_mlp_b_dst}),
                dependencies=tuple(mlp1_deps),
                copy_input=False,
            )
        if next_phased_qb is not None:
            if pending_next_wo is not None:
                next_phased_qb = PhasedDS41Qb(next_phased_qb.layer_index, next_phased_qb.q_b, pending_wo=pending_next_wo)
            elif pending_next_woa is not None:
                next_phased_qb = PhasedDS41Qb(next_phased_qb.layer_index, next_phased_qb.q_b, pending_woa=pending_next_woa)
            if weight_handoff is not None:
                weight_handoff.append(next_phased_qb)
        elif pending_next_qb_woa is not None and pending_next_wob is not None:
            order_deps = [p_mlp_b.output] if isinstance(getattr(p_mlp_b, "output", None), torch.Tensor) else []
            next_attn_weights = weight_gather.unpack_layer(pending_next_qb_woa, pending_next_wob, order_after=order_deps)
            if weight_handoff is not None:
                weight_handoff.append(next_attn_weights)
        if self.defer_mlp_b and self.post is not None:
            if has_fold:
                raise ValueError("fold-steered row-shard DMA layer requires defer_mlp_b=False")
            if self.defer_post_a_to_engram and self.fused_post_engram_halfa and engram_project is None:
                incoming = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
                next_mix = (next_mix_a, next_mix_b)
            else:
                out_a = self.post(mlp_a, res_a, post_a, comb_a)
                if engram_project is not None:
                    consumer_engram, engram_state = engram_project
                    pw_chunks = engram_state.get("proj_weight_chunks")
                    engram_state["projected"] = (
                        consumer_engram.project_gathered(engram_state["chunks"], proj_weight_chunks=pw_chunks)
                        if pw_chunks
                        else consumer_engram.project_gathered(engram_state["chunks"])
                    )
                incoming = (out_a, p_mlp_b, res_b, post_b, comb_b)
                next_mix = (next_mix_a, next_mix_b)
        elif self.defer_mlp_b:
            if has_fold:
                raise ValueError("fold-steered row-shard DMA layer requires defer_mlp_b=False")
            incoming = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        elif self.post is not None:
            out_a = self.post(mlp_a, res_a, post_a, comb_a)
            if has_fold:
                out_a = steer_hc_fold(out_a, steering, torch.index_select(token_scale, 0, self.shard_rows_a))
            finish_dep = out_a
            if engram_project is not None:
                consumer_engram, engram_state = engram_project
                pw_chunks = engram_state.get("proj_weight_chunks")
                projected = (
                    consumer_engram.project_gathered(engram_state["chunks"], proj_weight_chunks=pw_chunks)
                    if pw_chunks
                    else consumer_engram.project_gathered(engram_state["chunks"])
                )
                engram_state["projected"] = projected
                finish_dep = projected
            mlp_b = _finish_mlp_b_any(p_mlp_b, finish_dep)
            out_b = self.post(mlp_b, res_b, post_b, comb_b)
            if has_fold:
                out_b = steer_hc_fold(out_b, steering, torch.index_select(token_scale, 0, self.shard_rows_b))
            incoming = (out_a, out_b)
            next_mix = (next_mix_a, next_mix_b)
        else:
            if has_fold:
                raise ValueError("fold-steered row-shard DMA layer requires materialized post fold (defer_post=False)")
            mlp_b = _finish_mlp_b_any(p_mlp_b, res_a)
            incoming = (mlp_a, res_a, post_a, comb_a, mlp_b, res_b, post_b, comb_b)
            next_mix = (next_mix_a, next_mix_b)
        return incoming, next_mix, records, selection

    def _run(
        self,
        incoming,
        pre_mix,
        metadata,
        indices,
        selection,
        *,
        boundary=None,
        window_cache=None,
        image_mask=None,
        engram_projected=None,
        engram_gathered=None,
        engram_proj_weight_chunks=None,
        engram_prefetched_blk0=None,
        engram_prefetched_blk1=None,
        engram_overlap=None,
        engram_project=None,
        ffn_engram_overlaps=None,
        ffn_proj_weight_overlaps=None,
        ffn_engram_blk0_prefetches=None,
        shard_inputs=None,
        engram_handoff=None,
        engram_partial=None,
        engram_stage1_handoff=None,
        mma_pads=None,
        token_scale=None,
        weight_gather=None,
        attn_weights=None,
        pending_attn_weights=None,
        next_layer_index=None,
        weight_channel_token=None,
        weight_handoff=None,
        out_next_qb=None,
        out_next_woa=None,
        out_mlp_a=None,
        out_mlp_b_src=None,
        out_mlp_b_dst=None,
        deferred_src_b=None,
        prelaunched_engram_side=None,
        residual_handoff=None,
        has_draft_ctx: bool = False,
        mega_out=None,
        mega_post_norm_out=None,
        packed_engram_blk0_prefetch=None,
    ):
        if getattr(self, "row_shard_dma", False):
            incoming_d, next_mix_d, records_d, selection_d = self._run_row_shard_dma(
                incoming,
                pre_mix,
                metadata,
                indices,
                selection,
                window_cache=window_cache,
                image_mask=image_mask,
                engram_projected=engram_projected,
                engram_gathered=engram_gathered,
                engram_proj_weight_chunks=engram_proj_weight_chunks,
                engram_prefetched_blk0=engram_prefetched_blk0,
                engram_prefetched_blk1=engram_prefetched_blk1,
                engram_overlap=engram_overlap,
                engram_project=engram_project,
                ffn_engram_overlaps=ffn_engram_overlaps,
                ffn_proj_weight_overlaps=ffn_proj_weight_overlaps,
                ffn_engram_blk0_prefetches=ffn_engram_blk0_prefetches,
                shard_inputs=shard_inputs,
                token_scale=token_scale,
                weight_gather=weight_gather,
                attn_weights=attn_weights,
                pending_attn_weights=pending_attn_weights,
                next_layer_index=next_layer_index,
                weight_channel_token=weight_channel_token,
                weight_handoff=weight_handoff,
                out_next_qb=out_next_qb,
                out_next_woa=out_next_woa,
                out_mlp_a=out_mlp_a,
                out_mlp_b_src=out_mlp_b_src,
                out_mlp_b_dst=out_mlp_b_dst,
                deferred_src_b=deferred_src_b,
            )
            return incoming_d, next_mix_d, records_d, selection_d, {}
        if getattr(self, "row_shard_roce", False):
            incoming_r, next_mix_r, records_r, selection_r = self._run_row_shard_roce(
                incoming,
                pre_mix,
                metadata,
                indices,
                selection,
                window_cache=window_cache,
                image_mask=image_mask,
                engram_projected=engram_projected,
                engram_gathered=engram_gathered,
                ffn_engram_overlaps=ffn_engram_overlaps,
                shard_inputs=shard_inputs,
                token_scale=token_scale,
            )
            return incoming_r, next_mix_r, records_r, selection_r, {}
        has_engram_side = (
            getattr(self, "engram_side", None) is not None
            or getattr(self, "engram_side_post_megakernel", None) is not None
            or getattr(self, "engram_side_stage1", None) is not None
            or getattr(self, "engram_side_stage2", None) is not None
        )
        defer_engram_side = bool(
            has_engram_side
            and self.engram_low_prio_mode == "after_q_b"
            and hasattr(self.attention, "_run")
            and getattr(self.attention, "concurrent_query", None) is None
            and not getattr(self, "pipelined_attn", None)
        )
        # Never launch a side-stream Engram collective concurrently with attn_fused_mhc on the same oneshot channel.
        defer_after_attn_reduce = bool(
            has_engram_side
            and not defer_engram_side
            and not getattr(self, "pipelined_attn", None)
            and len(incoming) == 5
            and getattr(self, "attn_fused_mhc", None) is not None
        )
        side = prelaunched_engram_side

        def _launch_engram_side(anchor):
            nonlocal side
            if side is not None:
                return
            if self.engram_side is not None:
                side = self.engram_side.start_side(anchor, metadata)
            elif self.engram_side_post_megakernel is not None:
                side = self.engram_side_post_megakernel.start_stage1(anchor, metadata)
            elif self.engram_side_stage1 is not None:
                side = self.engram_side_stage1.start_stage1(anchor, metadata)
            elif self.engram_side_stage2 is not None:
                side = self.engram_side_stage2.start_stage2(anchor, engram_partial)

        if side is None and has_engram_side and not defer_engram_side and not defer_after_attn_reduce:
            _launch_engram_side(incoming[0])
        if self.engram is not None:
            blk0_kw = {"prefetched_blk0": engram_prefetched_blk0} if engram_prefetched_blk0 is not None else {}
            if engram_gathered is not None:
                incoming = (
                    self.engram.mix(incoming[0], self.engram.project_gathered(engram_gathered, **blk0_kw), metadata),
                )
            elif engram_projected is not None:
                incoming = (self.engram.mix(incoming[0], engram_projected, metadata),)
            else:
                incoming = (self.engram(incoming[0], metadata, **blk0_kw),)
        steering = getattr(self, "steering", None)
        has_attn = bool(steering is not None and steering.has_attention)
        has_shared = bool(steering is not None and steering.has_shared)
        has_fold = bool(steering is not None and steering.has_fold)
        if token_scale is None:
            token_scale = getattr(metadata, "steering_scale", None)
        if steering is not None and token_scale is None:
            raise ValueError("steering-enabled decoder layer requires per-token scale")
        h = getattr(self, "half_tokens", 0)
        h_pad = getattr(self, "half_pad_tokens", h)
        pipelined_attn = getattr(self, "pipelined_attn", None)
        pipelined_attn_hc = getattr(self, "pipelined_attn_hc", False)
        pipelined_ffn = getattr(self, "pipelined_ffn", False)
        if pipelined_attn == "full":
            wo_pad = h_pad if h_pad > h else None
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                )
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                out_a = self.attention.run_half(
                    norm_a, metadata, selection, indices=indices, window_cache=wc, half_idx=0, pad_rows=wo_pad
                )
                mlp_b_raw = self.cr_att_0.finish(p_mlp_b, out_a)
                mlp_b = _unpad_rows(mlp_b_raw, h)
                p_att_a = _start_concurrent(
                    self.cr_att_0,
                    _pad_rows(out_a, h_pad),
                    dependencies=(mlp_b_raw,),
                    copy_input=False,
                    anchors=(mlp_b,),
                )
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b
                )
                out_b = self.attention.run_half(
                    norm_b, metadata, selection, indices=indices, window_cache=wc, half_idx=1, pad_rows=wo_pad
                )
            else:
                src = incoming[0]
                attn_mix_a = torch.empty_like(pre_mix[:h])
                res_a, post_a, comb_a, norm_a = self.attention_hc(src[:h], pre_mix=pre_mix[:h], pre_out=attn_mix_a)
                wc = self.attention.init_window_cache(metadata, norm_a.device) if window_cache is None else window_cache
                out_a = self.attention.run_half(
                    norm_a, metadata, selection, indices=indices, window_cache=wc, half_idx=0, pad_rows=wo_pad
                )
                p_att_a = _start_concurrent(
                    self.cr_att_0,
                    _pad_rows(out_a, h_pad),
                    dependencies=(out_a,),
                    copy_input=False,
                    anchors=(src,),
                )
                attn_mix_b = torch.empty_like(pre_mix[h:])
                res_b, post_b, comb_b, norm_b = self.attention_hc(src[h:], pre_mix=pre_mix[h:], pre_out=attn_mix_b)
                out_b = self.attention.run_half(
                    norm_b, metadata, selection, indices=indices, window_cache=wc, half_idx=1, pad_rows=wo_pad
                )
            records = (wc, None)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            att_a_raw = self.cr_att_0.finish(p_att_a, out_b)
            att_a = _unpad_rows(att_a_raw, h)
            attention_normalized = norm_a
            observations = {}
        elif pipelined_attn == "mla_wo":
            wo_pad = h_pad if h_pad > h else None
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                )
                mlp_b = _unpad_rows(self.cr_att_0.finish(p_mlp_b, norm_a), h)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b
                )
                normalized = torch.cat((norm_a, norm_b), dim=0)
            else:
                attn_mix = torch.empty_like(pre_mix)
                residual, post, comb, normalized = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
                res_a, res_b = residual[:h], residual[h:]
                post_a, post_b = post[:h], post[h:]
                comb_a, comb_b = comb[:h], comb[h:]
                attn_mix_a, attn_mix_b = attn_mix[:h], attn_mix[h:]
            attention_normalized = normalized
            pending_engram = None
            if engram_overlap is not None:
                prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                if prepare_engram is not None:
                    engram_state["engram"] = prepare_engram
                    engram_state["partial"] = (
                        prepare_engram.lookup_local(normalized, metadata)
                        if use_gather
                        else prepare_engram.project(normalized, metadata).view(-1, 5120)
                    )
                begin, end = bounds
                slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(engram_state["partial"], begin, end)
                    if slice_fn is not None
                    else engram_state["partial"][begin:end]
                )
                pending_engram = _start_concurrent(
                    cr_engram, eng_src, dependencies=(normalized,), copy_input=False, anchors=(normalized,)
                )
            prefix_state = self.attention.run_prefix(normalized, metadata, selection, indices=indices, window_cache=window_cache)
            _, wc, kv_records, selection, _, _ = prefix_state
            out_a = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=0, pad_rows=wo_pad)
            att0_deps = ()
            if pending_engram is not None:
                engram_chunk = cr_engram.finish(pending_engram, out_a)
                engram_state["chunks"].append(engram_chunk)
                att0_deps = (engram_chunk,)
            att0_anchors = (prefix_state[0],) if isinstance(prefix_state[0], torch.Tensor) else ()
            p_att_a = _start_concurrent(
                self.cr_att_0,
                _pad_rows(out_a, h_pad),
                dependencies=att0_deps,
                copy_input=False,
                anchors=att0_anchors,
            )
            out_b = self.attention.run_mla_wo_half(prefix_state, metadata, indices=indices, half_idx=1, pad_rows=wo_pad)
            records = (wc, kv_records)
            if self.attention.mode == "prefill":
                self.attention.commit(metadata.lengths, records, metadata)
            att_a_raw = self.cr_att_0.finish(p_att_a, out_b)
            att_a = _unpad_rows(att_a_raw, h)
            observations = {}
        else:
            pending_attn_hc = None
            prequant_qkv_bases = None
            if pipelined_attn_hc:
                mlp_a, prev_res_a, prev_post_a, prev_comb_a, p_mlp_b, prev_res_b, prev_post_b, prev_comb_b = incoming
                pre_mix_a, pre_mix_b = pre_mix
                attn_mix_a = torch.empty_like(pre_mix_a)
                res_a, post_a, comb_a, norm_a = self.attention_hc(
                    mlp_a, prev_res_a, prev_post_a, prev_comb_a, pre_mix=pre_mix_a, pre_out=attn_mix_a
                )
                mlp_b = _unpad_rows(self.cr_att_1.finish(p_mlp_b, norm_a), h)
                attn_mix_b = torch.empty_like(pre_mix_b)
                res_b, post_b, comb_b, norm_b = self.attention_hc(
                    mlp_b, prev_res_b, prev_post_b, prev_comb_b, pre_mix=pre_mix_b, pre_out=attn_mix_b
                )
                normalized = torch.cat((norm_a, norm_b), dim=0)
                residual = post = comb = attn_mix = None
            elif boundary is None:
                if getattr(self, "split_mhc", False):
                    if len(incoming) == 3 and getattr(self, "mega_post_norm_fused", False):
                        residual, normalized, prequant_qkv_bases = incoming
                        attn_pq_0 = attn_pq_1 = None
                    elif len(incoming) == 5 and getattr(self, "attn_fused_mhc", None) is not None:
                        prev_routed, prev_shared, prev_res, prev_post, prev_comb = incoming
                        residual, normalized, attn_pq_0, attn_pq_1 = self.attn_fused_mhc(
                            prev_routed, prev_res, prev_post, prev_comb, pre_mix=pre_mix, input_addend=prev_shared
                        )
                    elif (
                        len(incoming) == 4
                        and getattr(self, "attn_fused_mhc_deferred_mega", False)
                        and getattr(self, "attn_fused_mhc", None) is not None
                    ):
                        prev_mlp, prev_res, prev_post, prev_comb = incoming
                        residual, normalized, attn_pq_0, attn_pq_1 = self.attn_fused_mhc(
                            prev_mlp, prev_res, prev_post, prev_comb, pre_mix=pre_mix
                        )
                    else:
                        residual, normalized, attn_pq_0, attn_pq_1 = self.attention_hc.post_y_norm(
                            *incoming, pre_mix=pre_mix, **({} if mma_pads is None else {"mma_pads": mma_pads})
                        )
                    post = comb = attn_mix = None
                    if getattr(self, "ffn_fused_mhc", None) is not None or getattr(
                        self, "cute_megakernel_full_layer", False
                    ):
                        if isinstance(attn_pq_0, tuple):
                            sinkhorn_anchors = tuple(t for t in attn_pq_0 if isinstance(t, torch.Tensor))
                        elif attn_pq_0 is not None and attn_pq_1 is not None:
                            sinkhorn_anchors = (attn_pq_0, attn_pq_1)
                        elif prequant_qkv_bases is not None:
                            sinkhorn_anchors = tuple(t for t in prequant_qkv_bases if isinstance(t, torch.Tensor))
                        else:
                            sinkhorn_anchors = ()
                        pending_attn_hc = self.attention_hc.start_sinkhorn(
                            residual, normalized, anchors=sinkhorn_anchors
                        )
                    if isinstance(attn_pq_0, tuple):
                        prequant_qkv_bases = attn_pq_0
                    elif attn_pq_0 is not None and attn_pq_1 is not None:
                        hidden = normalized.shape[1]
                        qkv_srows = attn_pq_1.view(1, normalized.shape[0], hidden // 32)
                        qkv_smma = pack_mxfp8_scale_mma(attn_pq_1, hidden)
                        prequant_qkv_bases = (attn_pq_0.view(torch.float8_e4m3fn), qkv_srows, qkv_smma)
                else:
                    attn_mix = torch.empty_like(pre_mix)
                    residual, post, comb, normalized = self.attention_hc(*incoming, pre_mix=pre_mix, pre_out=attn_mix)
            else:
                (residual, post, comb, normalized), attn_mix = boundary
            if residual_handoff is not None:
                residual_handoff.append(residual)
            attention_normalized = normalized
            if defer_after_attn_reduce:
                _launch_engram_side(normalized)
            pending_engram = None
            if engram_overlap is not None:
                prepare_engram, cr_engram, bounds, engram_state, use_gather = engram_overlap
                if prepare_engram is not None:
                    engram_state["engram"] = prepare_engram
                    engram_state["partial"] = (
                        prepare_engram.lookup_local(normalized, metadata)
                        if use_gather
                        else prepare_engram.project(normalized, metadata).view(-1, 5120)
                    )
                begin, end = bounds
                slice_fn = getattr(engram_state.get("engram"), "slice_exchange_chunk", None)
                eng_src = (
                    slice_fn(engram_state["partial"], begin, end)
                    if slice_fn is not None
                    else engram_state["partial"][begin:end]
                )
                pending_engram = _start_concurrent(
                    cr_engram, eng_src, dependencies=(normalized,), copy_input=False, anchors=(normalized,)
                )
            full_wo_pad = None
            if not pipelined_ffn and not getattr(self, "cute_megakernel_full_layer", False):
                _tokens = getattr(self, "tokens", normalized.shape[0])
                _full_pad = getattr(self, "full_pad_tokens", _tokens)
                if _full_pad > _tokens:
                    full_wo_pad = _full_pad
            if hasattr(self.attention, "_run"):
                after_q_b = _launch_engram_side if defer_engram_side else None
                attended, records, selection, observations = self.attention._run(
                    normalized,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=window_cache,
                    **({} if mma_pads is None else {"mma_pads": mma_pads}),
                    **({} if full_wo_pad is None else {"pad_rows": full_wo_pad}),
                    **({} if prequant_qkv_bases is None else {"qkv_encoded_bases": prequant_qkv_bases}),
                    **({} if after_q_b is None else {"after_q_b": after_q_b}),
                )
                if defer_engram_side and side is None:
                    _launch_engram_side(attended)
            else:
                attended, records, selection = self.attention(
                    normalized,
                    metadata,
                    selection,
                    indices=indices,
                    window_cache=window_cache,
                    **({} if prequant_qkv_bases is None else {"qkv_encoded_bases": prequant_qkv_bases}),
                )
                observations = {}
            att_reduce_deps = ()
            if pending_engram is not None:
                engram_chunk = cr_engram.finish(pending_engram, attended)
                engram_state["chunks"].append(engram_chunk)
                att_reduce_deps = (engram_chunk,)
        if side is not None and not (
            self.engram_side_post_megakernel is not None
            and self.cute_megakernel is not None
            and self.cute_megakernel_full_layer
        ):
            if self.engram_side is not None:
                engram_handoff.append(self.engram_side.finish_side(side, attended))
            elif self.engram_side_post_megakernel is not None:
                partial = self.engram_side_post_megakernel.finish_stage1(side, attended)
                engram_handoff.append(self.engram_side_post_megakernel.reduce_partial(partial))
            elif self.engram_side_stage1 is not None:
                engram_stage1_handoff.append(self.engram_side_stage1.finish_stage1(side, attended))
            else:
                engram_handoff.append(self.engram_side_stage2.finish_stage2(side, attended))

        # Native b12x CuTe DSL full-layer persistent megakernel (invRoPE + wo_a/wo_b + Push-v2 AR + mHC + MoE + Shared).
        if getattr(self, "cute_megakernel", None) is not None and getattr(self, "cute_megakernel_full_layer", False):
            if steering is not None:
                raise ValueError(
                    "full-layer persistent megakernel fuses attention and routed+shared FFN and does not support "
                    "external steering"
                )
            if self.has_image_mask and image_mask is None:
                image_mask = metadata.token_ids >= 129280
            if pending_attn_hc is not None:
                post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attended)
            angle_key = (bool(getattr(self.attention, "use_compressed_rope", self.attention.ratio)), 0)
            layer_angles = indices.angles.get(angle_key) if indices.angles else None
            valid_tokens = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
            next_hc = getattr(self, "mega_post_norm_hc", None)
            if next_hc is not None:
                dense_layout = next_hc.dense_encoded_layout if getattr(next_hc, "emit_mxfp8_dense", False) else None
                pn_out_kw: dict[str, object] = {}
                if mega_post_norm_out is not None:
                    out_res, out_norm, out_qkv, out_mix = mega_post_norm_out
                    pn_out_kw = dict(
                        out_residual=out_res,
                        out_normalized=out_norm,
                        out_qkv_bases=out_qkv,
                        out_pre_mix=out_mix,
                    )
                incoming, next_mix = self.cute_megakernel.run_post_norm(
                    attended,
                    residual,
                    post,
                    comb,
                    attn_mix,
                    getattr(indices, "position", None),
                    next_hc.weights.norm,
                    angles=layer_angles,
                    image_mask=image_mask,
                    num_valid_tokens=valid_tokens,
                    dense_encoded_layout=dense_layout,
                    mma_pads=mma_pads,
                    norm_eps=next_hc.norm_eps,
                    min_amax=float(getattr(next_hc, "mxfp8_min_amax", 0.0)) if dense_layout is not None else 0.0,
                    token_scale=token_scale if steering is not None else None,
                    **pn_out_kw,
                )
            else:
                output, (residual, post, comb), next_mix = self.cute_megakernel.run_full_layer(
                    attended,
                    residual,
                    post,
                    comb,
                    attn_mix,
                    getattr(indices, "position", None),
                    angles=layer_angles,
                    image_mask=image_mask,
                    num_valid_tokens=valid_tokens,
                    out=mega_out,
                    token_scale=token_scale if steering is not None else None,
                )
                incoming = (
                    (self.post(output, residual, post, comb),) if self.post is not None else (output, residual, post, comb)
                )
            if side is not None and self.engram_side_post_megakernel is not None:
                partial = self.engram_side_post_megakernel.finish_stage1(side, incoming[0])
                engram_handoff.append(self.engram_side_post_megakernel.reduce_partial(partial))
            observations = {"attention." + key: value for key, value in observations.items()}
            observations.update({"attention_hc.normalized": attention_normalized, "output": incoming[0]})
            return incoming, next_mix, records, selection, observations

        if self.has_image_mask:
            if image_mask is None:
                image_mask = metadata.token_ids >= 129280
        else:
            image_mask = None
        if pipelined_ffn:
            if self.pipelined_attn is None:
                if not self.pipelined_attn_hc:
                    res_a, res_b = residual[:h], residual[h:]
                    post_a, post_b = post[:h], post[h:]
                    comb_a, comb_b = comb[:h], comb[h:]
                    attn_mix_a, attn_mix_b = attn_mix[:h], attn_mix[h:]
                att_a_raw = (
                    self.att_reduce_0(_pad_rows(attended[:h], h_pad), dependencies=att_reduce_deps)
                    if att_reduce_deps
                    else self.att_reduce_0(_pad_rows(attended[:h], h_pad))
                )
                att_a = _unpad_rows(att_a_raw, h)
                out_b = attended[h:]
            p_att_b = _start_concurrent(
                self.cr_att_1,
                _pad_rows(out_b, h_pad),
                dependencies=(att_a_raw,),
                copy_input=self.pipelined_attn is None,
                anchors=(att_a,),
            )
            if has_attn:
                att_a = steer_attention(att_a, steering, token_scale[:h])
            next_mix_a = torch.empty_like(attn_mix_a)
            res_a, post_a, comb_a, norm_a = self.ffn_hc(att_a, res_a, post_a, comb_a, pre_mix=attn_mix_a, pre_out=next_mix_a)
            valid = metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None
            mask_a = None if image_mask is None else image_mask[:h]
            logits_a = self.router_projection(norm_a)
            route_a_kwargs = {"image_mask": mask_a}
            if valid is not None:
                route_a_kwargs["num_valid_tokens"] = valid.clamp(0, h).to(torch.int32)
            route_a = self.router(logits_a, **route_a_kwargs)
            if getattr(self, "hot_map", None) is not None:
                safe_a = route_a.ids.clamp_min(0)
                mapped_a = torch.index_select(self.hot_map, 0, safe_a.reshape(-1)).view(route_a.ids.shape)
                ids_a = torch.where(route_a.ids >= 0, mapped_a, route_a.ids)
            else:
                ids_a = route_a.ids
            expert_kwargs_a = {"has_draft_ctx": True} if (has_draft_ctx and getattr(self.experts, "accepts_draft_ctx", False)) else {}
            routed_a = self.experts(
                norm_a,
                ids_a,
                route_a.weights,
                router_logits=logits_a,
                selected_logits=route_a.selected_logits,
                image_mask=mask_a,
                **expert_kwargs_a,
            )
            if not has_shared and h_pad == h and getattr(self.shared, "supports_residual", False):
                partial_a = self.shared(norm_a, residual=routed_a)
            else:
                shared_a = self.shared(norm_a)
                if has_shared:
                    shared_a = steer_shared_expert(shared_a, steering, token_scale[:h])
                partial_a = _add_and_pad_rows(routed_a, shared_a, h_pad)
            att_b_raw = self.cr_att_1.finish(p_att_b, partial_a)
            att_b = _unpad_rows(att_b_raw, h)
            p_mlp_a = _start_concurrent(
                self.cr_mlp_0, partial_a, dependencies=(att_b_raw,), copy_input=False, anchors=(att_b,)
            )
            if has_attn:
                att_b = steer_attention(att_b, steering, token_scale[h:])
            next_mix_b = torch.empty_like(attn_mix_b)
            res_b, post_b, comb_b, norm_b = self.ffn_hc(att_b, res_b, post_b, comb_b, pre_mix=attn_mix_b, pre_out=next_mix_b)
            mask_b = None if image_mask is None else image_mask[h:]
            logits_b = self.router_projection(norm_b)
            route_b_kwargs = {"image_mask": mask_b}
            if valid is not None:
                route_b_kwargs["num_valid_tokens"] = (valid - h).clamp(0, h).to(torch.int32)
            route_b = self.router(logits_b, **route_b_kwargs)
            if getattr(self, "hot_map", None) is not None:
                safe_b = route_b.ids.clamp_min(0)
                mapped_b = torch.index_select(self.hot_map, 0, safe_b.reshape(-1)).view(route_b.ids.shape)
                ids_b = torch.where(route_b.ids >= 0, mapped_b, route_b.ids)
            else:
                ids_b = route_b.ids
            routed_b = self.experts(
                norm_b,
                ids_b,
                route_b.weights,
                router_logits=logits_b,
                selected_logits=route_b.selected_logits,
                image_mask=mask_b,
                **expert_kwargs_a,
            )
            if not has_shared and h_pad == h and getattr(self.shared, "supports_residual", False):
                partial_b = self.shared(norm_b, residual=routed_b)
            else:
                shared_b = self.shared(norm_b)
                if has_shared:
                    shared_b = steer_shared_expert(shared_b, steering, token_scale[h:])
                partial_b = _add_and_pad_rows(routed_b, shared_b, h_pad)
            mlp_a_raw = self.cr_mlp_0.finish(p_mlp_a, partial_b)
            mlp_a = _unpad_rows(mlp_a_raw, h)
            mlp1_anchors = (mlp_a,) if (self.defer_mlp_b or self.post is not None) else (res_a,)
            p_mlp_b = _start_concurrent(
                self.cr_mlp_1, partial_b, dependencies=(mlp_a_raw,), copy_input=False, anchors=mlp1_anchors
            )
            if self.defer_mlp_b:
                if has_fold:
                    raise ValueError("fold-steered pipelined layer requires defer_mlp_b=False")
                incoming = (mlp_a, res_a, post_a, comb_a, p_mlp_b, res_b, post_b, comb_b)
                next_mix = (next_mix_a, next_mix_b)
            elif self.post is not None:
                out_a = self.post(mlp_a, res_a, post_a, comb_a)
                if has_fold:
                    out_a = steer_hc_fold(out_a, steering, token_scale[:h])
                finish_dep = out_a
                if engram_project is not None:
                    consumer_engram, engram_state = engram_project
                    projected = consumer_engram.project_gathered(engram_state["chunks"])
                    engram_state["projected"] = projected
                    finish_dep = projected
                next_mix = torch.cat((next_mix_a, next_mix_b), dim=0)
                mlp_b = _unpad_rows(self.cr_mlp_1.finish(p_mlp_b, finish_dep), h)
                out_b = self.post(mlp_b, res_b, post_b, comb_b)
                if has_fold:
                    out_b = steer_hc_fold(out_b, steering, token_scale[h:])
                incoming = (torch.cat((out_a, out_b), dim=0),)
            else:
                if has_fold:
                    raise ValueError("fold-steered pipelined layer requires materialized post fold (defer_post=False)")
                res_full = torch.cat((res_a, res_b), dim=0)
                post_full = torch.cat((post_a, post_b), dim=0)
                comb_full = torch.cat((comb_a, comb_b), dim=0)
                next_mix = torch.cat((next_mix_a, next_mix_b), dim=0)
                mlp_b = _unpad_rows(self.cr_mlp_1.finish(p_mlp_b, res_full), h)
                mlp_full = torch.cat((mlp_a, mlp_b), dim=0)
                incoming = (mlp_full, res_full, post_full, comb_full)
            observations = {"attention." + key: value for key, value in observations.items()}
            observations.update(
                {
                    "attention_hc.normalized": attention_normalized,
                    "router.ids": torch.cat((route_a.ids, route_b.ids), dim=0),
                    "output": incoming[0],
                }
            )
            return incoming, next_mix, records, selection, observations

        split_mhc = getattr(self, "split_mhc", False)
        tokens = getattr(self, "tokens", attended.shape[0])
        full_pad = getattr(self, "full_pad_tokens", tokens)
        ar_live_kw = {"live_rows": metadata.live_counts[:1]} if getattr(self, "dynamic_live_rows", False) else {}
        prequant_v = prequant_s = None
        pending_ffn_hc = None
        if split_mhc and getattr(self, "ffn_fused_mhc", None) is not None:
            if pending_attn_hc is None:
                pending_attn_hc = self.attention_hc.start_sinkhorn(residual, attended)
            if has_attn:
                attended = steer_attention(attended, steering, token_scale)
            post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attended)
            residual, normalized, prequant_v, prequant_s = self.ffn_fused_mhc(
                attended, residual, post, comb, pre_mix=attn_mix, dependencies=att_reduce_deps
            )
            pending_ffn_hc = (
                self.ffn_hc.start_sinkhorn(residual, normalized) if getattr(self, "defer_mlp_reduce", False) else None
            )
            next_mix = None
        else:
            if split_mhc:
                pending_attn_hc = self.attention_hc.start_sinkhorn(residual, attended)
                att_reduce_deps = (*att_reduce_deps, pending_attn_hc.pre_out)
            att_src = _pad_rows(attended, full_pad)
            attention_output = (
                self.attention_reduce(att_src, dependencies=att_reduce_deps, **ar_live_kw)
                if att_reduce_deps
                else self.attention_reduce(att_src, **ar_live_kw)
            )
            attention_output = _unpad_rows(attention_output, tokens)
            if split_mhc:
                post, comb, attn_mix = self.attention_hc.finish_sinkhorn(pending_attn_hc, attention_output)
            if has_attn:
                attention_output = steer_attention(attention_output, steering, token_scale)
            if split_mhc:
                residual, normalized, prequant_v, prequant_s = self.ffn_hc.post_y_norm(
                    attention_output, residual, post, comb, pre_mix=attn_mix
                )
                next_mix = None
            else:
                next_mix = torch.empty_like(attn_mix)
                residual, post, comb, normalized = self.ffn_hc(
                    attention_output, residual, post, comb, pre_mix=attn_mix, pre_out=next_mix
                )

        # Native b12x CuTe DSL FFN-only persistent megakernel (M=1..96, TP=3/TP=4, dense+CSF).
        if getattr(self, "cute_megakernel", None) is not None and not getattr(self, "cute_megakernel_full_layer", False):
            if steering is not None:
                raise ValueError(
                    "FFN-only persistent megakernel returns combined routed+shared output and does not support "
                    "external shared-expert steering"
                )
            mlp_deps = ()
            if split_mhc and pending_ffn_hc is None:
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, normalized)
                mlp_deps = (pending_ffn_hc.pre_out,)
            partial = self.cute_megakernel(
                normalized,
                image_mask=image_mask,
                num_valid_tokens=metadata.live_counts[:1] if getattr(self, "has_valid_tokens", False) else None,
                positions=getattr(indices, "position", None),
            )
            if getattr(self, "defer_mlp_reduce", False) and pending_ffn_hc is not None:
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, partial)
                incoming = (partial, residual, post, comb)
            else:
                mlp_src = _pad_rows(partial, full_pad)
                output = _unpad_rows(
                    self.mlp_reduce(mlp_src, dependencies=mlp_deps, **ar_live_kw)
                    if mlp_deps
                    else self.mlp_reduce(mlp_src, **ar_live_kw),
                    tokens,
                )
                if split_mhc and pending_ffn_hc is not None:
                    post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
                incoming = (
                    (self.post(output, residual, post, comb),) if self.post is not None else (output, residual, post, comb)
                )
            observations = {"attention." + key: value for key, value in observations.items()}
            observations.update({"attention_hc.normalized": attention_normalized, "output": incoming[0]})
            return incoming, next_mix, records, selection, observations

        p_packed_blk0 = None
        if packed_engram_blk0_prefetch is not None:
            p_eng_b0, p_eng_handoff = packed_engram_blk0_prefetch
            p_packed_blk0 = p_eng_b0.start_proj_block_prefetch(
                0,
                dependencies=(normalized,),
                dma_only=bool(getattr(p_eng_b0, "has_stream_dual_k6144_seg", False)),
            )
        router_logits = self.router_projection(normalized)
        pending = (
            None
            if self.concurrent_shared is None
            else self.concurrent_shared.start(normalized, anchors=(router_logits,))
        )
        router_kwargs = {"image_mask": image_mask}
        if getattr(self, "has_valid_tokens", False):
            router_kwargs["num_valid_tokens"] = metadata.live_counts[:1]
        route = self.router(router_logits, **router_kwargs)
        ids = route.ids
        if getattr(self, "hot_map", None) is not None:
            safe = ids.clamp_min(0)
            mapped = torch.index_select(self.hot_map, 0, safe.reshape(-1)).view(ids.shape)
            ids = torch.where(ids >= 0, mapped, ids)
        prequant_kw = {"prequant_a_values": prequant_v, "prequant_a_scales": prequant_s} if prequant_v is not None else {}
        if has_draft_ctx and getattr(self.experts, "accepts_draft_ctx", False):
            prequant_kw["has_draft_ctx"] = True
        routed = self.experts(
            normalized,
            ids,
            route.weights,
            router_logits=router_logits,
            selected_logits=route.selected_logits,
            image_mask=image_mask,
            **prequant_kw,
        )
        packed_blk0_dep = None
        if p_packed_blk0 is not None:
            joined_blk0 = p_eng_b0.finish_proj_block_prefetch(p_packed_blk0, routed)
            p_eng_handoff.append(joined_blk0)
            packed_blk0_dep = p_eng_b0.proj_block_dep(joined_blk0)
        if pending_ffn_hc is not None:
            if has_fold:
                raise ValueError("fold-steered decoder layer requires materialized post fold (defer_mlp_reduce=False)")
            shared = self.shared(normalized) if self.concurrent_shared is None else self.concurrent_shared.finish(pending, routed)
            if has_shared:
                shared = steer_shared_expert(shared, steering, token_scale)
            post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, shared)
            incoming = (routed, shared, residual, post, comb)
            observations = {"attention." + key: value for key, value in observations.items()}
            observations.update({"attention_hc.normalized": attention_normalized, "router.ids": route.ids, "output": incoming[0]})
            return incoming, next_mix, records, selection, observations
        fuse_shared_residual = (
            self.concurrent_shared is None
            and not has_shared
            and not getattr(self.mlp_reduce, "fused_addend", False)
            and full_pad == tokens
            and getattr(self.shared, "supports_residual", False)
        )
        if fuse_shared_residual:
            summed = self.shared(normalized, residual=routed)
            if split_mhc:
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, summed)
                fused_deps = (
                    (packed_blk0_dep, pending_ffn_hc.pre_out)
                    if packed_blk0_dep is not None
                    else (pending_ffn_hc.pre_out,)
                )
                output = self.mlp_reduce(summed, dependencies=fused_deps, **ar_live_kw)
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
            else:
                output = (
                    self.mlp_reduce(summed, dependencies=(packed_blk0_dep,), **ar_live_kw)
                    if packed_blk0_dep is not None
                    else self.mlp_reduce(summed, **ar_live_kw)
                )
        else:
            shared = self.shared(normalized) if self.concurrent_shared is None else self.concurrent_shared.finish(pending, routed)
            if has_shared:
                shared = steer_shared_expert(shared, steering, token_scale)
            mlp_deps = (packed_blk0_dep,) if packed_blk0_dep is not None else ()
            if split_mhc:
                pending_ffn_hc = self.ffn_hc.start_sinkhorn(residual, shared, routed)
                mlp_deps = (*mlp_deps, pending_ffn_hc.pre_out)
            if getattr(self.mlp_reduce, "fused_addend", False):
                output = (
                    self.mlp_reduce(routed, addend=shared, dependencies=mlp_deps, **ar_live_kw)
                    if mlp_deps
                    else self.mlp_reduce(routed, addend=shared, **ar_live_kw)
                )
            else:
                if full_pad > tokens:
                    mlp_src = _add_and_pad_rows(routed, shared, full_pad)
                else:
                    mlp_src = _pad_rows(routed + shared, full_pad)
                output = _unpad_rows(
                    self.mlp_reduce(mlp_src, dependencies=mlp_deps, **ar_live_kw)
                    if mlp_deps
                    else self.mlp_reduce(mlp_src, **ar_live_kw),
                    tokens,
                )
            if split_mhc:
                post, comb, next_mix = self.ffn_hc.finish_sinkhorn(pending_ffn_hc, output)
        if self.post is not None:
            folded = self.post(output, residual, post, comb)
            if has_fold:
                folded = steer_hc_fold(folded, steering, token_scale)
            incoming = (folded,)
        else:
            if has_fold:
                raise ValueError("fold-steered decoder layer requires materialized post fold (defer_post=False)")
            incoming = (output, residual, post, comb)
        observations = {"attention." + key: value for key, value in observations.items()}
        observations.update({"attention_hc.normalized": attention_normalized, "router.ids": route.ids, "output": incoming[0]})
        return incoming, next_mix, records, selection, observations


# ---------------------------------------------------------------------------
# MMA pad helpers, decode Engram side-stream wiring & host embed staging
# ---------------------------------------------------------------------------


def mma_pad_layouts(attentions):
    layouts = []
    for attention in attentions:
        for layout in attention.padded_mma_layouts():
            if layout not in layouts:
                layouts.append(layout)
    return tuple(layouts)


def allocate_mma_pads(layouts, device):
    if not layouts:
        return None
    return tuple(torch.zeros(shape, dtype=dtype, device=device) for shape, dtype in layouts)


def persistent_mma_pads(layouts, device):
    if not layouts:
        return None
    from ignition.preparation.persistent import persistent_zeros

    return tuple(persistent_zeros(shape, dtype, device) for shape, dtype in layouts)


def _engram_side_slot_free(layer) -> bool:
    return (
        layer.boundary is None
        and layer.engram is None
        and layer.engram_side is None
        and getattr(layer, "engram_side_post_megakernel", None) is None
        and getattr(layer, "engram_side_stage1", None) is None
        and getattr(layer, "engram_side_stage2", None) is None
    )


def _layer_is_dsa_full(layer) -> bool:
    attn = getattr(layer, "attention", None)
    return attn is not None and getattr(attn, "global_kv", None) is not None and bool(getattr(attn, "selectors", ()))


def configure_engram_side(
    layers,
    engram_side_layers,
    mode,
    *,
    split: bool = False,
    dsa_overlap: bool = False,
    tokens: int | None = None,
    stage1_layer: int | None = None,
    stage2_layer: int | None = None,
    l0_post_megakernel: bool = False,
):
    if mode not in ("decode", "verify") or not engram_side_layers:
        return
    if tokens is None:
        for layer in layers:
            layer_tokens = getattr(layer, "tokens", None)
            if isinstance(layer_tokens, int) and layer_tokens > 0:
                tokens = layer_tokens
                break
    decode_dsa_overlap = bool(dsa_overlap and (tokens is None or int(tokens) <= 96))
    for index in sorted(engram_side_layers):
        engram = layers[index].engram if index < len(layers) else None
        if engram is None or index == 0:
            continue
        if split and index >= 2:
            s1_idx, s2_idx = index - 2, index - 1
            if decode_dsa_overlap and index >= 4:
                if stage1_layer is not None or stage2_layer is not None:
                    cand_s1 = 2 if stage1_layer is None else int(stage1_layer)
                    cand_s2 = (index - 1 if cand_s1 >= 8 else 8) if stage2_layer is None else int(stage2_layer)
                    if cand_s1 < 0 or cand_s1 >= cand_s2:
                        raise ValueError(
                            f"engram2 stage layers ({cand_s1}, {cand_s2}) must satisfy 0 <= stage1 < stage2"
                        )
                    if cand_s2 < index:
                        s1_idx, s2_idx = cand_s1, cand_s2
                    else:
                        dsa_candidates = [
                            t for t in range(1, index) if _layer_is_dsa_full(layers[t]) and _engram_side_slot_free(layers[t])
                        ]
                        if len(dsa_candidates) >= 2:
                            s1_idx, s2_idx = dsa_candidates[-2], dsa_candidates[-1]
                else:
                    dsa_candidates = [
                        t for t in range(1, index) if _layer_is_dsa_full(layers[t]) and _engram_side_slot_free(layers[t])
                    ]
                    if len(dsa_candidates) >= 2:
                        s1_idx, s2_idx = dsa_candidates[-2], dsa_candidates[-1]
            stage1_layer_obj, stage2_layer_obj = layers[s1_idx], layers[s2_idx]
            if not (_engram_side_slot_free(stage1_layer_obj) and _engram_side_slot_free(stage2_layer_obj)):
                continue
            engram.enable_side(split=True)
            stage1_layer_obj.engram_side_stage1 = engram
            stage1_layer_obj.engram_side_stage1_consumer = index
            stage2_layer_obj.engram_side_stage2 = engram
            stage2_layer_obj.engram_side_stage2_consumer = index
            continue
        previous = layers[index - 1]
        if not _engram_side_slot_free(previous):
            continue
        wait_handle = getattr(getattr(getattr(engram, "lookup", None), "wait", None), "handle", 0)
        if (
            index == 1
            and l0_post_megakernel
            and getattr(previous, "cute_megakernel_full_layer", False)
            and getattr(previous, "cute_megakernel", None) is not None
            and not getattr(engram, "use_all_gather", False)
            and not wait_handle
        ):
            previous.engram_side_post_megakernel = engram.enable_side(stage1_only=True)
            previous.engram_side_post_megakernel_consumer = index
        else:
            previous.engram_side = engram.enable_side()
            previous.engram_side_consumer = index


# ---------------------------------------------------------------------------
# PreparedDecoder
# ---------------------------------------------------------------------------


class PreparedDecoder:
    host_rows = None
    packing = None
    glue_pass2 = concatenated_feedback = False
    mma_pad_layouts = ()
    _mma_pads = None
    commits_hidden = True
    returns_context_angles = True
    _compact_logits_requested = False
    compact_logits = False

    def __init__(
        self,
        weights,
        tables,
        scratch,
        metadata,
        pool,
        *,
        mode,
        runtime,
        vocabulary_runtime,
        coordinator,
        session,
        name,
        workspace,
        vision=None,
        mla_compute_mode="auto",
        scoring=None,
        vocabulary_parallel=False,
        examples=None,
        suffix_runtime=None,
        kv_runtime=None,
        encoder_only=False,
        row_shard_prefill=False,
        row_shard_attention=False,
        lookahead_inputs=None,
        compact_logits=False,
        engram_gather_runtime=None,
        push_v2_peer_ptrs=None,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        if scratch.local_logits.dtype != torch.float32 or scratch.logits.dtype != torch.float32:
            raise ValueError("DeepSeek target vocabulary logits require FP32 storage")
        attn_scratch = getattr(scratch, "attention", None)
        encoder_tokens = (
            attn_scratch.output.shape[0]
            if attn_scratch is not None
            else int(metadata.positions.numel())
        )
        world = getattr(getattr(weights, "shard", None), "world_size", 1)
        self.policy = _default_policy(
            policy,
            world_size=world,
            tokens=encoder_tokens,
            row_shard_prefill=bool(row_shard_prefill),
            row_shard_attention=bool(row_shard_attention),
        )
        mem_pol = self.policy.memory
        prefill_pol = self.policy.prefill
        decode_pol = self.policy.decode

        self.glue_pass2 = bool(decode_pol.glue_pass2 and mode in ("decode", "verify"))
        self.weights, self.scratch, self.metadata, self.pool = weights, scratch, metadata, pool
        self.mode = mode
        self.encoder_only = bool(encoder_only)
        self._compact_logits_requested = bool(compact_logits)
        self.compact_logits = False
        self._offload_runtime = None
        if any(
            getattr(getattr(getattr(layer, "experts", None), "experts", None), "_is_offloaded_layer_scales", False)
            for layer in weights.layers
        ):
            from hyperflare_recipes.components.tiered_moe_offload import TieredMoeRuntime

            self._offload_runtime = TieredMoeRuntime.from_weights(weights)
        self.vision = vision if mode == "prefill" and metadata.starts.numel() == 1 else None
        self.table_requests = PreparedTableRequests(
            tables,
            metadata,
            pool,
            session=session,
            name=name + ".table_requests",
            lookahead_inputs=lookahead_inputs if mode == "prefill" else None,
        )
        self._defer_l15_l0 = bool(
            getattr(self.table_requests, "supports_split_publish", False)
            and (
                (prefill_pol.overlap_l1_engram_w4a8 and mode == "prefill")
                or (
                    decode_pol.engram2_dsa_overlap
                    and mode in ("decode", "verify")
                    and metadata.token_ids.numel() <= 96
                )
            )
        )
        self.defer_l15_engram_publish = self._defer_l15_l0
        self.decollide_l0_h2d = bool(prefill_pol.decollide_l0_h2d)
        self.decollide_l0_qb_h2d = bool(prefill_pol.decollide_l0_qb_h2d)
        self.l0_decouple_qb = bool(prefill_pol.l0_decouple_qb)
        self.hoist_decode_l1_engram = bool(decode_pol.hoist_decode_l1_engram)
        decoder_start = weights.config.decoder_start
        if self.encoder_only:
            if mode != "prefill" or decoder_start is None or scoring is not None:
                raise ValueError("encoder-only prefill requires a non-scored prefill with a decoder boundary")
            if any(layer.engram is not None for layer in weights.layers[decoder_start:]) or any(
                source.layer > decoder_start for source in weights.config.sources
            ):
                raise ValueError("encoder-only prefill requires Engram and compressed KV sources before its boundary")
        self.packing = None
        if (
            not self.encoder_only
            and mode == "prefill"
            and metadata.starts.numel() > 1
            and metadata.max_query_tokens > 128
            and decoder_start is not None
            and scoring is None
        ):
            raise ValueError(
                "packed multi-request prefill requires max_query_tokens <= 128 until per-request suffix replay is implemented"
            )
        if (
            not self.encoder_only
            and mode == "prefill"
            and metadata.starts.numel() == 1
            and metadata.positions.numel() > 128
            and decoder_start is not None
            and scoring is None
        ):
            if any(layer.engram is not None for layer in weights.layers[decoder_start:]) or any(
                source.layer > decoder_start for source in weights.config.sources
            ):
                raise ValueError("decoder suffix replay requires Engram and compressed KV sources before its boundary")
            self.packing = PreparedDecoderSuffix(metadata)
        self.output_metadata = metadata if self.packing is None else self.packing.metadata
        self.output_scratch = scratch
        if self.packing is not None:
            key = ("decoder.suffix_scratch", scratch.hidden.shape[0], weights.shard.world_size, scratch.embedding.device)
            self.output_scratch = None if examples is None else examples.get(key)
            if self.output_scratch is None:
                self.output_scratch = Scratch.allocate(128, *key[1:])
                if examples is not None:
                    examples[key] = self.output_scratch
        if suffix_runtime is not None and not _runtime_accepts(suffix_runtime, self.output_scratch.attention.output):
            suffix_runtime = None
        self.dfly2_indices = (
            not self.encoder_only and weights.draft is not None and isinstance(weights.config.draft, DFly2Config)
        )
        if self.dfly2_indices:
            self.aux_layers = ()
            self.index_capture_layers = weights.config.draft.index_capture_layers
            if self.packing is not None and any(layer < decoder_start for layer in self.index_capture_layers):
                raise ValueError("bounded decoder feedback requires DFly2 index capture layers at or after its boundary")
            self.auxiliary_shape = (
                self.output_metadata.token_ids.numel(),
                len(self.index_capture_layers),
                weights.config.draft.index_topk,
            )
            self.auxiliary_dtype = torch.int32
        else:
            self.aux_layers = () if (self.encoder_only or weights.draft is None) else weights.config.draft.target_layers
            self.index_capture_layers = ()
            if self.packing is not None and any(layer <= decoder_start for layer in self.aux_layers):
                raise ValueError("bounded decoder feedback requires draft target layers after its global-KV boundary")
            self.auxiliary_shape = (
                (0, 0) if self.encoder_only else (self.output_metadata.token_ids.numel(), len(self.aux_layers) * 5120)
            )
            self.auxiliary_dtype = torch.bfloat16
        if self.encoder_only:
            self.auxiliary = None
        elif examples is not None:
            self.auxiliary = declaration_tensor(
                examples, "decoder.auxiliary", self.auxiliary_shape, self.auxiliary_dtype, metadata.positions.device
            )
        else:
            self.auxiliary = torch.zeros(self.auxiliary_shape, dtype=self.auxiliary_dtype, device=metadata.positions.device)
        self.concatenated_feedback = (
            not self.dfly2_indices
            and self.glue_pass2
            and self.packing is None
            and bool(self.aux_layers)
            and all(layer < len(weights.layers) for layer in self.aux_layers)
        )
        self.fused_feedback = (
            self.concatenated_feedback
            and mode == "verify"
            and len(self.aux_layers) == 3
            and world in (2, 3)
            and self.auxiliary_shape[0] < POST_PRE_INPLACE_MIN_TOKENS
            and metadata.positions.is_cuda
            and torch.cuda.get_device_capability(metadata.positions.device) == (12, 0)
        )
        self.safe_tokens = torch.zeros_like(metadata.token_ids) if self.vision is not None else metadata.token_ids
        self.host_rows = (
            HostRowGather(weights.embedding, rows=metadata.token_ids.numel(), max_ctas=mem_pol.host_embed_max_ctas)
            if mem_pol.embed_rows and mode in ("decode", "verify")
            else None
        )
        self._host_rows_task = None
        if self.host_rows is not None and metadata.token_ids.is_cuda and decode_pol.overlap_host_embed:
            from hyperflare_recipes.components import side_streams

            host_rows = self.host_rows

            def _run_host_rows(inputs, outputs):
                ids_in, live_in = inputs
                (out_buf,) = outputs
                host_rows.run_into(ids_in, live_in, out_buf)

            self._host_rows_task = side_streams.register(_run_host_rows, "ds41-host-embed", metadata.token_ids.device)
        self.shard_host_rows = False
        self.embedding = None
        self.rotary = Rotary(weights.config, scratch.embedding.device)
        self.window_commit = None
        if mode == "verify":
            staging = (
                None
                if examples is None
                else declaration_tensor(
                    examples,
                    "verification.window_staging",
                    (len(weights.layers), metadata.state_rows.numel(), (128 + metadata.max_query_tokens) * 528),
                    torch.uint8,
                    metadata.positions.device,
                )
            )
            self.window_commit = PreparedRingCommit(
                pool.reserved_backing,
                [pool.layout.region(f"layer{index}.window").offset for index in range(len(weights.layers))],
                metadata.state_rows,
                metadata.starts,
                token_capacity=metadata.max_query_tokens,
                window_tokens=128,
                record_bytes=528,
                staging=staging,
            )
        ratios = weights.config.text["compress_ratios"][: len(weights.layers)]
        prefix_ratios = ratios if (self.packing is None and not self.encoder_only) else ratios[: decoder_start + 1]
        self.window_metadata = AttentionIndices(
            metadata,
            mode=mode,
            tokens=metadata.positions.numel(),
            page_size=128 if mode == "decode" else 128 + metadata.max_query_tokens,
            width=128,
            ratios=set(prefix_ratios) - {0},
            fuse_decode_prologue=decode_pol.fuse_decode_prologue,
        )
        self.suffix_window_metadata = None
        if self.packing is not None:
            self.suffix_window_metadata = AttentionIndices(
                self.output_metadata,
                mode=mode,
                tokens=self.output_metadata.positions.numel(),
                page_size=128 + self.output_metadata.max_query_tokens,
                width=128,
                replay_start=self.packing.replay_start,
                ratios=set(ratios[decoder_start:]) - {0},
                fuse_decode_prologue=decode_pol.fuse_decode_prologue,
            )

        def _layer_runtime(index):
            if self.packing is not None and index >= decoder_start and suffix_runtime is not None:
                return suffix_runtime
            return runtime

        def _layer_tokens(index):
            if self.packing is not None and index >= decoder_start:
                return self.output_scratch.attention.output.shape[0]
            return scratch.attention.output.shape[0]

        active_layers = weights.layers[:decoder_start] if self.encoder_only else weights.layers
        can_overlap = isinstance(workspace, ScratchArena) and workspace.overlap and mode == "prefill"
        roce_overlap = _is_roce_overlap_runtime(runtime)
        engram_all_full = all(
            layer.engram is None or (isinstance(layer.engram, dict) and "projection_full" in layer.engram)
            for layer in (weights.layers[:decoder_start] if decoder_start is not None else ())
        )
        self.row_shard_dma = (
            bool(row_shard_prefill)
            and mode == "prefill"
            and (self.encoder_only or self.packing is not None)
            and scoring is None
            and can_overlap
            and (_is_dma_runtime(runtime) or roce_overlap)
            and row_shard_surfaces(runtime)
            and world > 1
            and decoder_start is not None
            and encoder_tokens >= 768
            and (not roce_overlap or encoder_tokens >= _min_roce_overlap_tokens(scratch.residual.device))
            and (not roce_overlap or engram_all_full)
            and encoder_tokens % (2 * world) == 0
            and (encoder_tokens // (2 * world)) % 128 == 0
            and PreparedReduceScatter.fits(
                runtime, scratch.attention.output[: encoder_tokens // 2], scratch.attention_output[: encoder_tokens // (2 * world)]
            )
            and PreparedGatherShards.fits(
                runtime,
                scratch.attention_hc.normalized[: encoder_tokens // (2 * world)],
                scratch.attention_hc.normalized[: encoder_tokens // 2],
            )
        )
        layer_pipelined = [
            can_overlap
            and self._offload_runtime is None
            and metadata.starts.numel() == 1
            and (
                _is_dma_runtime(_layer_runtime(i))
                or (self.row_shard_dma and i < decoder_start and _is_roce_overlap_runtime(_layer_runtime(i)))
            )
            and _layer_tokens(i) >= 768
            and _layer_tokens(i) % 2 == 0
            and (
                (not _is_dma_runtime(_layer_runtime(i)))
                or (
                    ((_layer_tokens(i) // 2 + _dma_row_align(_layer_runtime(i), 5120) - 1) // _dma_row_align(_layer_runtime(i), 5120))
                    * _dma_row_align(_layer_runtime(i), 5120)
                    * 5120
                    * 2
                    <= _layer_runtime(i).max_bytes
                )
            )
            for i in range(len(active_layers))
        ]
        roce_shard_tokens = encoder_tokens // world if world > 1 else 0
        self.row_shard_roce = (
            bool(row_shard_prefill)
            and not self.row_shard_dma
            and mode == "prefill"
            and (self.encoder_only or self.packing is not None)
            and scoring is None
            and runtime is not None
            and not _is_dma_runtime(runtime)
            and row_shard_surfaces(runtime)
            and world > 1
            and decoder_start is not None
            and encoder_tokens >= 512
            and encoder_tokens % world == 0
            and roce_shard_tokens % 128 == 0
            and engram_all_full
            and PreparedReduceScatter.fits(runtime, scratch.attention.output, scratch.attention_output[:roce_shard_tokens])
            and PreparedGatherShards.fits(runtime, scratch.attention_hc.normalized[:roce_shard_tokens], scratch.attention_hc.normalized)
            and PreparedChunkedGatherShards.fits(runtime, scratch.residual[:roce_shard_tokens], scratch.residual)
        )
        self.world_size = world
        self.half_tokens = encoder_tokens // 2
        rep_attn = getattr(weights, "replicated_attention", None)
        has_r2_comp = bool(
            self.row_shard_dma
            and any("compressor" in layer.attention and ratios[i] == 2 for i, layer in enumerate(weights.layers[:decoder_start]))
        )
        self.row_shard_roce_attn = False
        roce_attn_scratch = None
        roce_window_target = None
        if self.row_shard_dma:
            base_splits, base_offsets = compute_row_shard_splits(self.half_tokens, world, None)
            base_st = base_splits[0]
            base_mla_wo_kv_fits = True
            if has_r2_comp:
                dev = scratch.residual.device
                mla_wo_kv_in = declaration_tensor(examples, "row_shard.kv_pack_in.2560", (base_st, 2560), torch.bfloat16, dev)
                mla_wo_kv_out = declaration_tensor(
                    examples, "row_shard.kv_pack_out_a.2560", (self.half_tokens, 2560), torch.bfloat16, dev
                )
                base_mla_wo_kv_fits = PreparedGatherShards.fits(runtime, mla_wo_kv_in, mla_wo_kv_out)
            attn_wv = getattr(scratch.attention, "window_values", None)
            self.row_shard_attention = (
                bool(row_shard_attention)
                and rep_attn is not None
                and all(i in rep_attn for i in range(decoder_start))
                and attn_wv is not None
                and PreparedGatherShards.fits(
                    runtime, attn_wv[:base_st], attn_wv[: self.half_tokens]
                )
                and base_mla_wo_kv_fits
            )
            cand_splits, cand_offsets = (
                compute_row_shard_splits(self.half_tokens, world, prefill_pol.row_shard_weights)
                if self.row_shard_attention
                else (base_splits, base_offsets)
            )
            cand_max = max(cand_splits)
            cand_asym = self.row_shard_attention and len(set(cand_splits)) > 1
            wv_chk_in = attn_wv[:base_st] if attn_wv is not None else None
            wv_chk_out = attn_wv[: self.half_tokens] if attn_wv is not None else None
            if cand_asym:
                dev = scratch.residual.device
                p_h = world * cand_max
                rs_chk_in = (
                    scratch.attention.output[:p_h]
                    if p_h <= scratch.attention.output.shape[0]
                    else declaration_tensor(
                        examples, "row_shard.asym_buf_5120_full", (p_h, 5120), scratch.attention.output.dtype, dev
                    )
                )
                rs_chk_out = (
                    scratch.attention_output[:cand_max]
                    if cand_max <= scratch.attention_output.shape[0]
                    else declaration_tensor(
                        examples, "row_shard.asym_buf_5120_shard", (cand_max, 5120), scratch.attention_output.dtype, dev
                    )
                )
                asym_wv_in = declaration_tensor(examples, "row_shard.wv_chk_in.512", (cand_max, 512), torch.bfloat16, dev)
                asym_wv_out = declaration_tensor(examples, "row_shard.wv_chk_out.512", (p_h, 512), torch.bfloat16, dev)
                asym_kv_fits = True
                if has_r2_comp:
                    asym_kv_in = declaration_tensor(
                        examples, "row_shard.kv_pack_in.2560", (cand_max, 2560), torch.bfloat16, dev
                    )
                    asym_kv_out = declaration_tensor(
                        examples, "row_shard.kv_pack_out_a.2560", (p_h, 2560), torch.bfloat16, dev
                    )
                    asym_kv_fits = PreparedGatherShards.fits(runtime, asym_kv_in, asym_kv_out)
                if not (
                    PreparedReduceScatter.fits(runtime, rs_chk_in, rs_chk_out)
                    and PreparedGatherShards.fits(runtime, rs_chk_out, rs_chk_in)
                    and PreparedGatherShards.fits(runtime, asym_wv_in, asym_wv_out)
                    and asym_kv_fits
                ):
                    cand_splits, cand_offsets = base_splits, base_offsets
                    cand_max = base_st
                    cand_asym = False
                else:
                    wv_chk_in, wv_chk_out = asym_wv_in, asym_wv_out
            self.rank_row_splits = cand_splits
            self.rank_row_offsets = cand_offsets
            self.max_shard_tokens = cand_max
            self.is_asym_row_shard = cand_asym
            self.shard_tokens = cand_splits[getattr(weights.shard, "rank", 0)]
        elif self.row_shard_roce:
            self.row_shard_attention = False
            self.rank_row_splits = ()
            self.rank_row_offsets = ()
            self.max_shard_tokens = roce_shard_tokens
            self.is_asym_row_shard = False
            self.shard_tokens = roce_shard_tokens
            wv_chk_in = wv_chk_out = None
            if bool(row_shard_attention):
                dev = scratch.residual.device
                roce_window_local = declaration_tensor(
                    examples, "row_shard_roce.window_local", (roce_shard_tokens, 512), torch.bfloat16, dev
                )
                roce_window_target = declaration_tensor(
                    examples, "row_shard_roce.window_full", (encoder_tokens, 512), torch.bfloat16, dev
                )
                has_rep_attn = rep_attn is not None and all(i in rep_attn for i in range(decoder_start))
                if has_rep_attn and PreparedGatherShards.fits(runtime, roce_window_local, roce_window_target):
                    self.row_shard_roce_attn = True
                    roce_attn_scratch = AttentionScratch.allocate(
                        encoder_tokens, world, dev, shard_rows=roce_shard_tokens, examples=examples
                    )
        else:
            self.row_shard_attention = False
            self.rank_row_splits = ()
            self.rank_row_offsets = ()
            self.max_shard_tokens = 0
            self.is_asym_row_shard = False
            self.shard_tokens = 0
            wv_chk_in = wv_chk_out = None

        if (
            self.host_rows is None
            and self.row_shard_dma
            and mem_pol.embed_rows
            and mem_pol.shard_host_embed
            and weights.embedding.dtype in (torch.bfloat16, torch.float32)
        ):
            self.host_rows = HostRowGather(
                weights.embedding, rows=metadata.token_ids.numel(), max_ctas=mem_pol.host_embed_max_ctas
            )
            self.shard_host_rows = True
        if (
            self.host_rows is None
            and mode == "prefill"
            and mem_pol.embed_rows
            and weights.embedding.dtype in (torch.bfloat16, torch.float32)
        ):
            self.host_rows = HostRowGather(
                weights.embedding, rows=metadata.token_ids.numel(), max_ctas=mem_pol.host_embed_max_ctas
            )
        if self.host_rows is None:
            self.embedding = PreparedEmbedding(
                weights.embedding,
                self.safe_tokens,
                scratch.embedding,
                num_rows=metadata.live_counts[:1],
                session=session,
                name=name + ".embedding",
            ).functional(session=session, dynamic_inputs=True)

        rep_has_full = (
            rep_attn is not None
            and all(
                isinstance(rep_attn.get(i), dict)
                and rep_attn[i].get("q_b_full") is not None
                and rep_attn[i].get("output_full") is not None
                for i in range(decoder_start)
            )
            if self.row_shard_attention
            else False
        )
        rep_sink_only = (
            rep_attn is not None
            and not rep_has_full
            and all(
                isinstance(rep_attn.get(i), dict) and rep_attn[i].get("sink_full") is not None
                for i in range(decoder_start)
            )
            if self.row_shard_attention
            else False
        )
        if self.row_shard_attention and rep_sink_only and not mem_pol.zero_rep_attention:
            raise ValueError("replicated_attention is missing q_b_full/output_full while zero_rep_attention=False")
        self.zero_rep_attention = (
            self.row_shard_attention
            and is_gatherable_ds41_attention(weights.layers[:decoder_start])
            and (rep_sink_only or mem_pol.zero_rep_attention)
        )
        if self.row_shard_attention and rep_sink_only and not self.zero_rep_attention:
            raise ValueError("sink-only replicated_attention requires gatherable MXFP8 sharded encoder attention weights")
        attn_template = (
            full_ds41_attention_template(
                weights.layers[0].attention, weights.config.text, device=scratch.residual.device, examples=examples
            )
            if self.zero_rep_attention
            else None
        )
        kv_is_separate_dma = bool(kv_runtime is not None and _is_dma_runtime(kv_runtime) and kv_runtime is not runtime)
        kv_layer_runtime = (
            kv_runtime
            if (
                self.row_shard_attention
                and kv_runtime is not None
                and getattr(kv_runtime, "world_size", 0) == world
                and (
                    (kv_is_separate_dma and PreparedGatherShards.fits(kv_runtime, wv_chk_in, wv_chk_out))
                    or (
                        not kv_is_separate_dma
                        and not self.is_asym_row_shard
                        and 0 < self.shard_tokens <= getattr(kv_runtime, "max_batch_size", 0)
                        and getattr(kv_runtime, "heads_per_rank", 0) * getattr(kv_runtime, "query_head_dim", 0) == 512
                    )
                )
            )
            else None
        )
        if self.row_shard_dma:
            r = getattr(weights.shard, "rank", 0)
            dev = scratch.residual.device
            s0 = self.rank_row_offsets[r]
            self._rank_row_offset = int(s0)
            self._shard_rank = _ShardRankSlot(r)
            self.shard_rows_a = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_rows_b = persistent_copy(
                torch.arange(self.half_tokens + s0, self.half_tokens + s0 + self.shard_tokens, dtype=torch.int64, device=dev)
            )
            self.shard_offset_a = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            self.shard_offset_b = persistent_copy(torch.tensor([self.half_tokens + s0], dtype=torch.int32, device=dev))
            shared_shard_rows = (self.shard_rows_a, self.shard_rows_b, self.shard_offset_a, self.shard_offset_b)
            self.shard_rows = self.shard_offset = None
        elif self.row_shard_roce:
            r = getattr(weights.shard, "rank", 0)
            dev = scratch.residual.device
            s0 = r * self.shard_tokens
            self._rank_row_offset = int(s0)
            self._shard_rank = None
            self.shard_rows = persistent_copy(torch.arange(s0, s0 + self.shard_tokens, dtype=torch.int64, device=dev))
            self.shard_offset = persistent_copy(torch.tensor([s0], dtype=torch.int32, device=dev))
            shared_shard_rows = (self.shard_rows, self.shard_offset)
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
        else:
            self._rank_row_offset = 0
            self._shard_rank = None
            self.shard_rows_a = self.shard_rows_b = self.shard_offset_a = self.shard_offset_b = None
            self.shard_rows = self.shard_offset = None
            shared_shard_rows = None

        self.layers, carry, prev_defer_mlp_b = [], False, False
        self.engram_overlaps = {}
        self.ffn_engram_overlaps = {}
        self.ffn_proj_weight_overlaps = {}
        self.ffn_engram_blk0_prefetches = {}
        self.packed_engram_blk0_prefetches = {}
        self.engram_consumers = {}
        self.engram_projects = {}
        defer_aux_mhc = bool(
            decode_pol.defer_aux_mhc
            and mode in ("decode", "verify")
            and metadata.token_ids.numel() <= 96
            and self.packing is None
            and not self.row_shard_dma
            and not self.row_shard_roce
        )
        for index, layer in enumerate(active_layers):
            boundary = replay_start = None
            layer_scratch, layer_metadata = scratch, metadata
            layer_runtime = _layer_runtime(index)
            if self.packing is not None and index >= decoder_start:
                layer_scratch, layer_metadata = self.output_scratch, self.output_metadata
                replay_start = self.packing.replay_start
                if index == decoder_start:
                    boundary = PreparedDecoderBoundary(
                        index,
                        layer,
                        scratch,
                        layer_scratch,
                        self.packing,
                        pool,
                        self.rotary,
                        carry=carry,
                        session=session,
                        name=f"{name}.layer{index}",
                        workspace=workspace,
                        window_metadata=self.suffix_window_metadata,
                        source_indices=self.window_metadata,
                        row_shard_dma=self.row_shard_dma,
                        row_shard_roce=self.row_shard_roce,
                        shard=weights.shard,
                        runtime=runtime,
                        coordinator=coordinator,
                        examples=examples,
                        val_runtime=(kv_runtime if kv_is_separate_dma else None),
                        rank_row_splits=self.rank_row_splits if self.is_asym_row_shard else None,
                        rank_row_offsets=self.rank_row_offsets if self.is_asym_row_shard else None,
                        deferred_mlp_reduce=(
                            self.layers[index - 1].cr_mlp_1 if (prev_defer_mlp_b and self.row_shard_dma and index > 0) else None
                        ),
                        deferred_mlp_reduce_paced=(
                            (self.layers[index - 1].cr_mlp_1a, self.layers[index - 1].cr_mlp_1b)
                            if (
                                prev_defer_mlp_b
                                and self.row_shard_dma
                                and index > 0
                                and getattr(self.layers[index - 1], "pace_mlp_b", False)
                            )
                            else None
                        ),
                        policy=self.policy,
                    )
                    layer = replace(
                        layer,
                        attention={
                            key: value
                            for key, value in layer.attention.items()
                            if key not in ("compressor", "index_k", "index_norm")
                        },
                    )
            layer_steering = None if getattr(weights, "steering", None) is None else weights.steering.layers.get(index)
            has_fold_steering = bool(layer_steering is not None and layer_steering.has_fold)
            defer = (
                index + 1 < len(weights.layers)
                and weights.layers[index + 1].engram is None
                and (defer_aux_mhc or index + 1 not in self.aux_layers)
                and not has_fold_steering
            )
            pipelined_ffn = layer_pipelined[index] and boundary is None
            layer_row_shard_dma = self.row_shard_dma and index < decoder_start and pipelined_ffn
            layer_row_shard_roce = self.row_shard_roce and index < decoder_start
            layer_row_shard_roce_attn = layer_row_shard_roce and self.row_shard_roce_attn
            pipelined_attn = None
            if pipelined_ffn and boundary is None:
                if "compressor" not in layer.attention and "index_q" not in layer.attention:
                    pipelined_attn = "full"
                else:
                    pipelined_attn = "mla_wo"
            pipelined_attn_hc = prev_defer_mlp_b and pipelined_ffn
            next_has_boundary = (self.packing is not None or self.encoder_only) and index + 1 == decoder_start
            next_engram_defer = False
            if (
                layer_row_shard_dma
                and not defer
                and not has_fold_steering
                and index + 1 < len(active_layers)
                and weights.layers[index + 1].engram is not None
                and (
                    not isinstance(weights.layers[index + 1].engram, dict)
                    or "projection_full" in weights.layers[index + 1].engram
                    or weights.layers[index + 1].engram.get("projection_gather", False)
                )
                and index + 1 not in self.aux_layers
                and layer_pipelined[index + 1]
                and not next_has_boundary
                and (_is_dma_runtime(_layer_runtime(index + 1)) or _is_roce_overlap_runtime(_layer_runtime(index + 1)))
                and world > 1
            ):
                next_idx = index + 1
                next_rt = _layer_runtime(next_idx)
                local_eng_cols = 6144 // world
                max_eng_rows = getattr(next_rt, "shard_capacity", 0) // (local_eng_cols * 2)
                max_bytes = getattr(next_rt, "max_bytes", 0)
                max_a2a_rows = min(max_eng_rows, max_bytes // (world * local_eng_cols * 2)) if max_bytes > 0 else 0
                if next_idx == 1:
                    target_count = 1
                else:
                    prev_eng = max((i for i in range(next_idx) if weights.layers[i].engram is not None), default=-1)
                    target_count = sum(
                        1
                        for t in range(max(2, prev_eng + 1), next_idx - 1)
                        if getattr(self.layers[t], "row_shard_dma", False)
                        and getattr(self.layers[t], "ffn_compute_plans", ())
                        and t not in self.ffn_engram_overlaps
                        and t not in self.engram_overlaps
                    )
                min_eng_chunks = 2 if next_idx == 1 else 4
                if max_a2a_rows >= 1:
                    total_a2a_rows = 2 * self.max_shard_tokens if self.is_asym_row_shard else encoder_tokens // world
                    needed_chunks = max(min_eng_chunks, (total_a2a_rows + max_a2a_rows - 1) // max_a2a_rows)
                    next_engram_defer = needed_chunks <= 2 * target_count
                elif max_eng_rows >= 1:
                    needed_chunks = max(min_eng_chunks, (encoder_tokens + max_eng_rows - 1) // max_eng_rows)
                    next_engram_defer = needed_chunks <= 2 * target_count
            boundary_defer_mlp_b = bool(
                layer_row_shard_dma and defer and next_has_boundary and (self.packing is not None or self.encoder_only)
            )
            defer_mlp_b = (
                (
                    pipelined_ffn
                    and (defer or next_engram_defer)
                    and index + 1 < len(active_layers)
                    and layer_pipelined[index + 1]
                    and not next_has_boundary
                )
                or boundary_defer_mlp_b
            )
            layer_tokens = _layer_tokens(index)
            overlap_engram = (
                can_overlap
                and (_is_dma_runtime(layer_runtime) or ((layer_row_shard_dma or layer_row_shard_roce) and row_shard_surfaces(layer_runtime)))
                and layer.engram is not None
                and world > 1
                and (index >= 1 if (layer_row_shard_dma or layer_row_shard_roce) else index >= 8)
                and ((self.packing is None and not self.encoder_only) or index < decoder_start)
                and (
                    self.row_shard_dma
                    or self.row_shard_roce
                    or prefill_pol.engram_chunk_rows == 0
                    or layer_tokens <= prefill_pol.engram_chunk_rows
                )
            )
            engram_min_chunks = (2 if index == 1 else 4) if (overlap_engram and layer_row_shard_dma) else 1
            layer_kv_runtime = (
                kv_layer_runtime
                if (
                    kv_layer_runtime is not None
                    and self.row_shard_attention
                    and layer_row_shard_dma
                    and pipelined_attn_hc
                    and (
                        (kv_is_separate_dma and pipelined_attn in ("full", "mla_wo"))
                        or (
                            not kv_is_separate_dma
                            and (
                                (pipelined_attn == "full" and self.shard_tokens <= getattr(kv_layer_runtime, "max_batch_size", 0))
                                or (pipelined_attn == "mla_wo" and 5 * self.shard_tokens <= getattr(kv_layer_runtime, "max_batch_size", 0))
                            )
                        )
                    )
                )
                else None
            )
            incoming_post = (
                self.layers[index - 1].post
                if (pipelined_attn_hc and not carry and layer_row_shard_dma and layer.engram is not None)
                else None
            )
            layer_rep_attn = None
            if self.row_shard_attention and layer_row_shard_dma and pipelined_attn in ("full", "mla_wo"):
                if self.zero_rep_attention:
                    layer_rep_attn = {
                        **attn_template,
                        "sink_full": weights.replicated_attention[index]["sink_full"],
                    }
                else:
                    layer_rep_attn = weights.replicated_attention.get(index)
            elif layer_row_shard_roce_attn:
                layer_rep_attn = weights.replicated_attention.get(index)
            overlapped_dma_moe = (
                (layer_row_shard_dma and (decoder_start is None or index < decoder_start))
                or (pipelined_ffn and world > 1 and (_is_dma_runtime(layer_runtime) or collectives._roce(layer_runtime)))
            )
            layer_reserve_sms = (
                _collective_reserve_sms(layer_runtime, moe_reserve_sms=prefill_pol.moe_reserve_sms)
                if overlapped_dma_moe
                else 0
            )
            next_is_compressor = index + 1 < len(weights.layers) and (
                "compressor" in weights.layers[index + 1].attention or "index_q" in weights.layers[index + 1].attention
            )
            next_is_engram = index + 1 < len(weights.layers) and weights.layers[index + 1].engram is not None
            pace_mlp_b = bool(
                prefill_pol.pace_cr_mlp1
                and layer_row_shard_dma
                and defer_mlp_b
                and (not boundary_defer_mlp_b or prefill_pol.boundary_pace_mlp1)
                and self.row_shard_attention
                and not self.is_asym_row_shard
                and kv_is_separate_dma
                and (index + 1 < len(active_layers) or (boundary_defer_mlp_b and prefill_pol.boundary_pace_mlp1))
                and (
                    not next_is_engram
                    or (
                        prefill_pol.engram_overlap_cr_mlp1
                        and (not prefill_pol.engram_dma_opt or prefill_pol.pace_engram_cr_mlp1 > 0)
                    )
                )
                and (
                    not next_is_compressor
                    or prefill_pol.defer_cr_mlp1_mode == "all"
                    or prefill_pol.pace_comp_crmlp1
                )
                and self.shard_tokens % 2 == 0
                and (self.shard_tokens // 2) >= 256
            )
            prepared_layer = PreparedLayer(
                index,
                layer,
                tables,
                layer_scratch,
                layer_metadata,
                pool,
                self.rotary,
                shard=weights.shard,
                mode=mode,
                runtime=layer_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.layer{index}",
                workspace=workspace,
                carry=carry,
                defer_post=defer,
                boundary=boundary,
                replay_start=replay_start,
                window_staging=None if self.window_commit is None else self.window_commit.staging[index],
                mla_compute_mode=mla_compute_mode,
                window_metadata=(self.window_metadata if layer_metadata is metadata else self.suffix_window_metadata),
                examples=examples,
                pipelined_ffn=pipelined_ffn,
                pipelined_attn_hc=pipelined_attn_hc,
                defer_mlp_b=defer_mlp_b,
                defer_engram_reduce=overlap_engram,
                pipelined_attn=pipelined_attn,
                row_shard_dma=layer_row_shard_dma,
                row_shard_roce=layer_row_shard_roce,
                row_shard_attn=layer_row_shard_roce_attn,
                shard_rows=shared_shard_rows if (layer_row_shard_dma or layer_row_shard_roce) else None,
                replicated_attention=layer_rep_attn,
                rank_row_splits=self.rank_row_splits if self.is_asym_row_shard else None,
                rank_row_offsets=self.rank_row_offsets if self.is_asym_row_shard else None,
                runtime_weights=self.zero_rep_attention and layer_row_shard_dma,
                reserve_sms=layer_reserve_sms,
                kv_runtime=layer_kv_runtime,
                engram_min_gather_chunks=engram_min_chunks,
                incoming_post=incoming_post,
                dfly_target_layer=index if self.dfly2_indices else None,
                shard_attention_scratch=roce_attn_scratch if layer_row_shard_roce_attn else None,
                window_target=roce_window_target if layer_row_shard_roce_attn else None,
                steering=layer_steering,
                policy=self.policy,
                engram_gather_runtime=(
                    engram_gather_runtime
                    if (
                        mode in ("decode", "verify")
                        or (mode == "prefill" and not _is_dma_runtime(layer_runtime))
                    )
                    else None
                ),
                pace_mlp_b=pace_mlp_b,
                encoder_only=self.encoder_only,
                push_v2_peer_ptrs=push_v2_peer_ptrs,
                prev_full_layer_mega=bool(
                    index > 0 and getattr(self.layers[index - 1], "cute_megakernel_full_layer", False)
                ),
                next_is_engram=next_is_engram,
            )
            if pipelined_attn_hc:
                prev_l = self.layers[index - 1]
                if prepared_layer.engram is not None and getattr(prev_l, "cr_mlp_1", None) is not None:
                    _prev_rs = getattr(prev_l.cr_mlp_1, "reduce", None)
                    _mlp_rt = getattr(_prev_rs, "runtime", None)
                    _wg_op = getattr(prepared_layer.engram, "_proj_views3_op", None)
                    _wg_rt = getattr(getattr(_wg_op, "gather", None), "runtime", None)
                    prepared_layer._engram_wg_disjoint_from_prev_mlp = bool(
                        _mlp_rt is not None and _wg_rt is not None and _wg_rt is not _mlp_rt
                    )
                    prepared_layer._prev_mlp_rs_handle = (
                        int(_prev_rs.handle) if getattr(_prev_rs, "handle", None) is not None else -1
                    )
                    _prev_rs_1b = getattr(getattr(prev_l, "cr_mlp_1b", None), "reduce", None)
                    prepared_layer._prev_mlp_1b_rs_handle = (
                        int(_prev_rs_1b.handle) if getattr(_prev_rs_1b, "handle", None) is not None else -1
                    )
                if (
                    incoming_post is not None
                    and prepared_layer.engram is not None
                    and prefill_pol.fused_post_engram_halfa
                    and getattr(prepared_layer.engram, "supports_fused_post_mix_half", False)
                    and getattr(prepared_layer.engram, "use_projection_gather", False)
                    and getattr(prepared_layer.engram, "projection_half", None) is not None
                    and getattr(prepared_layer.engram, "has_stream_dual_block_projection", False)
                    and index not in self.aux_layers
                    and getattr(prev_l, "defer_mlp_b", False)
                    and prev_l.post is not None
                ):
                    prev_l.defer_post_a_to_engram = True
                prev_plans = tuple(
                    cr.reduce.plan
                    for cr in (prev_l.cr_mlp_1, getattr(prev_l, "cr_mlp_1a", None), getattr(prev_l, "cr_mlp_1b", None))
                    if cr is not None
                )
                for prev_plan in prev_plans:
                    if prepared_layer.engram is not None and getattr(prepared_layer.engram, "mix_plan", None) is not None:
                        workspace.register_parallel(prev_plan, prepared_layer.engram.mix_plan)
                    if prepared_layer.engram is not None and getattr(prepared_layer.engram, "projection_half", None) is not None:
                        for plan in prepared_layer.engram.projection_plans(half=True):
                            workspace.register_parallel(prev_plan, plan)
                    if getattr(prepared_layer.attention_hc, "plan", None) is not None:
                        workspace.register_parallel(prev_plan, prepared_layer.attention_hc.plan)
                    if pipelined_attn == "full" or getattr(prepared_layer, "row_shard_attention", False):
                        for plan in prepared_layer.attention.plans():
                            workspace.register_parallel(prev_plan, plan)
                    if getattr(prepared_layer, "p2p_kv_gather", False):
                        if getattr(prepared_layer, "kv_split_gather", False):
                            for part_g in prepared_layer.kv_gather_parts_0:
                                workspace.register_parallel(prev_plan, part_g.plan)
                        else:
                            workspace.register_parallel(prev_plan, prepared_layer.kv_gather_0.plan)
                        for plan in getattr(prepared_layer, "shard_prep_plans", ()):
                            workspace.register_parallel(prev_plan, plan)
            if overlap_engram and prepared_layer.engram is not None:
                engram = prepared_layer.engram
                if engram.use_all_gather:
                    parts = engram.gather_parts
                    bounds = engram.gather_bounds
                    cr_engram_cls = (
                        ConcurrentAllToAll
                        if getattr(engram, "use_all_to_all", False)
                        else (
                            ConcurrentGatherShards
                            if parts and isinstance(parts[0], PreparedGatherShards)
                            else ConcurrentAllGather
                        )
                    )
                    placed = False
                    if layer_row_shard_dma or layer_row_shard_roce:
                        prev_engram_idx = max(
                            (i for i in range(index) if weights.layers[i].engram is not None), default=-1
                        )
                        use_prev_layer_engram_dma = bool(layer_row_shard_dma and prefill_pol.engram_dma_opt)
                        if layer_row_shard_dma:
                            start_target = 0 if index == 1 else max(2, prev_engram_idx + 1)
                            # Under PCIe engram_dma_opt, schedule all Engram AllToAll chunks inside
                            # the immediately preceding layer's FFN (L0->L1, L13->L14) so staged
                            # Engram buffers never cross MLA attention peaks (-126 MiB) and
                            # pair-staged (L13, L14) keeps all Engram state stage-local.
                            stop_target = index if (index == 1 or use_prev_layer_engram_dma) else index - 1
                            target_attr = "row_shard_dma"
                        else:
                            start_target = max(0, prev_engram_idx + 1)
                            stop_target = index
                            target_attr = "row_shard_roce"
                        ffn_targets = [
                            t
                            for t in range(start_target, stop_target)
                            if getattr(self.layers[t], target_attr, False)
                            and getattr(self.layers[t], "ffn_compute_plans", ())
                            and t not in self.ffn_engram_overlaps
                            and t not in self.engram_overlaps
                        ]
                        if use_prev_layer_engram_dma:
                            chosen_slots = [(ffn_targets[-1],)] * len(parts) if ffn_targets else None
                        elif len(parts) <= len(ffn_targets):
                            chosen_slots = [(t,) for t in ffn_targets[-len(parts) :]]
                        elif len(parts) <= 2 * len(ffn_targets):
                            needed_layers = (len(parts) + 1) // 2
                            chosen_layers = ffn_targets[-needed_layers:]
                            flat_slots = [t for t in chosen_layers for _ in range(2)][: len(parts)]
                            chosen_slots = [(t,) for t in flat_slots]
                        else:
                            chosen_slots = None
                        if chosen_slots is not None:
                            split_eng_parts = len(parts) // 2 if len(parts) > 1 else len(parts)
                            use_decollided_kv_a2a = bool(
                                prefill_pol.decollide_engram1_mlp0
                                and cr_engram_cls is ConcurrentAllToAll
                                and PreparedAllToAll is not None
                                and kv_is_separate_dma
                            )
                            for ordinal, ((target,), part, bound) in enumerate(zip(chosen_slots, parts, bounds, strict=True)):
                                use_part = part
                                if use_decollided_kv_a2a and ordinal >= split_eng_parts and part.output is not None:
                                    kv_src_ex = declaration_tensor(
                                        examples, f"engram.kv_a2a_src.{index}.{ordinal}",
                                        tuple(part.output.shape), part.output.dtype, part.output.device,
                                    )
                                    kv_dst_ex = declaration_tensor(
                                        examples, f"engram.kv_a2a_dst.{index}.{ordinal}",
                                        tuple(part.output.shape), part.output.dtype, part.output.device,
                                    )
                                    if PreparedAllToAll.fits(kv_runtime, kv_src_ex, kv_dst_ex):
                                        use_part = PreparedAllToAll(
                                            kv_src_ex, kv_dst_ex,
                                            runtime=kv_runtime, session=session, coordinator=coordinator,
                                            name=f"{name}.layer{index}.engram.kv_a2a.{ordinal}",
                                        )
                                        part.functional(session=session)
                                cr_part = _make_concurrent(
                                    cr_engram_cls,
                                    use_part,
                                    workspace=workspace,
                                    session=session,
                                    parallel_plans=self.layers[target].ffn_compute_plans,
                                    copy_input=False,
                                ).functional(session=session)
                                mlp_rt = getattr(
                                    getattr(getattr(self.layers[target], "cr_mlp_0", None), "reduce", None), "runtime", None
                                )
                                e_rt = getattr(use_part, "runtime", None)
                                cr_part._separate_from_mlp_rt = bool(
                                    mlp_rt is not None and e_rt is not None and e_rt is not mlp_rt
                                )
                                self.ffn_engram_overlaps.setdefault(target, []).append(
                                    (index, engram if ordinal == 0 else None, cr_part, bound, True)
                                )
                            self.engram_consumers[index] = (len(parts), True)
                            placed = True
                    else:
                        mla_wo_targets = [
                            t
                            for t in range(2, index)
                            if self.layers[t].pipelined_attn == "mla_wo"
                            and not getattr(self.layers[t], "row_shard_attention", False)
                            and t not in self.engram_overlaps
                        ]
                        non_pipe_targets = [
                            t for t in range(2, index) if self.layers[t].pipelined_attn is None and t not in self.engram_overlaps
                        ]
                        candidates = mla_wo_targets if len(mla_wo_targets) >= len(parts) else non_pipe_targets
                        if len(candidates) >= len(parts):
                            chosen = candidates[-len(parts) :]
                            for ordinal, (target, part, bound) in enumerate(zip(chosen, parts, bounds, strict=True)):
                                cr_part = _make_concurrent(
                                    cr_engram_cls,
                                    part,
                                    workspace=workspace,
                                    session=session,
                                    parallel_plans=self.layers[target].attention.plans(),
                                    copy_input=False,
                                ).functional(session=session)
                                self.engram_overlaps[target] = (index, engram if ordinal == 0 else None, cr_part, bound, True)
                            self.engram_consumers[index] = (len(parts), True)
                            placed = True
                    if placed:
                        prev_layer = self.layers[index - 1]
                        defer_proj_weights = bool(
                            getattr(engram, "use_projection_gather", False)
                            and getattr(engram, "projection_half", None) is not None
                            and prev_layer.pipelined_ffn
                            and prev_layer.post is not None
                            and prev_layer.defer_mlp_b
                        )
                        if getattr(engram, "use_projection_gather", False) and engram.proj_gather_parts:
                            pw_parts = engram.proj_gather_parts
                            pw_bounds = engram.proj_gather_bounds
                            pw_slots = None
                            if layer_row_shard_dma and not defer_proj_weights:
                                if index == 1 and getattr(self.layers[0], "ffn_compute_plans", ()):
                                    split = len(pw_parts) // 2
                                    pw_slots = [(0, 0)] * split + [(0, 1)] * (len(pw_parts) - split)
                                else:
                                    prev_eng = max(
                                        (i for i in range(index) if weights.layers[i].engram is not None), default=-1
                                    )
                                    pw_targets = [
                                        t
                                        for t in range(max(0, prev_eng + 1), index)
                                        if getattr(self.layers[t], "row_shard_dma", False)
                                        and getattr(self.layers[t], "ffn_compute_plans", ())
                                    ]
                                    avail = [(t, half) for t in pw_targets for half in (0, 1)]
                                    if len(avail) >= len(pw_parts):
                                        pw_slots = avail[-len(pw_parts) :]
                                    elif pw_targets:
                                        last_t = pw_targets[-1]
                                        split = len(pw_parts) // 2
                                        pw_slots = [(last_t, 0)] * split + [(last_t, 1)] * (len(pw_parts) - split)
                            if pw_slots is not None:
                                for (target, half_idx), part, bound in zip(pw_slots, pw_parts, pw_bounds, strict=True):
                                    cr_pw = _make_concurrent(
                                        ConcurrentAllGather,
                                        part,
                                        workspace=workspace,
                                        session=session,
                                        parallel_plans=self.layers[target].ffn_compute_plans,
                                        copy_input=False,
                                    ).functional(session=session)
                                    self.ffn_proj_weight_overlaps.setdefault(target, []).append(
                                        (half_idx, index, cr_pw, engram, bound)
                                    )
                            else:
                                for part in pw_parts:
                                    part.functional(session=session)
                        if prev_layer.pipelined_ffn and prev_layer.post is not None:
                            if getattr(engram, "projection_half", None) is not None and prev_layer.defer_mlp_b:
                                for plan in engram.projection_plans(half=True):
                                    workspace.register_parallel(prev_layer.cr_mlp_1.reduce.plan, plan)
                                if (
                                    prefill_pol.engram_prefetch_blk0 in (1, 3)
                                    and layer_row_shard_dma
                                    and getattr(engram, "has_stream_dual_block_projection", False)
                                    and getattr(engram, "cr_proj_block_packed", None) is not None
                                    and getattr(prev_layer, "row_shard_dma", False)
                                    and getattr(prev_layer, "ffn_compute_plans", ())
                                ):
                                    for plan in prev_layer.ffn_compute_plans:
                                        workspace.register_parallel(engram.proj_block_packed_gather.plan, plan)
                                    for plan in prev_layer.attention.plans():
                                        workspace.register_parallel(engram.proj_block_packed_gather.plan, plan)
                                    self.ffn_engram_blk0_prefetches.setdefault(index - 1, []).append((index, engram))
                            else:
                                self.engram_projects[index - 1] = (index, engram)
                                _proj_plans_fn = getattr(engram, "projection_plans", None)
                                _proj_plans = (
                                    _proj_plans_fn(half=False)
                                    if callable(_proj_plans_fn)
                                    else (
                                        (engram.projection.plan,)
                                        if getattr(getattr(engram, "projection", None), "plan", None) is not None
                                        else ()
                                    )
                                )
                                for plan in _proj_plans:
                                    workspace.register_parallel(prev_layer.cr_mlp_1.reduce.plan, plan)
                    else:
                        for part in parts:
                            part.functional(session=session)
                        for part in getattr(engram, "proj_gather_parts", ()):
                            part.functional(session=session)
                elif engram.reduce is not None and not engram.chunked:
                    parts = engram.reduce.parts
                    bounds = engram.reduce.bounds
                    start_layer = index - 1 - len(parts)
                    if (
                        start_layer >= 2
                        and all(part.runtime is layer_runtime for part in parts)
                        and all(
                            self.layers[target].pipelined_attn is None and target not in self.engram_overlaps
                            for target in range(start_layer, index - 1)
                        )
                    ):
                        for ordinal, (part, bound) in enumerate(zip(parts, bounds, strict=True)):
                            target = start_layer + ordinal
                            cr_part = ConcurrentAllReduce(
                                part, workspace=workspace, session=session, parallel_plans=self.layers[target].attention.plans()
                            ).functional(session=session)
                            self.engram_overlaps[target] = (index, engram if ordinal == 0 else None, cr_part, bound, False)
                        engram.reduce.functional(session=session)
                        self.engram_consumers[index] = (len(parts), False)
                    else:
                        engram.reduce.functional(session=session)
            if (
                not layer_row_shard_dma
                and metadata.starts.numel() > 1
                and prefill_pol.packed_stream_engram_wg
                and prepared_layer.engram is not None
                and getattr(prepared_layer.engram, "has_packed_stream_block_projection", False)
                and getattr(prepared_layer.engram, "cr_proj_block_packed", None) is not None
                and index > 0
                and isinstance(workspace, ScratchArena)
                and workspace.overlap
            ):
                prev_packed_layer = self.layers[index - 1]
                if (
                    not getattr(prev_packed_layer, "row_shard_dma", False)
                    and not getattr(prev_packed_layer, "pipelined_ffn", False)
                    and getattr(prev_packed_layer, "boundary", None) is None
                ):
                    engram_blk0_plan = prepared_layer.engram.proj_block_packed_gather.plan
                    for comp in (
                        getattr(prev_packed_layer, "experts", None),
                        getattr(prev_packed_layer, "shared", None),
                        getattr(prev_packed_layer, "router_projection", None),
                    ):
                        if comp is None:
                            continue
                        if callable(getattr(comp, "plans", None)):
                            for p_comp in comp.plans():
                                if p_comp is not None:
                                    workspace.register_parallel(engram_blk0_plan, p_comp)
                        else:
                            for p_attr in ("plan", "quantizer_plan"):
                                p_comp = getattr(comp, p_attr, None)
                                if p_comp is not None:
                                    workspace.register_parallel(engram_blk0_plan, p_comp)
                    self.packed_engram_blk0_prefetches[index - 1] = (index, prepared_layer.engram)
            self.layers.append(prepared_layer)
            carry = defer
            prev_defer_mlp_b = defer_mlp_b
        attn_template = None
        self.weight_gather = None
        if self.zero_rep_attention:
            replicated_wob = {
                i: weights.replicated_attention[i]["wo_b_full"]
                for i in range(decoder_start)
                if isinstance(weights.replicated_attention, dict)
                and isinstance(weights.replicated_attention.get(i), dict)
                and weights.replicated_attention[i].get("wo_b_full") is not None
            }
            self.weight_gather = DS41AttentionWeightGatherer(
                [layer.attention for layer in weights.layers[:decoder_start]],
                weights.config.text,
                world_size=world,
                runtime=runtime,
                coordinator=coordinator,
                session=session,
                name=name,
                workspace=workspace,
                device=scratch.residual.device,
                examples=examples,
                replicated_wob=replicated_wob or None,
                policy=WeightGatherPolicy.from_policy(self.policy),
            )
            parallel_plans = []
            if self.embedding is not None and getattr(self.embedding, "plan", None) is not None:
                parallel_plans.append(self.embedding.plan)
            for layer_idx in range(min(decoder_start, len(self.layers))):
                enc_layer = self.layers[layer_idx]
                if getattr(enc_layer.attention_hc, "plan", None) is not None:
                    parallel_plans.append(enc_layer.attention_hc.plan)
                inc_post = getattr(enc_layer, "incoming_post", None)
                if inc_post is not None and getattr(inc_post, "plan", None) is not None:
                    parallel_plans.append(inc_post.plan)
                eng = getattr(enc_layer, "engram", None)
                if eng is not None:
                    if getattr(eng, "mix_plan", None) is not None:
                        parallel_plans.append(eng.mix_plan)
                    if getattr(eng, "mix_blocks4_plan", None) is not None:
                        parallel_plans.append(eng.mix_blocks4_plan)
                    if hasattr(eng, "projection_plans"):
                        parallel_plans.extend(eng.projection_plans(half=True))
                parallel_plans.extend(enc_layer.attention.plans())
            for layer_idx in range(min(decoder_start - 1, len(self.layers))):
                parallel_plans.extend(getattr(self.layers[layer_idx], "ffn_compute_plans", ()))
            wg_reserve_sms = _collective_reserve_sms(runtime, moe_reserve_sms=prefill_pol.moe_reserve_sms)
            self.weight_gather.register_parallel(workspace, parallel_plans, reserve_sms=wg_reserve_sms)
            self.weight_gather.functional(session=session)
        _link_fused_mhc_layers(self.layers)
        _link_cute_megakernel_post_norm_layers(self.layers)
        configure_engram_side(
            self.layers,
            decode_pol.engram_side_layers,
            mode,
            split=bool(decode_pol.engram_side_split),
            dsa_overlap=bool(decode_pol.engram2_dsa_overlap),
            tokens=metadata.positions.numel(),
            stage1_layer=decode_pol.engram2_stage1_layer,
            stage2_layer=decode_pol.engram2_stage2_layer,
            l0_post_megakernel=bool(decode_pol.l0_engram_post_megakernel),
        )
        self.mma_pad_layouts = (
            mma_pad_layouts(layer.attention for layer in self.layers)
            if decode_pol.mma_pad_once and mode in ("decode", "verify") and self.packing is None
            else ()
        )
        self._mma_pads = persistent_mma_pads(self.mma_pad_layouts, scratch.embedding.device)
        self.encoder_boundary = None
        if self.encoder_only:
            self.encoder_boundary = PreparedDecoderBoundary(
                decoder_start,
                weights.layers[decoder_start],
                scratch,
                None,
                None,
                pool,
                self.rotary,
                carry=carry,
                session=session,
                name=f"{name}.layer{decoder_start}",
                workspace=workspace,
                window_metadata=None,
                source_indices=self.window_metadata,
                row_shard_dma=self.row_shard_dma,
                row_shard_roce=self.row_shard_roce,
                shard=weights.shard,
                runtime=runtime,
                coordinator=coordinator,
                examples=examples,
                val_runtime=(kv_runtime if kv_is_separate_dma else None),
                rank_row_splits=self.rank_row_splits if self.is_asym_row_shard else None,
                rank_row_offsets=self.rank_row_offsets if self.is_asym_row_shard else None,
                deferred_mlp_reduce=(
                    self.layers[decoder_start - 1].cr_mlp_1 if (prev_defer_mlp_b and self.row_shard_dma and decoder_start > 0) else None
                ),
                deferred_mlp_reduce_paced=(
                    (self.layers[decoder_start - 1].cr_mlp_1a, self.layers[decoder_start - 1].cr_mlp_1b)
                    if (
                        prev_defer_mlp_b
                        and self.row_shard_dma
                        and decoder_start > 0
                        and getattr(self.layers[decoder_start - 1], "pace_mlp_b", False)
                    )
                    else None
                ),
                policy=self.policy,
            )
            self.scoring = self.head = self.head_hidden = self.local_logits = None
            self.compact_head = False
        else:
            self.scoring = (
                None
                if scoring is None
                else scoring.prepare(
                    scratch.embedding,
                    weights.head,
                    vocabulary=129280,
                    session=session,
                    coordinator=coordinator,
                    name=name + ".prompt",
                    logits_dtype=torch.float32,
                )
            )
            self._prepare_head(
                vocabulary_parallel=vocabulary_parallel,
                vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name,
                workspace=workspace,
            )
        self.window_metadata.functional()
        if self.suffix_window_metadata is not None:
            self.suffix_window_metadata.functional()
            self.packing.functional()
        self.staging_shape = None if self.window_commit is None else tuple(self.window_commit.staging.shape)
        if self.window_commit is not None:
            self.window_commit.functional()
        table_layers = getattr(self.table_requests, "layer_ids", ())
        self._first_engram_layer = table_layers[0] if table_layers else None
        defer_l15_after_first = bool(
            mode in ("decode", "verify")
            and not self.encoder_only
            and lookahead_inputs is None
            and len(getattr(self.table_requests, "operations", ())) > 1
            and self._first_engram_layer is not None
            and 0 <= self._first_engram_layer < len(self.layers)
            and all(layer_id > self._first_engram_layer for layer_id in table_layers[1:])
            and not self.engram_overlaps
            and not self.ffn_engram_overlaps
        )
        self._defer_l15_publish_layer = (
            0
            if getattr(self, "_defer_l15_l0", False)
            else (self._first_engram_layer if defer_l15_after_first else None)
        )
        self.defer_l15_engram_publish = self._defer_l15_publish_layer is not None
        register_finalizer(session, self.release_outputs)

    def _prepare_head(self, *, vocabulary_parallel, vocabulary_runtime, coordinator, session, name, workspace=None):
        scratch, weights = self.scratch, self.weights
        self.compact_head = scratch.hidden.shape[0] > self.output_metadata.token_ids.numel()
        head_rows = self.output_metadata.token_ids.numel() if self.compact_head else scratch.hidden.shape[0]
        self.head_hidden = scratch.hidden[:head_rows]
        self.compact_logits = bool(self._compact_logits_requested and vocabulary_parallel and self.compact_head)
        if self.compact_logits:
            local_slice = scratch.local_logits[:head_rows]
            self.head = PreparedVocabularyProjection(
                self.head_hidden,
                weights.head,
                local_slice,
                local_slice,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=name + ".head",
                row_indices=None,
                gather=False,
                workspace=workspace,
            )
            self.local_logits = local_slice
            self.head.functional(session=session, dynamic_indices=False)
            return
        head_output = scratch.logits
        if vocabulary_parallel and self.compact_head:
            head_output = scratch.logits.view(-1)[: scratch.local_logits.numel()].view_as(scratch.local_logits)
        self.head = PreparedVocabularyProjection(
            self.head_hidden,
            weights.head,
            scratch.local_logits[:head_rows],
            head_output,
            runtime=vocabulary_runtime,
            coordinator=coordinator,
            session=session,
            name=name + ".head",
            row_indices=self.output_metadata.sample_indices if self.compact_head else None,
            gather=not vocabulary_parallel,
            workspace=workspace,
        )
        self.local_logits = self.head.output if vocabulary_parallel else scratch.local_logits
        self.head.functional(session=session, dynamic_indices=True)

    def release_outputs(self):
        self.scratch = self.metadata = self.output_scratch = self.output_metadata = None
        self.auxiliary = self.safe_tokens = self.head_hidden = self.local_logits = None

    @property
    def accepts_draft_ctx(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        return bool(rt is not None and getattr(rt, "uses_draft_ctx", False))

    @property
    def accepts_draft_surv(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        return bool(
            rt is not None
            and self.mode in ("decode", "verify")
            and getattr(getattr(rt, "config", None), "predictor_mode", None) == "learned"
        )

    @property
    def supports_early_embed_prefetch(self) -> bool:
        rt = getattr(self, "_offload_runtime", None)
        emb_weight = getattr(getattr(self, "weights", None), "embedding", None)
        return bool(
            rt is not None
            and self.mode in ("decode", "verify")
            and getattr(rt, "supports_early_embed_prefetch", False)
            and emb_weight is not None
        )

    def prefetch_early_from_draft(
        self,
        token_ids: torch.Tensor,
        draft_ctx: torch.Tensor,
        *,
        spec_width: int,
        draft_surv: torch.Tensor | None = None,
    ) -> bool:
        if not self.supports_early_embed_prefetch:
            return False
        kw = {"draft_ctx": draft_ctx, "spec_width": spec_width}
        if draft_surv is not None:
            kw["draft_surv"] = draft_surv
        return bool(self._offload_runtime.prefetch_early_from_tokens(token_ids, self.weights.embedding, **kw))

    def allocate_staging(self, device) -> torch.Tensor | None:
        if self.staging_shape is None:
            return None
        return torch.empty(self.staging_shape, dtype=torch.uint8, device=device)

    def staging_slice_spec(self, device):
        if self.staging_shape is None:
            return None
        from ignition.preparation.aot import StageTensorSpec

        return StageTensorSpec(tuple(self.staging_shape[1:]), torch.uint8, device)

    def staging_slot_read(self, index: int) -> tuple[str, int] | None:
        return None if self.staging_shape is None else ("staging", int(index))

    def _embed_incoming(self, metadata, *, offload_runtime=None, draft_ctx=None, draft_surv=None, skip_embed_prefetch=False):
        dev = metadata.token_ids.device
        tokens = (
            metadata.token_ids.clamp(0, self.weights.embedding.shape[0] - 1)
            if self.vision is not None
            else metadata.token_ids
        )
        if getattr(self, "row_shard_dma", False):
            s_tok = self.shard_tokens
            if getattr(self, "shard_host_rows", False) and self.host_rows is not None:
                res_a, res_b = self.host_rows.gather_sharded(
                    tokens, metadata.live_counts[:1], self.shard_offset_a, self.shard_offset_b, s_tok, streams=4
                )
                if self.vision is not None:
                    self.vision.inject_rows(metadata, res_a, self.shard_rows_a)
                    self.vision.inject_rows(metadata, res_b, self.shard_rows_b)
            else:
                embedding = (
                    self.embedding(token_ids=tokens, num_rows=metadata.live_counts[:1])
                    if self.host_rows is None
                    else self.host_rows(tokens, metadata.live_counts[:1])
                )
                if self.vision is not None:
                    self.vision.inject(metadata, embedding)
                res_a = torch.index_select(embedding, 0, self.shard_rows_a)[:, None, :].expand(-1, 4, -1).contiguous()
                res_b = torch.index_select(embedding, 0, self.shard_rows_b)[:, None, :].expand(-1, 4, -1).contiguous()
            incoming = (res_a, res_b)
            pre_mix_a = initial_mix(s_tok, dev, functional=self.glue_pass2)
            pre_mix_b = initial_mix(s_tok, dev, functional=self.glue_pass2)
            return incoming, (pre_mix_a, pre_mix_b), None
        embedding = (
            self.embedding(token_ids=tokens, num_rows=metadata.live_counts[:1])
            if self.host_rows is None
            else self.host_rows(tokens, metadata.live_counts[:1])
        )
        if self.vision is not None:
            self.vision.inject(metadata, embedding)
        if offload_runtime is not None and self.mode in ("decode", "verify"):
            offload_runtime.prepare_step_context(
                embedding,
                metadata.live_counts[:1],
                draft_ctx=draft_ctx,
                draft_surv=draft_surv,
                skip_embed_prefetch=skip_embed_prefetch,
            )
        if getattr(self, "row_shard_roce", False):
            s_tok = self.shard_tokens
            res_sh = torch.index_select(embedding, 0, self.shard_rows)[:, None, :].expand(-1, 4, -1).contiguous()
            return (res_sh,), initial_mix(s_tok, dev, functional=self.glue_pass2), embedding
        residual = embedding[:, None, :].expand(-1, 4, -1).contiguous()
        pre_mix = initial_mix(embedding.shape[0], dev, functional=self.glue_pass2)
        return (residual,), pre_mix, embedding

    def __call__(
        self,
        metadata,
        *,
        prepublished_raw_history=None,
        draft_ctx: torch.Tensor | None = None,
        draft_surv: torch.Tensor | None = None,
        skip_embed_prefetch: bool = False,
    ):
        source_metadata = metadata
        token_scale = getattr(metadata, "steering_scale", None)
        if getattr(self.weights, "steering", None) is not None and token_scale is None:
            raise ValueError("steering-enabled decoder requires per-token scale metadata")
        dev = metadata.token_ids.device
        offload_runtime = getattr(self, "_offload_runtime", None)
        has_draft_ctx = draft_ctx is not None
        defer_l15_publish = bool(getattr(self, "defer_l15_engram_publish", False))
        if prepublished_raw_history is not None:
            raw_history = prepublished_raw_history
        elif defer_l15_publish:
            raw_history = self.table_requests.publish_first_layer(metadata)
        else:
            raw_history = self.table_requests(metadata)
        if hasattr(self.table_requests, "release_anchor"):
            release_anchor = (
                self.table_requests.release_anchor(first_layer_only=True)
                if defer_l15_publish
                else self.table_requests.release_anchor()
            )
        else:
            release_anchor = None
        host_rows_task = (
            getattr(self, "_host_rows_task", None)
            if (
                not getattr(self, "row_shard_dma", False)
                and not getattr(self, "row_shard_roce", False)
                and offload_runtime is None
            )
            else None
        )
        host_embed_pending = None
        if host_rows_task is not None:
            embed_tokens = (
                metadata.token_ids.clamp(0, self.weights.embedding.shape[0] - 1)
                if self.vision is not None
                else metadata.token_ids
            )
            embed_live = metadata.live_counts[:1]
            host_embed_out = torch.empty(
                (self.host_rows.rows, self.weights.embedding.shape[1]), dtype=self.weights.embedding.dtype, device=dev
            )
            launch_anchor = (
                release_anchor
                if isinstance(release_anchor, torch.Tensor)
                else (raw_history if isinstance(raw_history, torch.Tensor) else embed_tokens)
            )
            host_rows_task.launch(launch_anchor, [embed_tokens, embed_live], [host_embed_out])
            host_embed_pending = (embed_tokens, embed_live, host_embed_out)
        hoisted_l0_engram = None
        if getattr(self, "hoist_decode_l1_engram", False) and self.mode in ("decode", "verify") and len(self.layers) > 0:
            layer0 = self.layers[0]
            if (
                getattr(layer0, "boundary", None) is None
                and not getattr(layer0, "row_shard_dma", False)
                and not getattr(layer0, "row_shard_roce", False)
                and not getattr(layer0, "pipelined_attn", None)
                and getattr(layer0, "engram", None) is None
            ):
                engram_anchor = (
                    release_anchor
                    if isinstance(release_anchor, torch.Tensor)
                    else (raw_history if isinstance(raw_history, torch.Tensor) else metadata.token_ids)
                )
                l0_tokens = (
                    int(self.host_rows.rows)
                    if getattr(self, "host_rows", None) is not None and hasattr(self.host_rows, "rows")
                    else int(metadata.token_ids.shape[0])
                )
                if getattr(layer0, "engram_side", None) is not None:
                    hoisted_l0_engram = layer0.engram_side.start_side(engram_anchor, metadata, tokens=l0_tokens)
                elif getattr(layer0, "engram_side_post_megakernel", None) is not None:
                    hoisted_l0_engram = layer0.engram_side_post_megakernel.start_stage1(
                        engram_anchor, metadata, tokens=l0_tokens
                    )
                elif getattr(layer0, "engram_side_stage1", None) is not None:
                    hoisted_l0_engram = layer0.engram_side_stage1.start_stage1(engram_anchor, metadata, tokens=l0_tokens)
        weight_gather = getattr(self, "weight_gather", None)
        weight_channel_token = None
        cur_pending_w = None
        cur_attn_weights = None
        if weight_gather is not None:
            weight_channel_token = torch.empty(1, dtype=torch.int32, device=dev)
            start_l0 = getattr(weight_gather, "start_qb", weight_gather.start_all)
            cur_pending_w = start_l0(0, [metadata.token_ids], channel_token=weight_channel_token)
        has_image_mask = any(layer.has_image_mask for layer in self.layers)
        embedding_ref = None
        if host_embed_pending is None:
            incoming, pre_mix, embedding_ref = self._embed_incoming(
                metadata,
                offload_runtime=offload_runtime,
                draft_ctx=draft_ctx,
                draft_surv=draft_surv,
                skip_embed_prefetch=skip_embed_prefetch,
            )
        emit_fused_aux = bool(
            dev.type == "cuda"
            and self.mode in ("decode", "verify")
            and isinstance(self.window_metadata, AttentionIndices)
        )
        if emit_fused_aux:
            emit_pre_mix = bool(host_embed_pending is not None and host_embed_pending[2].shape[0] == metadata.positions.numel())
            indices = self.window_metadata(metadata, emit_image_mask=has_image_mask, emit_pre_mix=emit_pre_mix)
        else:
            indices = self.window_metadata(metadata)
        if host_embed_pending is not None:
            embed_tokens, embed_live, host_embed_out = host_embed_pending
            pre_mix = (
                indices.pre_mix
                if (isinstance(indices, AttentionGeometry) and indices.pre_mix is not None)
                else initial_mix(host_embed_out.shape[0], dev, functional=self.glue_pass2)
            )
            join_dep = (
                indices.window_lengths
                if isinstance(indices, AttentionGeometry)
                else (raw_history if isinstance(raw_history, torch.Tensor) else pre_mix)
            )
            host_rows_task.join(join_dep, [embed_tokens, embed_live], [host_embed_out])
            if self.vision is not None:
                self.vision.inject(metadata, host_embed_out)
            residual = host_embed_out[:, None, :].expand(-1, 4, -1).contiguous()
            incoming = (residual,)
        shard_inputs = None
        if getattr(self, "row_shard_attention", False) and isinstance(indices, AttentionGeometry):
            ra, rb = self.shard_rows_a, self.shard_rows_b
            rank_slot = getattr(self, "_shard_rank", None)
            if getattr(self, "is_asym_row_shard", False):
                h_s = self.half_tokens
                s0_s = self._rank_row_offset
                st_s = self.shard_tokens

                def _shard_pair(tensor, *, realized=False):
                    base = tensor if realized else torch.ops.flare.snapshot(tensor)
                    return base[s0_s : s0_s + st_s], base[h_s + s0_s : h_s + s0_s + st_s]

            elif rank_slot is not None:
                rank_h = rank_slot.handle
                world_s = self.world_size
                st_s = self.shard_tokens

                def _shard_pair(tensor, *, realized=False):
                    base = tensor if realized else torch.ops.flare.snapshot(tensor)
                    v = base.view(2, world_s, st_s, *tensor.shape[1:])
                    return v[0].select(0, rank_h), v[1].select(0, rank_h)

            else:

                def _shard_pair(tensor, *, realized=False):
                    return torch.index_select(tensor, 0, ra), torch.index_select(tensor, 0, rb)

            angles_realized = bool(getattr(indices, "angles_realized", False))
            sh_angles = {key: _shard_pair(val, realized=angles_realized) for key, val in (indices.angles or {}).items() if key[1] == 0}
            sh_idx_len = sh_comp_len = sh_pt = sh_req_ids = active_a = None
            if 2 in indices.ratios:
                from hyperflare_recipes.components.compressed_mla import (
                    supports_request_ids as _compressed_mla_supports_request_ids,
                )

                r2 = indices.ratios[2]
                sh_idx_len = _shard_pair(r2.index_lengths, realized=True)
                sh_comp_len = _shard_pair(r2.lengths, realized=True)
                sh_req_ids = (
                    torch.index_select(metadata.requests, 0, ra).to(torch.int32).contiguous(),
                    torch.index_select(metadata.requests, 0, rb).to(torch.int32).contiguous(),
                )
                needs_req_pt = any(
                    getattr(getattr(layer, "attention", None), "mla_uses_request_page_table", False)
                    or getattr(getattr(layer, "attention", None), "use_request_page_table", False)
                    for layer in self.layers[: self.weights.config.decoder_start]
                )
                if not _compressed_mla_supports_request_ids() or not needs_req_pt:
                    pt_a = _slice_shard_page_table(metadata.token_page_table, self.shard_tokens, ra)
                    pt_b = (
                        pt_a
                        if pt_a.stride() == (0, 1)
                        else _slice_shard_page_table(metadata.token_page_table, self.shard_tokens, rb)
                    )
                    sh_pt = (pt_a, pt_b)
                active_a = r2.lengths[: self.half_tokens].amax().view(1)
            shard_inputs = ShardAttentionInputs(
                window_indices=_shard_pair(indices.window_indices, realized=False),
                window_lengths=_shard_pair(indices.window_lengths, realized=True),
                angles=sh_angles,
                index_lengths=sh_idx_len,
                compressed_lengths=sh_comp_len,
                page_table=sh_pt,
                request_ids=sh_req_ids,
                active_width_a=active_a,
            )
        elif getattr(self, "row_shard_roce_attn", False) and isinstance(indices, AttentionGeometry):
            rs = self.shard_rows
            decoder_start_r = self.weights.config.decoder_start
            sh_angles = {key: torch.index_select(val, 0, rs) for key, val in (indices.angles or {}).items() if key[1] == 0}
            sh_idx_len = {ratio: torch.index_select(geom.index_lengths, 0, rs) for ratio, geom in indices.ratios.items()}
            sh_comp_len = {ratio: torch.index_select(geom.lengths, 0, rs) for ratio, geom in indices.ratios.items()}
            sh_pt = (
                _slice_shard_page_table(metadata.token_page_table, self.shard_tokens, rs)
                if indices.ratios
                else None
            )
            needs_req = any(
                getattr(getattr(layer, "attention", None), "use_request_page_table", False)
                for layer in self.layers[:decoder_start_r]
            )
            sh_req = torch.index_select(metadata.requests, 0, rs) if needs_req else None
            shard_inputs = ShardAttentionInputs(
                window_indices=torch.index_select(indices.window_indices, 0, rs),
                window_lengths=torch.index_select(indices.window_lengths, 0, rs),
                angles=sh_angles,
                index_lengths=sh_idx_len,
                compressed_lengths=sh_comp_len,
                page_table=sh_pt,
                requests=sh_req,
            )
        deferred_src_b = None

        if getattr(self, "row_shard_attention", False):
            selection = ((None, None), None, None)
        elif getattr(self, "row_shard_roce_attn", False):
            selection = (torch.full((self.shard_tokens, 512), -1, dtype=torch.int32, device=dev), None, None)
        elif getattr(metadata, "positions", None) is not None:
            selection = (torch.full((metadata.positions.numel(), 512), -1, dtype=torch.int32, device=dev), None, None)
        else:
            selection = (None, None, None)
        staging = self.allocate_staging(dev)
        if self.encoder_only:
            auxiliary = None
        elif self.dfly2_indices:
            auxiliary = torch.empty(self.auxiliary_shape, dtype=self.auxiliary_dtype, device=dev)
        elif self.concatenated_feedback:
            auxiliary = None
        else:
            auxiliary = (
                torch.empty if all(layer < len(self.layers) for layer in self.aux_layers) else torch.zeros
            )(self.auxiliary_shape, dtype=self.auxiliary_dtype, device=dev)
        feedbacks = {}
        suffix, records = None, []
        image_mask = (
            indices.image_mask
            if (isinstance(indices, AttentionGeometry) and indices.image_mask is not None)
            else torch.ops.flare.snapshot(metadata.token_ids >= 129280)
        ) if has_image_mask else None
        image_mask_sh = (
            torch.index_select(image_mask, 0, self.shard_rows)
            if image_mask is not None and getattr(self, "row_shard_roce", False)
            else None
        )
        image_mask_dma = (
            (
                torch.index_select(image_mask, 0, self.shard_rows_a),
                torch.index_select(image_mask, 0, self.shard_rows_b),
            )
            if image_mask is not None and getattr(self, "row_shard_dma", False)
            else None
        )
        engram_states = {
            consumer: {
                "partial": None,
                "chunks": [],
                "proj_weight_chunks": [],
                "expected_chunks": self.engram_consumers[consumer][0],
            }
            for consumer in self.engram_consumers
        }
        engram_side_projected_by_consumer = {}
        engram_partial_by_consumer = {}
        packed_engram_blk0_by_consumer = {}
        mma_pads = self._mma_pads if self._mma_pads is not None else allocate_mma_pads(self.mma_pad_layouts, dev)
        decoder_start = self.weights.config.decoder_start
        for index, layer in enumerate(self.layers):
            boundary = None
            if layer.boundary is not None:
                suffix, state, attn_mix = layer.boundary(
                    incoming, pre_mix, metadata, indices, layer.attention.selectors[0]
                )
                if token_scale is not None:
                    token_scale = suffix.gather(token_scale)
                metadata = suffix.metadata
                indices = self.suffix_window_metadata(metadata, replay_start=suffix.replay_start)
                boundary = state, attn_mix
                selection = (
                    (torch.full((metadata.positions.numel(), 512), -1, dtype=torch.int32, device=dev), None, None)
                    if self.dfly2_indices
                    else (None, None, None)
                )
                image_mask = torch.ops.flare.snapshot(metadata.token_ids >= 129280) if has_image_mask else None
            deferred_aux_capture = index in self.aux_layers and len(incoming) != 1
            if index in self.aux_layers and not deferred_aux_capture:
                feedback = incoming[0] if getattr(self, "fused_feedback", False) else _mean_four_streams_bf16(incoming[0])
                if suffix is not None:
                    feedback = torch.where(suffix.live[:, None], feedback, 0)
                column = self.aux_layers.index(index)
                if self.concatenated_feedback:
                    feedbacks[column] = feedback
                else:
                    auxiliary[:, column * 5120 : (column + 1) * 5120].copy_(feedback)
            engram_projected = engram_side_projected_by_consumer.pop(index, None)
            engram_gathered = None
            engram_proj_weight_chunks = None
            engram_prefetched_blk0 = None
            engram_prefetched_blk1 = None
            if index in engram_states:
                engram_state = engram_states.pop(index)
                engram_proj_weight_chunks = engram_state.get("proj_weight_chunks") or None
                engram_prefetched_blk0 = engram_state.get("prefetched_blk0")
                engram_prefetched_blk1 = engram_state.get("prefetched_blk1")
                if "projected" in engram_state:
                    engram_projected = engram_state["projected"]
                elif self.engram_consumers[index][1]:
                    engram_gathered = engram_state["chunks"]
                else:
                    engram_projected = torch.cat(engram_state["chunks"], dim=0).view(incoming[0].shape[0], 25600)
            if engram_prefetched_blk0 is None and index in packed_engram_blk0_by_consumer:
                engram_prefetched_blk0 = packed_engram_blk0_by_consumer.pop(index)
            packed_blk0_consumer = None
            packed_blk0_handoff = None
            packed_engram_blk0_prefetch = None
            _packed_b0_map = getattr(self, "packed_engram_blk0_prefetches", ())
            if index in _packed_b0_map:
                packed_blk0_consumer, packed_blk0_eng = _packed_b0_map[index]
                packed_blk0_handoff = []
                packed_engram_blk0_prefetch = (packed_blk0_eng, packed_blk0_handoff)
            engram_overlap = None
            if index in self.engram_overlaps:
                consumer, prepare_engram, cr_part, bound, use_gather = self.engram_overlaps[index]
                engram_overlap = (prepare_engram, cr_part, bound, engram_states[consumer], use_gather)
            ffn_engram_overlaps = None
            if index in self.ffn_engram_overlaps:
                ffn_engram_overlaps = tuple(
                    (prepare_engram, cr_part, bound, engram_states[consumer], use_gather)
                    for consumer, prepare_engram, cr_part, bound, use_gather in self.ffn_engram_overlaps[index]
                )
            ffn_proj_weight_overlaps = None
            _ffn_pw_map = getattr(self, "ffn_proj_weight_overlaps", ())
            if index in _ffn_pw_map:
                ffn_proj_weight_overlaps = tuple(
                    (half_idx, cr_pw, eng_pw, bound, engram_states[consumer])
                    for half_idx, consumer, cr_pw, eng_pw, bound in _ffn_pw_map[index]
                )
            ffn_engram_blk0_prefetches = None
            _ffn_b0_map = getattr(self, "ffn_engram_blk0_prefetches", ())
            if index in _ffn_b0_map:
                ffn_engram_blk0_prefetches = tuple(
                    (eng_b0, engram_states[consumer]) for consumer, eng_b0 in _ffn_b0_map[index]
                )
            engram_project = None
            if index in self.engram_projects:
                consumer, consumer_engram = self.engram_projects[index]
                engram_project = (consumer_engram, engram_states[consumer])
            handoff = (
                None
                if (
                    getattr(layer, "engram_side", None) is None
                    and getattr(layer, "engram_side_post_megakernel", None) is None
                    and getattr(layer, "engram_side_stage2", None) is None
                )
                else []
            )
            stage1_handoff = None if getattr(layer, "engram_side_stage1", None) is None else []
            stage2_consumer = (
                getattr(layer, "engram_side_stage2_consumer", index + 1)
                if getattr(layer, "engram_side_stage2", None) is not None
                else None
            )
            layer_engram_partial = (
                engram_partial_by_consumer.pop(stage2_consumer, None) if stage2_consumer is not None else None
            )
            residual_handoff = [] if deferred_aux_capture else None
            layer_kw = {}
            if residual_handoff is not None:
                layer_kw["residual_handoff"] = residual_handoff
            if ffn_engram_overlaps is not None:
                layer_kw["ffn_engram_overlaps"] = ffn_engram_overlaps
            if ffn_proj_weight_overlaps is not None:
                layer_kw["ffn_proj_weight_overlaps"] = ffn_proj_weight_overlaps
            if ffn_engram_blk0_prefetches is not None:
                layer_kw["ffn_engram_blk0_prefetches"] = ffn_engram_blk0_prefetches
            if engram_proj_weight_chunks is not None:
                layer_kw["engram_proj_weight_chunks"] = engram_proj_weight_chunks
            if engram_prefetched_blk0 is not None:
                layer_kw["engram_prefetched_blk0"] = engram_prefetched_blk0
            if engram_prefetched_blk1 is not None:
                layer_kw["engram_prefetched_blk1"] = engram_prefetched_blk1
            if packed_engram_blk0_prefetch is not None:
                layer_kw["packed_engram_blk0_prefetch"] = packed_engram_blk0_prefetch
            if shard_inputs is not None and (decoder_start is None or index < decoder_start):
                layer_kw["shard_inputs"] = shard_inputs
            if index == 0 and deferred_src_b is not None:
                layer_kw["deferred_src_b"] = deferred_src_b
                deferred_src_b = None
            if index == 0 and hoisted_l0_engram is not None:
                layer_kw["prelaunched_engram_side"] = hoisted_l0_engram
                hoisted_l0_engram = None
            if has_draft_ctx:
                layer_kw["has_draft_ctx"] = True
            weight_handoff = None
            if weight_gather is not None and decoder_start is not None and index < decoder_start:
                next_layer_index = index + 1 if index + 1 < decoder_start else None
                weight_handoff = [] if next_layer_index is not None else None
                layer_kw["weight_gather"] = weight_gather
                layer_kw["attn_weights"] = cur_attn_weights
                layer_kw["pending_attn_weights"] = cur_pending_w
                layer_kw["next_layer_index"] = next_layer_index
                layer_kw["weight_channel_token"] = weight_channel_token
                layer_kw["weight_handoff"] = weight_handoff
            if getattr(layer, "row_shard_dma", False):
                layer_image_mask = image_mask_dma
            elif getattr(layer, "row_shard_roce", False):
                layer_image_mask = image_mask_sh
            else:
                layer_image_mask = image_mask
            incoming, pre_mix, record, selection = layer(
                incoming,
                pre_mix,
                metadata,
                indices,
                selection,
                boundary=boundary,
                window_cache=None if staging is None else staging[index],
                image_mask=layer_image_mask,
                engram_projected=engram_projected,
                engram_gathered=engram_gathered,
                engram_overlap=engram_overlap,
                engram_project=engram_project,
                engram_handoff=handoff,
                engram_partial=layer_engram_partial,
                engram_stage1_handoff=stage1_handoff,
                token_scale=token_scale,
                **layer_kw,
                **({} if mma_pads is None else {"mma_pads": mma_pads}),
            )
            if self.index_capture_layers and index in self.index_capture_layers:
                column = self.index_capture_layers.index(index)
                auxiliary[:, column, :].copy_(selection[0])
            if deferred_aux_capture:
                aux_residual = residual_handoff[0]
                feedback = aux_residual if self.fused_feedback else _mean_four_streams_bf16(aux_residual)
                if suffix is not None:
                    feedback = torch.where(suffix.live[:, None], feedback, 0)
                column = self.aux_layers.index(index)
                if self.concatenated_feedback:
                    feedbacks[column] = feedback
                else:
                    auxiliary[:, column * 5120 : (column + 1) * 5120].copy_(feedback)
            defer_publish_layer = getattr(self, "_defer_l15_publish_layer", None)
            if defer_publish_layer is None and defer_l15_publish:
                defer_publish_layer = getattr(self, "_first_engram_layer", 0)
            if defer_l15_publish and index == defer_publish_layer:
                l15_anchor = next((t for t in incoming if isinstance(t, torch.Tensor)), None)
                if defer_publish_layer == 0:
                    self.table_requests.publish_remaining_layers(metadata, raw_history, anchor=l15_anchor)
                    l15_release = (
                        self.table_requests.release_anchor() if hasattr(self.table_requests, "release_anchor") else None
                    )
                    if isinstance(l15_anchor, torch.Tensor) and isinstance(l15_release, torch.Tensor):
                        _engram_order_after([l15_anchor], [l15_release])
                else:
                    self.table_requests.publish_remaining_layers(
                        source_metadata, raw_history, dependencies=(incoming[0],),
                    )
            if weight_gather is not None and decoder_start is not None and index < decoder_start:
                cur_pending_w = None
                cur_attn_weights = weight_handoff[0] if weight_handoff else None
            if handoff:
                if getattr(layer, "engram_side_stage2", None) is not None:
                    proj_consumer = getattr(layer, "engram_side_stage2_consumer", index + 1)
                elif getattr(layer, "engram_side_post_megakernel", None) is not None:
                    proj_consumer = getattr(layer, "engram_side_post_megakernel_consumer", index + 1)
                else:
                    proj_consumer = getattr(layer, "engram_side_consumer", index + 1)
                engram_side_projected_by_consumer[proj_consumer] = handoff[0]
            if stage1_handoff:
                s1_consumer = getattr(layer, "engram_side_stage1_consumer", index + 2)
                engram_partial_by_consumer[s1_consumer] = stage1_handoff[0]
            if packed_blk0_handoff:
                packed_engram_blk0_by_consumer[packed_blk0_consumer] = packed_blk0_handoff[0]
            records.append(record)
        if self.encoder_only:
            self.encoder_boundary(incoming, pre_mix, metadata, indices)
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
            return None, None, None, (staging, tuple(records), raw_history)
        (residual,) = incoming
        if self.concatenated_feedback:
            values = tuple(feedbacks[column] for column in range(len(self.aux_layers)))
            auxiliary = (
                concatenate_stream_means(values) if self.fused_feedback else torch.cat(values, dim=1).to(torch.bfloat16)
            )
            if tuple(auxiliary.shape) != self.auxiliary_shape:
                raise ValueError("concatenated draft feedback must match the auxiliary rows")
        samples = metadata.sample_indices
        eps = self.weights.config.text["rms_norm_eps"]
        if self.scoring is not None:
            normalized = _collapse_and_normalize(residual, pre_mix, self.weights.norm, eps)
            self.scoring(normalized)
            hidden = normalized[samples]
        else:
            hidden = _collapse_and_normalize(
                residual, pre_mix, self.weights.norm, eps, samples=None if self.compact_head else samples
            )
        logits = self.head(hidden, row_indices=samples if (self.compact_head and not self.compact_logits) else None)
        if self.mode != "verify":
            if self.compact_head and not self.compact_logits:
                hidden = hidden[samples]
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
        context_angles = (
            indices.angles.get((False, 0))
            if self.mode == "verify" and self.packing is None and indices is not None and indices.angles
            else None
        )
        return hidden, logits, auxiliary, (staging, tuple(records), raw_history, context_angles)

    def commit(self, counts, records, metadata, *, hidden=None, last_hidden=None, width=None):
        if self.window_commit is None:
            raise ValueError("accepted decoder commits require verification staging")
        staging, layers, raw_history = records[:3]
        self.window_commit(counts, staging=staging, rows=metadata.state_rows, starts=metadata.starts)
        pending_r2 = [
            (layer.attention.global_kv.compressor, record[1])
            for layer, record in zip(self.layers, layers, strict=True)
            if (
                getattr(layer.attention, "mode", None) == "verify"
                and getattr(layer.attention, "global_kv", None) is not None
                and layer.attention.global_kv.compressor.ratio == 2
            )
        ]
        if len(pending_r2) == 3 and counts.is_cuda:
            commit_compressor_pending_3l(
                tuple(item[0] for item in pending_r2),
                tuple(item[1] for item in pending_r2),
                counts,
                metadata,
            )
        else:
            for layer, record in zip(self.layers, layers, strict=True):
                layer.attention.commit_pending(counts, record, metadata)
        if hidden is not None and last_hidden is not None:
            if hidden.is_cuda and last_hidden.is_cuda and hidden.stride(1) == 1 and last_hidden.stride(1) == 1:
                engram_history = self.pool.region("engram_history")
                torch.library.wrap_triton(_commit_hidden_and_engram_history_kernel)[(counts.numel(),)](
                    metadata.token_ids,
                    metadata.query_start_loc,
                    raw_history,
                    counts,
                    metadata.state_rows,
                    engram_history,
                    hidden,
                    last_hidden,
                    RAW_STRIDE=raw_history.stride(0),
                    EH_STRIDE=engram_history.stride(0),
                    HIDDEN_STRIDE=hidden.stride(0),
                    LAST_HIDDEN_STRIDE=last_hidden.stride(0),
                    TOKENS=metadata.token_ids.numel(),
                    HIDDEN_ROWS=hidden.shape[0],
                    WIDTH=1 if width is None else width,
                    H=hidden.shape[1],
                    COMPACT=bool(self.compact_head),
                    BLOCK=1024,
                    num_warps=4,
                )
            else:
                from ignition.components.state import save_hidden

                self.table_requests.commit(counts, raw_history, metadata)
                b = counts.numel()
                if self.compact_head:
                    idx = (metadata.query_start_loc[:-1] + (counts - 1).clamp_min(0)).long().clamp(0, hidden.shape[0] - 1)
                    selected = hidden[idx]
                else:
                    w = 1 if width is None else width
                    rows = torch.arange(b, device=hidden.device)
                    selected = hidden.view(b, w, hidden.shape[-1])[rows, (counts - 1).long().clamp_min(0)]
                save_hidden(selected, last_hidden, metadata.state_rows, counts > 0)
        else:
            self.table_requests.commit(counts, raw_history, metadata)
