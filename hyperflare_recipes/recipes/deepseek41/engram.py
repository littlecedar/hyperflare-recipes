# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""File-backed FP8 n-gram tables, streamed sharded prefill projection, and residual injection.

Preserves upstream canonical LCM shard partitioning (``EmbeddingHeadPartition`` / ``lcm_shards``)
while cleanly integrating streamed sharded ``wkv`` projection, zero-copy ``views3``
and 2-segment DMA gather, fused permute3+MXFP8 quantization, direct vectorized A2A chunk lookup,
native ``b12x`` CuTe ``engram_mix_blocks4`` / ``fused_post_engram_mix_blocks4``, split L1/L14
request publication, and decode side-stream overlap — all driven by ``DeepSeek41TP3Policy``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
import inspect
import itertools
import weakref

import torch
import triton
import triton.language as tl
from b12x.norm import hyperconnection
from b12x.preparation import PreparedCall
from b12x.sequence import engram

from hyperflare_recipes.components.collectives import (
    ConcurrentAllGather,
    PreparedAllGather,
    PreparedAllToAll,
    PreparedChunkedAllReduce,
    PreparedGatherShards,
    order_barrier,
    readiness_barrier,
    row_shard_surfaces,
)
from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from hyperflare_recipes.components.linear import QuantizedProjection
from ignition.components.engram import (
    EngramInputs,
    PreparedEngramLookup,
    PreparedEngramRequests,
)
from ignition.components.readiness import ReadinessTimings, wait_for_readiness
from ignition.components.state import gather_rows, save_hidden
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.persistent import persistent_copy, persistent_empty, persistent_zeros
from ignition.preparation.runtime_core import FileSource
from ignition.preparation.tuning import declare, register_finalizer
from ignition.progress import phase


def _supports_compact_heads() -> bool:
    return (
        "heads" in inspect.signature(EngramInputs.allocate).parameters
        and "head_indices" in inspect.signature(PreparedEngramRequests.__init__).parameters
    )


def _supports_advisory_prefetch() -> bool:
    return hasattr(PreparedEngramRequests, "publish_lookahead")


def _b12x_engram_mix_blocks4_fn():
    """Probe ``b12x.norm.hyperconnection.engram_mix_blocks4``; return callable or None."""
    try:
        from b12x.norm import hyperconnection as _hc
    except Exception:
        return None
    supports = getattr(_hc, "supports_engram_mix_blocks4", None)
    if callable(supports):
        try:
            if not supports():
                return None
        except Exception:
            return None
    fn = getattr(_hc, "engram_mix_blocks4", None)
    return fn if callable(fn) else None


def _runtime_supports_scratch_views(runtime) -> bool:
    return bool(
        callable(getattr(runtime, "all_gather_to_scratch", None))
        and callable(getattr(runtime, "release_all_gather_scratch", None))
    )


def _runtime_supports_segmented_all_gather(runtime) -> bool:
    if runtime is None:
        return False
    probe = getattr(runtime, "supports_segmented_all_gather", None)
    if callable(probe):
        try:
            if not probe():
                return False
        except Exception:
            return False
    elif probe is not True:
        return False
    return bool(callable(getattr(runtime, "all_gather_segments_to_scratch", None)))


def _select_engram_dual_proj_rows(shard_rows: int, chunk_cap: int) -> int:
    """Choose the prepared row count for ``stream_project_dual`` GEMMs."""
    dual_rows = 2 * shard_rows
    if chunk_cap <= 0 or chunk_cap >= dual_rows:
        return dual_rows
    if chunk_cap >= shard_rows:
        return shard_rows
    if shard_rows % chunk_cap == 0:
        return chunk_cap
    for cand in range((chunk_cap // 128) * 128, 0, -128):
        if shard_rows % cand == 0:
            return cand
    return shard_rows


def _select_engram_proj_blocks(
    out_features: int,
    m_tiles: int,
    in_features: int,
    scale_bytes: int,
    shard_capacity: int,
    min_blocks: int,
    *,
    packed: bool = False,
) -> int:
    """Pick smallest divisor ``K >= min_blocks`` of ``m_tiles`` whose block vals & scales fit ``shard_capacity``."""
    if min_blocks <= 1 or m_tiles <= 1 or out_features % m_tiles != 0:
        return 1
    for k in range(min_blocks, m_tiles + 1):
        if m_tiles % k != 0 or out_features % k != 0 or scale_bytes % k != 0:
            continue
        v_bytes = (out_features // k) * in_features
        s_bytes = scale_bytes // k
        fits = (v_bytes + s_bytes <= shard_capacity) if packed else (v_bytes <= shard_capacity and s_bytes <= shard_capacity)
        if v_bytes % 512 == 0 and s_bytes % 512 == 0 and fits:
            return k
    return 1


@dataclass(frozen=True)
class LookaheadInputs:
    """Upcoming prefill-chunk token window consumed by graph-driven advisory prefetch."""

    lookahead_token_ids: torch.Tensor
    lookahead_query_lengths: torch.Tensor

    @classmethod
    def allocate(cls, tokens, capacity, device):
        return cls(
            torch.zeros(tokens, dtype=torch.int64, device=device),
            torch.zeros(capacity, dtype=torch.int32, device=device),
        )

    def buffers(self):
        return {
            "lookahead_token_ids": self.lookahead_token_ids,
            "lookahead_query_lengths": self.lookahead_query_lengths,
        }


@dataclass(frozen=True)
class Tables:
    geometry: object
    token_map: tuple[int, ...]
    sources: dict
    inputs: dict
    mailboxes: dict
    sequence: torch.Tensor
    shard: object
    row_mapping: dict
    columns: torch.Tensor
    readiness_runtime: object = None
    prefetch_mailboxes: dict = field(default_factory=dict)
    lcm_shards: int | None = None
    staging_hosts: dict = field(default_factory=dict)
    share_token_map: bool = False
    no_readiness_barrier: bool = False

    @property
    def staged_heads(self) -> int:
        if self.inputs:
            return next(iter(self.inputs.values())).hashes.shape[1]
        if _supports_compact_heads() and self.shard.world_size > 1 and 24 % self.shard.world_size == 0:
            return 24 // self.shard.world_size
        return 24

    def local_heads(self, rank=None) -> tuple[int, ...]:
        """Canonical LCM-bucket ordered head indices owned by ``rank``."""
        rank = self.shard.rank if rank is None else rank
        return EmbeddingHeadPartition.rank_heads(24, rank, self.shard.world_size, lcm_shards=self.lcm_shards)

    @classmethod
    def prepare(
        cls,
        manifest,
        config,
        *,
        tokens,
        device,
        sequence,
        frame,
        host_allocator,
        progress=None,
        shard=None,
        lcm_shards=None,
        extra_readiness_intervals=0,
        policy=None,
        engram_staging_host: bool | None = None,
        share_token_map: bool | None = None,
        no_readiness_barrier: bool | None = None,
    ):
        from transformers import PreTrainedTokenizerFast
        from hyperflare_recipes.components.parallel import TensorParallelShard

        shard = shard or TensorParallelShard(0, 1)
        if engram_staging_host is None:
            engram_staging_host = bool(policy.memory.engram_staging_host) if policy is not None else False
        if share_token_map is None:
            share_token_map = bool(policy.memory.share_engram_token_map) if policy is not None else False
        if no_readiness_barrier is None:
            no_readiness_barrier = bool(policy.prefill.engram_no_readiness_barrier) if policy is not None else False

        tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(manifest.metadata_path / "tokenizer.json"))
        token_map, size = engram.build_compressed_token_map(tokenizer)
        text = config.text
        if size != text["engram_compressed_vocab_size"]:
            raise ValueError(f"Engram compressed vocabulary differs: {size}")
        geometry = engram.build_geometry(
            layer_ids=tuple(text["engram_layer_ids"]),
            base_table_size=text["engram_vocab_size"],
            compressed_vocab_size=size,
        )
        if geometry.num_embeddings != tuple(text["engram_num_embeddings"]):
            raise ValueError("Engram hash geometry differs from checkpoint tables")
        compact_heads = _supports_compact_heads() and shard.world_size > 1 and 24 % shard.world_size == 0
        staged_heads = 24 // shard.world_size if compact_heads else 24
        advisory_prefetch = _supports_advisory_prefetch()
        sources, inputs, mailboxes, prefetch_mailboxes, row_mapping, staging_hosts = {}, {}, {}, {}, {}, {}
        timings = ReadinessTimings.allocate(frame, len(geometry.layer_ids) + extra_readiness_intervals)
        with phase(progress, "Prepare embedding tables") as stage:
            for index, layer in enumerate(geometry.layer_ids):
                rows = geometry.num_embeddings[index]
                pair = []
                for suffix, columns, dtype in (("weight", 256, "F8_E4M3"), ("scale", 8, "F8_E8M0")):
                    name = f"layers.{layer}.engram.embed.{suffix}"
                    metadata = manifest.tensors[name]
                    if metadata.shape != (rows, columns) or metadata.dtype != dtype:
                        raise ValueError(f"{name}: invalid Engram table geometry or dtype")
                    pair.append(FileSource(manifest.snapshot / metadata.shard, metadata.offset, rows * columns))
                sources[layer] = tuple(pair)
                partition = EmbeddingHeadPartition.for_rank(
                    geometry.offsets[index], rows, shard.rank, shard.world_size, lcm_shards=lcm_shards
                )
                row_mapping[layer] = torch.tensor(partition.row_mapping, dtype=torch.int64, device=device)
                if engram_staging_host and host_allocator is not None:
                    w_host = host_allocator(f"engram_{layer}_weights", (tokens * staged_heads, 256), torch.uint8)
                    w_host.host_view.zero_()
                    s_host = host_allocator(f"engram_{layer}_scales", (tokens * staged_heads, 8), torch.uint8)
                    s_host.host_view.zero_()
                    staging_hosts[layer] = (w_host, s_host)
                    hashes = persistent_zeros((tokens, staged_heads), torch.int64, device).fill_(-1)
                    ready = torch.cuda.Event(external=True)
                    if torch.device(device).type == "cuda":
                        ready.record(torch.cuda.current_stream(device))
                    inputs[layer] = EngramInputs(w_host.device_view, s_host.device_view, hashes, ready, timings, index)
                elif compact_heads:
                    inputs[layer] = EngramInputs.allocate(
                        tokens, device, timings=timings, interval=index, heads=staged_heads
                    )
                else:
                    inputs[layer] = EngramInputs.allocate(tokens, device, timings=timings, interval=index)
                mailboxes[layer] = host_allocator(f"engram_{layer}_requests", (tokens * staged_heads + 1,), torch.int64)
                mailboxes[layer].host_view.zero_()
                if advisory_prefetch:
                    prefetch_mailboxes[layer] = host_allocator(
                        f"engram_{layer}_prefetch", (tokens * staged_heads + 2,), torch.int64
                    )
                    prefetch_mailboxes[layer].host_view.zero_()
            stage.update(
                f"{sum(source.nbytes for pair in sources.values() for source in pair) / (1 << 30):.1f} GiB in checkpoint spans"
            )
        rank_heads = EmbeddingHeadPartition.rank_heads(24, shard.rank, shard.world_size, lcm_shards=lcm_shards)
        columns = persistent_copy(
            torch.tensor([head * 256 + column for head in rank_heads for column in range(256)], dtype=torch.int64, device=device)
        )
        return cls(
            geometry,
            tuple(token_map),
            sources,
            inputs,
            mailboxes,
            sequence,
            shard,
            row_mapping,
            columns,
            prefetch_mailboxes=prefetch_mailboxes,
            lcm_shards=lcm_shards,
            staging_hosts=staging_hosts,
            share_token_map=bool(share_token_map),
            no_readiness_barrier=bool(no_readiness_barrier),
        )

    @cached_property
    def device_token_map(self):
        device = next(iter(self.inputs.values())).hashes.device
        return persistent_copy(torch.tensor(self.token_map, dtype=torch.int64, device=device))

    @property
    def timings(self):
        return next(iter(self.inputs.values())).timings

    @cached_property
    def device_hash_geometry(self):
        device = next(iter(self.inputs.values())).hashes.device
        multipliers = persistent_copy(torch.tensor(self.geometry.multipliers, dtype=torch.int64, device=device))
        primes = persistent_copy(torch.tensor(self.geometry.primes, dtype=torch.int64, device=device))
        offsets = persistent_copy(torch.tensor(self.geometry.offsets, dtype=torch.int64, device=device))
        return multipliers, primes, offsets

    def buffers(self):
        return {
            **{name: tensor for layer, inputs in self.inputs.items() for name, tensor in inputs.buffers(layer).items()},
            **{f"engram_{layer}_requests": mailbox.device_view for layer, mailbox in self.mailboxes.items()},
            **{f"engram_{layer}_prefetch": mailbox.device_view for layer, mailbox in self.prefetch_mailboxes.items()},
            **next(iter(self.inputs.values())).timings.buffers(),
        }

    def events(self):
        return {f"engram_{layer}_ready": inputs.ready.cuda_event for layer, inputs in self.inputs.items()}

    def resident_catalog(self):
        """Source spans and native bindings for shared RAM delivery without core export."""
        staged_heads = self.staged_heads
        return {
            "vocabulary": len(self.token_map),
            "tables": [
                {
                    "planes": [
                        {
                            "segments": [
                                {
                                    "path": str(source.path),
                                    "offset": source.offset + first * row_bytes,
                                    "nbytes": (last - first) * row_bytes,
                                }
                                for first, last in partition.source_rows
                            ],
                            "row_bytes": row_bytes,
                        }
                        for source, row_bytes in zip(self.sources[layer], (256, 8), strict=True)
                    ],
                    "heads": staged_heads,
                    "weights": f"engram_{layer}_weights",
                    "scales": f"engram_{layer}_scales",
                    "hashes": f"engram_{layer}_hashes",
                    "event": f"engram_{layer}_ready",
                    "request": f"engram_{layer}_requests",
                }
                for ordinal, layer in enumerate(self.geometry.layer_ids)
                for partition in (self.partition(ordinal, self.shard.rank),)
            ],
        }

    def partition(self, ordinal, rank):
        return EmbeddingHeadPartition.for_rank(
            self.geometry.offsets[ordinal],
            self.geometry.num_embeddings[ordinal],
            rank,
            self.shard.world_size,
            lcm_shards=self.lcm_shards,
        )

    def export_metadata(self):
        """Describe table geometry and checkpoint spans for native publication (preserving LCM buckets)."""
        buckets = EmbeddingHeadPartition.resolve_lcm_shards(24, self.shard.world_size, self.lcm_shards)
        buckets_per_rank = buckets // self.shard.world_size
        tables = []
        for ordinal, layer in enumerate(self.geometry.layer_ids):
            table = dict(
                layer=layer,
                rows=self.geometry.num_embeddings[ordinal],
                embedding_width=256,
                scale_block=32,
                encoding="FP8_E4M3_E8M0",
                weight_buffer=f"engram_{layer}_weights",
                scale_buffer=f"engram_{layer}_scales",
                hash_buffer=f"engram_{layer}_hashes",
                ready_event=f"engram_{layer}_ready",
                request_buffer=f"engram_{layer}_requests",
                **({"prefetch_buffer": f"engram_{layer}_prefetch"} if layer in self.prefetch_mailboxes else {}),
            )
            offsets = [0] * 24
            first = 0
            shards = []
            for bucket, partition in enumerate(
                EmbeddingHeadPartition.lcm_buckets(
                    self.geometry.offsets[ordinal],
                    self.geometry.num_embeddings[ordinal],
                    buckets,
                )
            ):
                for head in partition.heads:
                    offsets[head] = first + partition.row_mapping[head][2]
                planes = dict(rank=bucket // buckets_per_rank, first_row=first, rows=partition.rows)
                for name, source, width in zip(("weights", "scales"), self.sources[layer], (256, 8), strict=True):
                    planes[name] = [
                        dict(path=str(source.path), offset=source.offset + start * width, nbytes=(end - start) * width)
                        for start, end in partition.source_rows
                    ]
                if buckets == 1:
                    table.update(weights=planes["weights"], scales=planes["scales"])
                else:
                    shards.append(planes)
                first += partition.rows
            table["hash"] = dict(
                method="XOR_MODULO",
                orders=[order for order in (2, 3, 4) for _ in range(8)],
                multipliers=list(self.geometry.multipliers[ordinal]),
                primes=list(self.geometry.primes[ordinal]),
                offsets=offsets,
            )
            if shards:
                table["shards"] = shards
            tables.append(table)
        return dict(
            token_map=list(self.token_map),
            pad_token_id=2,
            compressed_vocabulary=self.geometry.compressed_vocab_size,
            tables=tables,
        )


@triton.jit
def _engram_hash_copy_kernel(
    token_ids_ptr,
    query_start_loc_ptr,
    seq_starts_ptr,
    raw_history_ptr,
    num_seqs_ptr,
    num_tokens_ptr,
    token_map_ptr,
    mult0_ptr,
    primes0_ptr,
    offsets0_ptr,
    remap0_ptr,
    hashes0_ptr,
    mailbox0_ptr,
    mult1_ptr,
    primes1_ptr,
    offsets1_ptr,
    remap1_ptr,
    hashes1_ptr,
    mailbox1_ptr,
    head_indices_ptr,
    V: tl.constexpr,
    PAD: tl.constexpr,
    STAGED_HEADS: tl.constexpr,
    HAS_HEAD_INDICES: tl.constexpr,
    TWO_LAYERS: tl.constexpr,
    HAS_REMAP0: tl.constexpr,
    HAS_REMAP1: tl.constexpr,
):
    """Deduplicated token compression, request-id search, history lookup, XOR-mod hashing, and mailbox write."""
    t = tl.program_id(0)
    num_tokens = tl.load(num_tokens_ptr).to(tl.int32)
    num_seqs = tl.load(num_seqs_ptr).to(tl.int32)
    live_tok = t < num_tokens

    low = tl.zeros((), tl.int32)
    high = tl.maximum(num_seqs, 1)
    while low + 1 < high:
        middle = (low + high) // 2
        start_m = tl.load(query_start_loc_ptr + middle, mask=live_tok, other=0).to(tl.int32)
        low = tl.where(start_m <= t, middle, low)
        high = tl.where(start_m <= t, high, middle)
    req = tl.where(live_tok & (num_seqs > 0), low, -1)
    live = live_tok & (req >= 0)

    q_start = tl.load(query_start_loc_ptr + req, mask=live, other=0).to(tl.int32)
    q_rel = t - q_start
    req_start = tl.load(seq_starts_ptr + req, mask=live, other=0).to(tl.int64)

    blocked = tl.full((), False, tl.int1)

    for lag in tl.static_range(4):
        src_rel = q_rel - lag
        from_q = src_rel >= 0
        q_idx = q_start + src_rel
        raw_q = tl.load(token_ids_ptr + q_idx.to(tl.int64), mask=live & from_q, other=-1).to(tl.int64)
        in_vq = (raw_q >= 0) & (raw_q < V)
        q_val = tl.load(token_map_ptr + raw_q, mask=live & from_q & in_vq, other=-1)
        h_idx = 3 + src_rel
        in_h = live & (~from_q) & (h_idx >= 0)
        raw_h = tl.load(raw_history_ptr + req.to(tl.int64) * 3 + h_idx.to(tl.int64), mask=in_h, other=2).to(tl.int64)
        raw_h = tl.where(h_idx.to(tl.int64) >= 3 - req_start, raw_h, 2)
        in_vh = (raw_h >= 0) & (raw_h < V)
        h_val = tl.load(token_map_ptr + raw_h, mask=in_h & in_vh, other=-1)
        src = tl.where(from_q, q_val, h_val)
        blocked = blocked | (src == -1)
        val = tl.where(blocked, PAD, src).to(tl.int64)
        if lag == 0:
            v0 = val
        elif lag == 1:
            v1 = val
        elif lag == 2:
            v2 = val
        else:
            v3 = val

    slot = tl.arange(0, 32)
    hm = slot < STAGED_HEADS
    if HAS_HEAD_INDICES:
        h = tl.load(head_indices_ptr + slot, mask=hm, other=0)
    else:
        h = slot
    out_off = t.to(tl.int64) * STAGED_HEADS + slot

    m0 = tl.load(mult0_ptr + 0)
    m1 = tl.load(mult0_ptr + 1)
    m2 = tl.load(mult0_ptr + 2)
    m3 = tl.load(mult0_ptr + 3)
    mix2 = (v0 * m0) ^ (v1 * m1)
    mix3 = mix2 ^ (v2 * m2)
    mix4 = mix3 ^ (v3 * m3)
    mixed = tl.where(h < 8, mix2, tl.where(h < 16, mix3, mix4))
    prime = tl.load(primes0_ptr + h, mask=hm, other=1)
    rem = mixed % prime
    rem = tl.where(rem < 0, rem + prime, rem)
    res = tl.where(live, rem + tl.load(offsets0_ptr + h, mask=hm, other=0), -1)
    if HAS_REMAP0:
        rs = tl.load(remap0_ptr + h * 3 + 0, mask=hm, other=0)
        re = tl.load(remap0_ptr + h * 3 + 1, mask=hm, other=0)
        rd = tl.load(remap0_ptr + h * 3 + 2, mask=hm, other=-1)
        res = tl.where((rd >= 0) & (res >= rs) & (res < re), res - rs + rd, -1)
    tl.store(hashes0_ptr + out_off, res, mask=hm)
    tl.store(mailbox0_ptr + out_off, res, mask=hm)

    if TWO_LAYERS:
        m0 = tl.load(mult1_ptr + 0)
        m1 = tl.load(mult1_ptr + 1)
        m2 = tl.load(mult1_ptr + 2)
        m3 = tl.load(mult1_ptr + 3)
        mix2 = (v0 * m0) ^ (v1 * m1)
        mix3 = mix2 ^ (v2 * m2)
        mix4 = mix3 ^ (v3 * m3)
        mixed = tl.where(h < 8, mix2, tl.where(h < 16, mix3, mix4))
        prime = tl.load(primes1_ptr + h, mask=hm, other=1)
        rem = mixed % prime
        rem = tl.where(rem < 0, rem + prime, rem)
        res = tl.where(live, rem + tl.load(offsets1_ptr + h, mask=hm, other=0), -1)
        if HAS_REMAP1:
            rs = tl.load(remap1_ptr + h * 3 + 0, mask=hm, other=0)
            re = tl.load(remap1_ptr + h * 3 + 1, mask=hm, other=0)
            rd = tl.load(remap1_ptr + h * 3 + 2, mask=hm, other=-1)
            res = tl.where((rd >= 0) & (res >= rs) & (res < re), res - rs + rd, -1)
        tl.store(hashes1_ptr + out_off, res, mask=hm)
        tl.store(mailbox1_ptr + out_off, res, mask=hm)


@triton.jit
def _publish_mailboxes_kernel(
    mailbox0_ptr,
    mailbox1_ptr,
    sequence_ptr,
    FLAG0: tl.constexpr,
    FLAG1: tl.constexpr,
    TWO_LAYERS: tl.constexpr,
):
    value = tl.load(sequence_ptr)
    tl.atomic_xchg(mailbox0_ptr + FLAG0, value, sem="release", scope="sys")
    if TWO_LAYERS:
        tl.atomic_xchg(mailbox1_ptr + FLAG1, value, sem="release", scope="sys")


@torch.library.custom_op("flare::engram_table_requests_1l", mutates_args=("hashes0", "mailbox0"))
def _engram_table_requests_1l(
    token_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_starts: torch.Tensor,
    raw_history: torch.Tensor,
    live_counts: torch.Tensor,
    token_map: torch.Tensor,
    sequence: torch.Tensor,
    mult0: torch.Tensor,
    primes0: torch.Tensor,
    offsets0: torch.Tensor,
    remap0: torch.Tensor | None,
    hashes0: torch.Tensor,
    mailbox0: torch.Tensor,
    head_indices: torch.Tensor | None,
    pad_id: int,
) -> None:
    tokens = token_ids.numel()
    staged_heads = hashes0.shape[1]
    has_remap0 = remap0 is not None
    has_heads = head_indices is not None
    rm0 = remap0 if has_remap0 else hashes0
    hi = head_indices if has_heads else hashes0
    _engram_hash_copy_kernel[(tokens,)](
        token_ids,
        query_start_loc,
        seq_starts,
        raw_history,
        live_counts[1:],
        live_counts[:1],
        token_map,
        mult0,
        primes0,
        offsets0,
        rm0,
        hashes0,
        mailbox0,
        mult0,
        primes0,
        offsets0,
        rm0,
        hashes0,
        mailbox0,
        hi,
        V=token_map.numel(),
        PAD=pad_id,
        STAGED_HEADS=staged_heads,
        HAS_HEAD_INDICES=has_heads,
        TWO_LAYERS=False,
        HAS_REMAP0=has_remap0,
        HAS_REMAP1=False,
        num_warps=1,
    )
    flag0 = mailbox0.numel() - 1
    _publish_mailboxes_kernel[(1,)](
        mailbox0, mailbox0, sequence, FLAG0=flag0, FLAG1=flag0, TWO_LAYERS=False, num_warps=1
    )


@_engram_table_requests_1l.register_fake
def _engram_table_requests_1l_fake(
    token_ids, query_start_loc, seq_starts, raw_history, live_counts, token_map, sequence,
    mult0, primes0, offsets0, remap0, hashes0, mailbox0, head_indices, pad_id,
) -> None:
    pass


@torch.library.custom_op("flare::engram_table_requests_1l_ordered", mutates_args=("hashes0", "mailbox0"))
def _engram_table_requests_1l_ordered(
    token_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_starts: torch.Tensor,
    raw_history: torch.Tensor,
    live_counts: torch.Tensor,
    token_map: torch.Tensor,
    sequence: torch.Tensor,
    mult0: torch.Tensor,
    primes0: torch.Tensor,
    offsets0: torch.Tensor,
    remap0: torch.Tensor | None,
    hashes0: torch.Tensor,
    mailbox0: torch.Tensor,
    head_indices: torch.Tensor | None,
    pad_id: int,
    anchor: torch.Tensor,
) -> None:
    del anchor
    _engram_table_requests_1l(
        token_ids, query_start_loc, seq_starts, raw_history, live_counts, token_map, sequence,
        mult0, primes0, offsets0, remap0, hashes0, mailbox0, head_indices, pad_id,
    )


@_engram_table_requests_1l_ordered.register_fake
def _engram_table_requests_1l_ordered_fake(
    token_ids, query_start_loc, seq_starts, raw_history, live_counts, token_map, sequence,
    mult0, primes0, offsets0, remap0, hashes0, mailbox0, head_indices, pad_id, anchor,
) -> None:
    pass


@torch.library.custom_op("flare::engram_table_requests_2l", mutates_args=("hashes0", "mailbox0", "hashes1", "mailbox1"))
def _engram_table_requests_2l(
    token_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_starts: torch.Tensor,
    raw_history: torch.Tensor,
    live_counts: torch.Tensor,
    token_map: torch.Tensor,
    sequence: torch.Tensor,
    mult0: torch.Tensor,
    primes0: torch.Tensor,
    offsets0: torch.Tensor,
    remap0: torch.Tensor | None,
    hashes0: torch.Tensor,
    mailbox0: torch.Tensor,
    mult1: torch.Tensor,
    primes1: torch.Tensor,
    offsets1: torch.Tensor,
    remap1: torch.Tensor | None,
    hashes1: torch.Tensor,
    mailbox1: torch.Tensor,
    head_indices: torch.Tensor | None,
    pad_id: int,
) -> None:
    tokens = token_ids.numel()
    staged_heads = hashes0.shape[1]
    has_remap0 = remap0 is not None
    has_remap1 = remap1 is not None
    has_heads = head_indices is not None
    rm0 = remap0 if has_remap0 else hashes0
    rm1 = remap1 if has_remap1 else hashes1
    hi = head_indices if has_heads else hashes0
    _engram_hash_copy_kernel[(tokens,)](
        token_ids,
        query_start_loc,
        seq_starts,
        raw_history,
        live_counts[1:],
        live_counts[:1],
        token_map,
        mult0,
        primes0,
        offsets0,
        rm0,
        hashes0,
        mailbox0,
        mult1,
        primes1,
        offsets1,
        rm1,
        hashes1,
        mailbox1,
        hi,
        V=token_map.numel(),
        PAD=pad_id,
        STAGED_HEADS=staged_heads,
        HAS_HEAD_INDICES=has_heads,
        TWO_LAYERS=True,
        HAS_REMAP0=has_remap0,
        HAS_REMAP1=has_remap1,
        num_warps=1,
    )
    _publish_mailboxes_kernel[(1,)](
        mailbox0,
        mailbox1,
        sequence,
        FLAG0=mailbox0.numel() - 1,
        FLAG1=mailbox1.numel() - 1,
        TWO_LAYERS=True,
        num_warps=1,
    )


@_engram_table_requests_2l.register_fake
def _engram_table_requests_2l_fake(
    token_ids, query_start_loc, seq_starts, raw_history, live_counts, token_map, sequence,
    mult0, primes0, offsets0, remap0, hashes0, mailbox0,
    mult1, primes1, offsets1, remap1, hashes1, mailbox1, head_indices, pad_id,
) -> None:
    pass


class PreparedTableRequests:
    def __init__(self, tables, metadata, pool, *, session, name, lookahead_inputs=None, split_publish: bool = True):
        self.pool = pool
        self.token_map = tables.device_token_map
        self.sequence = tables.sequence
        self.pad_id = int(tables.token_map[2])
        self.lookahead_inputs = lookahead_inputs
        tokens = metadata.token_ids.numel()
        self.tokens = tokens
        self.staged_heads = tables.staged_heads
        device = metadata.token_ids.device
        self.layer_ids = tuple(tables.inputs.keys())
        self.operations = ()
        self.lookahead_ops = ()
        self.layer_pairs = ()
        self.layer_specs = ()
        self.head_indices = None
        self.supports_split_publish = False

        def _build_prepared_ops(op_prefix):
            history = torch.zeros((metadata.starts.numel(), 3), dtype=torch.int64, device=device)
            shared_token_map = tables.device_token_map if getattr(tables, "share_token_map", False) else None
            ops = []
            mbs = []
            req_params = inspect.signature(PreparedEngramRequests.__init__).parameters
            for ordinal, (layer, inputs) in enumerate(tables.inputs.items()):
                extra = (
                    {"head_indices": tables.partition(ordinal, tables.shard.rank).heads}
                    if inputs.hashes.shape[1] < 24
                    else {}
                )
                if shared_token_map is not None and "shared_token_map" in req_params:
                    extra["shared_token_map"] = shared_token_map
                row_mapping = None if not tables.row_mapping else tables.row_mapping.get(layer)
                ops.append(
                    PreparedEngramRequests(
                        inputs,
                        metadata.token_ids,
                        metadata.query_start_loc,
                        history,
                        metadata.live_counts,
                        tables.mailboxes[layer].device_view,
                        tables.sequence,
                        layer=layer,
                        token_map=tables.token_map,
                        geometry=tables.geometry,
                        session=session,
                        name=f"{op_prefix}.{layer}",
                        row_mapping=row_mapping,
                        **extra,
                    ).functional()
                )
                mailbox = tables.prefetch_mailboxes.get(layer)
                mbs.append(None if mailbox is None else mailbox.device_view)
            return tuple(ops), tuple(mbs)

        if device.type != "cuda":
            ops, mbs = _build_prepared_ops(name)
            self.operations = ops
            self.lookahead_ops = tuple((op, mb) for op, mb in zip(ops, mbs, strict=True) if mb is not None)
            self.supports_split_publish = len(ops) >= 2
            return
        if lookahead_inputs is not None and any(tables.prefetch_mailboxes.get(layer) is not None for layer in tables.inputs):
            ops, mbs = _build_prepared_ops(f"{name}.lookahead")
            self.lookahead_ops = tuple((op, mb) for op, mb in zip(ops, mbs, strict=True) if mb is not None)
        multipliers, primes, offsets = tables.device_hash_geometry
        layer_specs = []
        staged_heads = None
        for ordinal, (layer, inputs) in enumerate(tables.inputs.items()):
            idx = tables.geometry.layer_ids.index(layer)
            hashes = inputs.hashes[:tokens]
            if hashes.ndim != 2 or not 1 <= hashes.shape[1] <= 24:
                raise ValueError("Engram requests require between 1 and 24 staged heads")
            if staged_heads is None:
                staged_heads = hashes.shape[1]
                if staged_heads < 24:
                    heads = tables.partition(ordinal, tables.shard.rank).heads
                    if len(heads) != staged_heads:
                        raise ValueError("head_indices must match staged head width")
                    self.head_indices = persistent_copy(torch.tensor(heads, dtype=torch.int64, device=device))
            elif hashes.shape[1] != staged_heads:
                raise ValueError("Engram layers must share staged head width")
            mailbox = tables.mailboxes[layer].device_view
            if mailbox.ndim != 1 or mailbox.shape[0] < tokens * staged_heads + 1:
                raise ValueError("Engram request mailbox must hold tokens * staged_heads entries plus sequence flag")
            row_mapping = None if not tables.row_mapping else tables.row_mapping.get(layer)
            if row_mapping is not None and (
                row_mapping.shape != (24, 3) or row_mapping.dtype != torch.int64 or row_mapping.device != device
            ):
                raise ValueError("embedding row mapping must have int64 source bounds and a destination per head")
            layer_specs.append((multipliers[idx], primes[idx], offsets[idx], row_mapping, hashes, mailbox))
        self.layer_specs = tuple(layer_specs)
        self.layer_pairs = tuple(tuple(layer_specs[i : i + 2]) for i in range(0, len(layer_specs), 2))
        self.supports_split_publish = len(self.layer_specs) >= 2
        rows = metadata.starts.numel()
        starts_dtype = metadata.starts.dtype

        def warm():
            if device.type != "cuda" or not self.layer_pairs:
                return
            with torch.cuda.device(device):
                tok = torch.empty((tokens,), dtype=torch.int64, device=device)
                qsl = torch.empty((rows + 1,), dtype=torch.int32, device=device)
                st = torch.empty((rows,), dtype=starts_dtype, device=device)
                rh = torch.empty((rows, 3), dtype=torch.int64, device=device)
                lc = torch.empty((2,), dtype=torch.int32, device=device)
                has_heads = self.head_indices is not None
                for pair in self.layer_pairs:
                    two = len(pair) == 2
                    m0, p0, o0, r0, h0, mb0 = pair[0]
                    has_r0 = r0 is not None
                    rm0 = r0 if has_r0 else h0
                    hi = self.head_indices if has_heads else h0
                    if two:
                        m1, p1, o1, r1, h1, mb1 = pair[1]
                        has_r1 = r1 is not None
                        rm1 = r1 if has_r1 else h1
                    else:
                        m1, p1, o1, rm1, h1, mb1 = m0, p0, o0, rm0, h0, mb0
                        has_r1 = False
                    compiled = _engram_hash_copy_kernel.warmup(
                        tok, qsl, st, rh, lc[1:], lc[:1], self.token_map,
                        m0, p0, o0, rm0, h0, mb0, m1, p1, o1, rm1, h1, mb1, hi,
                        V=self.token_map.numel(), PAD=self.pad_id, STAGED_HEADS=h0.shape[1],
                        HAS_HEAD_INDICES=has_heads, TWO_LAYERS=two, HAS_REMAP0=has_r0, HAS_REMAP1=has_r1,
                        grid=(tokens,), num_warps=1,
                    )
                    compiled._init_handles()
                    pub = _publish_mailboxes_kernel.warmup(
                        mb0, mb1, self.sequence, FLAG0=mb0.numel() - 1, FLAG1=mb1.numel() - 1,
                        TWO_LAYERS=two, grid=(1,), num_warps=1,
                    )
                    pub._init_handles()
                if len(self.layer_specs) >= 2 and split_publish:
                    for m0, p0, o0, r0, h0, mb0 in self.layer_specs:
                        has_r0 = r0 is not None
                        rm0 = r0 if has_r0 else h0
                        hi = self.head_indices if has_heads else h0
                        c1 = _engram_hash_copy_kernel.warmup(
                            tok, qsl, st, rh, lc[1:], lc[:1], self.token_map,
                            m0, p0, o0, rm0, h0, mb0, m0, p0, o0, rm0, h0, mb0, hi,
                            V=self.token_map.numel(), PAD=self.pad_id, STAGED_HEADS=h0.shape[1],
                            HAS_HEAD_INDICES=has_heads, TWO_LAYERS=False, HAS_REMAP0=has_r0, HAS_REMAP1=False,
                            grid=(tokens,), num_warps=1,
                        )
                        c1._init_handles()
                        p1 = _publish_mailboxes_kernel.warmup(
                            mb0, mb0, self.sequence, FLAG0=mb0.numel() - 1, FLAG1=mb0.numel() - 1,
                            TWO_LAYERS=False, grid=(1,), num_warps=1,
                        )
                        p1._init_handles()

        register_finalizer(session, warm)

    def _publish_lookahead(self, metadata, raw_history):
        m = metadata
        if self.lookahead_inputs is None or not self.lookahead_ops:
            return
        columns = torch.arange(3, device=m.starts.device)
        rows = m.starts.numel()
        la_tokens = self.lookahead_inputs.lookahead_token_ids[: self.tokens]
        la_lengths = torch.where(m.lengths > 0, self.lookahead_inputs.lookahead_query_lengths[:rows], 0).clamp(
            0, self.tokens
        )
        la_ends = la_lengths.cumsum(0).clamp(max=self.tokens).to(torch.int32)
        la_qsl = torch.cat((torch.zeros(1, dtype=torch.int32, device=m.starts.device), la_ends))
        la_live_seqs = torch.where(la_ends[-1:] > 0, rows, 0).to(torch.int32)
        la_live_counts = torch.cat((la_ends[-1:], la_live_seqs))
        la_live_rows = la_ends[-1:].to(torch.int64) * self.staged_heads
        relative = m.lengths[:, None].long() + columns - 3
        indices = (m.query_start_loc[:-1, None] + relative).clamp(0, m.token_ids.numel() - 1)
        next_raw = torch.where(relative >= 0, m.token_ids[indices], raw_history.gather(1, (relative + 3).clamp(0, 2)))
        next_starts = m.starts.long() + m.lengths.long()
        next_raw = torch.where(columns >= 3 - next_starts[:, None], next_raw, 2)
        next_text = (next_raw >= 0) & (next_raw < self.token_map.numel())
        next_history = torch.where(next_text, self.token_map[next_raw.clamp(0, self.token_map.numel() - 1)], -1)
        for operation, mailbox in self.lookahead_ops:
            operation.publish_lookahead(la_tokens, la_qsl, next_history, la_live_counts, la_live_rows, mailbox)

    def _map_history(self, metadata, raw_history):
        columns = torch.arange(3, device=metadata.starts.device)
        raw = torch.where(columns >= 3 - metadata.starts[:, None].long(), raw_history, 2)
        text = (raw >= 0) & (raw < self.token_map.numel())
        return torch.where(text, self.token_map[raw.clamp(0, self.token_map.numel() - 1)], -1)

    def __call__(self, metadata):
        m = metadata
        raw_history = torch.empty((m.starts.numel(), 3), dtype=torch.int64, device=m.starts.device)
        gather_rows(self.pool.region("engram_history"), m.state_rows, raw_history)
        self._publish_lookahead(m, raw_history)
        if self.operations:
            history = self._map_history(m, raw_history)
            for operation in self.operations:
                operation(m.token_ids, m.query_start_loc, history, m.live_counts)
            return raw_history
        for pair in self.layer_pairs:
            if len(pair) == 2:
                (m0, p0, o0, r0, h0, mb0), (m1, p1, o1, r1, h1, mb1) = pair
                _engram_table_requests_2l(
                    m.token_ids, m.query_start_loc, m.starts, raw_history, m.live_counts,
                    self.token_map, self.sequence,
                    m0, p0, o0, r0, h0, mb0, m1, p1, o1, r1, h1, mb1, self.head_indices, self.pad_id,
                )
            else:
                (m0, p0, o0, r0, h0, mb0), = pair
                _engram_table_requests_1l(
                    m.token_ids, m.query_start_loc, m.starts, raw_history, m.live_counts,
                    self.token_map, self.sequence,
                    m0, p0, o0, r0, h0, mb0, self.head_indices, self.pad_id,
                )
        return raw_history

    def publish_first_layer(self, metadata):
        """Publish ONLY the first Engram layer mailbox (L1) before L0."""
        m = metadata
        raw_history = torch.empty((m.starts.numel(), 3), dtype=torch.int64, device=m.starts.device)
        gather_rows(self.pool.region("engram_history"), m.state_rows, raw_history)
        self._publish_lookahead(m, raw_history)
        if self.operations:
            history = self._map_history(m, raw_history)
            self.operations[0](m.token_ids, m.query_start_loc, history, m.live_counts)
            return raw_history
        if self.layer_specs:
            m0, p0, o0, r0, h0, mb0 = self.layer_specs[0]
            _engram_table_requests_1l(
                m.token_ids, m.query_start_loc, m.starts, raw_history, m.live_counts,
                self.token_map, self.sequence,
                m0, p0, o0, r0, h0, mb0, self.head_indices, self.pad_id,
            )
        return raw_history

    def publish_remaining_layers(
        self,
        metadata,
        raw_history,
        anchor: torch.Tensor | None = None,
        *,
        dependencies=(),
    ):
        """Publish deferred Engram layer mailboxes (L14+) after Layer 0 finishes."""
        m = metadata
        order_deps = [d for d in dependencies if isinstance(d, torch.Tensor)]
        if isinstance(anchor, torch.Tensor):
            order_deps.append(anchor)
        if self.operations:
            if len(self.operations) <= 1:
                return
            history = self._map_history(m, raw_history)
            if order_deps:
                order_barrier(history, order_deps)
            for operation in self.operations[1:]:
                operation(m.token_ids, m.query_start_loc, history, m.live_counts)
            return
        if order_deps:
            order_barrier(raw_history, order_deps)
        eff_anchor = anchor if isinstance(anchor, torch.Tensor) else (order_deps[0] if order_deps else None)
        for m0, p0, o0, r0, h0, mb0 in self.layer_specs[1:]:
            if isinstance(eff_anchor, torch.Tensor):
                _engram_table_requests_1l_ordered(
                    m.token_ids, m.query_start_loc, m.starts, raw_history, m.live_counts,
                    self.token_map, self.sequence,
                    m0, p0, o0, r0, h0, mb0, self.head_indices, self.pad_id, eff_anchor,
                )
            else:
                _engram_table_requests_1l(
                    m.token_ids, m.query_start_loc, m.starts, raw_history, m.live_counts,
                    self.token_map, self.sequence,
                    m0, p0, o0, r0, h0, mb0, self.head_indices, self.pad_id,
                )

    def release_anchor(self, *, first_layer_only: bool = False) -> torch.Tensor | None:
        if first_layer_only:
            if self.layer_specs:
                return self.layer_specs[0][4]
            if self.operations:
                return getattr(self.operations[0], "hashes", None)
            return None
        if self.layer_pairs:
            return self.layer_pairs[-1][-1][4]
        if self.operations:
            return getattr(self.operations[-1], "hashes", None)
        return None

    def commit(self, counts, raw_history, metadata):
        m = metadata
        columns = torch.arange(3, device=m.starts.device)
        relative = counts[:, None].long() + columns - 3
        indices = (m.query_start_loc[:-1, None] + relative).clamp(0, m.token_ids.numel() - 1)
        history = torch.where(relative >= 0, m.token_ids[indices], raw_history.gather(1, (relative + 3).clamp(0, 2)))
        save_hidden(history, self.pool.region("engram_history"), m.state_rows, counts > 0)


@dataclass(frozen=True)
class EngramScratch:
    """Intermediate lookup and projection storage for serialized Engram layers."""

    mask: torch.Tensor
    gathered: torch.Tensor
    local: torch.Tensor
    partial: torch.Tensor
    projected: torch.Tensor

    @classmethod
    def allocate(cls, tokens, device, *, world=1, chunk_rows=0, full_projection=False, needs_gathered=True,
                 non_gather_rows=512):
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        if type(chunk_rows) is not int or chunk_rows < 0:
            raise ValueError("Engram chunk rows must be a non-negative integer")
        if type(non_gather_rows) is not int or non_gather_rows < 1:
            raise ValueError("Engram non-gather rows must be a positive integer")
        rows = min(tokens, chunk_rows) if chunk_rows else tokens
        if needs_gathered or world == 1:
            gathered = zeros((tokens, 6144), torch.bfloat16)
            local = gathered[:rows] if world == 1 else zeros((rows, 6144 // world), torch.bfloat16)
        else:
            gathered = zeros((tokens, 0), torch.bfloat16)
            local = zeros((rows, 6144 // world), torch.bfloat16)
        # Full projection normally reaches all-gather and leaves partial unused, but graphs that
        # cannot all-gather (such as packed multi-request prefill) project through partial rows.
        partial_rows = min(rows, non_gather_rows) if (full_projection and world > 1 and not chunk_rows) else rows
        partial = zeros((partial_rows, 25600), torch.bfloat16)
        projected = partial if world == 1 else zeros((rows, 25600), torch.bfloat16)
        return cls(zeros(tokens, torch.bool), gathered, local, partial, projected)


@torch.library.custom_op("flare::engram_accum_add", mutates_args=("dst",))
def _engram_accum_add(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.add_(src)


@_engram_accum_add.register_fake
def _engram_accum_add_fake(dst, src):
    pass


@torch.library.custom_op("flare::engram_slice_after", mutates_args=("out",))
def _engram_slice_after_op(
    source: torch.Tensor, dep: torch.Tensor, out: torch.Tensor, rank: int, local_cols: int
) -> None:
    del dep
    if source.ndim == 3:
        out.copy_(source[rank])
    else:
        out.copy_(source[:, rank * local_cols : (rank + 1) * local_cols])


@_engram_slice_after_op.register_fake
def _engram_slice_after_op_fake(source, dep, out, rank, local_cols):
    pass


def _engram_slice_after(source: torch.Tensor, dep: torch.Tensor, rank: int, local_cols: int) -> torch.Tensor:
    shape = (source.shape[1], source.shape[2]) if source.ndim == 3 else (source.shape[0], local_cols)
    out = torch.empty(shape, dtype=source.dtype, device=source.device)
    _engram_slice_after_op(source, dep, out, rank, local_cols)
    return out


@torch.library.custom_op("flare::engram_order_after", mutates_args=("targets",))
def _engram_order_after(targets: list[torch.Tensor], dependencies: list[torch.Tensor]) -> None:
    """Zero-cost FX scheduling barrier ordering readers of ``targets`` after ``dependencies``."""


@_engram_order_after.register_fake
def _fake_engram_order_after(targets, dependencies):
    pass


@torch.library.custom_op("flare::engram_split_halves", mutates_args=("out0", "out1"))
def _engram_split_halves_op(full: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor, shard_rows: int) -> None:
    if full.ndim == 3:
        out0.copy_(full[:, :shard_rows, :])
        out1.copy_(full[:, shard_rows:, :])
    else:
        out0.copy_(full[:shard_rows])
        out1.copy_(full[shard_rows:])


@_engram_split_halves_op.register_fake
def _engram_split_halves_op_fake(full, out0, out1, shard_rows):
    pass


def _engram_split_halves(full: torch.Tensor, shard_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    if full.ndim == 3:
        w, total, c = full.shape
        out0 = torch.empty((w, shard_rows, c), dtype=full.dtype, device=full.device)
        out1 = torch.empty((w, total - shard_rows, c), dtype=full.dtype, device=full.device)
    else:
        total, c = full.shape
        out0 = torch.empty((shard_rows, c), dtype=full.dtype, device=full.device)
        out1 = torch.empty((total - shard_rows, c), dtype=full.dtype, device=full.device)
    _engram_split_halves_op(full, out0, out1, shard_rows)
    return out0, out1


def _engram_packed_projection_bf16(weight) -> torch.Tensor:
    """Return contiguous 512B-row [rows, 256] BF16 view of (values, scale_mma), zero-copy when packed."""
    packed = weight.weight
    vals = packed.values
    sc_phys = packed.scale_mma.permute(5, 2, 4, 0, 1, 3)
    if not vals.is_contiguous() or not sc_phys.is_contiguous():
        raise ValueError("Engram projection gather requires contiguous MXFP8 values and F8_128x4 scale_mma")
    v_bytes = vals.numel() * vals.element_size()
    s_bytes = sc_phys.numel() * sc_phys.element_size()
    if v_bytes % 512 != 0 or s_bytes % 512 != 0:
        raise ValueError(f"Engram projection gather requires 512B-aligned planes, got {v_bytes} B and {s_bytes} B")
    total_bytes = v_bytes + s_bytes
    if (
        vals.device == sc_phys.device
        and not vals.is_meta
        and vals.untyped_storage().data_ptr() == sc_phys.untyped_storage().data_ptr()
    ):
        v_off = vals.storage_offset() * vals.element_size()
        s_off = sc_phys.storage_offset() * sc_phys.element_size()
        if s_off == v_off + v_bytes and v_off % 512 == 0:
            buf_u8 = torch.empty(0, dtype=torch.uint8, device=vals.device).set_(
                vals.untyped_storage(), v_off, (total_bytes,), (1,)
            )
            return buf_u8.view(torch.bfloat16).view(total_bytes // 512, 256)
    buf_u8 = persistent_empty((total_bytes,), dtype=torch.uint8, device=vals.device, alignment=512)
    buf_u8[:v_bytes].copy_(vals.view(torch.uint8).reshape(-1))
    buf_u8[v_bytes:].copy_(sc_phys.view(torch.uint8).reshape(-1))
    return buf_u8.view(torch.bfloat16).view(total_bytes // 512, 256)


@triton.jit
def _fused_unpack_engram_kconcat_views3_kernel(
    V0, V1, V2, DST_VALS, DST_SC,
    BLOCK_OUT: tl.constexpr, LOCAL_COLS_I32: tl.constexpr, FULL_COLS_I32: tl.constexpr,
    M_TILES: tl.constexpr, LOCAL_KTILES: tl.constexpr, FULL_KTILES: tl.constexpr,
    VALS_I32_PER_RANK: tl.constexpr, ROWS_PER_CTA: tl.constexpr, BLOCK_I32: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    vals_ctas: tl.constexpr = BLOCK_OUT // ROWS_PER_CTA
    if pid < vals_ctas:
        row0 = pid * ROWS_PER_CTA
        for dr in tl.static_range(ROWS_PER_CTA):
            row = row0 + dr
            src0 = row * LOCAL_COLS_I32
            dst_base = row * FULL_COLS_I32
            for off in tl.static_range(0, LOCAL_COLS_I32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < LOCAL_COLS_I32
                tl.store(DST_VALS + dst_base + idx, tl.load(V0 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_VALS + dst_base + LOCAL_COLS_I32 + idx, tl.load(V1 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_VALS + dst_base + 2 * LOCAL_COLS_I32 + idx, tl.load(V2 + src0 + idx, mask=mask), mask=mask)
    else:
        tile = pid - vals_ctas
        if tile < M_TILES:
            local_sc_i32: tl.constexpr = LOCAL_KTILES * 128
            full_sc_i32: tl.constexpr = FULL_KTILES * 128
            src0 = VALS_I32_PER_RANK + tile * local_sc_i32
            dst_base = tile * full_sc_i32
            for off in tl.static_range(0, local_sc_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < local_sc_i32
                tl.store(DST_SC + dst_base + idx, tl.load(V0 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_SC + dst_base + local_sc_i32 + idx, tl.load(V1 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_SC + dst_base + 2 * local_sc_i32 + idx, tl.load(V2 + src0 + idx, mask=mask), mask=mask)


@triton.jit
def _fused_unpack_engram_kconcat_views3_vals_kernel(
    V0, V1, V2, DST_VALS,
    BLOCK_OUT: tl.constexpr, LOCAL_COLS_I32: tl.constexpr, FULL_COLS_I32: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr, BLOCK_I32: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row0 = pid * ROWS_PER_CTA
    for dr in tl.static_range(ROWS_PER_CTA):
        row = row0 + dr
        src0 = row * LOCAL_COLS_I32
        dst_base = row * FULL_COLS_I32
        for off in tl.static_range(0, LOCAL_COLS_I32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            mask = idx < LOCAL_COLS_I32
            tl.store(DST_VALS + dst_base + idx, tl.load(V0 + src0 + idx, mask=mask), mask=mask)
            tl.store(DST_VALS + dst_base + LOCAL_COLS_I32 + idx, tl.load(V1 + src0 + idx, mask=mask), mask=mask)
            tl.store(DST_VALS + dst_base + 2 * LOCAL_COLS_I32 + idx, tl.load(V2 + src0 + idx, mask=mask), mask=mask)


@triton.jit
def _fused_unpack_engram_kconcat_views3_sc_kernel(
    S0, S1, S2, DST_SC,
    M_TILES: tl.constexpr, LOCAL_KTILES: tl.constexpr, FULL_KTILES: tl.constexpr, BLOCK_I32: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    if tile < M_TILES:
        local_sc_i32: tl.constexpr = LOCAL_KTILES * 128
        full_sc_i32: tl.constexpr = FULL_KTILES * 128
        src0 = tile * local_sc_i32
        dst_base = tile * full_sc_i32
        for off in tl.static_range(0, local_sc_i32, BLOCK_I32):
            idx = off + tl.arange(0, BLOCK_I32)
            mask = idx < local_sc_i32
            tl.store(DST_SC + dst_base + idx, tl.load(S0 + src0 + idx, mask=mask), mask=mask)
            tl.store(DST_SC + dst_base + local_sc_i32 + idx, tl.load(S1 + src0 + idx, mask=mask), mask=mask)
            tl.store(DST_SC + dst_base + 2 * local_sc_i32 + idx, tl.load(S2 + src0 + idx, mask=mask), mask=mask)


@triton.jit
def _fused_unpack_engram_kconcat_views3_seg_kernel(
    V0, V1, V2, S0, S1, S2, DST_VALS, DST_SC,
    BLOCK_OUT: tl.constexpr, LOCAL_COLS_I32: tl.constexpr, FULL_COLS_I32: tl.constexpr,
    M_TILES: tl.constexpr, LOCAL_KTILES: tl.constexpr, FULL_KTILES: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr, BLOCK_I32: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    vals_ctas: tl.constexpr = BLOCK_OUT // ROWS_PER_CTA
    if pid < vals_ctas:
        row0 = pid * ROWS_PER_CTA
        for dr in tl.static_range(ROWS_PER_CTA):
            row = row0 + dr
            src0 = row * LOCAL_COLS_I32
            dst_base = row * FULL_COLS_I32
            for off in tl.static_range(0, LOCAL_COLS_I32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < LOCAL_COLS_I32
                tl.store(DST_VALS + dst_base + idx, tl.load(V0 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_VALS + dst_base + LOCAL_COLS_I32 + idx, tl.load(V1 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_VALS + dst_base + 2 * LOCAL_COLS_I32 + idx, tl.load(V2 + src0 + idx, mask=mask), mask=mask)
    else:
        tile = pid - vals_ctas
        if tile < M_TILES:
            local_sc_i32: tl.constexpr = LOCAL_KTILES * 128
            full_sc_i32: tl.constexpr = FULL_KTILES * 128
            src0 = tile * local_sc_i32
            dst_base = tile * full_sc_i32
            for off in tl.static_range(0, local_sc_i32, BLOCK_I32):
                idx = off + tl.arange(0, BLOCK_I32)
                mask = idx < local_sc_i32
                tl.store(DST_SC + dst_base + idx, tl.load(S0 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_SC + dst_base + local_sc_i32 + idx, tl.load(S1 + src0 + idx, mask=mask), mask=mask)
                tl.store(DST_SC + dst_base + 2 * local_sc_i32 + idx, tl.load(S2 + src0 + idx, mask=mask), mask=mask)


def _copy_unpack_engram_kconcat_views(
    rank_views: tuple[torch.Tensor, ...], dst_vals: torch.Tensor, dst_sc_phys: torch.Tensor,
    *, world: int, block_out: int, local_cols: int, block_m_tiles: int, k_tiles_local: int,
) -> None:
    full_cols = world * local_cols
    full_ktiles = world * k_tiles_local
    v_bytes = block_out * local_cols
    if dst_vals.is_cuda and world == 3 and len(rank_views) == 3 and local_cols % 4 == 0 and v_bytes % 4 == 0:
        rows_per_cta = 4 if block_out % 4 == 0 else 1
        _fused_unpack_engram_kconcat_views3_kernel[(block_out // rows_per_cta + block_m_tiles,)](
            rank_views[0].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[1].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[2].view(torch.uint8).reshape(-1).view(torch.int32),
            dst_vals.view(torch.uint8).reshape(-1).view(torch.int32),
            dst_sc_phys.view(torch.uint8).reshape(-1).view(torch.int32),
            BLOCK_OUT=block_out, LOCAL_COLS_I32=local_cols // 4, FULL_COLS_I32=full_cols // 4,
            M_TILES=block_m_tiles, LOCAL_KTILES=k_tiles_local, FULL_KTILES=full_ktiles,
            VALS_I32_PER_RANK=v_bytes // 4, ROWS_PER_CTA=rows_per_cta, BLOCK_I32=256, num_warps=4,
        )
        return
    s_bytes = block_m_tiles * k_tiles_local * 512
    dst_v, dst_s = dst_vals.view(torch.uint8), dst_sc_phys.view(torch.uint8)
    for r in range(world):
        view_u8 = rank_views[r].view(torch.uint8).reshape(-1)
        dst_v[:, r * local_cols : (r + 1) * local_cols].copy_(view_u8[:v_bytes].view(block_out, local_cols))
        dst_s[0, :, r * k_tiles_local : (r + 1) * k_tiles_local].copy_(
            view_u8[v_bytes : v_bytes + s_bytes].view(block_m_tiles, k_tiles_local, 32, 4, 4)
        )


def _copy_unpack_engram_kconcat_vals_views(
    rank_views: tuple[torch.Tensor, ...], dst_vals: torch.Tensor,
    *, world: int, block_out: int, local_cols: int,
) -> None:
    full_cols = world * local_cols
    v_bytes = block_out * local_cols
    if dst_vals.is_cuda and world == 3 and len(rank_views) == 3 and local_cols % 4 == 0 and v_bytes % 4 == 0:
        rows_per_cta = 4 if block_out % 4 == 0 else 1
        _fused_unpack_engram_kconcat_views3_vals_kernel[(block_out // rows_per_cta,)](
            rank_views[0].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[1].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[2].view(torch.uint8).reshape(-1).view(torch.int32),
            dst_vals.view(torch.uint8).reshape(-1).view(torch.int32),
            BLOCK_OUT=block_out, LOCAL_COLS_I32=local_cols // 4, FULL_COLS_I32=full_cols // 4,
            ROWS_PER_CTA=rows_per_cta, BLOCK_I32=256, num_warps=4,
        )
        return
    dst_v = dst_vals.view(torch.uint8)
    for r in range(world):
        view_u8 = rank_views[r].view(torch.uint8).reshape(-1)
        dst_v[:, r * local_cols : (r + 1) * local_cols].copy_(view_u8[:v_bytes].view(block_out, local_cols))


def _copy_unpack_engram_kconcat_sc_views(
    rank_views: tuple[torch.Tensor, ...], dst_sc_phys: torch.Tensor,
    *, world: int, block_m_tiles: int, k_tiles_local: int,
) -> None:
    full_ktiles = world * k_tiles_local
    s_bytes = block_m_tiles * k_tiles_local * 512
    if dst_sc_phys.is_cuda and world == 3 and len(rank_views) == 3 and s_bytes % 4 == 0:
        _fused_unpack_engram_kconcat_views3_sc_kernel[(block_m_tiles,)](
            rank_views[0].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[1].view(torch.uint8).reshape(-1).view(torch.int32),
            rank_views[2].view(torch.uint8).reshape(-1).view(torch.int32),
            dst_sc_phys.view(torch.uint8).reshape(-1).view(torch.int32),
            M_TILES=block_m_tiles, LOCAL_KTILES=k_tiles_local, FULL_KTILES=full_ktiles, BLOCK_I32=256, num_warps=4,
        )
        return
    dst_s = dst_sc_phys.view(torch.uint8)
    for r in range(world):
        view_u8 = rank_views[r].view(torch.uint8).reshape(-1)
        dst_s[0, :, r * k_tiles_local : (r + 1) * k_tiles_local].copy_(
            view_u8[:s_bytes].view(block_m_tiles, k_tiles_local, 32, 4, 4)
        )


def _copy_unpack_engram_kconcat_seg_views(
    rank_views: tuple[torch.Tensor, ...], local_vals: torch.Tensor, local_sc: torch.Tensor,
    dst_vals: torch.Tensor, dst_sc_phys: torch.Tensor,
    *, world: int, local_rank: int, block_out: int, local_cols: int, block_m_tiles: int, k_tiles_local: int,
) -> None:
    full_cols = world * local_cols
    full_ktiles = world * k_tiles_local
    v_bytes = block_out * local_cols
    s_bytes = block_m_tiles * k_tiles_local * 512
    v_srcs_u8, s_srcs_u8 = [], []
    for r in range(world):
        if r == local_rank:
            v_srcs_u8.append(local_vals.view(torch.uint8).reshape(-1)[:v_bytes])
            s_srcs_u8.append(local_sc.view(torch.uint8).reshape(-1)[:s_bytes])
        else:
            raw = rank_views[r].view(torch.uint8).reshape(-1)
            v_srcs_u8.append(raw[:v_bytes])
            s_srcs_u8.append(raw[v_bytes : v_bytes + s_bytes])
    if (
        dst_vals.is_cuda and world == 3 and len(rank_views) == 3
        and local_cols % 4 == 0 and v_bytes % 4 == 0 and s_bytes % 4 == 0
    ):
        rows_per_cta = 4 if block_out % 4 == 0 else 1
        _fused_unpack_engram_kconcat_views3_seg_kernel[(block_out // rows_per_cta + block_m_tiles,)](
            v_srcs_u8[0].view(torch.int32), v_srcs_u8[1].view(torch.int32), v_srcs_u8[2].view(torch.int32),
            s_srcs_u8[0].view(torch.int32), s_srcs_u8[1].view(torch.int32), s_srcs_u8[2].view(torch.int32),
            dst_vals.view(torch.uint8).reshape(-1).view(torch.int32),
            dst_sc_phys.view(torch.uint8).reshape(-1).view(torch.int32),
            BLOCK_OUT=block_out, LOCAL_COLS_I32=local_cols // 4, FULL_COLS_I32=full_cols // 4,
            M_TILES=block_m_tiles, LOCAL_KTILES=k_tiles_local, FULL_KTILES=full_ktiles,
            ROWS_PER_CTA=rows_per_cta, BLOCK_I32=256, num_warps=4,
        )
        return
    dst_v, dst_s = dst_vals.view(torch.uint8), dst_sc_phys.view(torch.uint8)
    for r in range(world):
        dst_v[:, r * local_cols : (r + 1) * local_cols].copy_(v_srcs_u8[r].view(block_out, local_cols))
        dst_s[0, :, r * k_tiles_local : (r + 1) * k_tiles_local].copy_(
            s_srcs_u8[r].view(block_m_tiles, k_tiles_local, 32, 4, 4)
        )


_ENGRAM_VIEWS3_OPS = weakref.WeakValueDictionary()
_ENGRAM_VIEWS3_HANDLES = itertools.count()
_ENGRAM_EVENTS = weakref.WeakValueDictionary()
_ENGRAM_EVENT_HANDLES = itertools.count()


class _EngramEventSlot:
    """Handle-addressed lazy CUDA event slot for cross-stream Engram readiness synchronization."""

    def __init__(self):
        self._event: torch.cuda.Event | None = None
        self.handle = next(_ENGRAM_EVENT_HANDLES)
        _ENGRAM_EVENTS[self.handle] = self

    def get(self) -> torch.cuda.Event:
        if self._event is None:
            self._event = torch.cuda.Event(enable_timing=False)
        return self._event


class _EngramViews3Op:
    """AOT-rebindable handle wrapper for Engram ``all_gather[_segments]_to_scratch`` + K-concat unpack."""

    def __init__(
        self, gather, *, world: int, block_out: int, local_cols: int,
        block_m_tiles: int, k_tiles_local: int, v_block_rows: int = 0, s_block_rows: int = 0, segmented: bool = False,
    ):
        self.gather = gather
        self.world = int(world)
        self.block_out = int(block_out)
        self.local_cols = int(local_cols)
        self.block_m_tiles = int(block_m_tiles)
        self.k_tiles_local = int(k_tiles_local)
        self.v_block_rows = int(v_block_rows) if v_block_rows > 0 else (self.block_out * self.local_cols) // 512
        self.s_block_rows = int(s_block_rows) if s_block_rows > 0 else (self.block_m_tiles * self.k_tiles_local)
        self.segmented = bool(segmented)
        self._pending_dma_views = None
        self.handle = next(_ENGRAM_VIEWS3_HANDLES)
        _ENGRAM_VIEWS3_OPS[self.handle] = self


def _exec_engram_views3_kconcat(op: _EngramViews3Op, source: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor) -> None:
    g = op.gather
    views = g.runtime.all_gather_to_scratch(source, plan=g.plan)
    try:
        _copy_unpack_engram_kconcat_views(
            views, dst_vals, dst_sc, world=op.world, block_out=op.block_out,
            local_cols=op.local_cols, block_m_tiles=op.block_m_tiles, k_tiles_local=op.k_tiles_local,
        )
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)


def _exec_engram_views3_seg_gather(op: _EngramViews3Op, source_vals: torch.Tensor, source_sc: torch.Tensor):
    g = op.gather
    return g.runtime.all_gather_segments_to_scratch(
        (source_vals, source_sc), shard_shape=(op.v_block_rows + op.s_block_rows, 256),
        dtype=source_vals.dtype, plan=g.plan, local_view=source_vals,
    )


def _exec_engram_views3_seg_kconcat(
    op: _EngramViews3Op, source_vals: torch.Tensor, source_sc: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor
) -> None:
    g = op.gather
    views = _exec_engram_views3_seg_gather(op, source_vals, source_sc)
    try:
        _copy_unpack_engram_kconcat_seg_views(
            views, source_vals, source_sc, dst_vals, dst_sc, world=op.world,
            local_rank=int(getattr(g.runtime, "rank", 0)), block_out=op.block_out,
            local_cols=op.local_cols, block_m_tiles=op.block_m_tiles, k_tiles_local=op.k_tiles_local,
        )
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)


@torch.library.custom_op("flare::engram_gather_kconcat_views3_sync", mutates_args=("dst_vals", "dst_sc"))
def _engram_gather_kconcat_views3_sync(
    source: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor, dependencies: list[torch.Tensor], op_handle: int
) -> None:
    del dependencies
    _exec_engram_views3_kconcat(_ENGRAM_VIEWS3_OPS[op_handle], source, dst_vals, dst_sc)


@_engram_gather_kconcat_views3_sync.register_fake
def _fake_engram_gather_kconcat_views3_sync(source, dst_vals, dst_sc, dependencies, op_handle):
    pass


@torch.library.custom_op("flare::start_engram_gather_kconcat_views3", mutates_args=("dst_vals", "dst_sc"))
def _start_engram_gather_kconcat_views3(
    source: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor,
    dependencies: list[torch.Tensor], op_handle: int, stream_handle: int,
) -> None:
    del dependencies
    op = _ENGRAM_VIEWS3_OPS[op_handle]
    if not source.is_cuda or stream_handle == 0:
        _exec_engram_views3_kconcat(op, source, dst_vals, dst_sc)
        return
    auxiliary = torch.cuda.ExternalStream(stream_handle, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        _exec_engram_views3_kconcat(op, source, dst_vals, dst_sc)


@_start_engram_gather_kconcat_views3.register_fake
def _fake_start_engram_gather_kconcat_views3(source, dst_vals, dst_sc, dependencies, op_handle, stream_handle):
    pass


@torch.library.custom_op("flare::join_engram_gather_kconcat_views3", mutates_args=("dst_vals", "dst_sc"))
def _join_engram_gather_kconcat_views3(
    source: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor,
    dependencies: list[torch.Tensor], dependency: torch.Tensor, stream_handle: int,
) -> None:
    del dependencies, dependency
    if source.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source.device)
        )


@_join_engram_gather_kconcat_views3.register_fake
def _fake_join_engram_gather_kconcat_views3(source, dst_vals, dst_sc, dependencies, dependency, stream_handle):
    pass


@torch.library.custom_op("flare::start_engram_gather_kconcat_views3_dma", mutates_args=("dma_token",))
def _start_engram_gather_kconcat_views3_dma(
    source_vals: torch.Tensor, dma_token: torch.Tensor, dependencies: list[torch.Tensor], op_handle: int, stream_handle: int
) -> None:
    del dma_token, dependencies
    op = _ENGRAM_VIEWS3_OPS[op_handle]
    g = op.gather
    if not source_vals.is_cuda or stream_handle == 0:
        op._pending_dma_views = g.runtime.all_gather_to_scratch(source_vals, plan=g.plan)
        return
    auxiliary = torch.cuda.ExternalStream(stream_handle, device=source_vals.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source_vals.device))
    with torch.cuda.stream(auxiliary):
        op._pending_dma_views = g.runtime.all_gather_to_scratch(source_vals, plan=g.plan)


@_start_engram_gather_kconcat_views3_dma.register_fake
def _fake_start_engram_gather_kconcat_views3_dma(source_vals, dma_token, dependencies, op_handle, stream_handle):
    pass


@torch.library.custom_op("flare::join_engram_gather_kconcat_views3_dma", mutates_args=("dst_vals", "dst_sc"))
def _join_engram_gather_kconcat_views3_dma(
    source_vals: torch.Tensor, source_sc: torch.Tensor, dma_token: torch.Tensor,
    dst_vals: torch.Tensor, dst_sc: torch.Tensor, dependencies: list[torch.Tensor],
    dependency: torch.Tensor, op_handle: int, stream_handle: int,
) -> None:
    del dma_token, dependencies, dependency
    op = _ENGRAM_VIEWS3_OPS[op_handle]
    g = op.gather
    if source_vals.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source_vals.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source_vals.device)
        )
    views = op._pending_dma_views
    op._pending_dma_views = None
    if views is None:
        views = g.runtime.all_gather_to_scratch(source_vals, plan=g.plan)
    try:
        _copy_unpack_engram_kconcat_vals_views(
            views, dst_vals, world=op.world, block_out=op.block_out, local_cols=op.local_cols
        )
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)
    sc_views = g.runtime.all_gather_to_scratch(source_sc, plan=g.plan)
    try:
        _copy_unpack_engram_kconcat_sc_views(
            sc_views, dst_sc, world=op.world, block_m_tiles=op.block_m_tiles, k_tiles_local=op.k_tiles_local
        )
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)


@_join_engram_gather_kconcat_views3_dma.register_fake
def _fake_join_engram_gather_kconcat_views3_dma(
    source_vals, source_sc, dma_token, dst_vals, dst_sc, dependencies, dependency, op_handle, stream_handle
):
    pass


@torch.library.custom_op("flare::engram_gather_kconcat_views3_seg_sync", mutates_args=("dst_vals", "dst_sc"))
def _engram_gather_kconcat_views3_seg_sync(
    source_vals: torch.Tensor, source_sc: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor,
    dependencies: list[torch.Tensor], op_handle: int,
) -> None:
    del dependencies
    _exec_engram_views3_seg_kconcat(_ENGRAM_VIEWS3_OPS[op_handle], source_vals, source_sc, dst_vals, dst_sc)


@_engram_gather_kconcat_views3_seg_sync.register_fake
def _fake_engram_gather_kconcat_views3_seg_sync(source_vals, source_sc, dst_vals, dst_sc, dependencies, op_handle):
    pass


@torch.library.custom_op("flare::start_engram_gather_kconcat_views3_seg", mutates_args=("dst_vals", "dst_sc"))
def _start_engram_gather_kconcat_views3_seg(
    source_vals: torch.Tensor, source_sc: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor,
    dependencies: list[torch.Tensor], op_handle: int, stream_handle: int,
) -> None:
    del dependencies
    op = _ENGRAM_VIEWS3_OPS[op_handle]
    if not source_vals.is_cuda or stream_handle == 0:
        _exec_engram_views3_seg_kconcat(op, source_vals, source_sc, dst_vals, dst_sc)
        return
    auxiliary = torch.cuda.ExternalStream(stream_handle, device=source_vals.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source_vals.device))
    with torch.cuda.stream(auxiliary):
        _exec_engram_views3_seg_kconcat(op, source_vals, source_sc, dst_vals, dst_sc)


@_start_engram_gather_kconcat_views3_seg.register_fake
def _fake_start_engram_gather_kconcat_views3_seg(
    source_vals, source_sc, dst_vals, dst_sc, dependencies, op_handle, stream_handle
):
    pass


@torch.library.custom_op("flare::join_engram_gather_kconcat_views3_seg", mutates_args=("dst_vals", "dst_sc"))
def _join_engram_gather_kconcat_views3_seg(
    source_vals: torch.Tensor, source_sc: torch.Tensor, dst_vals: torch.Tensor, dst_sc: torch.Tensor,
    dependencies: list[torch.Tensor], dependency: torch.Tensor, stream_handle: int,
) -> None:
    del dependencies, dependency
    if source_vals.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source_vals.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source_vals.device)
        )


@_join_engram_gather_kconcat_views3_seg.register_fake
def _fake_join_engram_gather_kconcat_views3_seg(
    source_vals, source_sc, dst_vals, dst_sc, dependencies, dependency, stream_handle
):
    pass


@torch.library.custom_op("flare::start_engram_gather_kconcat_views3_seg_dma", mutates_args=("dma_token",))
def _start_engram_gather_kconcat_views3_seg_dma(
    source_vals: torch.Tensor, source_sc: torch.Tensor, dma_token: torch.Tensor,
    dependencies: list[torch.Tensor], op_handle: int, stream_handle: int,
) -> None:
    del dma_token, dependencies
    op = _ENGRAM_VIEWS3_OPS[op_handle]
    if not source_vals.is_cuda or stream_handle == 0:
        op._pending_dma_views = _exec_engram_views3_seg_gather(op, source_vals, source_sc)
        return
    auxiliary = torch.cuda.ExternalStream(stream_handle, device=source_vals.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source_vals.device))
    with torch.cuda.stream(auxiliary):
        op._pending_dma_views = _exec_engram_views3_seg_gather(op, source_vals, source_sc)


@_start_engram_gather_kconcat_views3_seg_dma.register_fake
def _fake_start_engram_gather_kconcat_views3_seg_dma(
    source_vals, source_sc, dma_token, dependencies, op_handle, stream_handle
):
    pass


@torch.library.custom_op("flare::join_engram_gather_kconcat_views3_seg_dma", mutates_args=("dst_vals", "dst_sc"))
def _join_engram_gather_kconcat_views3_seg_dma(
    source_vals: torch.Tensor, source_sc: torch.Tensor, dma_token: torch.Tensor,
    dst_vals: torch.Tensor, dst_sc: torch.Tensor, dependencies: list[torch.Tensor],
    dependency: torch.Tensor, op_handle: int, stream_handle: int,
) -> None:
    del dma_token, dependencies, dependency
    op = _ENGRAM_VIEWS3_OPS[op_handle]
    g = op.gather
    if source_vals.is_cuda and stream_handle != 0:
        torch.cuda.current_stream(source_vals.device).wait_stream(
            torch.cuda.ExternalStream(stream_handle, device=source_vals.device)
        )
    views = op._pending_dma_views
    op._pending_dma_views = None
    if views is None:
        views = _exec_engram_views3_seg_gather(op, source_vals, source_sc)
    try:
        _copy_unpack_engram_kconcat_seg_views(
            views, source_vals, source_sc, dst_vals, dst_sc, world=op.world,
            local_rank=int(getattr(g.runtime, "rank", 0)), block_out=op.block_out,
            local_cols=op.local_cols, block_m_tiles=op.block_m_tiles, k_tiles_local=op.k_tiles_local,
        )
    finally:
        g.runtime.release_all_gather_scratch(plan=g.plan)


@_join_engram_gather_kconcat_views3_seg_dma.register_fake
def _fake_join_engram_gather_kconcat_views3_seg_dma(
    source_vals, source_sc, dma_token, dst_vals, dst_sc, dependencies, dependency, op_handle, stream_handle
):
    pass


@torch.library.custom_op("flare::start_engram_gather_kconcat_views3_seg_dma_on_p2p", mutates_args=("dma_token",))
def _start_engram_gather_kconcat_views3_seg_dma_on_p2p(
    source_vals: torch.Tensor,
    source_sc: torch.Tensor,
    dma_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    op_handle: int,
    stream_handle: int,
    wait_rs_handle: int,
) -> None:
    """Start 0-SM 2-segment P2P DMA on a dedicated side stream anchored on ReduceScatter p2p_done_event."""
    del dma_token, dependencies
    op = _ENGRAM_VIEWS3_OPS[op_handle]
    if not source_vals.is_cuda or stream_handle == 0:
        op._pending_dma_views = _exec_engram_views3_seg_gather(op, source_vals, source_sc)
        return
    main = torch.cuda.current_stream(source_vals.device)
    target = torch.cuda.ExternalStream(stream_handle, device=source_vals.device)
    if wait_rs_handle >= 0:
        from hyperflare_recipes.components import collectives as _hr_collectives

        owner = _hr_collectives._OWNERS.get(int(wait_rs_handle))
        rt = getattr(owner, "runtime", None)
        p2p_ev = getattr(rt, "p2p_done_event", None)
        if p2p_ev is not None:
            target.wait_event(p2p_ev)
        else:
            target.wait_stream(main)
    else:
        target.wait_stream(main)
    with torch.cuda.stream(target):
        op._pending_dma_views = _exec_engram_views3_seg_gather(op, source_vals, source_sc)


@_start_engram_gather_kconcat_views3_seg_dma_on_p2p.register_fake
def _fake_start_engram_gather_kconcat_views3_seg_dma_on_p2p(
    source_vals, source_sc, dma_token, dependencies, op_handle, stream_handle, wait_rs_handle
):
    pass


@triton.jit
def _fused_permute3_mxfp8_quant_kernel(
    X0, X1, X2, OUT_VALS, OUT_SMMA, M, ROW_STRIDE,
    LOCAL_COLS: tl.constexpr, FULL_COLS: tl.constexpr,
    LOCAL_KTILES: tl.constexpr, FULL_KTILES: tl.constexpr, BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_kt = tl.program_id(1)
    shard = pid_kt // LOCAL_KTILES
    local_kt = pid_kt % LOCAL_KTILES
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    r_ok = rows < M
    g4 = tl.arange(0, 4)
    e32 = tl.arange(0, 32)
    src_offs = rows[:, None, None].to(tl.int64) * ROW_STRIDE + (local_kt * 128) + g4[None, :, None] * 32 + e32[None, None, :]
    if shard == 0:
        x_f32 = tl.load(X0 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
    elif shard == 1:
        x_f32 = tl.load(X1 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
    else:
        x_f32 = tl.load(X2 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)

    max_abs = tl.max(tl.abs(x_f32), axis=2)
    scale = max_abs * (1.0 / 448.0)
    bits = scale.to(tl.uint32, bitcast=True)
    has_mant = (bits & 0x007FFFFF) != 0
    bits = tl.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0 = (bits >> 23) & 0xFF
    ue8m0 = tl.where(max_abs == 0.0, 127, ue8m0)
    inv_scale = tl.where(
        ue8m0 == 0, 0.0, tl.where(ue8m0 == 254, 2.0**-127, ((254 - ue8m0) << 23).to(tl.float32, bitcast=True))
    )
    q = (x_f32 * inv_scale[:, :, None]).to(tl.float8e4nv)
    dst_v_offs = rows[:, None, None].to(tl.int64) * FULL_COLS + (pid_kt * 128) + g4[None, :, None] * 32 + e32[None, None, :]
    tl.store(OUT_VALS + dst_v_offs, q, mask=r_ok[:, None, None])

    row32 = rows % 32
    row4 = (rows // 32) % 4
    tile_m = rows // 128
    mma_offs = tile_m[:, None].to(tl.int64) * (FULL_KTILES * 512) + pid_kt * 512 + row32[:, None] * 16 + row4[:, None] * 4 + g4[None, :]
    tl.store(OUT_SMMA + mma_offs, ue8m0.to(tl.uint8), mask=r_ok[:, None])


def _permute3_mxfp8_quant_cpu(x0, x1, x2, out_vals_u8, out_smma_u8) -> None:
    x = torch.cat((x0, x1, x2), dim=1).to(torch.float32)
    rows, full_cols = x.shape
    groups = full_cols // 32
    blocks = x.view(rows, groups, 32)
    max_abs = blocks.abs().amax(dim=-1)
    scale = (max_abs * (1.0 / 448.0)).to(torch.float32)
    bits = scale.view(torch.int32)
    has_mant = (bits & 0x007FFFFF) != 0
    bits = torch.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0 = ((bits >> 23) & 0xFF).to(torch.int32)
    ue8m0 = torch.where(max_abs == 0.0, torch.full_like(ue8m0, 127), ue8m0)
    inv_scale = torch.where(
        ue8m0 == 0,
        torch.zeros_like(max_abs),
        torch.where(
            ue8m0 == 254,
            torch.full_like(max_abs, 2.0**-127),
            ((254 - ue8m0) << 23).to(torch.int32).view(torch.float32),
        ),
    )
    q = (blocks * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(rows, full_cols)
    out_vals_u8.copy_(q.view(torch.uint8))
    m_tiles = (rows + 127) // 128
    k_tiles = full_cols // 128
    padded = torch.zeros((m_tiles * 128, k_tiles * 4), dtype=torch.uint8, device=x.device)
    padded[:rows, :groups].copy_(ue8m0.to(torch.uint8))
    phys = padded.view(1, m_tiles, 4, 32, k_tiles, 4).permute(0, 1, 4, 3, 2, 5).contiguous()
    out_smma_u8.copy_(phys)


@torch.library.custom_op("flare::engram_permute3_quant_mxfp8", mutates_args=("out_vals_u8", "out_smma_u8"))
def _engram_permute3_quant_mxfp8_op(
    x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, out_vals_u8: torch.Tensor, out_smma_u8: torch.Tensor
) -> None:
    rows, local_cols = x0.shape
    full_cols = 3 * local_cols
    if (
        x0.is_cuda and local_cols % 128 == 0
        and x0.stride(0) == x1.stride(0) == x2.stride(0)
        and x0.stride(1) == 1 and x1.stride(1) == 1 and x2.stride(1) == 1
    ):
        block_m = 8
        _fused_permute3_mxfp8_quant_kernel[(triton.cdiv(rows, block_m), full_cols // 128)](
            x0, x1, x2, out_vals_u8.view(torch.float8_e4m3fn), out_smma_u8, rows, x0.stride(0),
            LOCAL_COLS=local_cols, FULL_COLS=full_cols, LOCAL_KTILES=local_cols // 128,
            FULL_KTILES=full_cols // 128, BLOCK_M=block_m, num_warps=4,
        )
        return
    _permute3_mxfp8_quant_cpu(x0, x1, x2, out_vals_u8, out_smma_u8)


@_engram_permute3_quant_mxfp8_op.register_fake
def _fake_engram_permute3_quant_mxfp8_op(x0, x1, x2, out_vals_u8, out_smma_u8):
    pass


def _engram_permute3_quant_mxfp8(src: torch.Tensor, local_cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    if src.ndim == 3:
        x0, x1, x2 = src[0], src[1], src[2]
        rows = src.shape[1]
    else:
        rows = src.shape[0]
        x0, x1, x2 = src[:, :local_cols], src[:, local_cols : 2 * local_cols], src[:, 2 * local_cols : 3 * local_cols]
    full_cols = 3 * local_cols
    m_tiles = (rows + 127) // 128
    k_tiles = full_cols // 128
    out_vals_u8 = torch.empty((rows, full_cols), dtype=torch.uint8, device=src.device)
    smma_alloc = torch.empty if rows % 128 == 0 else torch.zeros
    out_smma_u8 = smma_alloc((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=src.device)
    _engram_permute3_quant_mxfp8_op(x0, x1, x2, out_vals_u8, out_smma_u8)
    return out_vals_u8.view(torch.float8_e4m3fn), out_smma_u8


@triton.jit
def _fused_permute3_dual_mxfp8_quant_kernel(
    A0, A1, A2, B0, B1, B2, OUT_VALS, OUT_SMMA, HALF_M, ROW_STRIDE_A, ROW_STRIDE_B,
    LOCAL_COLS: tl.constexpr, FULL_COLS: tl.constexpr,
    LOCAL_KTILES: tl.constexpr, FULL_KTILES: tl.constexpr,
    BLOCK_M: tl.constexpr, ALIGNED_HALF: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_kt = tl.program_id(1)
    shard = pid_kt // LOCAL_KTILES
    local_kt = pid_kt % LOCAL_KTILES
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    total_m = 2 * HALF_M
    r_ok = rows < total_m
    g4 = tl.arange(0, 4)
    e32 = tl.arange(0, 32)
    col_off = (local_kt * 128) + g4[None, :, None] * 32 + e32[None, None, :]

    if ALIGNED_HALF:
        if pid_m * BLOCK_M < HALF_M:
            src_offs = rows[:, None, None].to(tl.int64) * ROW_STRIDE_A + col_off
            if shard == 0:
                x_f32 = tl.load(A0 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            elif shard == 1:
                x_f32 = tl.load(A1 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(A2 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
        else:
            b_rows = rows - HALF_M
            src_offs = b_rows[:, None, None].to(tl.int64) * ROW_STRIDE_B + col_off
            if shard == 0:
                x_f32 = tl.load(B0 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            elif shard == 1:
                x_f32 = tl.load(B1 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(B2 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
    else:
        is_b = rows >= HALF_M
        a_ok = r_ok & (~is_b)
        b_ok = r_ok & is_b
        b_rows = tl.where(is_b, rows - HALF_M, 0)
        src_a = rows[:, None, None].to(tl.int64) * ROW_STRIDE_A + col_off
        src_b = b_rows[:, None, None].to(tl.int64) * ROW_STRIDE_B + col_off
        if shard == 0:
            xa = tl.load(A0 + src_a, mask=a_ok[:, None, None], other=0.0).to(tl.float32)
            xb = tl.load(B0 + src_b, mask=b_ok[:, None, None], other=0.0).to(tl.float32)
        elif shard == 1:
            xa = tl.load(A1 + src_a, mask=a_ok[:, None, None], other=0.0).to(tl.float32)
            xb = tl.load(B1 + src_b, mask=b_ok[:, None, None], other=0.0).to(tl.float32)
        else:
            xa = tl.load(A2 + src_a, mask=a_ok[:, None, None], other=0.0).to(tl.float32)
            xb = tl.load(B2 + src_b, mask=b_ok[:, None, None], other=0.0).to(tl.float32)
        x_f32 = tl.where(is_b[:, None, None], xb, xa)

    max_abs = tl.max(tl.abs(x_f32), axis=2)
    scale = max_abs * (1.0 / 448.0)
    bits = scale.to(tl.uint32, bitcast=True)
    has_mant = (bits & 0x007FFFFF) != 0
    bits = tl.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0 = (bits >> 23) & 0xFF
    ue8m0 = tl.where(max_abs == 0.0, 127, ue8m0)
    inv_scale = tl.where(
        ue8m0 == 0, 0.0, tl.where(ue8m0 == 254, 2.0**-127, ((254 - ue8m0) << 23).to(tl.float32, bitcast=True))
    )
    q = (x_f32 * inv_scale[:, :, None]).to(tl.float8e4nv)
    dst_v_offs = rows[:, None, None].to(tl.int64) * FULL_COLS + (pid_kt * 128) + g4[None, :, None] * 32 + e32[None, None, :]
    tl.store(OUT_VALS + dst_v_offs, q, mask=r_ok[:, None, None])

    row32 = rows % 32
    row4 = (rows // 32) % 4
    tile_m = rows // 128
    mma_offs = tile_m[:, None].to(tl.int64) * (FULL_KTILES * 512) + pid_kt * 512 + row32[:, None] * 16 + row4[:, None] * 4 + g4[None, :]
    tl.store(OUT_SMMA + mma_offs, ue8m0.to(tl.uint8), mask=r_ok[:, None])


@torch.library.custom_op("flare::engram_permute3_dual_quant_mxfp8", mutates_args=("out_vals_u8", "out_smma_u8"))
def _engram_permute3_dual_quant_mxfp8_op(
    a0: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor,
    b0: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor,
    out_vals_u8: torch.Tensor, out_smma_u8: torch.Tensor,
) -> None:
    half_rows, local_cols = a0.shape
    total_rows = 2 * half_rows
    full_cols = 3 * local_cols
    if (
        a0.is_cuda and local_cols % 128 == 0
        and a0.stride(0) == a1.stride(0) == a2.stride(0)
        and b0.stride(0) == b1.stride(0) == b2.stride(0)
        and a0.stride(1) == 1 and a1.stride(1) == 1 and a2.stride(1) == 1
        and b0.stride(1) == 1 and b1.stride(1) == 1 and b2.stride(1) == 1
    ):
        block_m = 8
        _fused_permute3_dual_mxfp8_quant_kernel[(triton.cdiv(total_rows, block_m), full_cols // 128)](
            a0, a1, a2, b0, b1, b2, out_vals_u8.view(torch.float8_e4m3fn), out_smma_u8,
            half_rows, a0.stride(0), b0.stride(0),
            LOCAL_COLS=local_cols, FULL_COLS=full_cols, LOCAL_KTILES=local_cols // 128,
            FULL_KTILES=full_cols // 128, BLOCK_M=block_m, ALIGNED_HALF=(half_rows % block_m == 0), num_warps=4,
        )
        return
    _permute3_mxfp8_quant_cpu(
        torch.cat((a0, b0), dim=0), torch.cat((a1, b1), dim=0), torch.cat((a2, b2), dim=0), out_vals_u8, out_smma_u8
    )


@_engram_permute3_dual_quant_mxfp8_op.register_fake
def _fake_engram_permute3_dual_quant_mxfp8_op(a0, a1, a2, b0, b1, b2, out_vals_u8, out_smma_u8):
    pass


def _engram_permute3_dual_quant_mxfp8(
    ga: torch.Tensor, gb: torch.Tensor, local_cols: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if ga.ndim == 3:
        a0, a1, a2 = ga[0], ga[1], ga[2]
        b0, b1, b2 = gb[0], gb[1], gb[2]
        half_rows = ga.shape[1]
    else:
        half_rows = ga.shape[0]
        a0, a1, a2 = ga[:, :local_cols], ga[:, local_cols : 2 * local_cols], ga[:, 2 * local_cols : 3 * local_cols]
        b0, b1, b2 = gb[:, :local_cols], gb[:, local_cols : 2 * local_cols], gb[:, 2 * local_cols : 3 * local_cols]
    total_rows = 2 * half_rows
    full_cols = 3 * local_cols
    m_tiles = (total_rows + 127) // 128
    k_tiles = full_cols // 128
    out_vals_u8 = torch.empty((total_rows, full_cols), dtype=torch.uint8, device=ga.device)
    smma_alloc = torch.empty if total_rows % 128 == 0 else torch.zeros
    out_smma_u8 = smma_alloc((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=ga.device)
    _engram_permute3_dual_quant_mxfp8_op(a0, a1, a2, b0, b1, b2, out_vals_u8, out_smma_u8)
    return out_vals_u8.view(torch.float8_e4m3fn), out_smma_u8


@triton.jit
def _fused_permute3_quad_mxfp8_quant_kernel(
    C0_0, C0_1, C0_2,
    C1_0, C1_1, C1_2,
    C2_0, C2_1, C2_2,
    C3_0, C3_1, C3_2,
    OUT_VALS,
    OUT_SMMA,
    QUAD_M,
    ROW_STRIDE_0,
    ROW_STRIDE_1,
    ROW_STRIDE_2,
    ROW_STRIDE_3,
    LOCAL_COLS: tl.constexpr,
    FULL_COLS: tl.constexpr,
    LOCAL_KTILES: tl.constexpr,
    FULL_KTILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ALIGNED_QUAD: tl.constexpr,
):
    """Fused 4-chunk x 3-shard permute + MXFP8 quant without ``torch.cat((c0, c1, c2, c3), dim=1)``."""
    pid_m = tl.program_id(0)
    pid_kt = tl.program_id(1)
    shard = pid_kt // LOCAL_KTILES
    local_kt = pid_kt % LOCAL_KTILES
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    total_m = 4 * QUAD_M
    r_ok = rows < total_m
    g4 = tl.arange(0, 4)
    e32 = tl.arange(0, 32)
    col_off = (local_kt * 128) + g4[None, :, None] * 32 + e32[None, None, :]

    if ALIGNED_QUAD:
        chunk_id = (pid_m * BLOCK_M) // QUAD_M
        if chunk_id == 0:
            src_offs = rows[:, None, None].to(tl.int64) * ROW_STRIDE_0 + col_off
            if shard == 0:
                x_f32 = tl.load(C0_0 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            elif shard == 1:
                x_f32 = tl.load(C0_1 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(C0_2 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
        elif chunk_id == 1:
            loc_rows = rows - QUAD_M
            src_offs = loc_rows[:, None, None].to(tl.int64) * ROW_STRIDE_1 + col_off
            if shard == 0:
                x_f32 = tl.load(C1_0 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            elif shard == 1:
                x_f32 = tl.load(C1_1 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(C1_2 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
        elif chunk_id == 2:
            loc_rows = rows - 2 * QUAD_M
            src_offs = loc_rows[:, None, None].to(tl.int64) * ROW_STRIDE_2 + col_off
            if shard == 0:
                x_f32 = tl.load(C2_0 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            elif shard == 1:
                x_f32 = tl.load(C2_1 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(C2_2 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
        else:
            loc_rows = rows - 3 * QUAD_M
            src_offs = loc_rows[:, None, None].to(tl.int64) * ROW_STRIDE_3 + col_off
            if shard == 0:
                x_f32 = tl.load(C3_0 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            elif shard == 1:
                x_f32 = tl.load(C3_1 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
            else:
                x_f32 = tl.load(C3_2 + src_offs, mask=r_ok[:, None, None], other=0.0).to(tl.float32)
    else:
        c_id = rows // QUAD_M
        loc_r = rows - c_id * QUAD_M
        m0 = r_ok & (c_id == 0)
        m1 = r_ok & (c_id == 1)
        m2 = r_ok & (c_id == 2)
        m3 = r_ok & (c_id >= 3)
        s0 = tl.where(m0, loc_r, 0)[:, None, None].to(tl.int64) * ROW_STRIDE_0 + col_off
        s1 = tl.where(m1, loc_r, 0)[:, None, None].to(tl.int64) * ROW_STRIDE_1 + col_off
        s2 = tl.where(m2, loc_r, 0)[:, None, None].to(tl.int64) * ROW_STRIDE_2 + col_off
        s3 = tl.where(m3, loc_r, 0)[:, None, None].to(tl.int64) * ROW_STRIDE_3 + col_off
        if shard == 0:
            x0 = tl.load(C0_0 + s0, mask=m0[:, None, None], other=0.0).to(tl.float32)
            x1 = tl.load(C1_0 + s1, mask=m1[:, None, None], other=0.0).to(tl.float32)
            x2 = tl.load(C2_0 + s2, mask=m2[:, None, None], other=0.0).to(tl.float32)
            x3 = tl.load(C3_0 + s3, mask=m3[:, None, None], other=0.0).to(tl.float32)
        elif shard == 1:
            x0 = tl.load(C0_1 + s0, mask=m0[:, None, None], other=0.0).to(tl.float32)
            x1 = tl.load(C1_1 + s1, mask=m1[:, None, None], other=0.0).to(tl.float32)
            x2 = tl.load(C2_1 + s2, mask=m2[:, None, None], other=0.0).to(tl.float32)
            x3 = tl.load(C3_1 + s3, mask=m3[:, None, None], other=0.0).to(tl.float32)
        else:
            x0 = tl.load(C0_2 + s0, mask=m0[:, None, None], other=0.0).to(tl.float32)
            x1 = tl.load(C1_2 + s1, mask=m1[:, None, None], other=0.0).to(tl.float32)
            x2 = tl.load(C2_2 + s2, mask=m2[:, None, None], other=0.0).to(tl.float32)
            x3 = tl.load(C3_2 + s3, mask=m3[:, None, None], other=0.0).to(tl.float32)
        x_f32 = tl.where(m0[:, None, None], x0, tl.where(m1[:, None, None], x1, tl.where(m2[:, None, None], x2, x3)))

    max_abs = tl.max(tl.abs(x_f32), axis=2)
    scale = max_abs * (1.0 / 448.0)
    bits = scale.to(tl.uint32, bitcast=True)
    has_mant = (bits & 0x007FFFFF) != 0
    bits = tl.where(has_mant, (bits + 0x00800000) & 0x7F800000, bits)
    ue8m0 = (bits >> 23) & 0xFF
    ue8m0 = tl.where(max_abs == 0.0, 127, ue8m0)
    inv_scale = tl.where(
        ue8m0 == 0,
        0.0,
        tl.where(
            ue8m0 == 254,
            2.0 ** -127,
            ((254 - ue8m0) << 23).to(tl.float32, bitcast=True),
        ),
    )
    q = (x_f32 * inv_scale[:, :, None]).to(tl.float8e4nv)
    dst_v_offs = (
        rows[:, None, None].to(tl.int64) * FULL_COLS
        + (pid_kt * 128)
        + g4[None, :, None] * 32
        + e32[None, None, :]
    )
    tl.store(OUT_VALS + dst_v_offs, q, mask=r_ok[:, None, None])

    row32 = rows % 32
    row4 = (rows // 32) % 4
    tile_m = rows // 128
    mma_offs = (
        tile_m[:, None].to(tl.int64) * (FULL_KTILES * 512)
        + pid_kt * 512
        + row32[:, None] * 16
        + row4[:, None] * 4
        + g4[None, :]
    )
    tl.store(OUT_SMMA + mma_offs, ue8m0.to(tl.uint8), mask=r_ok[:, None])


def _permute3_quad_mxfp8_quant_cpu(
    c0_0: torch.Tensor, c0_1: torch.Tensor, c0_2: torch.Tensor,
    c1_0: torch.Tensor, c1_1: torch.Tensor, c1_2: torch.Tensor,
    c2_0: torch.Tensor, c2_1: torch.Tensor, c2_2: torch.Tensor,
    c3_0: torch.Tensor, c3_1: torch.Tensor, c3_2: torch.Tensor,
    out_vals_u8: torch.Tensor,
    out_smma_u8: torch.Tensor,
) -> None:
    """Bit-exact CPU reference matching ``_fused_permute3_quad_mxfp8_quant_kernel``."""
    _permute3_mxfp8_quant_cpu(
        torch.cat((c0_0, c1_0, c2_0, c3_0), dim=0),
        torch.cat((c0_1, c1_1, c2_1, c3_1), dim=0),
        torch.cat((c0_2, c1_2, c2_2, c3_2), dim=0),
        out_vals_u8,
        out_smma_u8,
    )


@torch.library.custom_op("flare::engram_permute3_quad_quant_mxfp8", mutates_args=("out_vals_u8", "out_smma_u8"))
def _engram_permute3_quad_quant_mxfp8_op(
    c0_0: torch.Tensor, c0_1: torch.Tensor, c0_2: torch.Tensor,
    c1_0: torch.Tensor, c1_1: torch.Tensor, c1_2: torch.Tensor,
    c2_0: torch.Tensor, c2_1: torch.Tensor, c2_2: torch.Tensor,
    c3_0: torch.Tensor, c3_1: torch.Tensor, c3_2: torch.Tensor,
    out_vals_u8: torch.Tensor,
    out_smma_u8: torch.Tensor,
) -> None:
    quad_rows, local_cols = c0_0.shape
    total_rows = 4 * quad_rows
    full_cols = 3 * local_cols
    if (
        c0_0.is_cuda
        and local_cols % 128 == 0
        and c0_0.stride(0) == c0_1.stride(0) == c0_2.stride(0)
        and c1_0.stride(0) == c1_1.stride(0) == c1_2.stride(0)
        and c2_0.stride(0) == c2_1.stride(0) == c2_2.stride(0)
        and c3_0.stride(0) == c3_1.stride(0) == c3_2.stride(0)
        and all(t.stride(1) == 1 for t in (c0_0, c0_1, c0_2, c1_0, c1_1, c1_2, c2_0, c2_1, c2_2, c3_0, c3_1, c3_2))
    ):
        block_m = 8
        grid = (triton.cdiv(total_rows, block_m), full_cols // 128)
        _fused_permute3_quad_mxfp8_quant_kernel[grid](
            c0_0, c0_1, c0_2,
            c1_0, c1_1, c1_2,
            c2_0, c2_1, c2_2,
            c3_0, c3_1, c3_2,
            out_vals_u8.view(torch.float8_e4m3fn),
            out_smma_u8,
            quad_rows,
            c0_0.stride(0),
            c1_0.stride(0),
            c2_0.stride(0),
            c3_0.stride(0),
            LOCAL_COLS=local_cols,
            FULL_COLS=full_cols,
            LOCAL_KTILES=local_cols // 128,
            FULL_KTILES=full_cols // 128,
            BLOCK_M=block_m,
            ALIGNED_QUAD=(quad_rows % block_m == 0),
            num_warps=4,
        )
        return
    _permute3_quad_mxfp8_quant_cpu(
        c0_0, c0_1, c0_2, c1_0, c1_1, c1_2, c2_0, c2_1, c2_2, c3_0, c3_1, c3_2,
        out_vals_u8, out_smma_u8,
    )


@_engram_permute3_quad_quant_mxfp8_op.register_fake
def _fake_engram_permute3_quad_quant_mxfp8_op(
    c0_0, c0_1, c0_2, c1_0, c1_1, c1_2, c2_0, c2_1, c2_2, c3_0, c3_1, c3_2, out_vals_u8, out_smma_u8
):
    pass


def _engram_permute3_quad_quant_mxfp8(
    c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor, local_cols: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 4 separate A2A chunks ``(c0, c1, c2, c3)`` directly into one MXFP8 base pair without ``torch.cat``."""
    if c0.ndim == 3:
        c0_0, c0_1, c0_2 = c0[0], c0[1], c0[2]
        c1_0, c1_1, c1_2 = c1[0], c1[1], c1[2]
        c2_0, c2_1, c2_2 = c2[0], c2[1], c2[2]
        c3_0, c3_1, c3_2 = c3[0], c3[1], c3[2]
        quad_rows = c0.shape[1]
    else:
        quad_rows = c0.shape[0]
        c0_0, c0_1, c0_2 = c0[:, :local_cols], c0[:, local_cols : 2 * local_cols], c0[:, 2 * local_cols : 3 * local_cols]
        c1_0, c1_1, c1_2 = c1[:, :local_cols], c1[:, local_cols : 2 * local_cols], c1[:, 2 * local_cols : 3 * local_cols]
        c2_0, c2_1, c2_2 = c2[:, :local_cols], c2[:, local_cols : 2 * local_cols], c2[:, 2 * local_cols : 3 * local_cols]
        c3_0, c3_1, c3_2 = c3[:, :local_cols], c3[:, local_cols : 2 * local_cols], c3[:, 2 * local_cols : 3 * local_cols]
    total_rows = 4 * quad_rows
    full_cols = 3 * local_cols
    m_tiles = (total_rows + 127) // 128
    k_tiles = full_cols // 128
    out_vals_u8 = torch.empty((total_rows, full_cols), dtype=torch.uint8, device=c0.device)
    smma_alloc = torch.empty if total_rows % 128 == 0 else torch.zeros
    out_smma_u8 = smma_alloc((1, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=c0.device)
    _engram_permute3_quad_quant_mxfp8_op(
        c0_0, c0_1, c0_2, c1_0, c1_1, c1_2, c2_0, c2_1, c2_2, c3_0, c3_1, c3_2,
        out_vals_u8, out_smma_u8,
    )
    return out_vals_u8.view(torch.float8_e4m3fn), out_smma_u8


@triton.jit
def _engram_mix_blocks4_kernel(
    STATE, B0, B1, B2, B3, NORM_W, MASK, OUT, EPS,
    HIDDEN: tl.constexpr, BLOCK_OUT: tl.constexpr, STREAMS: tl.constexpr,
    TILE: tl.constexpr, HAS_MASK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // STREAMS
    stream_id = row % STREAMS
    state_base = row * HIDDEN
    weight_base = stream_id * HIDDEN
    blk_row_base = token * BLOCK_OUT
    tiles_per_hidden: tl.constexpr = HIDDEN // TILE
    tiles_per_block: tl.constexpr = BLOCK_OUT // TILE
    val_global_tile0: tl.constexpr = STREAMS * tiles_per_hidden
    idx = tl.arange(0, TILE)

    h_sq = tl.zeros((TILE,), dtype=tl.float32)
    k_sq = tl.zeros((TILE,), dtype=tl.float32)
    dot_acc = tl.zeros((TILE,), dtype=tl.float32)
    for t in tl.static_range(tiles_per_hidden):
        col = t * TILE + idx
        h = tl.load(STATE + state_base + col).to(tl.float32)
        w = tl.load(NORM_W + weight_base + col).to(tl.float32)
        global_tile = stream_id * tiles_per_hidden + t
        blk_id = global_tile // tiles_per_block
        blk_col = (global_tile % tiles_per_block) * TILE + idx
        if blk_id == 0:
            k = tl.load(B0 + blk_row_base + blk_col).to(tl.float32)
        elif blk_id == 1:
            k = tl.load(B1 + blk_row_base + blk_col).to(tl.float32)
        elif blk_id == 2:
            k = tl.load(B2 + blk_row_base + blk_col).to(tl.float32)
        else:
            k = tl.load(B3 + blk_row_base + blk_col).to(tl.float32)
        h_sq += h * h
        k_sq += k * k
        dot_acc += (h * w) * k

    h_total = tl.sum(h_sq, axis=0)
    k_total = tl.sum(k_sq, axis=0)
    dot_total = tl.sum(dot_acc, axis=0)

    inv_hidden = 1.0 / float(HIDDEN)
    rstd = tl.rsqrt(h_total * inv_hidden + EPS) * tl.rsqrt(k_total * inv_hidden + EPS)
    dot = dot_total * rstd * (float(HIDDEN) ** -0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1.0e-6))
    mag_bits = magnitude.to(tl.uint32, bitcast=True)
    dot_bits = dot.to(tl.uint32, bitcast=True)
    signed = ((mag_bits & 0x7FFFFFFF) | (dot_bits & 0x80000000)).to(tl.float32, bitcast=True)
    gate = tl.sigmoid(signed)
    if HAS_MASK:
        tok_ok = tl.load(MASK + token).to(tl.int1)
        gate = tl.where(tok_ok, gate, 0.0)

    for t in tl.static_range(tiles_per_hidden):
        col = t * TILE + idx
        h = tl.load(STATE + state_base + col).to(tl.float32)
        v_tile = val_global_tile0 + t
        v_blk_id = v_tile // tiles_per_block
        v_blk_col = (v_tile % tiles_per_block) * TILE + idx
        if v_blk_id == 0:
            v = tl.load(B0 + blk_row_base + v_blk_col).to(tl.float32)
        elif v_blk_id == 1:
            v = tl.load(B1 + blk_row_base + v_blk_col).to(tl.float32)
        elif v_blk_id == 2:
            v = tl.load(B2 + blk_row_base + v_blk_col).to(tl.float32)
        else:
            v = tl.load(B3 + blk_row_base + v_blk_col).to(tl.float32)
        tl.store(OUT + state_base + col, (h + gate * v).to(tl.bfloat16))


def _engram_mix_blocks4_cpu(state, b0, b1, b2, b3, norm_weight, mask, out, eps: float) -> None:
    tokens = state.shape[0]
    hidden = state.shape[1] // 4
    projected = torch.cat((b0, b1, b2, b3), dim=1).view(tokens, 5, hidden).to(torch.float32)
    h = state.view(tokens, 4, hidden).to(torch.float32)
    w = norm_weight.view(4, hidden).to(torch.float32)
    k = projected[:, :4, :]
    v = projected[:, 4:5, :]
    h_mean = (h * h).mean(dim=-1)
    k_mean = (k * k).mean(dim=-1)
    dot_total = ((h * w.unsqueeze(0)) * k).sum(dim=-1)
    rstd = torch.rsqrt(h_mean + eps) * torch.rsqrt(k_mean + eps)
    dot = dot_total * rstd * (hidden**-0.5)
    magnitude = torch.sqrt(dot.abs().clamp_min(1.0e-6))
    signed = torch.copysign(magnitude, dot)
    gate = torch.sigmoid(signed)
    if mask is not None:
        gate = torch.where(mask[:, None], gate, torch.zeros_like(gate))
    mixed = (h + gate.unsqueeze(-1) * v).to(state.dtype)
    out.copy_(mixed.view(tokens, 4 * hidden))


@torch.library.custom_op("flare::engram_mix_blocks4", mutates_args=("out",))
def _engram_mix_blocks4_op(
    state: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b3: torch.Tensor,
    norm_weight: torch.Tensor, mask: torch.Tensor | None, out: torch.Tensor, eps: float,
) -> None:
    tokens = state.shape[0]
    if tokens == 0:
        return
    hidden = state.shape[1] // 4
    block_out = b0.shape[1]
    if state.is_cuda and hidden % 256 == 0 and block_out % 256 == 0:
        _engram_mix_blocks4_kernel[(tokens * 4,)](
            state, b0, b1, b2, b3, norm_weight, state if mask is None else mask, out, float(eps),
            HIDDEN=hidden, BLOCK_OUT=block_out, STREAMS=4, TILE=256, HAS_MASK=mask is not None, num_warps=8,
        )
        return
    _engram_mix_blocks4_cpu(state, b0, b1, b2, b3, norm_weight, mask, out, eps)


@_engram_mix_blocks4_op.register_fake
def _fake_engram_mix_blocks4_op(state, b0, b1, b2, b3, norm_weight, mask, out, eps):
    pass


def _engram_mix_blocks4(
    state: torch.Tensor, blocks: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    norm_weight: torch.Tensor, mask: torch.Tensor | None, *, eps: float, plan=None, use_cute: bool = True,
) -> torch.Tensor:
    out = torch.empty_like(state)
    if use_cute and state.is_cuda:
        cute_fn = _b12x_engram_mix_blocks4_fn()
        if cute_fn is not None:
            return cute_fn(
                state, blocks[0], blocks[1], blocks[2], blocks[3], norm_weight,
                eps=float(eps), out=out, token_mask=mask, streams=4, plan=plan,
            )
    _engram_mix_blocks4_op(state, blocks[0], blocks[1], blocks[2], blocks[3], norm_weight, mask, out, float(eps))
    return out


@triton.jit(do_not_specialize=["prepared_tokens"])
def _lookup_a2a_chunk_vec4_kernel(
    weight, scales, hashes, num_tokens, rank_ptr, out, prepared_tokens,
    BEGIN: tl.constexpr, CHUNK_ROWS: tl.constexpr, SHARD_ROWS: tl.constexpr, HALF_TOKENS: tl.constexpr,
    T: tl.constexpr, ROWS: tl.constexpr, WORLD: tl.constexpr, LOCAL_HEADS: tl.constexpr,
    STAGED_HEADS: tl.constexpr, STRIDED_RANK: tl.constexpr,
    HAS_ASYM: tl.constexpr = False, R0: tl.constexpr = 0, R1: tl.constexpr = 0, R2: tl.constexpr = 0,
    ROWS_PER_CTA: tl.constexpr = 4, CONTIG_ALL_HEADS: tl.constexpr = True, HAS_ROW_TAIL: tl.constexpr = False,
):
    """Coalesced multi-head x multi-row FP8 Engram A2A chunk dequantization kernel (0 B stack)."""
    pid = tl.program_id(0).to(tl.int64)
    total_out_rows = WORLD * CHUNK_ROWS
    base_row = pid * ROWS_PER_CTA
    nt = tl.load(num_tokens).to(tl.int64)
    nt_ok = (nt >= 0) & (nt <= T)
    rank = tl.load(rank_ptr).to(tl.int64) if STRIDED_RANK else tl.full((), 0, tl.int64)

    if CONTIG_ALL_HEADS:
        hidx = tl.arange(0, LOCAL_HEADS).to(tl.int64)
        sidx = tl.arange(0, LOCAL_HEADS * 8).to(tl.int64)
        col_all = tl.arange(0, LOCAL_HEADS * 256).to(tl.int64)
        for row_off in tl.static_range(ROWS_PER_CTA):
            out_row = base_row + row_off
            row_valid = (out_row < total_out_rows) if HAS_ROW_TAIL else True
            r = out_row // CHUNK_ROWS
            i = out_row % CHUNK_ROWS
            pos = BEGIN + i
            half_idx = pos // SHARD_ROWS
            in_half = pos % SHARD_ROWS
            if HAS_ASYM:
                r_split = tl.where(r == 0, R0, tl.where(r == 1, R1, R2))
                r_off = tl.where(r == 0, 0, tl.where(r == 1, R0, R0 + R1))
                t = half_idx * HALF_TOKENS + r_off + in_half
                in_shard = in_half < r_split
            else:
                t = half_idx * HALF_TOKENS + r * SHARD_ROWS + in_half
                in_shard = True
            live = row_valid & in_shard & (t < nt) & (t < prepared_tokens) & nt_ok
            row_h = tl.load(hashes + t * LOCAL_HEADS + hidx, mask=live, other=-1).to(tl.int64)
            local_h = live & (row_h >= 0) & (row_h < ROWS)
            local_s = tl.reshape(tl.broadcast_to(local_h[:, None], (LOCAL_HEADS, 8)), (LOCAL_HEADS * 8,))
            exp = tl.load(scales + t * (LOCAL_HEADS * 8) + sidx, mask=local_s, other=127).to(tl.uint32)
            scale_s = (exp << 23).to(tl.float32, bitcast=True)
            scale_s = tl.where(exp == 0, 2.0**-127, scale_s)
            scale_s = tl.where(exp == 255, float("nan"), scale_s)
            local_w = tl.reshape(tl.broadcast_to(local_h[:, None], (LOCAL_HEADS, 256)), (LOCAL_HEADS * 256,))
            quant = tl.load(weight + t * (LOCAL_HEADS * 256) + col_all, mask=local_w, other=0.0).to(tl.float32)
            scale_w = tl.reshape(tl.broadcast_to(scale_s[:, None], (LOCAL_HEADS * 8, 32)), (LOCAL_HEADS * 256,))
            out_vec = tl.where(local_w, (quant * scale_w).to(tl.bfloat16), 0)
            if HAS_ROW_TAIL:
                tl.store(out + out_row * (LOCAL_HEADS * 256) + col_all, out_vec, mask=row_valid)
            else:
                tl.store(out + out_row * (LOCAL_HEADS * 256) + col_all, out_vec)
    else:
        sidx8 = tl.arange(0, 8).to(tl.int64)
        col256 = tl.arange(0, 256).to(tl.int64)
        for row_off in tl.static_range(ROWS_PER_CTA):
            out_row = base_row + row_off
            row_valid = (out_row < total_out_rows) if HAS_ROW_TAIL else True
            r = out_row // CHUNK_ROWS
            i = out_row % CHUNK_ROWS
            pos = BEGIN + i
            half_idx = pos // SHARD_ROWS
            in_half = pos % SHARD_ROWS
            if HAS_ASYM:
                r_split = tl.where(r == 0, R0, tl.where(r == 1, R1, R2))
                r_off = tl.where(r == 0, 0, tl.where(r == 1, R0, R0 + R1))
                t = half_idx * HALF_TOKENS + r_off + in_half
                in_shard = in_half < r_split
            else:
                t = half_idx * HALF_TOKENS + r * SHARD_ROWS + in_half
                in_shard = True
            live = row_valid & in_shard & (t < nt) & (t < prepared_tokens) & nt_ok
            for lh in tl.static_range(LOCAL_HEADS):
                head = rank + lh * WORLD if STRIDED_RANK else lh
                local_row = t * STAGED_HEADS + head
                row_h = tl.load(hashes + local_row, mask=live, other=-1).to(tl.int64)
                local = live & (row_h >= 0) & (row_h < ROWS)
                exp8 = tl.load(scales + local_row * 8 + sidx8, mask=local, other=127).to(tl.uint32)
                scale8 = (exp8 << 23).to(tl.float32, bitcast=True)
                scale8 = tl.where(exp8 == 0, 2.0**-127, scale8)
                scale8 = tl.where(exp8 == 255, float("nan"), scale8)
                quant = tl.load(weight + local_row * 256 + col256, mask=local, other=0.0).to(tl.float32)
                scale256 = tl.reshape(tl.broadcast_to(scale8[:, None], (8, 32)), (256,))
                out_vec = tl.where(local, (quant * scale256).to(tl.bfloat16), 0)
                if HAS_ROW_TAIL:
                    tl.store(out + out_row * (LOCAL_HEADS * 256) + lh * 256 + col256, out_vec, mask=row_valid)
                else:
                    tl.store(out + out_row * (LOCAL_HEADS * 256) + lh * 256 + col256, out_vec)


def _vec4_launch_cfg(*, world: int, chunk_rows: int, local_heads: int, staged_heads: int, strided_rank: bool, rows_per_cta: int = 4):
    total_rows = world * chunk_rows
    grid = ((total_rows + rows_per_cta - 1) // rows_per_cta,)
    contig_all = (not strided_rank) and (staged_heads == local_heads) and (local_heads in (1, 2, 4, 8))
    has_tail = (total_rows % rows_per_cta) != 0
    return grid, contig_all, has_tail, 1


def _lookup_a2a_chunk_cpu(
    weight, scales, hashes, count, rank_tensor, out,
    *, begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank, rank_splits=None,
) -> None:
    tokens = hashes.shape[0]
    nt = int(count.reshape(-1)[0].item())
    valid_nt = 0 <= nt <= tokens
    rank = int(rank_tensor.reshape(-1)[0].item()) if strided_rank else 0
    heads = [rank + lh * world for lh in range(local_heads)] if strided_rank else list(range(local_heads))
    pos = torch.arange(begin, begin + chunk_rows, dtype=torch.int64)
    half_idx = pos // shard_rows
    in_half = pos % shard_rows
    if rank_splits is not None and len(rank_splits) == world:
        splits_t = torch.tensor(rank_splits, dtype=torch.int64)[:, None]
        offs = []
        cur = 0
        for sp in rank_splits:
            offs.append(cur)
            cur += int(sp)
        offs_t = torch.tensor(offs, dtype=torch.int64)[:, None]
        t_idx = half_idx[None, :] * half_tokens + offs_t + in_half[None, :]
        in_shard = in_half[None, :] < splits_t
    else:
        ranks = torch.arange(world, dtype=torch.int64)[:, None]
        t_idx = half_idx[None, :] * half_tokens + ranks * shard_rows + in_half[None, :]
        in_shard = torch.ones_like(t_idx, dtype=torch.bool)
    live = in_shard & (t_idx < nt) & (t_idx < tokens) if valid_nt else torch.zeros_like(t_idx, dtype=torch.bool)
    out.zero_()
    out_v = out.view(world, chunk_rows, local_heads, 256)
    for lh, head in enumerate(heads):
        h_ids = hashes[t_idx.clamp(0, max(tokens - 1, 0)), head]
        loc = live & (h_ids >= 0) & (h_ids < table_rows)
        if not bool(loc.any().item()):
            continue
        lrow = (t_idx * staged_heads + head).clamp(0, max(weight.shape[0] - 1, 0))
        quant = weight[lrow].view(torch.float8_e4m3fn).to(torch.float32)
        exp = scales[lrow].to(torch.int32)
        sc = (exp << 23).view(torch.float32)
        sc = torch.where(exp == 0, torch.full_like(sc, 2.0**-127), sc)
        sc = torch.where(exp == 255, torch.full_like(sc, float("nan")), sc)
        res = (quant * sc.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
        out_v[:, :, lh, :] = torch.where(loc.unsqueeze(-1), res, torch.zeros_like(res))


def _run_lookup_a2a_chunk(
    weight, scales, hashes, count, rank_tensor, out,
    begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
    r0=0, r1=0, r2=0,
) -> None:
    has_asym = bool(r0 > 0 and world == 3)
    rank_splits = (r0, r1, r2) if has_asym else None
    if out.is_cuda:
        tokens = hashes.shape[0]
        grid, contig_all, has_tail, num_warps = _vec4_launch_cfg(
            world=world, chunk_rows=chunk_rows, local_heads=local_heads,
            staged_heads=staged_heads, strided_rank=strided_rank,
        )
        _lookup_a2a_chunk_vec4_kernel[grid](
            weight.view(torch.float8_e4m3fn), scales, hashes, count, rank_tensor, out, tokens,
            BEGIN=begin, CHUNK_ROWS=chunk_rows, SHARD_ROWS=shard_rows, HALF_TOKENS=half_tokens,
            T=tokens, ROWS=table_rows, WORLD=world, LOCAL_HEADS=local_heads, STAGED_HEADS=staged_heads,
            STRIDED_RANK=strided_rank, HAS_ASYM=has_asym, R0=r0, R1=r1, R2=r2,
            ROWS_PER_CTA=4, CONTIG_ALL_HEADS=contig_all, HAS_ROW_TAIL=has_tail, num_warps=num_warps,
        )
        return
    _lookup_a2a_chunk_cpu(
        weight, scales, hashes, count, rank_tensor, out,
        begin=begin, chunk_rows=chunk_rows, shard_rows=shard_rows, half_tokens=half_tokens,
        world=world, local_heads=local_heads, staged_heads=staged_heads, table_rows=table_rows,
        strided_rank=strided_rank, rank_splits=rank_splits,
    )


@torch.library.custom_op("flare::engram_lookup_a2a_chunk_wait", mutates_args=("out", "timings", "barrier_output"))
def _engram_lookup_a2a_chunk_wait(
    source: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, hashes: torch.Tensor,
    count: torch.Tensor, rank_tensor: torch.Tensor, out: torch.Tensor, timings: torch.Tensor,
    frame: torch.Tensor, barrier_input: torch.Tensor, barrier_output: torch.Tensor,
    interval: int, barrier: int, event: int, begin: int, chunk_rows: int, shard_rows: int,
    half_tokens: int, world: int, local_heads: int, staged_heads: int, table_rows: int,
    strided_rank: bool, r0: int = 0, r1: int = 0, r2: int = 0,
) -> None:
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
    _run_lookup_a2a_chunk(
        weight, scales, hashes, count, rank_tensor, out,
        begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
        r0, r1, r2,
    )


@_engram_lookup_a2a_chunk_wait.register_fake
def _engram_lookup_a2a_chunk_wait_fake(
    source, weight, scales, hashes, count, rank_tensor, out, timings, frame,
    barrier_input, barrier_output, interval, barrier, event,
    begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
    r0=0, r1=0, r2=0,
) -> None:
    pass


@torch.library.custom_op(
    "flare::engram_lookup_a2a_chunk_wait_stream", mutates_args=("out", "timings", "frame", "barrier_output")
)
def _engram_lookup_a2a_chunk_wait_on_stream(
    source: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, hashes: torch.Tensor,
    count: torch.Tensor, rank_tensor: torch.Tensor, out: torch.Tensor, timings: torch.Tensor,
    frame: torch.Tensor, barrier_input: torch.Tensor, barrier_output: torch.Tensor,
    interval: int, barrier: int, event: int, begin: int, chunk_rows: int, shard_rows: int,
    half_tokens: int, world: int, local_heads: int, staged_heads: int, table_rows: int,
    strided_rank: bool, stream_handle: int, r0: int = 0, r1: int = 0, r2: int = 0, ready_ev: int = -1,
) -> None:
    if not source.is_cuda or stream_handle == 0:
        wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
        _run_lookup_a2a_chunk(
            weight, scales, hashes, count, rank_tensor, out,
            begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
            r0, r1, r2,
        )
        return
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream_handle, device=source.device)
    aux.wait_stream(main)
    with torch.cuda.stream(aux):
        wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
        if ready_ev >= 0:
            _ENGRAM_EVENTS[ready_ev].get().record(aux)
        _run_lookup_a2a_chunk(
            weight, scales, hashes, count, rank_tensor, out,
            begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
            r0, r1, r2,
        )


@_engram_lookup_a2a_chunk_wait_on_stream.register_fake
def _engram_lookup_a2a_chunk_wait_on_stream_fake(
    source, weight, scales, hashes, count, rank_tensor, out, timings, frame,
    barrier_input, barrier_output, interval, barrier, event,
    begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
    stream_handle, r0=0, r1=0, r2=0, ready_ev=-1,
) -> None:
    pass


@torch.library.custom_op("flare::engram_lookup_a2a_chunk", mutates_args=("out",))
def _engram_lookup_a2a_chunk(
    source: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor, hashes: torch.Tensor,
    count: torch.Tensor, rank_tensor: torch.Tensor, out: torch.Tensor,
    begin: int, chunk_rows: int, shard_rows: int, half_tokens: int, world: int,
    local_heads: int, staged_heads: int, table_rows: int, strided_rank: bool,
    r0: int = 0, r1: int = 0, r2: int = 0, wait_ev: int = -1, extra_dep: torch.Tensor | None = None,
) -> None:
    del extra_dep
    if wait_ev >= 0 and source.is_cuda:
        torch.cuda.current_stream(source.device).wait_event(_ENGRAM_EVENTS[wait_ev].get())
    _run_lookup_a2a_chunk(
        weight, scales, hashes, count, rank_tensor, out,
        begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
        r0, r1, r2,
    )


@_engram_lookup_a2a_chunk.register_fake
def _engram_lookup_a2a_chunk_fake(
    source, weight, scales, hashes, count, rank_tensor, out,
    begin, chunk_rows, shard_rows, half_tokens, world, local_heads, staged_heads, table_rows, strided_rank,
    r0=0, r1=0, r2=0, wait_ev=-1, extra_dep=None,
) -> None:
    pass


class _KConcatStreamedBlockProjection:
    """Apply ONE single K-concatenated ``[block_out, world*local_cols]`` MXFP8 GEMM per output block."""

    def __init__(self, projection, *, full_cols: int, block_out: int, values_dtype: torch.dtype, scale_dtype: torch.dtype):
        self.projection = projection
        self.full_cols = int(full_cols)
        self.block_out = int(block_out)
        self.values_dtype = values_dtype
        self.scale_dtype = scale_dtype
        self.plan = getattr(projection, "plan", None)
        self.quantizer_plan = getattr(projection, "quantizer_plan", None)

    def plans(self):
        return tuple(p for p in (self.plan, self.quantizer_plan) if p is not None)

    def _block_weight(self, vals_full: torch.Tensor, sc_phys_full: torch.Tensor):
        from b12x.gemm._shared.wo_mxfp8 import MXFP8Rows
        from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

        w_vals = vals_full.view(self.values_dtype)
        w_sc = sc_phys_full.view(self.scale_dtype).permute(3, 4, 1, 5, 2, 0)
        return MXFP8LinearWeight(
            weight=MXFP8Rows(values=w_vals, scale_rows=None, scale_mma=w_sc, values_tiled=None),
            in_features=self.full_cols,
            padded_in_features=self.full_cols,
            out_features=self.block_out,
        )

    def __call__(self, source: torch.Tensor, vals_full: torch.Tensor, sc_phys_full: torch.Tensor, *, encoded_bases=None) -> torch.Tensor:
        if encoded_bases is not None:
            return self.projection(
                source, encoded_bases=encoded_bases, prequantized=True, weight=self._block_weight(vals_full, sc_phys_full)
            )
        return self.projection(source, weight=self._block_weight(vals_full, sc_phys_full))


class _StreamedBlockProjection:
    """Apply ONE shared ``[block_out, local_cols]`` MXFP8 GEMM across ``world_size`` ranks for one output block."""

    def __init__(self, projection, *, local_cols: int, world_size: int, template_block_weight):
        self.projection = projection
        self.local_cols = local_cols
        self.world_size = world_size
        self.template_weight = template_block_weight
        self.plan = getattr(projection, "plan", None)
        self.quantizer_plan = getattr(projection, "quantizer_plan", None)
        packed = template_block_weight.weight
        self.values_shape = tuple(packed.values.shape)
        self.values_dtype = packed.values.dtype
        sc_phys = packed.scale_mma.permute(5, 2, 4, 0, 1, 3)
        self.scale_phys_shape = tuple(sc_phys.shape)
        self.scale_dtype = sc_phys.dtype

    def plans(self):
        return tuple(p for p in (self.plan, self.quantizer_plan) if p is not None)

    def _rank_weight(self, vals_r: torch.Tensor, sc_r: torch.Tensor):
        w_vals = vals_r.view(torch.uint8).view(self.values_dtype).view(self.values_shape)
        w_sc = sc_r.view(torch.uint8).view(self.scale_dtype).view(self.scale_phys_shape).permute(3, 4, 1, 5, 2, 0)
        return replace(
            self.template_weight,
            weight=replace(self.template_weight.weight, values=w_vals, scale_mma=w_sc, scale_rows=None),
        )

    def __call__(self, source: torch.Tensor, vals_g: torch.Tensor, sc_g: torch.Tensor) -> torch.Tensor:
        c = self.local_cols
        first = source[0].contiguous() if source.ndim == 3 else source[:, :c].contiguous()
        out = self.projection(first, weight=self._rank_weight(vals_g[0], sc_g[0]))
        for r in range(1, self.world_size):
            chunk = _engram_slice_after(source, out, r, c)
            partial = self.projection(chunk, weight=self._rank_weight(vals_g[r], sc_g[r]))
            _engram_accum_add(out, partial)
        return out


class _GatheredRankBlockProjection:
    """Apply ONE shared [25600, local_cols] projection plan across gathered rank-blocks."""

    def __init__(self, projection, *, local_cols: int, world_size: int, template_weight):
        self.projection = projection
        self.local_cols = local_cols
        self.world_size = world_size
        self.template_weight = template_weight
        self.plan = getattr(projection, "plan", None)
        self.quantizer_plan = getattr(projection, "quantizer_plan", None)
        packed = template_weight.weight
        self.values_shape = tuple(packed.values.shape)
        self.values_dtype = packed.values.dtype
        self.values_bytes = packed.values.numel() * packed.values.element_size()
        sc_phys = packed.scale_mma.permute(5, 2, 4, 0, 1, 3)
        self.scale_phys_shape = tuple(sc_phys.shape)
        self.scale_dtype = sc_phys.dtype
        self.scale_bytes = sc_phys.numel() * sc_phys.element_size()

    def plans(self):
        return tuple(p for p in (self.plan, self.quantizer_plan) if p is not None)

    def _unpack_single_rank(self, rank_bf16: torch.Tensor):
        rank_u8 = rank_bf16.view(torch.uint8).reshape(-1)
        w_vals = rank_u8[: self.values_bytes].view(self.values_dtype).view(self.values_shape)
        w_sc = (
            rank_u8[self.values_bytes : self.values_bytes + self.scale_bytes]
            .view(self.scale_dtype)
            .view(self.scale_phys_shape)
            .permute(3, 4, 1, 5, 2, 0)
        )
        return replace(
            self.template_weight,
            weight=replace(self.template_weight.weight, values=w_vals, scale_mma=w_sc, scale_rows=None),
        )

    def __call__(self, source, *, full_w: torch.Tensor | None = None, weight_chunks=None, rank_bufs=None):
        c = self.local_cols

        def _rank_weight(r: int):
            if rank_bufs is not None:
                return self._unpack_single_rank(rank_bufs[r])
            if weight_chunks is not None:
                buf = weight_chunks[0][r] if len(weight_chunks) == 1 else torch.cat([ch[r] for ch in weight_chunks], dim=0)
                return self._unpack_single_rank(buf)
            if full_w is None:
                raise ValueError("_GatheredRankBlockProjection requires full_w, weight_chunks, or rank_bufs")
            return self._unpack_single_rank(full_w[r])

        first = source[0].contiguous() if source.ndim == 3 else source[:, :c].contiguous()
        out = self.projection(first, weight=_rank_weight(0))
        for r in range(1, self.world_size):
            chunk = _engram_slice_after(source, out, r, c)
            partial = self.projection(chunk, weight=_rank_weight(r))
            _engram_accum_add(out, partial)
        return out


class PreparedEngram:
    SIDE_PURPOSE = "ds41-engram"

    def __init__(
        self,
        layer,
        weights,
        tables,
        source,
        output,
        metadata,
        pool,
        *,
        scratch,
        session,
        name,
        workspace,
        runtime=None,
        gather_runtime=None,
        coordinator=None,
        examples=None,
        defer_reduce_functional=False,
        row_shard=None,
        min_gather_chunks: int = 1,
        policy=None,
        chunk_rows: int = 0,
    ):
        from b12x.comm import pcie
        from ignition.preparation.scratch import ScratchArena

        self.pool = pool
        self.policy = policy
        tokens, device = metadata.token_ids.numel(), source.device
        mask, gathered, projected = scratch.mask, scratch.gathered, scratch.projected
        local, partial = scratch.local, scratch.partial
        chunk = local.shape[0]
        self.chunk_rows = int(chunk_rows) if chunk_rows else (chunk if chunk < tokens else 0)
        self.chunked = bool(self.chunk_rows and self.chunk_rows < tokens)
        self.bounds = (
            tuple((start, min(start + self.chunk_rows, tokens)) for start in range(0, tokens, self.chunk_rows))
            if self.chunked
            else ((0, tokens),)
        )
        self.columns = tables.columns
        self.sharded = tables.shard.world_size > 1
        if self.sharded and runtime is None:
            raise ValueError("sharded Engram projection requires a collective runtime")
        hashes = getattr(tables.inputs[layer], "hashes", None)
        staged_heads = 24 if hashes is None else hashes.shape[1]
        expected_local_heads = 24 // tables.shard.world_size
        if staged_heads not in (24, expected_local_heads):
            raise ValueError("Engram staged head width must match full or rank-local heads")
        self.compact_lookup = self.sharded and staged_heads == expected_local_heads
        self.direct_local = self.compact_lookup

        local_cols = 6144 // tables.shard.world_size
        dma_ag_runtime = (
            runtime
            if isinstance(runtime, pcie.DmaAllReduce)
            else (gather_runtime if isinstance(gather_runtime, pcie.DmaAllReduce) else None)
        )
        is_dma = dma_ag_runtime is not None
        self.use_projection_gather = bool(
            self.sharded
            and is_dma
            and weights.get("projection_gather", False)
            and "projection_full" not in weights
            and tokens >= 512
            and not self.chunked
        )
        use_roce_gather = (
            self.sharded
            and not is_dma
            and row_shard is not None
            and row_shard_surfaces(runtime)
            and "projection_full" in weights
            and tokens >= 512
        )
        self.use_all_gather = (
            self.sharded
            and ("projection_full" in weights or self.use_projection_gather)
            and tokens >= 512
            and not self.chunked
            and (is_dma or use_roce_gather)
        )
        ag_runtime = dma_ag_runtime if (self.use_all_gather and is_dma) else runtime
        self.ag_is_dcp = False
        if self.use_all_gather and is_dma and examples is not None and gathered.shape != (tokens, 6144):
            gathered = declaration_tensor(examples, "engram.gathered", (tokens, 6144), torch.bfloat16, device)
        needs_gathered = (not self.direct_local) or self.use_all_gather
        checks = [(mask, (tokens,), torch.bool), (local, (chunk, local_cols), torch.bfloat16), (projected, (chunk, 25600), torch.bfloat16)]
        if needs_gathered:
            checks.append((gathered, (tokens, 6144), torch.bfloat16))
        if not self.use_all_gather:
            checks.append((partial, (chunk, 25600), torch.bfloat16))
        for tensor, shape, dtype in checks:
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device or not tensor.is_contiguous():
                raise ValueError("Engram scratch must match the contiguous lookup and projection geometry")

        no_barrier = bool(getattr(tables, "no_readiness_barrier", False))
        barrier = (
            None
            if no_barrier
            else readiness_barrier(
                device, runtime=tables.readiness_runtime, session=session,
                coordinator=coordinator, name=name + ".lookup.readiness",
            )
        )
        if self.compact_lookup:
            if local.shape[0] == tokens:
                lookup_output = local
            elif examples is not None:
                lookup_output = declaration_tensor(examples, "engram.compact_local", (tokens, local_cols), torch.bfloat16, device)
            else:
                lookup_output = torch.empty((tokens, local_cols), dtype=torch.bfloat16, device=device)
        else:
            lookup_output = gathered
        self.lookup = PreparedEngramLookup(
            tables.inputs[layer], lookup_output, metadata.live_counts[:1],
            layer=layer, token_map=tables.token_map, geometry=tables.geometry,
            session=session, name=name + ".lookup", barrier=barrier,
            world_size=tables.shard.world_size,
        ).functional(session=session)

        self.world_size = tables.shard.world_size
        self.local_cols = local_cols
        self.row_shard = True if (row_shard is not None and self.use_all_gather) else None
        self.use_all_to_all = False
        self.half_tokens = 0
        self.shard_rows = 0
        self.rank_row_splits: tuple[int, ...] = ()
        self.rank_row_offsets: tuple[int, ...] = ()
        self.a2a_shard_rows = 0
        self.is_asym_row_shard = False
        if self.row_shard is not None:
            if len(row_shard) == 5:
                rank, half_tokens, shard_rows, rank_row_splits, rank_row_offsets = row_shard
                rank_row_splits = tuple(int(x) for x in rank_row_splits)
                rank_row_offsets = tuple(int(x) for x in rank_row_offsets)
            elif len(row_shard) == 3:
                rank, half_tokens, shard_rows = row_shard
                rank_row_splits = (int(shard_rows),) * self.world_size
                rank_row_offsets = tuple(r * int(shard_rows) for r in range(self.world_size))
            elif len(row_shard) == 2:
                rank, shard_rows = row_shard
                if shard_rows <= 0 or rank < 0 or (rank + 1) * shard_rows > tokens or shard_rows * self.world_size != tokens:
                    raise ValueError("Engram row shard must partition the chunk evenly across ranks")
                s0 = rank * shard_rows
                self.half_tokens = 0
                self.shard_rows = shard_rows
                self.a2a_shard_rows = shard_rows
                self.row_shard_indices = persistent_copy(torch.arange(s0, s0 + shard_rows, dtype=torch.int64, device=device))
                mix_tokens = shard_rows
                rank_row_splits = ()
            else:
                raise ValueError("Engram row shard must be 2-, 3-, or 5-tuple")
            if rank_row_splits:
                if (
                    2 * half_tokens != tokens or shard_rows <= 0 or rank < 0 or rank >= self.world_size
                    or rank_row_offsets[rank] + shard_rows > half_tokens or sum(rank_row_splits) != half_tokens
                ):
                    raise ValueError("Engram row shard must partition both microbatch halves within the chunk")
                s0 = rank_row_offsets[rank]
                self.half_tokens = half_tokens
                self.shard_rows = shard_rows
                self.rank_row_splits = rank_row_splits
                self.rank_row_offsets = rank_row_offsets
                self.a2a_shard_rows = max(rank_row_splits)
                self.is_asym_row_shard = len(set(rank_row_splits)) > 1
                self.row_shard_indices = persistent_copy(
                    torch.cat((
                        torch.arange(s0, s0 + shard_rows, dtype=torch.int64, device=device),
                        torch.arange(half_tokens + s0, half_tokens + s0 + shard_rows, dtype=torch.int64, device=device),
                    ))
                )
                mix_tokens = 2 * shard_rows
        else:
            self.row_shard_indices = None
            mix_tokens = chunk
        self.mix_tokens = mix_tokens

        # Policy-driven streamed projection settings.
        pref = policy.prefill if policy is not None else None
        self._split_mb_pool = bool(pref.engram_split_mb_pool) if pref is not None else False
        dual_stream = bool(pref.engram_proj_stream_dual) if pref is not None else False
        proj_blocks = int(pref.engram_proj_blocks) if pref is not None else 4
        chunk_cap = int(pref.engram_prefill_chunk_rows) if pref is not None else 6144
        want_views3 = bool(pref.engram_views3_k6144) if pref is not None else False
        want_dma_opt = bool(pref.engram_dma_opt) if pref is not None else False
        want_fused_layout = bool(pref.engram_fused_layout) if pref is not None else False
        want_cute_blocks4 = bool(pref.engram_cute_blocks4) if pref is not None else False
        want_fused_post = bool(pref.fused_post_engram_halfa) if pref is not None else False
        want_quad_quant = bool(pref.engram_quad_quant) if pref is not None else False
        want_packed_stream_wg = bool(pref.packed_stream_engram_wg) if pref is not None else False

        self.gather_parts = ()
        self.gather_bounds = ()
        self.proj_packed_bf16 = None
        self.proj_gather_parts = ()
        self.proj_gather_bounds = ()
        self.projection_half = None
        self.rank_block_projection = False
        self.has_stream_block_projection = False
        self.has_stream_dual_block_projection = False
        self.has_packed_stream_block_projection = False
        self.has_packed_stream_k6144_prequant = False
        self.has_stream_dual_k6144 = False
        self.has_stream_dual_k6144_seg = False
        self.has_stream_dual_k6144_prequant = False
        self.use_engram_quad_quant = want_quad_quant
        self.has_stream_dual_blocks4_mix = False
        self.use_cute_blocks4_mix = False
        self.mix_blocks4_plan = None
        self.supports_fused_post_mix_half = False
        self.projection_dual_block = None
        self.projection_packed_block = None
        self.proj_block_packed_gather = None
        self.cr_proj_block_packed = None
        self._proj_views3_op = None
        self._lookup_ready_ev = None
        self.proj_stream_k = 1
        self.side_task = None
        self.side_stage1_task = None
        self.side_stage2_task = None

        if self.use_all_gather:
            if type(min_gather_chunks) is not int or min_gather_chunks < 1:
                raise ValueError("Engram min_gather_chunks must be a positive integer")
            world = self.world_size
            if is_dma:
                if self.row_shard is not None and self.half_tokens > 0 and PreparedAllToAll is not None:
                    total_a2a_rows = 2 * self.a2a_shard_rows
                    max_a2a_rows = min(
                        ag_runtime.shard_capacity // (local_cols * 2),
                        ag_runtime.max_bytes // (world * local_cols * 2),
                    )
                    if max_a2a_rows >= 1:
                        a2a_chunks = min(total_a2a_rows, max(min_gather_chunks, (total_a2a_rows + max_a2a_rows - 1) // max_a2a_rows))
                        a2a_step = min(max_a2a_rows, (total_a2a_rows + a2a_chunks - 1) // a2a_chunks)
                        a2a_bounds = tuple((start, min(start + a2a_step, total_a2a_rows)) for start in range(0, total_a2a_rows, a2a_step))
                        if all(
                            PreparedAllToAll.fits(
                                ag_runtime,
                                local[: world * (end - begin)].view(world, end - begin, local_cols),
                                gathered[: end - begin].view(world, end - begin, local_cols),
                            )
                            for begin, end in a2a_bounds
                        ):
                            self.use_all_to_all = True
                            self._lookup_ready_ev = _EngramEventSlot()
                            self.gather_bounds = a2a_bounds
                            self.gather_parts = tuple(
                                PreparedAllToAll(
                                    local[: world * (end - begin)].view(world, end - begin, local_cols),
                                    gathered[: end - begin].view(world, end - begin, local_cols),
                                    runtime=ag_runtime, session=session, coordinator=coordinator,
                                    name=name + ".a2a" if len(a2a_bounds) == 1 else f"{name}.a2a.{index}",
                                )
                                for index, (begin, end) in enumerate(a2a_bounds)
                            )
                if not self.use_all_to_all:
                    max_rows = ag_runtime.shard_capacity // (local_cols * 2)
                    if max_rows < 1:
                        raise ValueError("DMA runtime shard capacity is too small for Engram all-gather")
                    chunks = max(min_gather_chunks, (tokens + max_rows - 1) // max_rows)
                    step = min(max_rows, (tokens + chunks - 1) // chunks)
                    self.gather_bounds = tuple((start, min(start + step, tokens)) for start in range(0, tokens, step))
                    self.gather_parts = tuple(
                        PreparedAllGather(
                            local[begin:end],
                            gathered[begin:end].view(world, end - begin, local_cols),
                            runtime=ag_runtime, session=session, coordinator=coordinator,
                            name=name + ".gather" if len(self.gather_bounds) == 1 else f"{name}.gather.{index}",
                        )
                        for index, (begin, end) in enumerate(self.gather_bounds)
                    )
            else:
                max_rows = ag_runtime.pipe_bytes // (world * local_cols * 2)
                if max_rows < 1:
                    raise ValueError("RoCE runtime pipe capacity is too small for Engram shard gather")
                chunks = max(min_gather_chunks, (tokens + max_rows - 1) // max_rows)
                step = min(max_rows, (tokens + chunks - 1) // chunks)
                self.gather_bounds = tuple((start, min(start + step, tokens)) for start in range(0, tokens, step))
                self.gather_parts = tuple(
                    PreparedGatherShards(
                        local[begin:end],
                        gathered[begin:end].view(world * (end - begin), local_cols),
                        runtime=ag_runtime, session=session, coordinator=coordinator,
                        name=name + ".gather" if len(self.gather_bounds) == 1 else f"{name}.gather.{index}",
                    )
                    for index, (begin, end) in enumerate(self.gather_bounds)
                )
            if not defer_reduce_functional:
                for part in self.gather_parts:
                    part.functional(session=session)

            if self.use_projection_gather:
                self.rank_block_projection = True
                w_proj = weights["projection"]
                w_packed = w_proj.weight
                w_vals = w_packed.values
                w_sc_phys = w_packed.scale_mma.permute(5, 2, 4, 0, 1, 3)
                stream_k = (
                    _select_engram_proj_blocks(
                        w_vals.shape[0], w_sc_phys.shape[1], w_vals.shape[1],
                        w_sc_phys.numel() * w_sc_phys.element_size(), ag_runtime.shard_capacity,
                        proj_blocks, packed=dual_stream,
                    )
                    if (
                        dual_stream and self.row_shard is not None and self.half_tokens > 0
                        and w_vals.is_contiguous() and w_sc_phys.is_contiguous()
                        and getattr(w_proj, "out_features", w_vals.shape[0]) == w_vals.shape[0]
                    )
                    else 1
                )
                if stream_k > 1:
                    block_out = w_vals.shape[0] // stream_k
                    block_m_tiles = w_sc_phys.shape[1] // stream_k
                    v_block_rows = (block_out * w_vals.shape[1]) // 512
                    s_block_rows = (w_sc_phys.numel() * w_sc_phys.element_size() // stream_k) // 512
                    tmpl_sc = w_sc_phys[:, :block_m_tiles].permute(3, 4, 1, 5, 2, 0)
                    tmpl_block_w = replace(
                        w_proj, out_features=block_out,
                        weight=replace(w_packed, values=w_vals[:block_out], scale_mma=tmpl_sc, scale_rows=None),
                    )
                    dual_rows = 2 * self.shard_rows
                    proj_rows = _select_engram_dual_proj_rows(self.shard_rows, chunk_cap)
                    packed_block_rows = v_block_rows + s_block_rows
                    packed_k0_bf16 = (
                        declaration_tensor(examples, f"engram.proj_block_packed_src.{packed_block_rows}", (packed_block_rows, 256), torch.bfloat16, device)
                        if examples is not None else torch.empty((packed_block_rows, 256), dtype=torch.bfloat16, device=device)
                    )
                    packed_dst_ex = (
                        declaration_tensor(examples, f"engram.proj_block_packed.{packed_block_rows}", (world, packed_block_rows, 256), torch.bfloat16, device)
                        if examples is not None else torch.empty((world, packed_block_rows, 256), dtype=torch.bfloat16, device=device)
                    )
                    raw_packed_gather = PreparedAllGather(
                        packed_k0_bf16, packed_dst_ex, runtime=ag_runtime, session=session,
                        coordinator=coordinator, name=f"{name}.proj_block_packed",
                    )
                    block_out_ex = (
                        declaration_tensor(examples, f"engram.proj_block_dual_out.{block_out}", (proj_rows, block_out), projected.dtype, device)
                        if examples is not None else torch.empty((proj_rows, block_out), dtype=projected.dtype, device=device)
                    )
                    k_tiles_local = local_cols // 128
                    use_views3_k6144 = bool(
                        want_views3 and world >= 2 and raw_packed_gather.dma
                        and _runtime_supports_scratch_views(ag_runtime)
                        and local_cols % 128 == 0 and block_out % 128 == 0 and block_m_tiles * 128 == block_out
                        and tuple(w_sc_phys.shape) == (1, w_sc_phys.shape[1], k_tiles_local, 32, 4, 4)
                    )
                    if use_views3_k6144:
                        from b12x.quantization import mxfp8 as _mxfp8
                        from hyperflare_recipes.components import sm103_projection

                        full_cols = world * local_cols
                        full_k_tiles = world * k_tiles_local
                        act_k6144_ex = (
                            declaration_tensor(examples, f"engram.proj_k6144_in.{full_cols}", (proj_rows, full_cols), local.dtype, device)
                            if examples is not None else torch.zeros((proj_rows, full_cols), dtype=local.dtype, device=device)
                        )
                        w_k6144_vals_ex = (
                            declaration_tensor(examples, f"ds41_wgather.tpl.engram_k6144_vals.{block_out}.{full_cols}", (block_out, full_cols), w_vals.dtype, device)
                            if examples is not None else torch.zeros((block_out, full_cols), dtype=w_vals.dtype, device=device)
                        )
                        if examples is not None:
                            w_k6144_sc_phys_ex = declaration_tensor(
                                examples, f"ds41_wgather.tpl.engram_k6144_sc.{block_m_tiles}.{full_k_tiles}",
                                (1, block_m_tiles, full_k_tiles, 32, 4, 4), w_sc_phys.dtype, device,
                            )
                            w_k6144_sc_phys_ex.fill_(127)
                        else:
                            w_k6144_sc_phys_ex = torch.full(
                                (1, block_m_tiles, full_k_tiles, 32, 4, 4), 127, dtype=w_sc_phys.dtype, device=device
                            )
                        w_k6144_sc_ex = w_k6144_sc_phys_ex.permute(3, 4, 1, 5, 2, 0)
                        tmpl_k6144_w = replace(
                            w_proj, in_features=full_cols, padded_in_features=full_cols, out_features=block_out,
                            weight=replace(w_packed, values=w_k6144_vals_ex, scale_mma=w_k6144_sc_ex, scale_rows=None, values_tiled=None),
                        )
                        use_fused_layout_k6144 = bool(
                            want_fused_layout and world == 3 and device.type == "cuda"
                            and workspace is not None and not sm103_projection.is_sm103(device)
                            and full_cols % 128 == 0 and local_cols % 128 == 0 and self.use_all_to_all
                        )
                        act_k6144_encoded = None
                        if use_fused_layout_k6144:
                            act_v_shape, act_sr_shape, act_sm_shape = _mxfp8.dense_rows_storage_shapes(proj_rows, full_cols)
                            act_v_ex = (
                                declaration_tensor(examples, f"engram.proj_k6144_vals.{full_cols}", act_v_shape, torch.float8_e4m3fn, device)
                                if examples is not None else torch.zeros(act_v_shape, dtype=torch.float8_e4m3fn, device=device)
                            )
                            act_sr_ex = (
                                declaration_tensor(examples, f"engram.proj_k6144_srows.{full_cols}", act_sr_shape, torch.uint8, device)
                                if examples is not None else torch.full(act_sr_shape, 127, dtype=torch.uint8, device=device)
                            )
                            act_sm_ex = (
                                declaration_tensor(examples, f"engram.proj_k6144_smma.{full_cols}", act_sm_shape, torch.uint8, device)
                                if examples is not None else torch.full(act_sm_shape, 127, dtype=torch.uint8, device=device)
                            )
                            act_k6144_encoded = _mxfp8.dense_rows_from_bases(act_v_ex, act_sr_ex, act_sm_ex)
                        shared_block_proj = QuantizedProjection(
                            act_k6144_ex, tmpl_k6144_w, block_out_ex, session=session,
                            name=f"{name}.projection_dual.block_k6144", workspace=workspace,
                            activation_mode="auto", encoded=act_k6144_encoded,
                            examples=examples, example_role="engram.projection_dual_block_k6144",
                        ).functional(session=session, release_weight=True)
                        self.projection_dual_block = _KConcatStreamedBlockProjection(
                            shared_block_proj, full_cols=full_cols, block_out=block_out,
                            values_dtype=w_vals.dtype, scale_dtype=w_sc_phys.dtype,
                        )
                        use_seg_k6144 = bool(want_dma_opt and _runtime_supports_segmented_all_gather(ag_runtime))
                        self._proj_views3_op = _EngramViews3Op(
                            raw_packed_gather, world=world, block_out=block_out, local_cols=local_cols,
                            block_m_tiles=block_m_tiles, k_tiles_local=k_tiles_local,
                            v_block_rows=v_block_rows, s_block_rows=s_block_rows, segmented=use_seg_k6144,
                        )
                        self.has_stream_dual_k6144 = True
                        self.has_stream_dual_k6144_seg = use_seg_k6144
                        self.has_stream_dual_k6144_prequant = use_fused_layout_k6144
                        self.proj_stream_k_tiles_local = k_tiles_local
                    else:
                        shared_block_proj = QuantizedProjection(
                            local[:proj_rows], tmpl_block_w, block_out_ex, session=session,
                            name=f"{name}.projection_dual.block", workspace=workspace, activation_mode="auto",
                            examples=examples, example_role="engram.projection_dual_block",
                        ).functional(session=session)
                        self.projection_dual_block = _StreamedBlockProjection(
                            shared_block_proj, local_cols=local_cols, world_size=world, template_block_weight=tmpl_block_w
                        )
                    self.proj_stream_dual_rows = proj_rows
                    plans = self.projection_dual_block.plans()
                    can_overlap = bool(
                        not raw_packed_gather.single and not raw_packed_gather.roce
                        and isinstance(workspace, ScratchArena) and workspace.overlap and plans
                    )
                    if can_overlap:
                        self.cr_proj_block_packed = ConcurrentAllGather(
                            raw_packed_gather, workspace=workspace, session=session, parallel_plans=plans
                        ).functional(session=session)
                        self.proj_block_packed_gather = raw_packed_gather
                    else:
                        self.proj_block_packed_gather = raw_packed_gather.functional(session=session)
                    self.has_stream_dual_block_projection = True
                    self.has_stream_block_projection = True
                    blocks4_geom_ok = bool(
                        stream_k == 4 and block_out == 6400 and w_vals.shape[0] == 25600
                        and proj_rows in (self.shard_rows, dual_rows)
                    )
                    self.use_cute_blocks4_mix = bool(want_cute_blocks4 and _b12x_engram_mix_blocks4_fn() is not None and blocks4_geom_ok)
                    self.has_stream_dual_blocks4_mix = bool(blocks4_geom_ok and (self.use_cute_blocks4_mix or want_cute_blocks4))
                    self.projection_half = self.projection_dual_block
                    self.proj_stream_k = stream_k
                    self.proj_stream_out_features = w_vals.shape[0]
                    self.proj_stream_block_out = block_out
                    self.proj_stream_block_m_tiles = block_m_tiles
                    self.proj_stream_v_block_rows = v_block_rows
                    self.proj_stream_s_block_rows = s_block_rows
                    self.proj_stream_src_vals = w_vals
                    self.proj_stream_src_sc_phys = w_sc_phys
                    self.projection = None
                else:
                    # Packed prefill streamed Engram projection weight gather: switch monolithic
                    # 8x13.52 MB PreparedAllGather to K=4 views3_seg blocks (reusing ag_runtime IPC
                    # scratch with 0 B extra VRAM), prefetching Block 0 behind the preceding layer's
                    # MoE and overlapping Block k+1 behind Block k GEMM.
                    packed_stream_ok = False
                    if (
                        self.row_shard is None
                        and want_packed_stream_wg
                        and metadata.starts.numel() > 1
                        and tokens <= 2048
                        and world >= 2
                        and isinstance(ag_runtime, pcie.DmaAllReduce)
                        and want_views3
                        and _runtime_supports_scratch_views(ag_runtime)
                        and w_vals.is_contiguous()
                        and w_sc_phys.is_contiguous()
                        and getattr(w_proj, "out_features", w_vals.shape[0]) == w_vals.shape[0]
                        and local_cols % 128 == 0
                    ):
                        packed_stream_k = _select_engram_proj_blocks(
                            w_vals.shape[0],
                            w_sc_phys.shape[1],
                            w_vals.shape[1],
                            w_sc_phys.numel() * w_sc_phys.element_size(),
                            ag_runtime.shard_capacity,
                            proj_blocks,
                            packed=True,
                        )
                        p_block_out = w_vals.shape[0] // packed_stream_k if packed_stream_k > 1 else 0
                        p_block_m_tiles = w_sc_phys.shape[1] // packed_stream_k if packed_stream_k > 1 else 0
                        p_k_tiles_local = local_cols // 128
                        if (
                            packed_stream_k > 1
                            and p_block_out % 128 == 0
                            and p_block_m_tiles * 128 == p_block_out
                            and tuple(w_sc_phys.shape) == (1, w_sc_phys.shape[1], p_k_tiles_local, 32, 4, 4)
                        ):
                            p_v_block_rows = (p_block_out * w_vals.shape[1]) // 512
                            p_s_block_rows = (w_sc_phys.numel() * w_sc_phys.element_size() // packed_stream_k) // 512
                            p_packed_block_rows = p_v_block_rows + p_s_block_rows
                            p_packed_k0 = (
                                declaration_tensor(
                                    examples, f"engram.proj_block_packed_src.{p_packed_block_rows}",
                                    (p_packed_block_rows, 256), torch.bfloat16, device,
                                )
                                if examples is not None
                                else torch.empty((p_packed_block_rows, 256), dtype=torch.bfloat16, device=device)
                            )
                            p_packed_dst = (
                                declaration_tensor(
                                    examples, f"engram.proj_block_packed.{p_packed_block_rows}",
                                    (world, p_packed_block_rows, 256), torch.bfloat16, device,
                                )
                                if examples is not None
                                else torch.empty((world, p_packed_block_rows, 256), dtype=torch.bfloat16, device=device)
                            )
                            p_raw_gather = PreparedAllGather(
                                p_packed_k0, p_packed_dst,
                                runtime=ag_runtime, session=session, coordinator=coordinator,
                                name=f"{name}.proj_block_packed",
                            )
                            if p_raw_gather.dma:
                                from b12x.quantization import mxfp8 as _mxfp8
                                from hyperflare_recipes.components import sm103_projection

                                full_cols = world * local_cols
                                full_k_tiles = world * p_k_tiles_local
                                p_block_out_ex = (
                                    declaration_tensor(
                                        examples, f"engram.proj_block_packed_out.{p_block_out}",
                                        (mix_tokens, p_block_out), projected.dtype, device,
                                    )
                                    if examples is not None
                                    else torch.empty((mix_tokens, p_block_out), dtype=projected.dtype, device=device)
                                )
                                p_act_ex = (
                                    declaration_tensor(
                                        examples, f"engram.proj_k6144_in.{full_cols}",
                                        (mix_tokens, full_cols), local.dtype, device,
                                    )
                                    if examples is not None
                                    else torch.zeros((mix_tokens, full_cols), dtype=local.dtype, device=device)
                                )
                                p_w_vals_ex = (
                                    declaration_tensor(
                                        examples, f"ds41_wgather.tpl.engram_k6144_vals.{p_block_out}.{full_cols}",
                                        (p_block_out, full_cols), w_vals.dtype, device,
                                    )
                                    if examples is not None
                                    else torch.zeros((p_block_out, full_cols), dtype=w_vals.dtype, device=device)
                                )
                                if examples is not None:
                                    p_w_sc_phys_ex = declaration_tensor(
                                        examples, f"ds41_wgather.tpl.engram_k6144_sc.{p_block_m_tiles}.{full_k_tiles}",
                                        (1, p_block_m_tiles, full_k_tiles, 32, 4, 4), w_sc_phys.dtype, device,
                                    )
                                    p_w_sc_phys_ex.fill_(127)
                                else:
                                    p_w_sc_phys_ex = torch.full(
                                        (1, p_block_m_tiles, full_k_tiles, 32, 4, 4), 127,
                                        dtype=w_sc_phys.dtype, device=device,
                                    )
                                p_w_sc_ex = p_w_sc_phys_ex.permute(3, 4, 1, 5, 2, 0)
                                p_tmpl_k6144_w = replace(
                                    w_proj,
                                    in_features=full_cols,
                                    padded_in_features=full_cols,
                                    out_features=p_block_out,
                                    weight=replace(
                                        w_packed,
                                        values=p_w_vals_ex,
                                        scale_mma=p_w_sc_ex,
                                        scale_rows=None,
                                        values_tiled=None,
                                    ),
                                )
                                p_use_prequant = bool(
                                    want_fused_layout
                                    and world == 3
                                    and device.type == "cuda"
                                    and workspace is not None
                                    and not sm103_projection.is_sm103(device)
                                    and full_cols % 128 == 0
                                    and local_cols % 128 == 0
                                    and not getattr(self, "ag_is_dcp", False)
                                )
                                p_act_encoded = None
                                if p_use_prequant:
                                    act_v_shape, act_sr_shape, act_sm_shape = _mxfp8.dense_rows_storage_shapes(
                                        mix_tokens, full_cols
                                    )
                                    act_v_ex = (
                                        declaration_tensor(
                                            examples, f"engram.proj_k6144_vals.{full_cols}",
                                            act_v_shape, torch.float8_e4m3fn, device,
                                        )
                                        if examples is not None
                                        else torch.zeros(act_v_shape, dtype=torch.float8_e4m3fn, device=device)
                                    )
                                    act_sr_ex = (
                                        declaration_tensor(
                                            examples, f"engram.proj_k6144_srows.{full_cols}",
                                            act_sr_shape, torch.uint8, device,
                                        )
                                        if examples is not None
                                        else torch.full(act_sr_shape, 127, dtype=torch.uint8, device=device)
                                    )
                                    act_sm_ex = (
                                        declaration_tensor(
                                            examples, f"engram.proj_k6144_smma.{full_cols}",
                                            act_sm_shape, torch.uint8, device,
                                        )
                                        if examples is not None
                                        else torch.full(act_sm_shape, 127, dtype=torch.uint8, device=device)
                                    )
                                    p_act_encoded = _mxfp8.dense_rows_from_bases(act_v_ex, act_sr_ex, act_sm_ex)
                                p_shared_proj = QuantizedProjection(
                                    p_act_ex, p_tmpl_k6144_w, p_block_out_ex,
                                    session=session, name=f"{name}.projection_packed.block_k6144", workspace=workspace,
                                    activation_mode="auto", encoded=p_act_encoded,
                                    examples=examples, example_role="engram.projection_packed_block_k6144",
                                ).functional(session=session, release_weight=True)
                                self.projection_packed_block = _KConcatStreamedBlockProjection(
                                    p_shared_proj,
                                    full_cols=full_cols,
                                    block_out=p_block_out,
                                    values_dtype=w_vals.dtype,
                                    scale_dtype=w_sc_phys.dtype,
                                )
                                p_use_seg = bool(
                                    want_dma_opt
                                    and _runtime_supports_segmented_all_gather(ag_runtime)
                                )
                                self._proj_views3_op = _EngramViews3Op(
                                    p_raw_gather,
                                    world=world,
                                    block_out=p_block_out,
                                    local_cols=local_cols,
                                    block_m_tiles=p_block_m_tiles,
                                    k_tiles_local=p_k_tiles_local,
                                    v_block_rows=p_v_block_rows,
                                    s_block_rows=p_s_block_rows,
                                    segmented=p_use_seg,
                                )
                                p_plans = self.projection_packed_block.plans()
                                p_can_overlap = bool(
                                    not p_raw_gather.single
                                    and not p_raw_gather.roce
                                    and isinstance(workspace, ScratchArena)
                                    and workspace.overlap
                                    and p_plans
                                )
                                if p_can_overlap:
                                    self.cr_proj_block_packed = ConcurrentAllGather(
                                        p_raw_gather,
                                        workspace=workspace,
                                        session=session,
                                        parallel_plans=p_plans,
                                    ).functional(session=session)
                                    self.proj_block_packed_gather = p_raw_gather
                                else:
                                    self.proj_block_packed_gather = p_raw_gather.functional(session=session)
                                self.has_packed_stream_block_projection = True
                                self.has_stream_dual_k6144 = True
                                self.has_stream_dual_k6144_seg = p_use_seg
                                self.has_packed_stream_k6144_prequant = p_use_prequant
                                self.proj_stream_k = packed_stream_k
                                self.proj_stream_out_features = w_vals.shape[0]
                                self.proj_stream_block_out = p_block_out
                                self.proj_stream_block_m_tiles = p_block_m_tiles
                                self.proj_stream_v_block_rows = p_v_block_rows
                                self.proj_stream_s_block_rows = p_s_block_rows
                                self.proj_stream_src_vals = w_vals
                                self.proj_stream_src_sc_phys = w_sc_phys
                                self.proj_stream_k_tiles_local = p_k_tiles_local
                                self.proj_packed_bf16 = None
                                self.proj_gather_bounds = ()
                                self.proj_gather_parts = ()
                                self.projection = None
                                self.projection_half = None
                                self.use_cute_blocks4_mix = bool(
                                    want_cute_blocks4
                                    and _b12x_engram_mix_blocks4_fn() is not None
                                    and packed_stream_k == 4
                                    and p_block_out == 6400
                                    and w_vals.shape[0] == 25600
                                )
                                packed_stream_ok = True
                    if not packed_stream_ok:
                        self.proj_packed_bf16 = _engram_packed_projection_bf16(w_proj)
                        total_w_rows = self.proj_packed_bf16.shape[0]
                        max_w_rows = ag_runtime.shard_capacity // 512
                        if max_w_rows < 1:
                            raise ValueError("DMA runtime shard capacity is too small for Engram projection weight all-gather")
                        w_chunks = (total_w_rows + max_w_rows - 1) // max_w_rows
                        w_step = min(max_w_rows, (total_w_rows + w_chunks - 1) // w_chunks)
                        self.proj_gather_bounds = tuple((start, min(start + w_step, total_w_rows)) for start in range(0, total_w_rows, w_step))
                        proj_parts = []
                        for idx, (begin, end) in enumerate(self.proj_gather_bounds):
                            slice_rows = end - begin
                            dst_ex = (
                                declaration_tensor(examples, f"engram.proj_gather.{slice_rows}", (world, slice_rows, 256), torch.bfloat16, device)
                                if examples is not None else torch.empty((world, slice_rows, 256), dtype=torch.bfloat16, device=device)
                            )
                            proj_parts.append(
                                PreparedAllGather(
                                    self.proj_packed_bf16[begin:end], dst_ex, runtime=ag_runtime,
                                    session=session, coordinator=coordinator, name=f"{name}.proj_gather.{idx}",
                                )
                            )
                        self.proj_gather_parts = tuple(proj_parts)
                        if not defer_reduce_functional:
                            for part in self.proj_gather_parts:
                                part.functional(session=session)
                        shared_proj = QuantizedProjection(
                            local[:mix_tokens], w_proj, projected[:mix_tokens], session=session,
                            name=name + ".projection", workspace=workspace, activation_mode="auto",
                            examples=examples, example_role="engram.projection",
                        ).functional(session=session)
                        self.projection = _GatheredRankBlockProjection(
                            shared_proj, local_cols=local_cols, world_size=world, template_weight=w_proj
                        )
            else:
                self.projection = QuantizedProjection(
                    gathered[:mix_tokens], weights["projection_full"], projected[:mix_tokens],
                    session=session, name=name + ".projection", workspace=workspace, activation_mode="auto",
                    examples=examples, example_role="engram.projection",
                ).functional(session=session)
            self.reduce = None
        else:
            self.projection = QuantizedProjection(
                local, weights["projection"], partial, session=session, name=name + ".projection",
                workspace=workspace, activation_mode="auto", examples=examples, example_role="engram.projection",
            ).functional(session=session)
            self.reduce = (
                PreparedChunkedAllReduce(
                    partial.view(-1, 5120), projected.view(-1, 5120), runtime=runtime,
                    session=session, coordinator=coordinator, name=name + ".reduce",
                )
                if self.sharded
                else None
            )
            if self.reduce is not None and not defer_reduce_functional:
                self.reduce.functional(session=session)

        self.norm_weight = weights["weight"].view(-1)
        self.eps = pool.config.text["rms_norm_eps"]
        self.mix_plan = hyperconnection.plan(
            hyperconnection.Caps(device=device, max_tokens=mix_tokens, hidden_size=5120),
            invocation={"operation": "engram_mix", "eps": self.eps, "token_mask": True},
        )
        proj_slice, mask_slice = projected[:mix_tokens], mask[:mix_tokens]
        declare(
            session,
            (
                self.mix_plan.request(
                    name=name + ".mix",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.launch(
                            source[:mix_tokens].view(mix_tokens, -1), proj_slice, self.norm_weight,
                            mask_slice, output[:mix_tokens].view(mix_tokens, -1), eps=self.eps,
                        )
                    ),
                ),
            ),
        )
        if self.use_cute_blocks4_mix:
            b4_rows = self.shard_rows if self.shard_rows > 0 else mix_tokens
            self.mix_blocks4_plan = hyperconnection.plan(
                hyperconnection.Caps(device=device, max_tokens=b4_rows, hidden_size=5120),
                invocation={"operation": "engram_mix_blocks4", "eps": self.eps, "token_mask": True},
            )
            b4_ex = (
                declaration_tensor(examples, "engram.mix_blocks4_block", (b4_rows, 6400), torch.bfloat16, device)
                if examples is not None
                else torch.empty((b4_rows, 6400), dtype=torch.bfloat16, device=device)
            )
            declare(
                session,
                (
                    self.mix_blocks4_plan.request(
                        name=name + ".mix_blocks4",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.launch(
                                source.view(tokens, -1)[:b4_rows], b4_ex, b4_ex, b4_ex, b4_ex,
                                self.norm_weight, mask[:b4_rows], output.view(tokens, -1)[:b4_rows],
                                eps=self.eps,
                            )
                        ),
                    ),
                ),
            )
            if want_fused_post and self.row_shard is not None and device.type == "cuda":
                try:
                    from b12x.norm.hyperconnection import _cute as _hc_cute
                    from b12x.norm.hyperconnection import _preparation as _hc_prep

                    if getattr(_hc_cute, "supports_fused_post_engram_mix_blocks4", lambda: False)():
                        _hc_prep.prepare_fused_post_engram_mix_blocks4(
                            hidden_size=5120, has_mask=True, device=device, eps=float(self.eps)
                        )
                        self.supports_fused_post_mix_half = True
                except Exception:
                    self.supports_fused_post_mix_half = False

    def enable_side(self, *, split: bool = False, stage1_only: bool = False, low_priority: bool = True):
        from hyperflare_recipes.components.side_streams import register

        if self.chunked or len(self.bounds) != 1:
            raise ValueError("the Engram side stream needs a graph that projects in one chunk (decode/verify)")
        if not self.sharded:
            raise ValueError("the Engram side stream is for tensor-parallel ranks")
        if stage1_only:
            self.side_stage1_task = register(
                self._run_side_stage1, self.SIDE_PURPOSE, self.columns.device, low_priority=low_priority
            )
            self.side_task = self.side_stage1_task
            return self
        if split:
            self.side_stage1_task = register(
                self._run_side_stage1, self.SIDE_PURPOSE, self.columns.device, low_priority=low_priority
            )
            self.side_stage2_task = register(
                self._run_side_stage2, self.SIDE_PURPOSE, self.columns.device, low_priority=low_priority
            )
            self.side_task = self.side_stage2_task
            return self
        self.side_task = register(self._run_side, self.SIDE_PURPOSE, self.columns.device, low_priority=low_priority)
        return self

    def _run_lookup_only(self, anchor, count, gathered, barrier_input, barrier_output, local):
        lookup, wait = self.lookup, self.lookup.wait
        if self.compact_lookup:
            from ignition.components.engram import _lookup_compact

            _lookup_compact(
                anchor, lookup.weights, lookup.scales, lookup.hashes, count, local,
                wait.timings.timestamps, wait.timings.frame, barrier_input, barrier_output,
                wait.interval, wait.handle, lookup.table_rows, lookup.handle,
            )
        else:
            from ignition.components.engram import _lookup

            _lookup(
                anchor, lookup.weights, lookup.scales, lookup.hashes, count, gathered,
                wait.timings.timestamps, wait.timings.frame, barrier_input, barrier_output,
                wait.interval, wait.handle, lookup.plan.handle, lookup.handle,
            )
            torch.index_select(gathered, 1, self.columns, out=local)

    def _run_lookup_and_proj(self, anchor, count, gathered, barrier_input, barrier_output, local, partial, workspace, bases):
        self._run_lookup_only(anchor, count, gathered, barrier_input, barrier_output, local)
        self.projection.run_into(local, partial, workspace, encoded_bases=tuple(bases) if bases else None)

    def _run_reduce(self, partial, projected):
        flat_in, flat_out = partial.view(-1, 5120), projected.view(-1, 5120)
        for (begin, end), part in zip(self.reduce.bounds, self.reduce.parts, strict=True):
            part(flat_in[begin:end], flat_out[begin:end])

    def _run_side(self, inputs, outputs):
        anchor, count = inputs
        if self.direct_local:
            barrier_input, barrier_output, local, partial, workspace, projected, *bases = outputs
            self._run_lookup_and_proj(anchor, count, None, barrier_input, barrier_output, local, partial, workspace, bases)
        else:
            gathered, barrier_input, barrier_output, local, partial, workspace, projected, *bases = outputs
            self._run_lookup_and_proj(anchor, count, gathered, barrier_input, barrier_output, local, partial, workspace, bases)
        self._run_reduce(partial, projected)

    def _run_side_stage1(self, inputs, outputs):
        anchor, count = inputs
        if self.direct_local:
            barrier_input, barrier_output, local, partial, workspace, *bases = outputs
            self._run_lookup_and_proj(anchor, count, None, barrier_input, barrier_output, local, partial, workspace, bases)
        else:
            gathered, barrier_input, barrier_output, local, partial, workspace, *bases = outputs
            self._run_lookup_and_proj(anchor, count, gathered, barrier_input, barrier_output, local, partial, workspace, bases)

    def _run_side_stage2(self, inputs, outputs):
        _, partial = inputs
        projected, = outputs
        self._run_reduce(partial, projected)

    def start_side(self, anchor, metadata, *, tokens: int | None = None):
        tokens = anchor.shape[0] if tokens is None else int(tokens)
        device = anchor.device
        barrier_input, barrier_output = self.lookup.wait.operands(anchor)
        partial, workspace, bases = self.projection.allocate(device)
        projected = torch.empty((tokens, 25600), dtype=partial.dtype, device=device)
        if self.direct_local:
            shape, dtype = self.lookup.output_layout
            local = torch.empty(shape, dtype=dtype, device=device)
            outputs = [barrier_input, barrier_output, local, partial, workspace, projected, *(bases or ())]
        else:
            shape, dtype = self.lookup.output_layout
            gathered = torch.zeros(shape, dtype=dtype, device=device)
            local = torch.empty((tokens, self.columns.numel()), dtype=gathered.dtype, device=device)
            outputs = [gathered, barrier_input, barrier_output, local, partial, workspace, projected, *(bases or ())]
        inputs = [anchor, metadata.live_counts[:1]]
        self.side_task.launch(anchor, inputs, outputs)
        return inputs, outputs

    def finish_side(self, pending, attended):
        inputs, outputs = pending
        self.side_task.join(inputs[0], inputs, [*outputs, attended])
        return outputs[5 if self.direct_local else 6]

    def start_stage1(self, anchor, metadata, *, tokens: int | None = None):
        tokens = anchor.shape[0] if tokens is None else int(tokens)
        device = anchor.device
        barrier_input, barrier_output = self.lookup.wait.operands(anchor)
        partial, workspace, bases = self.projection.allocate(device)
        if self.direct_local:
            shape, dtype = self.lookup.output_layout
            local = torch.empty(shape, dtype=dtype, device=device)
            outputs = [barrier_input, barrier_output, local, partial, workspace, *(bases or ())]
        else:
            shape, dtype = self.lookup.output_layout
            gathered = torch.zeros(shape, dtype=dtype, device=device)
            local = torch.empty((tokens, self.columns.numel()), dtype=gathered.dtype, device=device)
            outputs = [gathered, barrier_input, barrier_output, local, partial, workspace, *(bases or ())]
        inputs = [anchor, metadata.live_counts[:1]]
        self.side_stage1_task.launch(anchor, inputs, outputs)
        return inputs, outputs

    def finish_stage1(self, pending, attended):
        inputs, outputs = pending
        self.side_stage1_task.join(inputs[0], inputs, [*outputs, attended])
        return outputs[3 if self.direct_local else 4]

    def start_stage2(self, anchor, partial):
        projected = torch.empty((partial.shape[0], 25600), dtype=partial.dtype, device=partial.device)
        inputs = [anchor, partial]
        outputs = [projected]
        self.side_stage2_task.launch(anchor, inputs, outputs)
        return inputs, outputs

    def finish_stage2(self, pending, attended):
        inputs, outputs = pending
        self.side_stage2_task.join(inputs[0], inputs, [*outputs, attended])
        return outputs[0]

    def reduce_partial(self, partial):
        return self.reduce(partial.view(-1, 5120)).view(partial.shape[0], 25600)

    def lookup_local(self, source, metadata):
        gathered = self.lookup(source, metadata.live_counts[:1])
        if self.direct_local:
            return gathered
        return torch.index_select(gathered, 1, self.columns) if self.sharded else gathered

    def supports_a2a_chunk_lookup(self) -> bool:
        if (
            not self._split_mb_pool or not self.use_all_to_all or not self.direct_local
            or self.shard_rows <= 0 or self.half_tokens <= 0
        ):
            return False
        lookup = self.lookup
        if lookup is None or lookup.scales.dtype != torch.uint8 or lookup.scales.shape[-1] != 8:
            return False
        if isinstance(lookup, PreparedEngramLookup) and getattr(lookup, "plan", None) is None:
            return int(lookup.hashes.shape[1]) == 24 // self.world_size
        return False

    def lookup_local_a2a_chunk(
        self, source, metadata, begin: int, end: int, *, wait_ready: bool = True,
        stream_handle: int | None = None, record_ready_ev: bool = False,
        wait_ready_ev: bool = False, extra_dep: torch.Tensor | None = None,
    ):
        lookup = self.lookup
        chunk_rows = int(end) - int(begin)
        local_heads = 24 // self.world_size
        strided_rank = False
        staged_heads = int(lookup.hashes.shape[1])
        count = metadata.live_counts[:1]
        rank_tensor = count
        out = torch.empty((self.world_size, chunk_rows, self.local_cols), dtype=torch.bfloat16, device=source.device)
        a2a_st = int(self.a2a_shard_rows or self.shard_rows)
        asym_r = (
            (int(self.rank_row_splits[0]), int(self.rank_row_splits[1]), int(self.rank_row_splits[2]))
            if (self.is_asym_row_shard and self.world_size == 3)
            else (0, 0, 0)
        )
        ev_slot = self._lookup_ready_ev
        if wait_ready:
            barrier_input, barrier_output = lookup.wait.operands(source)
            if stream_handle is not None:
                ready_ev_h = ev_slot.handle if (record_ready_ev and ev_slot is not None) else -1
                _engram_lookup_a2a_chunk_wait_on_stream(
                    source, lookup.weights, lookup.scales, lookup.hashes, count, rank_tensor,
                    out, lookup.wait.timings.timestamps, lookup.wait.timings.frame,
                    barrier_input, barrier_output, lookup.wait.interval, lookup.wait.handle, lookup.handle,
                    int(begin), chunk_rows, a2a_st, int(self.half_tokens),
                    int(self.world_size), local_heads, staged_heads, int(lookup.table_rows),
                    strided_rank, stream_handle, asym_r[0], asym_r[1], asym_r[2], ready_ev_h,
                )
            else:
                _engram_lookup_a2a_chunk_wait(
                    source, lookup.weights, lookup.scales, lookup.hashes, count, rank_tensor,
                    out, lookup.wait.timings.timestamps, lookup.wait.timings.frame,
                    barrier_input, barrier_output, lookup.wait.interval, lookup.wait.handle, lookup.handle,
                    int(begin), chunk_rows, a2a_st, int(self.half_tokens),
                    int(self.world_size), local_heads, staged_heads, int(lookup.table_rows),
                    strided_rank, asym_r[0], asym_r[1], asym_r[2],
                )
        else:
            wait_ev_h = ev_slot.handle if (wait_ready_ev and ev_slot is not None) else -1
            _engram_lookup_a2a_chunk(
                source, lookup.weights, lookup.scales, lookup.hashes, count, rank_tensor,
                out, int(begin), chunk_rows, a2a_st, int(self.half_tokens),
                int(self.world_size), local_heads, staged_heads, int(lookup.table_rows),
                strided_rank, asym_r[0], asym_r[1], asym_r[2], wait_ev_h, extra_dep,
            )
        return out

    def prepare_all_to_all_chunk(self, local, begin, end):
        world, cols = self.world_size, self.local_cols
        if self.is_asym_row_shard:
            a2a_st = int(self.a2a_shard_rows)
            h = int(self.half_tokens)
            out = torch.zeros((world, end - begin, cols), dtype=local.dtype, device=local.device)
            for r in range(world):
                sp, off = int(self.rank_row_splits[r]), int(self.rank_row_offsets[r])
                a0, a1 = max(begin, 0), min(end, sp)
                if a1 > a0:
                    out[r, a0 - begin : a1 - begin].copy_(local[off + a0 : off + a1])
                b0, b1 = max(begin, a2a_st), min(end, a2a_st + sp)
                if b1 > b0:
                    out[r, b0 - begin : b1 - begin].copy_(local[h + off + (b0 - a2a_st) : h + off + (b1 - a2a_st)])
            return out
        st = self.shard_rows
        if end <= st:
            chunk = local[: self.half_tokens].view(world, st, cols)[:, begin:end, :]
        elif begin >= st:
            chunk = local[self.half_tokens :].view(world, st, cols)[:, begin - st : end - st, :]
        else:
            chunk = local.view(2, world, st, cols).permute(1, 0, 2, 3).reshape(world, 2 * st, cols)[:, begin:end, :]
        return chunk.contiguous()

    def slice_exchange_chunk(self, partial, begin, end):
        if self.use_all_to_all:
            return self.prepare_all_to_all_chunk(partial, begin, end)
        return partial[begin:end]

    def projection_plans(self, *, half: bool = False):
        proj = self.projection_half if (half and self.projection_half is not None) else self.projection
        if proj is None:
            proj = getattr(self, "projection_packed_block", None)
        if proj is None:
            return ()
        if hasattr(proj, "plans"):
            return proj.plans()
        return tuple(p for p in (getattr(proj, "plan", None), getattr(proj, "quantizer_plan", None)) if p is not None)

    def assemble_gathered(self, gathered_chunks):
        if self.has_stream_dual_k6144_prequant or self.has_packed_stream_k6144_prequant:
            if self.use_all_to_all and self.is_asym_row_shard:
                st, a2a_st = int(self.shard_rows), int(self.a2a_shard_rows)
                if len(gathered_chunks) == 2 and gathered_chunks[0].shape[1] == a2a_st and gathered_chunks[1].shape[1] == a2a_st:
                    return (gathered_chunks[0][:, :st, :].contiguous(), gathered_chunks[1][:, :st, :].contiguous())
                full_a2a = gathered_chunks[0] if len(gathered_chunks) == 1 else torch.cat(gathered_chunks, dim=1)
                return (full_a2a[:, :st, :].contiguous(), full_a2a[:, a2a_st : a2a_st + st, :].contiguous())
            if len(gathered_chunks) == 1:
                return gathered_chunks[0]
            if len(gathered_chunks) == 2 and gathered_chunks[0].shape[1] == self.shard_rows and gathered_chunks[1].shape[1] == self.shard_rows:
                return (gathered_chunks[0], gathered_chunks[1])
            if (
                len(gathered_chunks) == 4
                and self.use_engram_quad_quant
                and all(c.ndim == 3 and c.shape == gathered_chunks[0].shape for c in gathered_chunks)
                and 4 * gathered_chunks[0].shape[1] == 2 * self.shard_rows
                and 2 * self.shard_rows >= 1024
            ):
                return (
                    gathered_chunks[0],
                    gathered_chunks[1],
                    gathered_chunks[2],
                    gathered_chunks[3],
                )
            return torch.cat(gathered_chunks, dim=1)
        if self.rank_block_projection and not self.has_stream_dual_k6144:
            full = gathered_chunks[0] if len(gathered_chunks) == 1 else torch.cat(gathered_chunks, dim=1)
            if self.use_all_to_all and self.is_asym_row_shard:
                st, a2a_st = int(self.shard_rows), int(self.a2a_shard_rows)
                return torch.cat((full[:, :st, :], full[:, a2a_st : a2a_st + st, :]), dim=1)
            if self.row_shard_indices is not None and not self.use_all_to_all:
                full = torch.index_select(full, 1, self.row_shard_indices)
            return full
        reordered = [chunk.view(self.world_size, -1, self.local_cols).permute(1, 0, 2).reshape(-1, 6144) for chunk in gathered_chunks]
        full = reordered[0].contiguous() if len(reordered) == 1 else torch.cat(reordered, dim=0)
        if self.use_all_to_all and self.is_asym_row_shard:
            st, a2a_st = int(self.shard_rows), int(self.a2a_shard_rows)
            return torch.cat((full[:st], full[a2a_st : a2a_st + st]), dim=0)
        if self.row_shard_indices is not None and not self.use_all_to_all:
            full = torch.index_select(full, 0, self.row_shard_indices)
        return full

    def split_gathered_halves(self, gathered_chunks):
        full = self.assemble_gathered(gathered_chunks)
        if isinstance(full, tuple) and len(full) == 2:
            return full
        if isinstance(full, tuple) and len(full) == 4:
            dim = 1 if full[0].ndim == 3 else 0
            return (torch.cat(full[:2], dim=dim), torch.cat(full[2:], dim=dim))
        return _engram_split_halves(full, self.shard_rows)

    def _proj_block_views(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        c0 = k * self.proj_stream_block_out
        c1 = c0 + self.proj_stream_block_out
        m0 = k * self.proj_stream_block_m_tiles
        m1 = m0 + self.proj_stream_block_m_tiles
        v_k = self.proj_stream_src_vals[c0:c1].view(torch.uint8).view(torch.bfloat16).view(self.proj_stream_v_block_rows, 256)
        s_k = self.proj_stream_src_sc_phys[0, m0:m1].view(torch.uint8).view(torch.bfloat16).view(self.proj_stream_s_block_rows, 256)
        return v_k, s_k

    def _pack_proj_block(self, k: int) -> torch.Tensor:
        v_k, s_k = self._proj_block_views(k)
        return torch.cat((v_k, s_k), dim=0)

    def _allocate_k6144_block_buffers(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        full_cols = self.world_size * self.local_cols
        full_ktiles = self.world_size * self.proj_stream_k_tiles_local
        dst_vals = torch.empty((self.proj_stream_block_out, full_cols), dtype=torch.uint8, device=device)
        dst_sc = torch.empty((1, self.proj_stream_block_m_tiles, full_ktiles, 32, 4, 4), dtype=torch.uint8, device=device)
        return dst_vals, dst_sc

    def _gather_proj_block_sync(self, k: int, *, dependencies=()):
        if self.has_stream_dual_k6144:
            if self.has_stream_dual_k6144_seg:
                v_k, s_k = self._proj_block_views(k)
                dst_vals, dst_sc = self._allocate_k6144_block_buffers(v_k.device)
                _engram_gather_kconcat_views3_seg_sync(v_k, s_k, dst_vals, dst_sc, list(dependencies), self._proj_views3_op.handle)
                return dst_vals, dst_sc
            src = self._pack_proj_block(k)
            dst_vals, dst_sc = self._allocate_k6144_block_buffers(src.device)
            _engram_gather_kconcat_views3_sync(src, dst_vals, dst_sc, list(dependencies), self._proj_views3_op.handle)
            return dst_vals, dst_sc
        src = self._pack_proj_block(k)
        return self.proj_block_packed_gather(src, dependencies=dependencies) if dependencies else self.proj_block_packed_gather(src)

    def start_proj_block_prefetch(
        self,
        k: int = 0,
        *,
        dependencies=(),
        dma_only: bool = False,
        wait_rs_handle: int = -1,
        stream_handle_override=None,
    ):
        cr = self.cr_proj_block_packed
        if cr is None or self.proj_stream_k <= 1:
            return None
        eff_stream_h = cr.stream_handle if stream_handle_override is None else stream_handle_override
        if self.has_stream_dual_k6144:
            if self.has_stream_dual_k6144_seg:
                v_k, s_k = self._proj_block_views(k)
                deps = list(dependencies)
                if dma_only:
                    dma_token = torch.empty((1,), dtype=torch.int32, device=v_k.device)
                    if wait_rs_handle >= 0 and stream_handle_override is not None:
                        _start_engram_gather_kconcat_views3_seg_dma_on_p2p(
                            v_k, s_k, dma_token, deps, self._proj_views3_op.handle, eff_stream_h, wait_rs_handle,
                        )
                        return ("views3_seg_dma_stream", v_k, s_k, dma_token, deps, eff_stream_h)
                    _start_engram_gather_kconcat_views3_seg_dma(
                        v_k, s_k, dma_token, deps, self._proj_views3_op.handle, eff_stream_h,
                    )
                    return ("views3_seg_dma", v_k, s_k, dma_token, deps)
                dst_vals, dst_sc = self._allocate_k6144_block_buffers(v_k.device)
                _start_engram_gather_kconcat_views3_seg(
                    v_k, s_k, dst_vals, dst_sc, deps, self._proj_views3_op.handle, eff_stream_h,
                )
                return ("views3_seg", v_k, s_k, dst_vals, dst_sc, deps)
            if dma_only:
                v_k, s_k = self._proj_block_views(k)
                dma_token = torch.empty((1,), dtype=torch.int32, device=v_k.device)
                deps = list(dependencies)
                _start_engram_gather_kconcat_views3_dma(
                    v_k, dma_token, deps, self._proj_views3_op.handle, eff_stream_h,
                )
                return ("views3_dma", v_k, s_k, dma_token, deps)
            src = self._pack_proj_block(k)
            dst_vals, dst_sc = self._allocate_k6144_block_buffers(src.device)
            deps = list(dependencies)
            _start_engram_gather_kconcat_views3(
                src, dst_vals, dst_sc, deps, self._proj_views3_op.handle, eff_stream_h,
            )
            return ("views3", src, dst_vals, dst_sc, deps)
        src = self._pack_proj_block(k)
        return ("packed", cr.start(src, dependencies=dependencies))

    def finish_proj_block_prefetch(self, pending, dependency: torch.Tensor):
        cr = self.cr_proj_block_packed
        if pending[0] == "views3_seg_dma_stream":
            _, v_k, s_k, dma_token, deps, stream_h = pending
            dst_vals, dst_sc = self._allocate_k6144_block_buffers(v_k.device)
            _join_engram_gather_kconcat_views3_seg_dma(
                v_k, s_k, dma_token, dst_vals, dst_sc, deps, dependency, self._proj_views3_op.handle, stream_h,
            )
            return dst_vals, dst_sc
        if pending[0] == "views3_seg_dma":
            _, v_k, s_k, dma_token, deps = pending
            dst_vals, dst_sc = self._allocate_k6144_block_buffers(v_k.device)
            _join_engram_gather_kconcat_views3_seg_dma(
                v_k, s_k, dma_token, dst_vals, dst_sc, deps, dependency, self._proj_views3_op.handle, cr.stream_handle
            )
            return dst_vals, dst_sc
        if pending[0] == "views3_seg":
            _, v_k, s_k, dst_vals, dst_sc, deps = pending
            _join_engram_gather_kconcat_views3_seg(v_k, s_k, dst_vals, dst_sc, deps, dependency, cr.stream_handle)
            return dst_vals, dst_sc
        if pending[0] == "views3_dma":
            _, v_k, s_k, dma_token, deps = pending
            dst_vals, dst_sc = self._allocate_k6144_block_buffers(v_k.device)
            _join_engram_gather_kconcat_views3_dma(
                v_k, s_k, dma_token, dst_vals, dst_sc, deps, dependency, self._proj_views3_op.handle, cr.stream_handle
            )
            return dst_vals, dst_sc
        if pending[0] == "views3":
            _, src, dst_vals, dst_sc, deps = pending
            _join_engram_gather_kconcat_views3(src, dst_vals, dst_sc, deps, dependency, cr.stream_handle)
            return dst_vals, dst_sc
        return cr.finish(pending[1], dependency)

    @staticmethod
    def pending_proj_block_dep(pending) -> torch.Tensor:
        if pending[0] in ("views3_dma", "views3_seg_dma", "views3_seg_dma_stream", "views3_seg"):
            return pending[3]
        return pending[2] if pending[0] == "views3" else pending[1].output

    @staticmethod
    def proj_block_dep(gathered_block) -> torch.Tensor:
        return gathered_block[0] if isinstance(gathered_block, tuple) else gathered_block

    def stream_project_dual(
        self, full_or_ga, gb: torch.Tensor | None = None, *,
        prefetched_blk0=None, prefetched_blk1=None,
        on_block_prefetch_dep=None, on_after_block_done=None, on_after_prefetch_started=None,
        prefetch_dma_only: bool = False,
        defer_blk2_to_k1: bool = False,
        blk2_wait_rs_handle: int = -1,
        blk2_stream_handle=None,
    ):
        quad_chunks = None
        if isinstance(full_or_ga, tuple) and gb is None:
            if len(full_or_ga) == 2:
                ga_in, gb_in = full_or_ga
            elif len(full_or_ga) == 1:
                ga_in, gb_in = full_or_ga[0], None
            elif (
                len(full_or_ga) == 4
                and self.has_stream_dual_k6144_prequant
                and all(c.ndim == full_or_ga[0].ndim and c.shape == full_or_ga[0].shape for c in full_or_ga)
            ):
                quad_chunks = full_or_ga
                ga_in = gb_in = None
            else:
                ga_in, gb_in = torch.cat(full_or_ga, dim=1 if full_or_ga[0].ndim == 3 else 0), None
        else:
            ga_in, gb_in = full_or_ga, gb

        if quad_chunks is not None:
            quad_rows = quad_chunks[0].shape[1] if quad_chunks[0].ndim == 3 else quad_chunks[0].shape[0]
            total_rows = 4 * quad_rows
            half_rows = 2 * quad_rows
            src_dtype, src_device = quad_chunks[0].dtype, quad_chunks[0].device
            full = None
        elif gb_in is not None:
            half_rows = ga_in.shape[1] if ga_in.ndim == 3 else ga_in.shape[0]
            total_rows = 2 * half_rows
            src_dtype, src_device = ga_in.dtype, ga_in.device
            full = None
        else:
            full = ga_in
            total_rows = full.shape[1] if full.ndim == 3 else full.shape[0]
            half_rows = total_rows // 2
            if half_rows * 2 != total_rows:
                raise ValueError(f"stream_project_dual requires an even row count, got {total_rows}")
            src_dtype, src_device = full.dtype, full.device

        k_blocks = self.proj_stream_k
        b_out = self.proj_stream_block_out
        v_rows = self.proj_stream_v_block_rows
        is_k6144 = self.has_stream_dual_k6144
        use_prequant = self.has_stream_dual_k6144_prequant
        proj_rows = getattr(self, "proj_stream_dual_rows", total_rows)
        use_blocks4 = bool(
            self.has_stream_dual_blocks4_mix and k_blocks == 4 and b_out == 6400 and proj_rows in (half_rows, total_rows)
        )

        def _half_tensor(half_idx: int) -> torch.Tensor:
            if gb_in is not None:
                return ga_in if half_idx == 0 else gb_in
            if full.ndim == 3:
                return full[:, :half_rows, :] if half_idx == 0 else full[:, half_rows:, :]
            return full[:half_rows] if half_idx == 0 else full[half_rows:]

        enc_all = enc_a = enc_b = None
        enc_a_chunks, enc_b_chunks = [], []
        if use_prequant:
            if proj_rows == total_rows:
                if quad_chunks is not None:
                    all_v, all_sm = _engram_permute3_quad_quant_mxfp8(
                        quad_chunks[0], quad_chunks[1], quad_chunks[2], quad_chunks[3], self.local_cols
                    )
                elif gb_in is not None:
                    all_v, all_sm = _engram_permute3_dual_quant_mxfp8(ga_in, gb_in, self.local_cols)
                else:
                    all_v, all_sm = _engram_permute3_quant_mxfp8(full, self.local_cols)
                enc_all = (all_v, all_sm, all_sm)
                full = ga_in = gb_in = quad_chunks = None
            elif proj_rows == half_rows:
                if quad_chunks is not None:
                    a_v, a_sm = _engram_permute3_dual_quant_mxfp8(quad_chunks[0], quad_chunks[1], self.local_cols)
                    b_v, b_sm = _engram_permute3_dual_quant_mxfp8(quad_chunks[2], quad_chunks[3], self.local_cols)
                else:
                    a_v, a_sm = _engram_permute3_quant_mxfp8(_half_tensor(0), self.local_cols)
                    b_v, b_sm = _engram_permute3_quant_mxfp8(_half_tensor(1), self.local_cols)
                enc_a, enc_b = (a_v, a_sm, a_sm), (b_v, b_sm, b_sm)
                full = ga_in = gb_in = quad_chunks = None
            else:
                if quad_chunks is not None:
                    dim_q = 1 if quad_chunks[0].ndim == 3 else 0
                    ga_in = torch.cat(quad_chunks[:2], dim=dim_q)
                    gb_in = torch.cat(quad_chunks[2:], dim=dim_q)
                    quad_chunks = None
                src_a, src_b = _half_tensor(0), _half_tensor(1)
                for off in range(0, half_rows, proj_rows):
                    sub_a = src_a[:, off : off + proj_rows, :] if src_a.ndim == 3 else src_a[off : off + proj_rows]
                    av, asm = _engram_permute3_quant_mxfp8(sub_a, self.local_cols)
                    enc_a_chunks.append((av, asm, asm))
                    sub_b = src_b[:, off : off + proj_rows, :] if src_b.ndim == 3 else src_b[off : off + proj_rows]
                    bv, bsm = _engram_permute3_quant_mxfp8(sub_b, self.local_cols)
                    enc_b_chunks.append((bv, bsm, bsm))
                full = ga_in = gb_in = src_a = src_b = None
        elif quad_chunks is not None:
            full = torch.cat(quad_chunks, dim=1 if quad_chunks[0].ndim == 3 else 0)
            quad_chunks = None
        elif gb_in is not None and proj_rows == total_rows:
            full = torch.cat((ga_in, gb_in), dim=1 if ga_in.ndim == 3 else 0)
            ga_in = gb_in = None

        proj_a = None if use_blocks4 else torch.empty((half_rows, self.proj_stream_out_features), dtype=src_dtype, device=src_device)
        proj_b_direct = (
            torch.empty((half_rows, self.proj_stream_out_features), dtype=src_dtype, device=src_device)
            if (not use_blocks4 and proj_rows == total_rows)
            else None
        )
        ba_blocks, bb_blocks = [], []

        def _slice_rows(r0: int, r1: int) -> torch.Tensor:
            if gb_in is not None:
                src = ga_in if r1 <= half_rows else gb_in
                lo, hi = (r0, r1) if r1 <= half_rows else (r0 - half_rows, r1 - half_rows)
                if src.ndim == 3:
                    if is_k6144:
                        return src[:, lo:hi, :].permute(1, 0, 2).reshape(hi - lo, self.world_size * self.local_cols).contiguous()
                    return src[:, lo:hi, :].contiguous()
                return src[lo:hi].contiguous()
            if full.ndim == 3:
                if is_k6144:
                    return full[:, r0:r1, :].permute(1, 0, 2).reshape(r1 - r0, self.world_size * self.local_cols).contiguous()
                return full[:, r0:r1, :].contiguous()
            return full[r0:r1].contiguous()

        def _project_block_into_halves(vals_g: torch.Tensor, sc_g: torch.Tensor, c0: int) -> torch.Tensor:
            if proj_rows == total_rows:
                block_out = (
                    self.projection_dual_block(enc_all[0], vals_g, sc_g, encoded_bases=enc_all)
                    if use_prequant
                    else self.projection_dual_block(_slice_rows(0, total_rows) if (full.ndim == 3 and is_k6144) else full, vals_g, sc_g)
                )
                if use_blocks4:
                    ba_blocks.append(block_out[:half_rows])
                    return block_out[half_rows:]
                proj_a[:, c0 : c0 + b_out].copy_(block_out[:half_rows])
                if proj_b_direct is not None:
                    proj_b_direct[:, c0 : c0 + b_out].copy_(block_out[half_rows:])
                    return proj_b_direct
                return block_out[half_rows:].contiguous()
            if proj_rows == half_rows:
                if use_prequant:
                    out_a = self.projection_dual_block(enc_a[0], vals_g, sc_g, encoded_bases=enc_a)
                    out_b = self.projection_dual_block(enc_b[0], vals_g, sc_g, encoded_bases=enc_b)
                else:
                    out_a = self.projection_dual_block(_slice_rows(0, half_rows), vals_g, sc_g)
                    out_b = self.projection_dual_block(_slice_rows(half_rows, total_rows), vals_g, sc_g)
                if use_blocks4:
                    ba_blocks.append(out_a)
                    return out_b
                proj_a[:, c0 : c0 + b_out].copy_(out_a)
                return out_b
            for idx, off in enumerate(range(0, half_rows, proj_rows)):
                sub_a = (
                    self.projection_dual_block(enc_a_chunks[idx][0], vals_g, sc_g, encoded_bases=enc_a_chunks[idx])
                    if use_prequant
                    else self.projection_dual_block(_slice_rows(off, off + proj_rows), vals_g, sc_g)
                )
                proj_a[off : off + proj_rows, c0 : c0 + b_out].copy_(sub_a)
            bb_k = torch.empty((half_rows, b_out), dtype=src_dtype, device=src_device)
            for idx, off in enumerate(range(0, half_rows, proj_rows)):
                sub_b = (
                    self.projection_dual_block(enc_b_chunks[idx][0], vals_g, sc_g, encoded_bases=enc_b_chunks[idx])
                    if use_prequant
                    else self.projection_dual_block(_slice_rows(half_rows + off, half_rows + off + proj_rows), vals_g, sc_g)
                )
                bb_k[off : off + proj_rows].copy_(sub_b)
            return bb_k

        def _unpack_block(cur_blk):
            return (cur_blk[0], cur_blk[1], cur_blk[0]) if is_k6144 else (cur_blk[:, :v_rows, :], cur_blk[:, v_rows:, :], cur_blk)

        cr = self.cr_proj_block_packed
        use_dma_only_prefetch = bool(
            prefetch_dma_only and getattr(self, "has_stream_dual_k6144_seg", False)
        )
        if cr is not None and k_blocks > 1:
            if prefetched_blk0 is not None and prefetched_blk1 is not None and k_blocks >= 2:
                cur_blk, next_ready_blk, pending = prefetched_blk0, prefetched_blk1, None
                for k in range(k_blocks):
                    vals_g, sc_g, cur_dep = _unpack_block(cur_blk)
                    cur_blk = None
                    skip_k0_prefetch = bool(defer_blk2_to_k1 and k == 0)
                    if pending is None and not skip_k0_prefetch:
                        prefetch_idx = k + 2 if next_ready_blk is not None else k + 1
                        if prefetch_idx < k_blocks:
                            deps = on_block_prefetch_dep(k, cur_dep) if on_block_prefetch_dep is not None else (cur_dep,)
                            if not isinstance(deps, tuple):
                                deps = (deps,)
                            extra_pf_kw = {}
                            if (
                                prefetch_idx == 2
                                and k == 0
                                and blk2_wait_rs_handle >= 0
                                and blk2_stream_handle is not None
                                and use_dma_only_prefetch
                            ):
                                extra_pf_kw["wait_rs_handle"] = blk2_wait_rs_handle
                                extra_pf_kw["stream_handle_override"] = blk2_stream_handle
                            pending = self.start_proj_block_prefetch(
                                prefetch_idx,
                                dependencies=deps,
                                dma_only=use_dma_only_prefetch,
                                **extra_pf_kw,
                            )
                            if pending is not None and on_after_prefetch_started is not None:
                                on_after_prefetch_started(k, self.pending_proj_block_dep(pending))
                    bb_k = _project_block_into_halves(vals_g, sc_g, k * b_out)
                    vals_g = sc_g = None
                    if proj_b_direct is None:
                        bb_blocks.append(bb_k)
                    if next_ready_blk is not None:
                        cur_blk, next_ready_blk = next_ready_blk, None
                        if on_after_block_done is not None:
                            on_after_block_done(k, bb_k)
                    elif pending is not None:
                        cur_blk = self.finish_proj_block_prefetch(pending, bb_k)
                        pending = None
                        if on_after_block_done is not None:
                            on_after_block_done(k, self.proj_block_dep(cur_blk))
                    elif on_after_block_done is not None:
                        on_after_block_done(k, bb_k)
            else:
                cur_blk = prefetched_blk0 if prefetched_blk0 is not None else self._gather_proj_block_sync(0)
                for k in range(k_blocks):
                    vals_g, sc_g, cur_dep = _unpack_block(cur_blk)
                    cur_blk = None
                    deps = on_block_prefetch_dep(k, cur_dep) if on_block_prefetch_dep is not None else (cur_dep,)
                    if not isinstance(deps, tuple):
                        deps = (deps,)
                    pending = (
                        self.start_proj_block_prefetch(
                            k + 1, dependencies=deps, dma_only=use_dma_only_prefetch,
                        )
                        if k + 1 < k_blocks
                        else None
                    )
                    if pending is not None and on_after_prefetch_started is not None:
                        on_after_prefetch_started(k, self.pending_proj_block_dep(pending))
                    bb_k = _project_block_into_halves(vals_g, sc_g, k * b_out)
                    vals_g = sc_g = None
                    if proj_b_direct is None:
                        bb_blocks.append(bb_k)
                    cur_blk = self.finish_proj_block_prefetch(pending, bb_k) if pending is not None else None
                    if on_after_block_done is not None:
                        on_after_block_done(k, bb_k if cur_blk is None else self.proj_block_dep(cur_blk))
        else:
            for k in range(k_blocks):
                if k == 0 and prefetched_blk0 is not None:
                    cur_blk = prefetched_blk0
                elif k == 1 and prefetched_blk1 is not None:
                    cur_blk = prefetched_blk1
                else:
                    cur_blk = self._gather_proj_block_sync(k)
                vals_g, sc_g, _ = _unpack_block(cur_blk)
                cur_blk = None
                bb_k = _project_block_into_halves(vals_g, sc_g, k * b_out)
                if proj_b_direct is None:
                    bb_blocks.append(bb_k)
                if on_after_block_done is not None:
                    on_after_block_done(k, bb_k)

        if use_blocks4:
            return tuple(ba_blocks), tuple(bb_blocks)
        if proj_b_direct is not None:
            return proj_a, proj_b_direct
        proj_b = bb_blocks[0] if len(bb_blocks) == 1 else torch.cat(bb_blocks, dim=1)
        return proj_a, proj_b

    def gather_projection_rank_blocks(self):
        if len(self.proj_gather_parts) == 1:
            (begin, end), = self.proj_gather_bounds
            full_w = self.proj_gather_parts[0](self.proj_packed_bf16[begin:end])
            return tuple(full_w[r] for r in range(self.world_size))
        total_w_rows = self.proj_packed_bf16.shape[0]
        device = self.proj_packed_bf16.device
        rank_bufs = [torch.empty((total_w_rows, 256), dtype=torch.bfloat16, device=device) for _ in range(self.world_size)]
        for (begin, end), part in zip(self.proj_gather_bounds, self.proj_gather_parts, strict=True):
            chunk = part(self.proj_packed_bf16[begin:end])
            for r in range(self.world_size):
                rank_bufs[r][begin:end].copy_(chunk[r])
        return tuple(rank_bufs)

    def stream_project_packed(self, full, *, prefetched_blk0=None):
        """Stream K=4 Engram projection blocks with views3_seg double-buffering in packed prefill mode."""
        k_blocks = self.proj_stream_k
        b_out = self.proj_stream_block_out
        use_prequant = bool(getattr(self, "has_packed_stream_k6144_prequant", False))
        use_blocks4 = bool(
            getattr(self, "use_cute_blocks4_mix", False)
            and k_blocks == 4
            and b_out == 6400
        )
        if use_prequant:
            all_v, all_sm = _engram_permute3_quant_mxfp8(full, self.local_cols)
            enc_all = (all_v, all_sm, all_sm)
            src_dtype, src_device = full.dtype, full.device
            total_rows = full.shape[1] if full.ndim == 3 else full.shape[0]
            full = None
        else:
            enc_all = None
            if full.ndim == 3:
                full = (
                    full.permute(1, 0, 2)
                    .reshape(full.shape[1], self.world_size * self.local_cols)
                    .contiguous()
                )
            src_dtype, src_device = full.dtype, full.device
            total_rows = full.shape[0]

        proj_out = None if use_blocks4 else torch.empty(
            (total_rows, self.proj_stream_out_features), dtype=src_dtype, device=src_device
        )
        blocks_out: list[torch.Tensor] = []
        cr = getattr(self, "cr_proj_block_packed", None)
        use_dma_only = bool(getattr(self, "has_stream_dual_k6144_seg", False))
        if cr is not None and k_blocks > 1:
            cur_blk = prefetched_blk0 if prefetched_blk0 is not None else self._gather_proj_block_sync(0)
            for k in range(k_blocks):
                vals_g, sc_g = cur_blk[0], cur_blk[1]
                cur_dep = vals_g
                cur_blk = None
                pending = (
                    self.start_proj_block_prefetch(k + 1, dependencies=(cur_dep,), dma_only=use_dma_only)
                    if k + 1 < k_blocks
                    else None
                )
                if use_prequant:
                    block_out = self.projection_packed_block(enc_all[0], vals_g, sc_g, encoded_bases=enc_all)
                else:
                    block_out = self.projection_packed_block(full, vals_g, sc_g)
                vals_g = sc_g = None
                if use_blocks4:
                    blocks_out.append(block_out)
                else:
                    c0 = k * b_out
                    proj_out[:, c0 : c0 + b_out].copy_(block_out)
                if pending is not None:
                    cur_blk = self.finish_proj_block_prefetch(pending, block_out)
        else:
            for k in range(k_blocks):
                cur_blk = prefetched_blk0 if (k == 0 and prefetched_blk0 is not None) else self._gather_proj_block_sync(k)
                vals_g, sc_g = cur_blk[0], cur_blk[1]
                if use_prequant:
                    block_out = self.projection_packed_block(enc_all[0], vals_g, sc_g, encoded_bases=enc_all)
                else:
                    block_out = self.projection_packed_block(full, vals_g, sc_g)
                vals_g = sc_g = None
                if use_blocks4:
                    blocks_out.append(block_out)
                else:
                    c0 = k * b_out
                    proj_out[:, c0 : c0 + b_out].copy_(block_out)
        if use_blocks4:
            return tuple(blocks_out)
        return proj_out

    def project_gathered(self, gathered_chunks, *, proj_weight_chunks=None, rank_bufs=None, prefetched_blk0=None):
        full = self.assemble_gathered(gathered_chunks)
        if self.has_packed_stream_block_projection and rank_bufs is None and not proj_weight_chunks:
            return self.stream_project_packed(full, prefetched_blk0=prefetched_blk0)
        if self.has_stream_dual_block_projection and rank_bufs is None and not proj_weight_chunks:
            proj_a, proj_b = self.stream_project_dual(full, prefetched_blk0=prefetched_blk0)
            if isinstance(proj_a, tuple):
                proj_a = torch.cat(proj_a, dim=1)
            if isinstance(proj_b, tuple):
                proj_b = torch.cat(proj_b, dim=1)
            return torch.cat((proj_a, proj_b), dim=0)
        if self.use_projection_gather:
            if rank_bufs is not None:
                return self.projection(full, rank_bufs=rank_bufs)
            if proj_weight_chunks:
                return self.projection(full, weight_chunks=proj_weight_chunks)
            return self.projection(full, rank_bufs=self.gather_projection_rank_blocks())
        return self.projection(full)

    def project(self, source, metadata):
        local = self.lookup_local(source, metadata)
        return self.projection(local)

    def mix(self, source, projected, metadata):
        mask = (metadata.positions >= 0) & (metadata.token_ids < 129280)
        if self.row_shard_indices is not None:
            mask = torch.index_select(mask, 0, self.row_shard_indices)
        if isinstance(projected, tuple):
            rows = source.shape[0]
            if (
                len(projected) == 4
                and projected[0].shape == (rows, 6400)
                and source.numel() == rows * 4 * 5120
            ):
                mixed = _engram_mix_blocks4(
                    source.view(rows, -1),
                    projected,
                    self.norm_weight,
                    mask,
                    eps=self.eps,
                    plan=self.mix_blocks4_plan,
                    use_cute=self.use_cute_blocks4_mix,
                )
                return mixed.view_as(source)
            projected = torch.cat(projected, dim=1)
        output = torch.empty_like(source)
        hyperconnection.run_engram_mix(
            source.view(source.shape[0], -1), projected, self.norm_weight,
            eps=self.eps, plan=self.mix_plan, out=output.view(source.shape[0], -1), token_mask=mask,
        )
        return output

    def mix_half(self, source, projected, metadata, half_idx):
        if self.row_shard_indices is None:
            raise ValueError("half-chunk Engram mixing requires row-sharded Engram")
        shard_rows = source.shape[0]
        sl = slice(0, shard_rows) if half_idx == 0 else slice(shard_rows, 2 * shard_rows)
        mask = (metadata.positions >= 0) & (metadata.token_ids < 129280)
        mask = torch.index_select(mask, 0, self.row_shard_indices[sl])
        if isinstance(projected, tuple):
            if len(projected) == 4 and projected[0].shape == (shard_rows, 6400) and source.numel() == shard_rows * 4 * 5120:
                mixed = _engram_mix_blocks4(
                    source.view(shard_rows, -1), projected, self.norm_weight, mask,
                    eps=self.eps, plan=self.mix_blocks4_plan, use_cute=self.use_cute_blocks4_mix,
                )
                return mixed.view_as(source)
            projected = torch.cat(projected, dim=1)
        output = torch.empty_like(source)
        hyperconnection.run_engram_mix(
            source.view(shard_rows, -1), projected, self.norm_weight,
            eps=self.eps, plan=self.mix_plan, out=output.view(shard_rows, -1), token_mask=mask,
        )
        return output

    def mix_half_from_post(
        self, mlp_out, prev_res, prev_post, prev_comb, projected, metadata, half_idx, *, fallback_post
    ):
        """Fused ``incoming_post + mix_half`` via native b12x CuTe kernel when supported, else clean fallback."""
        if (
            self.supports_fused_post_mix_half
            and self.row_shard_indices is not None
            and isinstance(projected, tuple)
            and len(projected) == 4
            and prev_res.is_cuda
            and prev_res.ndim == 3
            and prev_res.shape[1:] == (4, 5120)
            and projected[0].shape == (prev_res.shape[0], 6400)
            and self.norm_weight.dtype == torch.float32
            and prev_post.dtype == torch.float32
            and prev_comb.dtype == torch.float32
            and hasattr(torch.ops.b12x, "hyperconnection_fused_post_engram_mix_blocks4")
        ):
            shard_rows = prev_res.shape[0]
            sl = slice(0, shard_rows) if half_idx == 0 else slice(shard_rows, 2 * shard_rows)
            mask = (metadata.positions >= 0) & (metadata.token_ids < 129280)
            mask = torch.index_select(mask, 0, self.row_shard_indices[sl])
            output = torch.empty_like(prev_res)
            torch.ops.b12x.hyperconnection_fused_post_engram_mix_blocks4(
                mlp_out, prev_res, prev_post, prev_comb,
                projected[0], projected[1], projected[2], projected[3],
                self.norm_weight, mask, output, float(self.eps),
            )
            return output
        out_half = fallback_post(mlp_out, prev_res, prev_post, prev_comb)
        return self.mix_half(out_half, projected, metadata, half_idx)

    def __call__(self, source, metadata, *, projected=None, prefetched_blk0=None):
        if projected is not None:
            if len(self.bounds) != 1:
                raise ValueError("a precomputed Engram projection needs a single-chunk Engram layer")
            return self.mix(source, projected, metadata)
        if self.use_all_gather:
            local = self.lookup_local(source, metadata)
            chunks = [
                part(self.slice_exchange_chunk(local, begin, end))
                for (begin, end), part in zip(self.gather_bounds, self.gather_parts, strict=True)
            ]
            projected = self.project_gathered(chunks, prefetched_blk0=prefetched_blk0)
            return self.mix(source, projected, metadata)
        if self.chunked:
            local_full = self.lookup_local(source, metadata)
            parts = []
            for begin, end in self.bounds:
                sub = local_full[begin:end]
                p = self.projection(sub)
                if self.sharded:
                    p = self.reduce(p.view(-1, 5120)).view(end - begin, 25600)
                mask = (metadata.positions[begin:end] >= 0) & (metadata.token_ids[begin:end] < 129280)
                out_c = torch.empty_like(source[begin:end])
                hyperconnection.run_engram_mix(
                    source[begin:end].view(end - begin, -1), p, self.norm_weight,
                    eps=self.eps, plan=self.mix_plan, out=out_c.view(end - begin, -1), token_mask=mask,
                )
                parts.append(out_c)
            return torch.cat(parts, dim=0)
        projected = self.project(source, metadata)
        if self.sharded:
            projected = self.reduce(projected.view(-1, 5120)).view(source.shape[0], 25600)
        return self.mix(source, projected, metadata)
