# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reusable per-layer ``CompiledStage`` pipelines for DeepSeek-V4.1 TP=3/TP=4 SM120.

Decomposes all four DeepSeek-V4.1 graph catalog families into reusable
:class:`ignition.preparation.aot.CompiledStage` pipelines driven cleanly by
:class:`DeepSeek41TP3Policy` (zero environment-variable sprawl, zero ``brrr/`` or
``exl3`` dependencies, full native ``b12x`` CuTe megakernel support):

1. **Decode / Verify / Packed-Speculative** (``decode{b}``, ``speculative{b}x1``,
   ``packed-speculative{b}x6-drafts{d}-tokens{p}``):
   - Collapses packed-spec proposal loops into unique ``(B, d)`` proposal stages
     independent of target token capacity ``P``.
   - Collapses the 40-layer target decoder into homogeneous body/stem templates +
     tail with ``begin + L0`` merged into ``stem`` and all interior layers
     ``L1..L38`` mutating preallocated ping-pong carry buffers in-place
     (``writes=()``, ``isolate_outputs=False``, 0 MiB ``graph_pool`` delta).
   - Uses Ignition indexed slot reads for verification window staging
     (``("staging", index)``), compressor pending records (``("comp_rec", slot_idx)``),
     and draft auxiliary captures (``("aux", col)``).
2. **Short Non-DMA Prefill & Shared ``suffix128``** (``prefill128``, ``prefill256``,
   ``prefill512`` plus the 128-token decoder suffix shared by all packed prefills):
   - Runs ``L20.boundary``, ``table_requests.commit``, and ``batch.finish`` inside
     the per-capacity boundary stage, drops all ``C``-sized slots, and shares 100%
     of ``suffix128`` (``L20..L39`` + tail) across all packed prefills.
3. **Row-Sharded DMA Prefill** (``prefill768..18432`` + ``terminal_prefill6144..18432``):
   - Merges ``begin + L0`` into ``stem``, preallocates single-buffered
     ``res_a``/``res_b``/``mlp_a``/``partial_b``/``mlp_b_out`` and ping-pong
     ``wg_a``/``wg_b`` weight-gather buffer pairs, and binds each layer via
     ``weight_gather.bind_layer(L, L+1)`` (``_BoundLayerWeightGather``).
   - Collapses homogeneous interior layers into reusable templates, pairs
     ``L13 + L14`` into a stage-local Engram handoff pair when ``L13`` feeds ``L14``
     (0 carry slots, ``writes=()``), and shares 100% of ``L1..L19`` between
     ``prefill{C}`` and ``terminal_prefill{C}``.
   - Capacities above ``policy.prefill.staged_row_shard_max_tokens`` fall back to a
     non-staged encoder while still sharing ``suffix128`` (keeping ``>= 18432``
     monolithic to preserve ``pool0 <= 962 MiB``).
4. **Vision** (``vision{576..9216}``):
   - Reuses 1 ViT block template 32x per patch capacity with in-place hidden carry
     (``writes=()``) and full namespace exclusion.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib

import torch
import torch.nn.functional as F
import triton

from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
from ignition.components.state import save_hidden
from ignition.preparation.aot import CompiledStage, StageTensorSpec

from hyperflare_recipes.components.collectives import PendingReduceScatter
from hyperflare_recipes.components.deepseek_vision import (
    PreparedVisionGeneration,
    _mlp_with,
    _projection_with,
)
from hyperflare_recipes.components.packed_speculation import (
    PreparedPackedSpeculativeRound,
    _apply_validation_agreement_kernel,
    _build_validation_buf_kernel,
    _mask_and_publish_confidence_kernel,
    _pack_confidence_and_valid_kernel,
    _packed_round_prologue_kernel,
    _unpack_and_publish_confidence_kernel,
)
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.parallel_draft import (
    DraftProposalState,
    PreparedParallelDraftRound,
    _verify_prologue_kernel,
)
from hyperflare_recipes.components.vision_staging import stage_copies
from hyperflare_recipes.components.vocabulary_logprobs import _verify_valid_and_logprobs_gate_kernel
from hyperflare_recipes.components.weight_gather import BOUND_NEXT_LAYER
from .attention import AttentionGeometry, AttentionIndices, CompressionGeometry, ShardAttentionInputs
from .decoder import (
    _PacedPendingMlpB,
    _collapse_and_normalize,
    _mean_four_streams_bf16,
    allocate_mma_pads,
    initial_mix,
)
from .draft_feedback import concatenate_stream_means
from .engram import _engram_order_after
from .tp3_policy import DeepSeek41TP3Policy


DEFAULT_ROW_SHARD_MAX_TOKENS = 6144
_ALL_NS_EXCLUDE = ("cute_megakernel", "steering", "tiered_moe_offload", "tiered_moe_weights")


def _short_sig_tag(signature_tuple) -> str:
    """Deterministic short digest of a structural signature tuple for human-readable stage keys."""
    return hashlib.sha1(repr(signature_tuple).encode("utf-8")).hexdigest()[:10]


def _resolve_policy(forward, policy: DeepSeek41TP3Policy | None = None) -> DeepSeek41TP3Policy | None:
    if policy is not None:
        return policy
    decoder = getattr(forward, "decoder", None)
    if decoder is not None and getattr(decoder, "policy", None) is not None:
        return decoder.policy
    target = getattr(forward, "target", None)
    if target is not None:
        t_dec = getattr(target, "decoder", None)
        if t_dec is not None and getattr(t_dec, "policy", None) is not None:
            return t_dec.policy
    return None


def _policy_staged_compile_enabled(policy: DeepSeek41TP3Policy | None) -> bool:
    if policy is None:
        return True
    return bool(policy.prefill.staged_compile)


def _policy_row_shard_max_tokens(policy: DeepSeek41TP3Policy | None) -> int:
    if policy is None:
        return DEFAULT_ROW_SHARD_MAX_TOKENS
    return int(policy.prefill.staged_row_shard_max_tokens)


def _wg_phased_enabled(wg, layer=None, policy: DeepSeek41TP3Policy | None = None) -> bool:
    if wg is None or not (hasattr(wg, "start_qb") and hasattr(wg, "start_wo")):
        return False
    wg_pol = getattr(wg, "policy", None)
    if wg_pol is not None and hasattr(wg_pol, "phased_wg_l1_19"):
        return bool(wg_pol.phased_wg_l1_19)
    if layer is not None and hasattr(layer, "phased_wg_l1_19"):
        return bool(layer.phased_wg_l1_19)
    if policy is not None:
        return bool(policy.prefill.phased_wg_l1_19)
    return True


def _unpack_embed_incoming(decoder, metadata):
    res = decoder._embed_incoming(metadata)
    return res[0], res[1]


# ---------------------------------------------------------------------------
# Metadata / AttentionGeometry / ShardAttentionInputs carry layouts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MetadataLayout:
    """Static schema for packing/unpacking ``Metadata`` without storage aliasing."""

    tokens: int
    rows: int
    blocks: int
    samples: int
    max_query_tokens: int
    has_rotary_positions: bool
    has_steering_scale: bool
    device: torch.device

    @classmethod
    def from_metadata(cls, meta: Metadata) -> _MetadataLayout:
        return cls(
            tokens=int(meta.token_ids.numel()),
            rows=int(meta.starts.numel()),
            blocks=int(meta.page_table.shape[1]),
            samples=int(meta.sample_indices.numel()),
            max_query_tokens=int(meta.max_query_tokens),
            has_rotary_positions=meta.rotary_positions is not None,
            has_steering_scale=meta.steering_scale is not None,
            device=meta.token_ids.device,
        )

    @classmethod
    def from_batch(cls, batch) -> _MetadataLayout:
        if getattr(batch, "metadata", None) is not None:
            return cls.from_metadata(batch.metadata)
        inputs = batch.inputs
        return cls(
            tokens=int(batch.tokens),
            rows=int(batch.rows),
            blocks=int(inputs.page_tables.shape[1]),
            samples=int(batch.sample_count),
            max_query_tokens=int(batch.max_query_tokens),
            has_rotary_positions=hasattr(batch, "rotary_offset"),
            has_steering_scale=getattr(inputs, "steering_scales", None) is not None,
            device=inputs.page_tables.device,
        )

    @classmethod
    def from_round(cls, round_, *, has_rotary_positions: bool) -> _MetadataLayout:
        if getattr(round_, "metadata", None) is not None:
            return cls.from_metadata(round_.metadata)
        owner = round_.owner
        inputs = owner.inputs
        return cls(
            tokens=int(round_.target_token_capacity),
            rows=int(round_.batch),
            blocks=int(inputs.page_tables.shape[1]),
            samples=int(round_.batch * round_.width),
            max_query_tokens=int(round_.width),
            has_rotary_positions=bool(has_rotary_positions),
            has_steering_scale=getattr(inputs, "steering_scales", None) is not None,
            device=inputs.page_tables.device,
        )

    @classmethod
    def for_suffix(cls, source_layout: _MetadataLayout, packing) -> _MetadataLayout:
        window = int(packing.window)
        return cls(
            tokens=window,
            rows=1,
            blocks=source_layout.blocks,
            samples=source_layout.samples,
            max_query_tokens=window,
            has_rotary_positions=False,
            has_steering_scale=source_layout.has_steering_scale,
            device=source_layout.device,
        )

    @property
    def tensor_count(self) -> int:
        count = 10  # core fields excluding token_page_table
        if self.rows > 1:
            count += 1
        if self.has_rotary_positions:
            count += 1
        if self.has_steering_scale:
            count += 1
        return count

    def specs(self) -> tuple[StageTensorSpec, ...]:
        d = self.device
        out = [
            StageTensorSpec((self.tokens,), torch.int64, d),
            StageTensorSpec((self.samples,), torch.int64, d),
            StageTensorSpec((self.rows + 1,), torch.int32, d),
            StageTensorSpec((self.rows,), torch.int64, d),
            StageTensorSpec((self.rows,), torch.int64, d),
            StageTensorSpec((self.rows,), torch.int32, d),
            StageTensorSpec((self.tokens,), torch.int64, d),
            StageTensorSpec((self.tokens,), torch.int64, d),
            StageTensorSpec((self.rows, self.blocks), torch.int32, d),
            StageTensorSpec((2,), torch.int32, d),
        ]
        if self.rows > 1:
            out.append(StageTensorSpec((self.tokens, self.blocks), torch.int32, d))
        if self.has_rotary_positions:
            out.append(StageTensorSpec((self.tokens, 1), torch.int64, d))
        if self.has_steering_scale:
            out.append(StageTensorSpec((self.tokens, 1), torch.float32, d))
        return tuple(out)


def _pack_metadata(meta: Metadata, layout: _MetadataLayout) -> tuple[torch.Tensor, ...]:
    items = [
        meta.token_ids,
        meta.sample_indices,
        meta.query_start_loc,
        meta.state_rows,
        meta.starts,
        meta.lengths,
        meta.requests,
        meta.positions,
        meta.page_table,
        meta.live_counts,
    ]
    if layout.rows > 1:
        items.append(meta.token_page_table)
    if layout.has_rotary_positions:
        items.append(meta.rotary_positions)
    if layout.has_steering_scale:
        items.append(meta.steering_scale)
    return tuple(items)


def _unpack_metadata(args: tuple, pos: int, layout: _MetadataLayout) -> tuple[Metadata, int]:
    token_ids = args[pos]
    sample_indices = args[pos + 1]
    query_start_loc = args[pos + 2]
    state_rows = args[pos + 3]
    starts = args[pos + 4]
    lengths = args[pos + 5]
    requests = args[pos + 6]
    positions = args[pos + 7]
    page_table = args[pos + 8]
    live_counts = args[pos + 9]
    cur = pos + 10
    if layout.rows > 1:
        token_page_table = args[cur]
        cur += 1
    else:
        token_page_table = page_table.expand(layout.tokens, -1)
    rotary_positions = None
    if layout.has_rotary_positions:
        rotary_positions = args[cur]
        cur += 1
    steering_scale = None
    if layout.has_steering_scale:
        steering_scale = args[cur]
        cur += 1
    meta = Metadata(
        token_ids=token_ids,
        sample_indices=sample_indices,
        query_start_loc=query_start_loc,
        state_rows=state_rows,
        starts=starts,
        lengths=lengths,
        requests=requests,
        positions=positions,
        page_table=page_table,
        token_page_table=token_page_table,
        live_counts=live_counts,
        max_query_tokens=layout.max_query_tokens,
        rotary_positions=rotary_positions,
        steering_scale=steering_scale,
    )
    return meta, cur


@dataclass(frozen=True)
class _GeometryLayout:
    """Static schema for ``AttentionGeometry`` + optional ``image_mask``.

    Deduplicates ``angles[(True, 1)]`` when ``can_fuse_angles`` aliases it to ``angles[(True, 0)]``
    so two carry tensors never share the same ``UntypedStorage``.
    """

    tokens: int
    width: int
    window_page_size: int
    ratio_ids: tuple[int, ...]
    packed_angle_keys: tuple[tuple[bool, int], ...]
    alias_r1_to_r0: bool
    angles_realized: bool
    has_image_mask: bool
    device: torch.device

    @classmethod
    def from_window_metadata(
        cls,
        window_metadata,
        *,
        tokens: int,
        has_image_mask: bool,
        device: torch.device,
    ) -> _GeometryLayout:
        ratio_ids = tuple(sorted(getattr(window_metadata, "ratio_ids", ())))
        angles_dict = getattr(window_metadata, "angles", None) or {}
        keys = set(angles_dict.keys())
        can_fuse_angles = (
            keys <= {(False, 0), (True, 0), (True, 1), (True, 2)}
            and {(False, 0), (True, 0), (True, 2)} <= keys
            and all(getattr(op, "split", False) and getattr(op, "values", None) is None for op in angles_dict.values())
        )
        can_fuse_uncomp_only = (
            not can_fuse_angles
            and keys == {(False, 0)}
            and getattr(angles_dict[(False, 0)], "split", False)
            and getattr(angles_dict[(False, 0)], "values", None) is None
        )
        alias_r1 = bool(can_fuse_angles and (True, 1) in keys and (True, 0) in keys)
        packed_keys = tuple(sorted(k for k in keys if not (alias_r1 and k == (True, 1))))
        angles_realized = bool(can_fuse_angles or can_fuse_uncomp_only)
        return cls(
            tokens=int(tokens),
            width=int(window_metadata.width),
            window_page_size=int(window_metadata.window_page_size),
            ratio_ids=ratio_ids,
            packed_angle_keys=packed_keys,
            alias_r1_to_r0=alias_r1,
            angles_realized=angles_realized,
            has_image_mask=bool(has_image_mask),
            device=device,
        )

    @property
    def tensor_count(self) -> int:
        return (
            4
            + 5 * len(self.ratio_ids)
            + len(self.packed_angle_keys)
            + (1 if self.has_image_mask else 0)
        )

    def specs(self) -> tuple[StageTensorSpec, ...]:
        d, t = self.device, self.tokens
        out = [
            StageTensorSpec((t,), torch.int64, d),
            StageTensorSpec((t, self.width), torch.int32, d),
            StageTensorSpec((t,), torch.int32, d),
            StageTensorSpec((t,), torch.int64, d),
        ]
        for _ in self.ratio_ids:
            out.extend(
                (
                    StageTensorSpec((t,), torch.int64, d),
                    StageTensorSpec((t,), torch.int32, d),
                    StageTensorSpec((t,), torch.int32, d),
                    StageTensorSpec((1,), torch.int32, d),
                    StageTensorSpec((t,), torch.int64, d),
                )
            )
        for _ in self.packed_angle_keys:
            out.append(StageTensorSpec((t, 64), torch.float32, d))
        if self.has_image_mask:
            out.append(StageTensorSpec((t,), torch.bool, d))
        return tuple(out)


def _pack_geometry(
    indices: AttentionGeometry,
    image_mask: torch.Tensor | None,
    layout: _GeometryLayout,
) -> tuple[torch.Tensor, ...]:
    items = [
        indices.window_slots,
        indices.window_indices,
        indices.window_lengths,
        indices.position,
    ]
    for r in layout.ratio_ids:
        g = indices.ratios[r]
        items.extend((g.slots, g.lengths, g.index_lengths, g.active_width, g.position))
    angles = indices.angles or {}
    for k in layout.packed_angle_keys:
        items.append(angles[k])
    if layout.has_image_mask:
        items.append(image_mask)
    return tuple(items)


def _unpack_geometry(
    args: tuple, pos: int, layout: _GeometryLayout
) -> tuple[AttentionGeometry, torch.Tensor | None, int]:
    w_slots = args[pos]
    w_indices = args[pos + 1]
    w_lengths = args[pos + 2]
    position = args[pos + 3]
    cur = pos + 4
    ratios = {}
    for r in layout.ratio_ids:
        ratios[r] = CompressionGeometry(
            slots=args[cur],
            lengths=args[cur + 1],
            index_lengths=args[cur + 2],
            active_width=args[cur + 3],
            position=args[cur + 4],
        )
        cur += 5
    angles = {}
    for k in layout.packed_angle_keys:
        angles[k] = args[cur]
        cur += 1
    if layout.alias_r1_to_r0:
        angles[(True, 1)] = angles[(True, 0)]
    image_mask = None
    if layout.has_image_mask:
        image_mask = args[cur]
        cur += 1
    geom = AttentionGeometry(
        window_slots=w_slots,
        window_indices=w_indices,
        window_lengths=w_lengths,
        window_page_size=layout.window_page_size,
        position=position,
        ratios=ratios,
        angles=angles,
        angles_realized=layout.angles_realized,
        image_mask=image_mask,
        pre_mix=None,
        raw_positions=None,
    )
    return geom, image_mask, cur


@dataclass(frozen=True)
class _ShardInputsLayout:
    """Static schema for ``ShardAttentionInputs`` (cloned contiguous to prevent storage aliasing)."""

    shard_tokens: int
    width: int
    blocks: int
    angle_keys: tuple[tuple[bool, int], ...]
    has_r2: bool
    has_page_table: bool
    device: torch.device

    @property
    def tensor_count(self) -> int:
        count = 4 + 2 * len(self.angle_keys)
        if self.has_r2:
            count += 7
            if self.has_page_table:
                count += 2
        return count

    def specs(self) -> tuple[StageTensorSpec, ...]:
        d, st = self.device, self.shard_tokens
        out = [
            StageTensorSpec((st, self.width), torch.int32, d),
            StageTensorSpec((st, self.width), torch.int32, d),
            StageTensorSpec((st,), torch.int32, d),
            StageTensorSpec((st,), torch.int32, d),
        ]
        for _ in self.angle_keys:
            out.append(StageTensorSpec((st, 64), torch.float32, d))
            out.append(StageTensorSpec((st, 64), torch.float32, d))
        if self.has_r2:
            out.extend(
                (
                    StageTensorSpec((st,), torch.int32, d),
                    StageTensorSpec((st,), torch.int32, d),
                    StageTensorSpec((st,), torch.int32, d),
                    StageTensorSpec((st,), torch.int32, d),
                    StageTensorSpec((st,), torch.int32, d),
                    StageTensorSpec((st,), torch.int32, d),
                    StageTensorSpec((1,), torch.int32, d),
                )
            )
            if self.has_page_table:
                out.append(StageTensorSpec((st, self.blocks), torch.int32, d))
                out.append(StageTensorSpec((st, self.blocks), torch.int32, d))
        return tuple(out)


def _pack_shard_inputs(shard_inputs: ShardAttentionInputs, layout: _ShardInputsLayout) -> tuple[torch.Tensor, ...]:
    """Pack ``ShardAttentionInputs`` as independent contiguous clones (0 aliasing with ``indices``)."""
    items = [
        shard_inputs.window_indices[0].contiguous().clone(),
        shard_inputs.window_indices[1].contiguous().clone(),
        shard_inputs.window_lengths[0].contiguous().clone(),
        shard_inputs.window_lengths[1].contiguous().clone(),
    ]
    for k in layout.angle_keys:
        a, b = shard_inputs.angles[k]
        items.append(a.contiguous().clone())
        items.append(b.contiguous().clone())
    if layout.has_r2:
        items.extend(
            (
                shard_inputs.index_lengths[0].contiguous().clone(),
                shard_inputs.index_lengths[1].contiguous().clone(),
                shard_inputs.compressed_lengths[0].contiguous().clone(),
                shard_inputs.compressed_lengths[1].contiguous().clone(),
                shard_inputs.request_ids[0].contiguous(),
                shard_inputs.request_ids[1].contiguous(),
                shard_inputs.active_width_a.contiguous(),
            )
        )
        if layout.has_page_table:
            items.append(shard_inputs.page_table[0].contiguous().clone())
            items.append(shard_inputs.page_table[1].contiguous().clone())
    return tuple(items)


def _unpack_shard_inputs(args: tuple, pos: int, layout: _ShardInputsLayout) -> tuple[ShardAttentionInputs, int]:
    win_idx = (args[pos], args[pos + 1])
    win_len = (args[pos + 2], args[pos + 3])
    cur = pos + 4
    angles = {}
    for k in layout.angle_keys:
        angles[k] = (args[cur], args[cur + 1])
        cur += 2
    idx_len = comp_len = req_ids = active_a = pt = None
    if layout.has_r2:
        idx_len = (args[cur], args[cur + 1])
        comp_len = (args[cur + 2], args[cur + 3])
        req_ids = (args[cur + 4], args[cur + 5])
        active_a = args[cur + 6]
        cur += 7
        if layout.has_page_table:
            pt = (args[cur], args[cur + 1])
            cur += 2
    return (
        ShardAttentionInputs(
            window_indices=win_idx,
            window_lengths=win_len,
            angles=angles,
            index_lengths=idx_len,
            compressed_lengths=comp_len,
            page_table=pt,
            request_ids=req_ids,
            active_width_a=active_a,
        ),
        cur,
    )


# ---------------------------------------------------------------------------
# Carry buffer schemas for standard (non-row-shard) and row-sharded layers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CarryLayout:
    """Ping-pong carry bundle layout for decode / verify / non-DMA prefill / suffix128 layers."""

    tokens: int
    hidden: int
    has_mhc4: bool
    has_deferred5: bool
    has_mega_pn: bool
    qkv_dense_layout: tuple | None
    device: torch.device

    @property
    def tensor_count(self) -> int:
        count = 2  # residual, pre_mix
        if self.has_mhc4 or self.has_deferred5:
            count += 3  # mlp_out, post, comb
        if self.has_deferred5:
            count += 1  # shared_out
        if self.has_mega_pn:
            count += 1  # normalized
            if self.qkv_dense_layout is not None:
                count += 3  # qkv_vals, qkv_srows, qkv_smma
        return count

    def specs(self) -> tuple[StageTensorSpec, ...]:
        d, t, h = self.device, self.tokens, self.hidden
        out = [
            StageTensorSpec((t, 4, h), torch.bfloat16, d),
            StageTensorSpec((t, 4), torch.float32, d),
        ]
        if self.has_mhc4 or self.has_deferred5:
            out.extend(
                (
                    StageTensorSpec((t, h), torch.bfloat16, d),
                    StageTensorSpec((t, 4), torch.float32, d),
                    StageTensorSpec((t, 4, 4), torch.float32, d),
                )
            )
        if self.has_deferred5:
            out.append(StageTensorSpec((t, h), torch.bfloat16, d))
        if self.has_mega_pn:
            out.append(StageTensorSpec((t, h), torch.bfloat16, d))
            if self.qkv_dense_layout is not None:
                for shape, dtype in self.qkv_dense_layout:
                    out.append(StageTensorSpec(tuple(shape), dtype, d))
        return tuple(out)

    def allocate(self, device: torch.device | None = None) -> tuple[torch.Tensor, ...]:
        from hyperflare_recipes.components.linear import mxfp8_dense_bases

        d = self.device if device is None else device
        t, h = self.tokens, self.hidden
        out = [
            torch.empty((t, 4, h), dtype=torch.bfloat16, device=d),
            torch.empty((t, 4), dtype=torch.float32, device=d),
        ]
        if self.has_mhc4 or self.has_deferred5:
            out.extend(
                (
                    torch.empty((t, h), dtype=torch.bfloat16, device=d),
                    torch.empty((t, 4), dtype=torch.float32, device=d),
                    torch.empty((t, 4, 4), dtype=torch.float32, device=d),
                )
            )
        if self.has_deferred5:
            out.append(torch.empty((t, h), dtype=torch.bfloat16, device=d))
        if self.has_mega_pn:
            out.append(torch.empty((t, h), dtype=torch.bfloat16, device=d))
            if self.qkv_dense_layout is not None:
                out.extend(mxfp8_dense_bases(self.qkv_dense_layout, d))
        return tuple(out)


def _carry_fields(bundle: tuple[torch.Tensor, ...], layout: _CarryLayout) -> dict[str, object]:
    cur = 2
    fields: dict[str, object] = {"residual": bundle[0], "pre_mix": bundle[1]}
    if layout.has_mhc4 or layout.has_deferred5:
        fields["mlp_out"] = bundle[cur]
        fields["post"] = bundle[cur + 1]
        fields["comb"] = bundle[cur + 2]
        cur += 3
    if layout.has_deferred5:
        fields["shared_out"] = bundle[cur]
        cur += 1
    if layout.has_mega_pn:
        fields["normalized"] = bundle[cur]
        cur += 1
        if layout.qkv_dense_layout is not None:
            fields["qkv_bases"] = (bundle[cur], bundle[cur + 1], bundle[cur + 2])
            cur += 3
        else:
            fields["qkv_bases"] = None
    return fields


def _unpack_incoming_from_carry(
    bundle: tuple[torch.Tensor, ...], layout: _CarryLayout, mode: str
) -> tuple[tuple, torch.Tensor]:
    f = _carry_fields(bundle, layout)
    if mode == "single":
        return (f["residual"],), f["pre_mix"]
    if mode == "mhc4":
        return (f["mlp_out"], f["residual"], f["post"], f["comb"]), f["pre_mix"]
    if mode == "deferred5":
        return (f["mlp_out"], f["shared_out"], f["residual"], f["post"], f["comb"]), f["pre_mix"]
    if mode == "mega_pn":
        return (f["residual"], f["normalized"], f["qkv_bases"]), f["pre_mix"]
    raise ValueError(f"unsupported carry incoming mode: {mode!r}")


def _store_outgoing_to_carry(
    incoming: tuple,
    next_mix: torch.Tensor,
    dst_bundle: tuple[torch.Tensor, ...],
    layout: _CarryLayout,
    mode: str,
) -> None:
    f = _carry_fields(dst_bundle, layout)
    if mode == "single":
        (res,) = incoming
        if res is not f["residual"]:
            f["residual"].copy_(res)
        if next_mix is not f["pre_mix"]:
            f["pre_mix"].copy_(next_mix)
        return
    if mode == "mhc4":
        mlp_out, res, post, comb = incoming
        if mlp_out is not f["mlp_out"]:
            f["mlp_out"].copy_(mlp_out)
        if res is not f["residual"]:
            f["residual"].copy_(res)
        if post is not f["post"]:
            f["post"].copy_(post)
        if comb is not f["comb"]:
            f["comb"].copy_(comb)
        if next_mix is not f["pre_mix"]:
            f["pre_mix"].copy_(next_mix)
        return
    if mode == "deferred5":
        routed, shared, res, post, comb = incoming
        if routed is not f["mlp_out"]:
            f["mlp_out"].copy_(routed)
        if shared is not f["shared_out"]:
            f["shared_out"].copy_(shared)
        if res is not f["residual"]:
            f["residual"].copy_(res)
        if post is not f["post"]:
            f["post"].copy_(post)
        if comb is not f["comb"]:
            f["comb"].copy_(comb)
        if next_mix is not f["pre_mix"]:
            f["pre_mix"].copy_(next_mix)
        return
    if mode == "mega_pn":
        res, norm, qkv_bases = incoming
        if res is not f["residual"]:
            f["residual"].copy_(res)
        if norm is not f["normalized"]:
            f["normalized"].copy_(norm)
        if qkv_bases is not None and f["qkv_bases"] is not None:
            for src_t, dst_t in zip(qkv_bases, f["qkv_bases"], strict=True):
                if src_t is not dst_t:
                    dst_t.copy_(src_t)
        if next_mix is not f["pre_mix"]:
            f["pre_mix"].copy_(next_mix)
        return
    raise ValueError(f"unsupported carry outgoing mode: {mode!r}")


def _layer_out_mode(layer) -> str:
    """Return static carry output mode emitted by a non-row-shard ``PreparedLayer``."""
    if (
        getattr(layer, "cute_megakernel", None) is not None
        and getattr(layer, "cute_megakernel_full_layer", False)
        and getattr(layer, "mega_post_norm_hc", None) is not None
    ):
        return "mega_pn"
    if getattr(layer, "defer_mlp_reduce", False):
        if getattr(layer, "cute_megakernel", None) is not None and not getattr(layer, "cute_megakernel_full_layer", False):
            return "mhc4"
        if getattr(layer, "ffn_fused_mhc", None) is not None and getattr(layer, "cute_megakernel", None) is None:
            return "deferred5"
    if getattr(layer, "post", None) is not None:
        return "single"
    return "mhc4"


def _row_shard_out_mode(layer) -> str:
    """Return static outgoing tuple format emitted by a row-sharded DMA ``PreparedLayer``."""
    if getattr(layer, "defer_mlp_b", False):
        if getattr(layer, "post", None) is not None:
            if getattr(layer, "defer_post_a_to_engram", False):
                return "rs_eight_deferred"
            return "rs_post_a_deferred_b"
        return "rs_eight_deferred"
    if getattr(layer, "post", None) is not None:
        return "rs_two"
    return "rs_eight_sync"


# ---------------------------------------------------------------------------
# Structural layer-template classifier & namespace exclusion
# ---------------------------------------------------------------------------


def _layer_has_parked_experts(layer) -> bool:
    experts = getattr(layer, "experts", None)
    if experts is None:
        return False
    return bool(
        getattr(experts, "has_parked_experts", False)
        or getattr(experts, "uses_offload", False)
        or getattr(layer, "hot_map", None) is not None
        or getattr(experts, "offload", None) is not None
    )


def _stage_namespace_exclude(
    layers: tuple,
    *,
    base_exclude: tuple[str, ...] = (),
    allow_cute_megakernel: bool = True,
    allow_moe_offload: bool = True,
    allow_steering: bool = True,
) -> tuple[str, ...]:
    """Compute per-stage ``namespace_exclude`` from the layers executed in this stage."""
    excluded = set(base_exclude)
    if not allow_cute_megakernel or not any(getattr(layer, "cute_megakernel", None) is not None for layer in layers):
        excluded.add("cute_megakernel")
    if not allow_steering or not any(getattr(layer, "steering", None) is not None for layer in layers):
        excluded.add("steering")
    if not allow_moe_offload or not any(_layer_has_parked_experts(layer) for layer in layers):
        excluded.add("tiered_moe_offload")
        excluded.add("tiered_moe_weights")
    return tuple(sorted(excluded))


def _mhc_sig(mhc) -> tuple:
    if mhc is None:
        return ("none",)
    return (
        type(mhc).__name__,
        bool(getattr(mhc, "emit_mxfp8_dense", False)),
        bool(getattr(mhc, "pre_only", False)),
        bool(getattr(mhc, "_supports_inplace_post_pre", False)),
        bool(getattr(mhc, "in_place_pre", False)),
        bool(getattr(mhc, "compile_post_y", True)),
        getattr(mhc, "dense_encoded_layout", None),
        float(getattr(mhc, "mxfp8_min_amax", 0.0)) if getattr(mhc, "emit_mxfp8_dense", False) else 0.0,
    )


def _attention_sig(attn) -> tuple:
    if attn is None:
        return ("none",)
    global_kv = getattr(attn, "global_kv", None)
    comp = None if global_kv is None else getattr(global_kv, "compressor", None)
    selectors = getattr(attn, "selectors", ()) or ()
    supports_split_wo = bool(
        callable(getattr(attn, "supports_split_wo_wait", None)) and attn.supports_split_wo_wait()
    )
    return (
        type(attn).__name__,
        getattr(attn, "mode", None),
        int(getattr(attn, "ratio", 0) or 0),
        int(getattr(attn, "window_page_size", 0) or 0),
        global_kv is not None,
        0 if comp is None else int(getattr(comp, "ratio", 0)),
        False if comp is None else bool(getattr(comp, "deferred", False)),
        False if comp is None else bool(getattr(comp, "skip_deferred_commit", False)),
        len(selectors),
        bool(getattr(attn, "is_candidate_producer", False)),
        bool(getattr(attn, "uses_candidates", False)),
        getattr(attn, "indexer_query_rows", None),
        bool(getattr(attn, "dedup_map_indexed", False)),
        bool(getattr(attn, "mla_uses_request_page_table", False)),
        bool(getattr(attn, "mla_fuses_mxfp8_wo", False)),
        bool(getattr(attn, "mla_fused_q_rope", False)),
        bool(getattr(attn, "external_tail", False)),
        bool(getattr(attn, "split_swa_h24", False)),
        getattr(attn, "concurrent_query", None) is not None,
        bool(getattr(attn, "use_attn_micro_tiling", False)),
        supports_split_wo,
        getattr(getattr(attn, "output_projection", None), "scratch", None) is None,
    )


def _engram_obj_sig(eng) -> tuple:
    if eng is None:
        return ("none",)
    return (
        type(eng).__name__,
        bool(getattr(eng, "use_all_gather", False)),
        bool(getattr(eng, "use_all_to_all", False)),
        bool(getattr(eng, "direct_local", False)),
        bool(getattr(eng, "ag_is_dcp", False)),
        bool(getattr(eng, "use_projection_gather", False)),
        getattr(eng, "projection_half", None) is not None,
        bool(getattr(eng, "has_stream_dual_block_projection", False)),
        bool(getattr(eng, "has_packed_stream_block_projection", False)),
        bool(getattr(eng, "has_packed_stream_k6144_prequant", False)),
        bool(getattr(eng, "has_stream_dual_k6144", False)),
        bool(getattr(eng, "has_stream_dual_k6144_seg", False)),
        bool(getattr(eng, "use_engram_quad_quant", False)),
        bool(getattr(eng, "supports_fused_post_mix_half", False)),
        int(getattr(eng, "proj_stream_k", 1)),
    )


def _cute_megakernel_sig(layer) -> tuple:
    mega = getattr(layer, "cute_megakernel", None)
    if mega is None:
        return ("none",)
    next_hc = getattr(layer, "mega_post_norm_hc", None)
    return (
        type(mega).__name__,
        bool(getattr(layer, "cute_megakernel_full_layer", False)),
        bool(getattr(layer, "mega_post_norm_fused", False)),
        "post_norm" if next_hc is not None else "tail",
        bool(getattr(next_hc, "emit_mxfp8_dense", False)) if next_hc is not None else False,
        float(getattr(next_hc, "mxfp8_min_amax", 0.0)) if next_hc is not None else 0.0,
        int(getattr(mega, "tokens", 0)),
        int(getattr(mega, "max_rows", 0)),
        int(getattr(mega, "experts", 0)),
        int(getattr(mega, "top_k", 0)),
        int(getattr(mega, "intermediate", 0)),
        int(getattr(mega, "oa", 0)),
        bool(getattr(mega, "csf_inline", False)),
        int(getattr(mega, "cps", 0)),
        bool(getattr(mega, "has_image_mask", False)),
        bool(getattr(mega, "uses_pool_workspace", False)),
        bool(getattr(mega, "has_valid_tokens", False)),
        int(getattr(mega, "sh_dn_k_stride", 0)),
        int(getattr(mega, "world_size", 1)),
        getattr(mega, "score_func", "sqrtsoftplus"),
        bool(getattr(mega, "use_pdl", True)),
        str(getattr(mega, "weight_pack", "standard")),
        int(getattr(mega, "p8_scratch_nbytes", 0)),
        bool(getattr(mega, "_p8_supports_prepacked", True)),
    )


def _layer_steering_sig(steering) -> tuple[bool, bool, bool, bool]:
    if steering is None:
        return (False, False, False, False)
    return (
        bool(getattr(steering, "has_attention", getattr(steering, "direction", None) is not None)),
        getattr(steering, "attention_gain_delta", None) is not None,
        bool(getattr(steering, "has_shared", getattr(steering, "direction", None) is not None)),
        bool(getattr(steering, "has_fold", getattr(steering, "fold_direction", None) is not None)),
    )


def _layer_structural_signature(
    layer,
    *,
    in_mode: str,
    out_mode: str,
    is_aux: bool = False,
    is_deferred_aux: bool = False,
    is_verify_r2_comp: bool = False,
    has_staging: bool = False,
    has_suffix_live: bool = False,
    has_engram_proj_in: bool = False,
    has_engram_s1_in: bool = False,
    has_engram_s1_out: bool = False,
    has_engram_proj_out: bool = False,
    prev_defer_mlp_b: bool = False,
    prev_pace_mlp_b: bool = False,
    prev_pace_mlp_b_zero_copy: bool = False,
    has_next_wg: bool = False,
    wg_cur_static_wob: bool = False,
    wg_next_static_wob: bool = False,
    wg_has_early_woa_in: bool = False,
    wg_cur_woa_waited: bool = False,
    wg_early_woa_out: str = "none",
    engram_in_kind: str = "none",
) -> tuple:
    """Return an exhaustive hashable tuple covering every Dynamo-traced Python attribute of ``layer``."""
    experts = getattr(layer, "experts", None)
    shared = getattr(layer, "shared", None)
    experts_sig = (
        None if experts is None else type(experts).__name__,
        bool(getattr(experts, "async_csf_reuses_across_halves", False)),
        bool(getattr(experts, "has_parked_experts", False)),
        None if shared is None else type(shared).__name__,
        bool(getattr(shared, "supports_residual", False)),
        getattr(layer, "concurrent_shared", None) is not None,
        bool(getattr(layer, "shared_joins_before_experts", False)),
        bool(getattr(layer, "prefill_shared_preinit_scatter", False)),
        bool(getattr(layer, "prefill_reuse_w1_scales", False)),
        bool(getattr(layer, "prefill_async_csf_decode", False)),
        bool(getattr(layer, "ffn_packed_gather", False)),
        bool(getattr(layer, "ffn_packed_views3", False)),
        bool(getattr(layer, "ffn_strided_a", False)),
        getattr(layer, "ffn_quantizer_plan", None) is not None,
        getattr(layer, "hot_map", None) is not None,
        bool(getattr(getattr(layer, "mlp_reduce", None), "fused_addend", False)),
    )
    engram_side_sig = (
        _engram_obj_sig(getattr(layer, "engram_side", None)),
        _engram_obj_sig(getattr(layer, "engram_side_post_megakernel", None)),
        _engram_obj_sig(getattr(layer, "engram_side_stage1", None)),
        _engram_obj_sig(getattr(layer, "engram_side_stage2", None)),
    )
    return (
        int(getattr(layer, "tokens", 0) or 0),
        int(getattr(layer, "full_pad_tokens", 0) or 0),
        int(getattr(layer, "half_tokens", 0) or 0),
        int(getattr(layer, "half_pad_tokens", 0) or 0),
        int(getattr(layer, "shard_tokens", 0) or 0),
        bool(getattr(layer, "is_asym_row_shard", False)),
        bool(getattr(layer, "row_shard_dma", False)),
        bool(getattr(layer, "row_shard_attention", False)),
        getattr(layer, "pipelined_attn", None),
        bool(getattr(layer, "pipelined_attn_hc", False)),
        bool(getattr(layer, "pipelined_ffn", False)),
        bool(getattr(layer, "defer_mlp_b", False)),
        bool(getattr(layer, "pace_mlp_b", False)),
        bool(getattr(layer, "pace_mlp_b_zero_copy", False)),
        bool(prev_defer_mlp_b),
        bool(prev_pace_mlp_b),
        bool(prev_pace_mlp_b_zero_copy),
        in_mode,
        out_mode,
        bool(getattr(layer, "carry", False)),
        getattr(layer, "post", None) is not None,
        getattr(layer, "incoming_post", None) is not None,
        bool(getattr(layer, "defer_post_a_to_engram", False)),
        bool(getattr(layer, "split_mhc", False)),
        getattr(layer, "attn_fused_mhc", None) is not None,
        bool(getattr(layer, "attn_fused_mhc_deferred_mega", False)),
        getattr(layer, "ffn_fused_mhc", None) is not None,
        bool(getattr(layer, "defer_mlp_reduce", False)),
        _cute_megakernel_sig(layer),
        _layer_steering_sig(getattr(layer, "steering", None)),
        _engram_obj_sig(getattr(layer, "engram", None)),
        bool(getattr(layer, "no_engram", False)),
        engram_side_sig,
        bool(getattr(layer, "engram_overlap_cr_mlp1", False)),
        int(getattr(layer, "engram_prefetch_blk0_mode_val", 0)),
        bool(getattr(layer, "engram_early_kconcat_prefetch", False)),
        bool(getattr(layer, "engram_dma_opt", False)),
        bool(getattr(layer, "overlap_l1_engram_w4a8", False)),
        bool(getattr(layer, "overlap_engram_lookup", False)),
        bool(getattr(layer, "decouple_engram_dma", False)),
        bool(getattr(layer, "decollide_engram1_mlp0", False)),
        int(getattr(layer, "pace_engram_cr_mlp1", 0)),
        bool(getattr(layer, "decollide_l0_qb_h2d", False)),
        bool(getattr(layer, "hide_wob_before_qb", False)),
        bool(getattr(layer, "defer_l0_engram_blk0", False)),
        getattr(layer, "boundary", None) is not None,
        bool(getattr(layer, "has_image_mask", False)),
        bool(getattr(layer, "has_valid_tokens", False)),
        bool(getattr(layer, "dynamic_live_rows", False)),
        bool(getattr(layer, "dsa_r2_hoist_kva", False)),
        bool(getattr(layer, "comp_early_kva", False)) if getattr(layer, "dsa_r2_hoist_kva", False) else False,
        bool(getattr(layer, "comp_pre_qb_half_b", False)) if getattr(layer, "dsa_r2_hoist_kva", False) else False,
        int(getattr(layer, "hide_wob_max_h", 0)) if getattr(layer, "row_shard_dma", False) else 0,
        bool(getattr(layer, "p2p_kv_gather", False)),
        bool(getattr(layer, "kv_uses_separate_dma", False)),
        bool(getattr(layer, "kv_sep_from_mlp", False)),
        getattr(layer, "kv_p2p_task_0", None) is not None,
        getattr(layer, "kv_p2p_task_1", None) is not None,
        bool(getattr(layer, "kv_p2p_rank_major", False)),
        bool(getattr(layer, "kv_split_gather", False)),
        bool(getattr(layer, "kv_comp_views3", False)),
        bool(getattr(layer, "wg_decouple_wob", False)),
        bool(getattr(layer, "hoist_kv_engram_dma", False)),
        bool(getattr(layer, "defer_qb_half_b", False)),
        bool(getattr(layer, "defer_ffna_behind_kvb", False)),
        bool(getattr(layer, "split_wo_wait", False)),
        getattr(layer, "attn_quantizer_plan", None) is not None,
        bool(getattr(layer, "attn_hc_emit_mxfp8", False)),
        _mhc_sig(getattr(layer, "attention_hc", None)),
        _mhc_sig(getattr(layer, "ffn_hc", None)),
        _attention_sig(getattr(layer, "attention", None)),
        experts_sig,
        bool(is_aux),
        bool(is_deferred_aux),
        bool(is_verify_r2_comp),
        bool(has_staging),
        bool(has_suffix_live),
        bool(has_engram_proj_in),
        bool(has_engram_s1_in),
        bool(has_engram_s1_out),
        bool(has_engram_proj_out),
        bool(has_next_wg),
        bool(wg_cur_static_wob),
        bool(wg_next_static_wob),
        bool(wg_has_early_woa_in),
        bool(wg_cur_woa_waited),
        wg_early_woa_out,
        engram_in_kind,
    )


def _layer_role_label(layer, *, is_aux: bool, has_next_wg: bool, row_shard: bool) -> str:
    """Human-readable template bucket name (purely cosmetic; uniqueness comes from signature digest)."""
    attn = getattr(layer, "attention", None)
    ratio = int(getattr(attn, "ratio", 0) or 0)
    has_gkv = getattr(attn, "global_kv", None) is not None
    has_eng = getattr(layer, "engram", None) is not None
    if row_shard:
        if has_eng and has_gkv:
            return "enc_r2_src_engram"
        if has_eng:
            return "enc_engram"
        if has_gkv:
            return "enc_r2_src"
        if not has_next_wg:
            return "enc_r2_last"
        return "enc_r2_interior"
    if has_eng and has_gkv:
        return f"r{ratio}_src_engram"
    if has_eng:
        return f"r{ratio}_engram"
    if getattr(attn, "is_candidate_producer", False):
        return f"r{ratio}_cand_prod"
    if getattr(attn, "uses_candidates", False):
        return f"r{ratio}_idx"
    if has_gkv:
        return f"r{ratio}_src"
    if is_aux:
        return f"r{ratio}_aux"
    return f"r{ratio}_cons"


# ---------------------------------------------------------------------------
# Shared decoder helper utilities (prologue, epilogue, selection, engram)
# ---------------------------------------------------------------------------


def _decoder_hidden(decoder) -> int:
    cfg = getattr(getattr(decoder, "weights", None), "config", None)
    text = getattr(cfg, "text", None)
    if isinstance(text, dict) and "hidden_size" in text:
        return int(text["hidden_size"])
    return 5120


def _candidate_width_for_decoder(decoder) -> int:
    for layer in decoder.layers:
        attn = getattr(layer, "attention", None)
        if attn is not None and getattr(attn, "is_candidate_producer", False):
            selectors = getattr(attn, "selectors", ()) or ()
            if selectors:
                outs = getattr(selectors[0], "outputs", None)
                if isinstance(outs, dict) and "candidate_output" in outs:
                    shape = outs["candidate_output"][0]
                    if len(shape) == 2:
                        return int(shape[1])
    return 16384


def _decoder_uses_candidates(layers) -> bool:
    return any(
        getattr(getattr(layer, "attention", None), "is_candidate_producer", False)
        or getattr(getattr(layer, "attention", None), "uses_candidates", False)
        for layer in layers
    )


def _decoder_uses_selection(layers) -> bool:
    return any(int(getattr(getattr(layer, "attention", None), "ratio", 0) or 0) > 0 for layer in layers)


def _engram_stage1_spec(engram, tokens: int, device: torch.device) -> StageTensorSpec:
    if getattr(engram, "use_all_gather", False):
        full_cols = int(getattr(engram, "world_size", 3)) * int(getattr(engram, "local_cols", 2048))
        shape = (
            (tokens, full_cols)
            if getattr(engram, "ag_is_dcp", False)
            else (int(engram.world_size), tokens, int(engram.local_cols))
        )
        return StageTensorSpec(shape, torch.bfloat16, device)
    return StageTensorSpec((tokens, 25600), torch.bfloat16, device)


def _engram_side_maps(decoder) -> tuple[dict[int, int], dict[int, int], dict[int, int], dict[int, object]]:
    """Map layer indices to Engram side-stream producer/consumer links."""
    s1_prod_to_cons: dict[int, int] = {}
    s2_prod_to_cons: dict[int, int] = {}
    proj_prod_to_cons: dict[int, int] = {}
    consumer_engram: dict[int, object] = {}
    for idx, layer in enumerate(decoder.layers):
        if getattr(layer, "engram", None) is not None:
            consumer_engram[idx] = layer.engram
        if getattr(layer, "engram_side_stage1", None) is not None:
            c = int(getattr(layer, "engram_side_stage1_consumer", idx + 2))
            s1_prod_to_cons[idx] = c
            consumer_engram.setdefault(c, layer.engram_side_stage1)
        if getattr(layer, "engram_side_stage2", None) is not None:
            c = int(getattr(layer, "engram_side_stage2_consumer", idx + 1))
            s2_prod_to_cons[idx] = c
            proj_prod_to_cons[idx] = c
            consumer_engram.setdefault(c, layer.engram_side_stage2)
        elif getattr(layer, "engram_side_post_megakernel", None) is not None:
            c = int(getattr(layer, "engram_side_post_megakernel_consumer", idx + 1))
            proj_prod_to_cons[idx] = c
            consumer_engram.setdefault(c, layer.engram_side_post_megakernel)
        elif getattr(layer, "engram_side", None) is not None:
            c = int(getattr(layer, "engram_side_consumer", idx + 1))
            proj_prod_to_cons[idx] = c
            consumer_engram.setdefault(c, layer.engram_side)
    return s1_prod_to_cons, s2_prod_to_cons, proj_prod_to_cons, consumer_engram


def _run_decoder_prologue_and_l0(
    decoder,
    metadata: Metadata,
    *,
    prepublished_raw_history=None,
    carry_layout: _CarryLayout,
    l0_out_mode: str,
    s1_prod_to_cons: dict[int, int],
    proj_prod_to_cons: dict[int, int],
    consumer_engram: dict[int, object],
    verify_r2_comp_layers: tuple[int, ...],
    has_selection: bool,
    has_candidates: bool,
    candidate_width: int,
    has_aux: bool,
):
    """Execute ``PreparedDecoder`` prologue + Layer 0 for non-row-shard forwards."""
    token_scale = getattr(metadata, "steering_scale", None)
    if getattr(decoder.weights, "steering", None) is not None and token_scale is None:
        raise ValueError("steering-enabled decoder requires per-token scale metadata")
    dev = metadata.token_ids.device

    defer_l15_publish = bool(getattr(decoder, "defer_l15_engram_publish", False))
    if prepublished_raw_history is not None:
        raw_history = prepublished_raw_history
    elif defer_l15_publish:
        raw_history = decoder.table_requests.publish_first_layer(metadata)
    else:
        raw_history = decoder.table_requests(metadata)
    if hasattr(decoder.table_requests, "release_anchor"):
        release_anchor = (
            decoder.table_requests.release_anchor(first_layer_only=True)
            if defer_l15_publish
            else decoder.table_requests.release_anchor()
        )
    else:
        release_anchor = None

    host_rows_task = (
        getattr(decoder, "_host_rows_task", None)
        if not getattr(decoder, "row_shard_dma", False)
        else None
    )
    host_embed_pending = None
    if host_rows_task is not None:
        embed_tokens = (
            metadata.token_ids.clamp(0, decoder.weights.embedding.shape[0] - 1)
            if decoder.vision is not None
            else metadata.token_ids
        )
        embed_live = metadata.live_counts[:1]
        host_embed_out = torch.empty(
            (decoder.host_rows.rows, decoder.weights.embedding.shape[1]),
            dtype=decoder.weights.embedding.dtype,
            device=dev,
        )
        launch_anchor = (
            release_anchor
            if isinstance(release_anchor, torch.Tensor)
            else (raw_history if isinstance(raw_history, torch.Tensor) else embed_tokens)
        )
        host_rows_task.launch(launch_anchor, [embed_tokens, embed_live], [host_embed_out])
        host_embed_pending = (embed_tokens, embed_live, host_embed_out)

    hoisted_l0_engram = None
    layer0 = decoder.layers[0]
    if getattr(decoder, "hoist_decode_l1_engram", False) and decoder.mode in ("decode", "verify"):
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
                int(decoder.host_rows.rows)
                if getattr(decoder, "host_rows", None) is not None and hasattr(decoder.host_rows, "rows")
                else int(metadata.token_ids.shape[0])
            )
            if getattr(layer0, "engram_side", None) is not None:
                hoisted_l0_engram = layer0.engram_side.start_side(engram_anchor, metadata, tokens=l0_tokens)
            elif getattr(layer0, "engram_side_post_megakernel", None) is not None:
                hoisted_l0_engram = layer0.engram_side_post_megakernel.start_stage1(
                    engram_anchor, metadata, tokens=l0_tokens
                )
            elif getattr(layer0, "engram_side_stage1", None) is not None:
                hoisted_l0_engram = layer0.engram_side_stage1.start_stage1(
                    engram_anchor, metadata, tokens=l0_tokens
                )

    has_image_mask = any(layer.has_image_mask for layer in decoder.layers)
    if host_embed_pending is None:
        incoming, pre_mix = _unpack_embed_incoming(decoder, metadata)
    emit_fused_aux = bool(
        dev.type == "cuda"
        and decoder.mode in ("decode", "verify")
        and isinstance(decoder.window_metadata, AttentionIndices)
    )
    if emit_fused_aux:
        emit_pre_mix = bool(
            host_embed_pending is not None
            and host_embed_pending[2].shape[0] == metadata.positions.numel()
        )
        indices = decoder.window_metadata(
            metadata,
            emit_image_mask=has_image_mask,
            emit_pre_mix=emit_pre_mix,
        )
    else:
        indices = decoder.window_metadata(metadata)

    if host_embed_pending is not None:
        embed_tokens, embed_live, host_embed_out = host_embed_pending
        pre_mix = (
            indices.pre_mix
            if (isinstance(indices, AttentionGeometry) and indices.pre_mix is not None)
            else initial_mix(host_embed_out.shape[0], dev, functional=decoder.glue_pass2)
        )
        join_dep = (
            indices.window_lengths
            if isinstance(indices, AttentionGeometry)
            else (raw_history if isinstance(raw_history, torch.Tensor) else pre_mix)
        )
        host_rows_task.join(join_dep, [embed_tokens, embed_live], [host_embed_out])
        if decoder.vision is not None:
            decoder.vision.inject(metadata, host_embed_out)
        residual = host_embed_out[:, None, :].expand(-1, 4, -1).contiguous()
        incoming = (residual,)

    staging = decoder.allocate_staging(dev)
    image_mask = (
        indices.image_mask
        if (isinstance(indices, AttentionGeometry) and indices.image_mask is not None)
        else torch.ops.flare.snapshot(metadata.token_ids >= 129280)
    ) if has_image_mask else None
    mma_pads = (
        decoder._mma_pads
        if decoder._mma_pads is not None
        else allocate_mma_pads(decoder.mma_pad_layouts, dev)
    )

    carry_a = carry_layout.allocate(dev)
    carry_b = carry_layout.allocate(dev)

    l0_handoff = [] if (
        getattr(layer0, "engram_side", None) is not None
        or getattr(layer0, "engram_side_post_megakernel", None) is not None
        or getattr(layer0, "engram_side_stage2", None) is not None
    ) else None
    l0_s1_handoff = [] if getattr(layer0, "engram_side_stage1", None) is not None else None
    l0_kw: dict[str, object] = {}
    if hoisted_l0_engram is not None:
        l0_kw["prelaunched_engram_side"] = hoisted_l0_engram
    if mma_pads is not None:
        l0_kw["mma_pads"] = mma_pads
    f_a = _carry_fields(carry_a, carry_layout)
    if l0_out_mode == "mega_pn":
        l0_kw["mega_post_norm_out"] = (f_a["residual"], f_a["normalized"], f_a["qkv_bases"], f_a["pre_mix"])
    elif l0_out_mode == "mhc4" and getattr(layer0, "cute_megakernel_full_layer", False):
        l0_kw["mega_out"] = (f_a["mlp_out"], f_a["residual"], f_a["post"], f_a["comb"], f_a["pre_mix"])

    incoming, pre_mix, _, _ = layer0(
        incoming,
        pre_mix,
        metadata,
        indices,
        (None, None, None),
        boundary=None,
        window_cache=None if staging is None else staging[0],
        image_mask=image_mask,
        engram_handoff=l0_handoff,
        engram_stage1_handoff=l0_s1_handoff,
        token_scale=token_scale,
        **l0_kw,
    )
    _store_outgoing_to_carry(incoming, pre_mix, carry_a, carry_layout, l0_out_mode)

    if defer_l15_publish:
        l15_anchor = next((t for t in incoming if isinstance(t, torch.Tensor)), None)
        decoder.table_requests.publish_remaining_layers(metadata, raw_history, anchor=l15_anchor)
        l15_release = (
            decoder.table_requests.release_anchor()
            if hasattr(decoder.table_requests, "release_anchor")
            else None
        )
        if isinstance(l15_anchor, torch.Tensor) and isinstance(l15_release, torch.Tensor):
            _engram_order_after([l15_anchor], [l15_release])

    tokens = carry_layout.tokens
    # Preallocate selection buffers in stem so all body layers mutate in-place (writes=()).
    sel_tensors: tuple[torch.Tensor, ...] = ()
    if has_selection:
        sel = torch.empty((tokens, 512), dtype=torch.int32, device=dev)
        if has_candidates:
            cands = torch.empty((tokens, candidate_width), dtype=torch.int32, device=dev)
            cand_counts = torch.empty((tokens,), dtype=torch.int32, device=dev)
            sel_tensors = (sel, cands, cand_counts)
        else:
            sel_tensors = (sel,)

    comp_rec_tensors: tuple[torch.Tensor, ...] = ()
    if verify_r2_comp_layers:
        n_comp = len(verify_r2_comp_layers)
        comp_rec_tensors = (
            torch.empty((n_comp, tokens, 512), dtype=torch.float32, device=dev),
            torch.empty((n_comp, tokens, 512), dtype=torch.float32, device=dev),
        )

    aux_tensors: tuple[torch.Tensor, ...] = ()
    if has_aux:
        n_aux = len(decoder.aux_layers)
        hid = carry_layout.hidden
        if decoder.concatenated_feedback and decoder.fused_feedback:
            aux_tensors = (torch.empty((n_aux, tokens, 4, hid), dtype=torch.bfloat16, device=dev),)
        else:
            aux_tensors = (torch.empty((n_aux, tokens, hid), dtype=torch.bfloat16, device=dev),)

    eng_s1_by_cons: dict[int, torch.Tensor] = {}
    for prod_idx, cons_idx in sorted(s1_prod_to_cons.items()):
        if prod_idx == 0 and l0_s1_handoff:
            eng_s1_by_cons[cons_idx] = l0_s1_handoff[0]
        else:
            spec = _engram_stage1_spec(consumer_engram[cons_idx], tokens, dev)
            eng_s1_by_cons[cons_idx] = torch.empty(spec.shape, dtype=spec.dtype, device=dev)

    eng_proj_by_cons: dict[int, torch.Tensor] = {}
    for prod_idx, cons_idx in sorted(proj_prod_to_cons.items()):
        if prod_idx == 0 and l0_handoff:
            eng_proj_by_cons[cons_idx] = l0_handoff[0]
        else:
            eng_proj_by_cons[cons_idx] = torch.empty((tokens, 25600), dtype=torch.bfloat16, device=dev)

    return (
        metadata,
        indices,
        image_mask,
        raw_history,
        staging,
        mma_pads if decoder._mma_pads is None else None,
        carry_a,
        carry_b,
        sel_tensors,
        comp_rec_tensors,
        aux_tensors,
        eng_s1_by_cons,
        eng_proj_by_cons,
    )


def _assemble_decoder_tail_outputs(
    decoder,
    source_metadata: Metadata,
    metadata: Metadata,
    indices: AttentionGeometry,
    incoming: tuple,
    pre_mix: torch.Tensor,
    aux_buf: torch.Tensor | None,
    staging: torch.Tensor | None,
    comp_rec: tuple[torch.Tensor, torch.Tensor] | None,
    verify_r2_comp_layers: tuple[int, ...],
    raw_history: torch.Tensor | None,
    *,
    commit_table_requests: bool = True,
):
    """Run final collapse + norm + LM head + auxiliary assembly (matches ``PreparedDecoder.__call__``)."""
    (residual,) = incoming
    auxiliary = None
    if aux_buf is not None:
        num_aux = len(decoder.aux_layers)
        if decoder.concatenated_feedback:
            values = tuple(aux_buf[c] for c in range(num_aux))
            auxiliary = (
                concatenate_stream_means(values)
                if decoder.fused_feedback
                else torch.cat(values, dim=1).to(torch.bfloat16)
            )
        else:
            auxiliary = torch.cat([aux_buf[c] for c in range(num_aux)], dim=1).to(torch.bfloat16)

    samples = metadata.sample_indices
    eps = decoder.weights.config.text["rms_norm_eps"]
    hidden = _collapse_and_normalize(
        residual, pre_mix, decoder.weights.norm, eps, samples=None if decoder.compact_head else samples
    )
    logits = decoder.head(
        hidden, row_indices=samples if (decoder.compact_head and not decoder.compact_logits) else None
    )
    if decoder.mode != "verify":
        if decoder.compact_head and not decoder.compact_logits:
            hidden = hidden[samples]
        if commit_table_requests and raw_history is not None:
            decoder.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
    context_angles = (
        indices.angles.get((False, 0))
        if decoder.mode == "verify" and decoder.packing is None and indices.angles
        else None
    )
    comp_map = {layer_idx: slot_idx for slot_idx, layer_idx in enumerate(verify_r2_comp_layers)}
    layer_records = []
    for idx in range(len(decoder.layers)):
        if idx in comp_map and comp_rec is not None:
            slot_idx = comp_map[idx]
            layer_records.append((None, (comp_rec[0][slot_idx], comp_rec[1][slot_idx])))
        else:
            layer_records.append((None, None))
    return hidden, logits, auxiliary, (staging, tuple(layer_records), raw_history, context_angles)


# ---------------------------------------------------------------------------
# Family 4: Vision (32x ViT block reuse, writes=() in-place residual carry)
# ---------------------------------------------------------------------------


class _VisionStemStage:
    """Validation + patch embedding + rotary cos/sin for ``PreparedVisionGeneration``."""

    def __init__(self, gen: PreparedVisionGeneration):
        self.encoder = gen.encoder
        self.state = gen.state

    def __call__(self):
        e, s = self.encoder, self.state
        i, r = e.inputs, s.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, features = i.vision_num_patches, i.vision_num_features
        offset = i.vision_feature_offset
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (features > 0) & (features <= capacity // 9)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        patch_live = torch.arange(capacity, device=count.device) < count
        indices = i.vision_merge_indices[: capacity // 9]
        feature_live = torch.arange(capacity // 9, device=count.device) < features
        valid &= (~feature_live[:, None] | ((indices >= -1) & (indices < count))).all()
        valid &= (~patch_live[:, None] | torch.isfinite(i.vision_pixel_values[:capacity])).all()
        valid &= (
            ~patch_live[:, None]
            | ((i.vision_position_ids[:capacity] >= 0) & (i.vision_position_ids[:capacity] < e.position_limit))
        ).all()
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        errors = (~valid).to(torch.int32)
        pixels = torch.where(valid & patch_live[:, None], i.vision_pixel_values[:capacity], 0).to(torch.bfloat16)
        positions = torch.where(valid & patch_live[:, None], i.vision_position_ids[:capacity], 0)
        merge = torch.where(valid & feature_live[:, None], indices, -1)
        cu = torch.where(valid, i.vision_cu_seqlens, 0)
        num_features = torch.where(valid, features, 0)

        patch = e.patch
        norm_weight = None
        if e.staged:
            resident = stage_copies(pixels, e.resident_sources, kernel_copy=e.kernel_copy)
            patch = _projection_with(
                patch, resident["vision.patch_embed.proj.weight"], resident.get("vision.patch_embed.proj.bias")
            )
            norm_weight = resident["vision.norm.weight"]
        residual = patch(pixels)
        angles = (positions.float()[:, :, None] * e.frequencies).flatten(1)[:, None, :]
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        if norm_weight is not None:
            return residual, cos, sin, cu, merge, feature_live, num_features, errors, norm_weight
        return residual, cos, sin, cu, merge, feature_live, num_features, errors


class _VisionBlockStage:
    """Single reusable DeepSeek ViT transformer block (in-place ``residual.add_``, ``writes=()``)."""

    def __init__(self, block, attention, *, staged: bool, block_source=None, kernel_copy: bool = False):
        self.block = block
        self.attention = attention
        self.staged = bool(staged)
        self.block_source = block_source
        self.kernel_copy = bool(kernel_copy)

    def __call__(self, residual, cos, sin, cu):
        norm1, qkv, output, norm2, mlp = self.block
        if self.staged:
            slot = stage_copies(residual, self.block_source, kernel_copy=self.kernel_copy)
            norm1 = replace(norm1, weight=slot["norm1.weight"])
            norm2 = replace(norm2, weight=slot["norm2.weight"])
            qkv = _projection_with(qkv, slot["attn.wqkv.weight"], slot.get("attn.wqkv.bias"))
            output = _projection_with(output, slot["attn.wo.weight"], slot.get("attn.wo.bias"))
            mlp = _mlp_with(mlp, slot["mlp.w1.weight"], slot["mlp.w2.weight"])
        q, k, v = qkv(norm1(residual)).view(-1, 3, 16, 64).unbind(1)
        qa, qb = q.float().chunk(2, dim=-1)
        rq = torch.cat((qa * cos - qb * sin, qb * cos + qa * sin), dim=-1).to(q.dtype)
        ka, kb = k.float().chunk(2, dim=-1)
        rk = torch.cat((ka * cos - kb * sin, kb * cos + ka * sin), dim=-1).to(k.dtype)
        attended = self.attention(rq, rk, v.contiguous(), cu).flatten(1)
        residual.add_(output(attended))
        residual.add_(mlp(norm2(residual)))
        return None


class _VisionTailStage:
    """Final norm + spatial merge + aligner + feature publication for ``PreparedVisionGeneration``."""

    def __init__(self, gen: PreparedVisionGeneration):
        self.encoder = gen.encoder
        self.publish = gen.publish
        self.staged = bool(gen.encoder.staged)

    def __call__(self, *args):
        residual, _cos, _sin, _cu = args[:4]
        if self.staged:
            merge, feature_live, num_features, errors, norm_weight = args[4:]
            norm = replace(self.encoder.norm, weight=norm_weight)
        else:
            merge, feature_live, num_features, errors = args[4:]
            norm = self.encoder.norm
        normalized = norm(residual)
        indices = merge.long()
        gathered = normalized[indices.clamp(0, normalized.shape[0] - 1)]
        gathered = torch.where(indices[:, :, None] >= 0, gathered, 0)
        merged = gathered.transpose(1, 2).reshape(indices.shape[0], -1)
        align1, align2 = self.encoder.align1, self.encoder.align2
        if self.staged:
            aligner = stage_copies(merged, self.encoder.aligner_sources, kernel_copy=self.encoder.kernel_copy)
            align1 = _projection_with(align1, aligner["aligner.w1.weight"], aligner.get("aligner.w1.bias"))
            align2 = _projection_with(align2, aligner["aligner.w2.weight"], aligner.get("aligner.w2.bias"))
        output = align2(F.gelu(align1(merged)))
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, num_features, errors)


class _StagedForwardBase:
    """Base wrapper delegating eager execution, attributes, and contextual unwrapping to ``self.forward``."""

    def __init__(self, forward, *, name: str, policy: DeepSeek41TP3Policy | None = None):
        self.forward = forward
        self.staged_name = name
        self._policy = _resolve_policy(forward, policy)

    def __call__(self):
        return self.forward()

    def observe(self):
        return self.forward.observe()

    def __getattr__(self, item: str):
        if item.startswith("__") and item.endswith("__"):
            raise AttributeError(item)
        forward = self.__dict__.get("forward")
        if forward is None:
            raise AttributeError(item)
        return getattr(forward, item)

    def compiled_stages(self) -> tuple[CompiledStage, ...] | None:
        if not _policy_staged_compile_enabled(self._policy):
            return None
        return self._build_stages()

    def _build_stages(self) -> tuple[CompiledStage, ...] | None:
        raise NotImplementedError


class StagedVisionForward(_StagedForwardBase):
    """Family 4: ``vision{C}`` compiled as ``stem + 32x shared ViT block + tail``."""

    def __init__(
        self,
        forward: PreparedVisionGeneration,
        *,
        name: str,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        super().__init__(forward, name=name, policy=policy)
        enc = forward.encoder
        self._capacity = int(enc.capacity)
        self._device = enc.frequencies.device
        self._staged_weights = bool(enc.staged)
        self._norm_shape = (1024,)
        if self._staged_weights and "vision.norm.weight" in enc.resident_sources:
            self._norm_shape = tuple(enc.resident_sources["vision.norm.weight"].shape)

    def _build_stages(self) -> tuple[CompiledStage, ...]:
        enc = self.forward.encoder
        cap = self._capacity
        dev = self._device
        staged_w = bool(enc.staged)
        carry_specs = (
            StageTensorSpec((cap, 1024), torch.bfloat16, dev),
            StageTensorSpec((cap, 1, 32), torch.float32, dev),
            StageTensorSpec((cap, 1, 32), torch.float32, dev),
            StageTensorSpec((2,), torch.int32, dev),
        )
        meta_specs = [
            StageTensorSpec((cap // 9, 9), torch.int32, dev),
            StageTensorSpec((cap // 9,), torch.bool, dev),
            StageTensorSpec((1,), torch.int32, dev),
            StageTensorSpec((1,), torch.int32, dev),
        ]
        if staged_w:
            meta_specs.append(StageTensorSpec(self._norm_shape, torch.bfloat16, dev))
        meta_specs_t = tuple(meta_specs)
        variant = getattr(self.forward, "compilation_variant", "shared")
        mode_tag = f"s{int(staged_w)}k{int(bool(enc.kernel_copy))}"

        stages = [
            CompiledStage(
                key=f"ds41_vision_stem_c{cap}_{mode_tag}",
                forward=_VisionStemStage(self.forward),
                example_args=None,
                variant=variant,
                namespace_exclude=_ALL_NS_EXCLUDE,
                writes=(("carry", len(carry_specs)), ("meta", len(meta_specs_t))),
            )
        ]
        block_key = f"ds41_vision_block_c{cap}_{mode_tag}"
        block_sources = getattr(enc, "block_sources", None)
        for idx, block in enumerate(enc.blocks):
            src = None if (not staged_w or block_sources is None) else block_sources[idx]
            stages.append(
                CompiledStage(
                    key=block_key,
                    forward=_VisionBlockStage(
                        block, enc.attention, staged=staged_w, block_source=src, kernel_copy=enc.kernel_copy
                    ),
                    example_args=carry_specs,
                    variant=variant,
                    namespace_exclude=_ALL_NS_EXCLUDE,
                    reads=("carry",),
                    writes=(),
                )
            )
        stages.append(
            CompiledStage(
                key=f"ds41_vision_tail_c{cap}_{mode_tag}",
                forward=_VisionTailStage(self.forward),
                example_args=(*carry_specs, *meta_specs_t),
                variant=variant,
                namespace_exclude=_ALL_NS_EXCLUDE,
                reads=("carry", "meta"),
                writes=None,
                drop_slots=("carry", "meta"),
            )
        )
        return tuple(stages)


# ---------------------------------------------------------------------------
# Family 1 & Family 2: Reusable non-row-shard body layer stage
# ---------------------------------------------------------------------------


class _StandardLayerStage:
    """Reusable in-place interior decoder layer stage (``writes=()``, ``isolate_outputs=False``).

    Used across:
    - Family 1 target decode / verify / packed-spec layers ``L1..L38``
    - Family 2 short non-DMA prefill encoder layers ``L1..L19`` (and ``L1..L38`` for ``prefill128``)
    - Shared ``suffix128`` layers ``L20..L38`` (reused across all packed prefills)
    """

    def __init__(
        self,
        layer,
        *,
        carry_layout: _CarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        in_mode: str,
        out_mode: str,
        has_selection: bool,
        has_candidates: bool,
        has_staging: bool,
        has_mma_pads_slot: bool,
        mma_pads_const,
        mma_pads_count: int,
        is_aux: bool,
        is_deferred_aux: bool,
        fused_feedback: bool,
        has_suffix_live: bool,
        is_verify_r2_comp: bool,
        has_engram_proj_in: bool,
        has_engram_s1_in: bool,
        has_engram_s1_out: bool,
        has_engram_proj_out: bool,
        has_boundary_in: bool = False,
    ):
        self.layer = layer
        self.carry_layout = carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.in_mode = in_mode
        self.out_mode = out_mode
        self.has_selection = bool(has_selection)
        self.has_candidates = bool(has_candidates)
        self.has_staging = bool(has_staging)
        self.has_mma_pads_slot = bool(has_mma_pads_slot)
        self.mma_pads_const = mma_pads_const
        self.mma_pads_count = int(mma_pads_count)
        self.is_aux = bool(is_aux)
        self.is_deferred_aux = bool(is_deferred_aux)
        self.fused_feedback = bool(fused_feedback)
        self.has_suffix_live = bool(has_suffix_live)
        self.is_verify_r2_comp = bool(is_verify_r2_comp)
        self.has_engram_proj_in = bool(has_engram_proj_in)
        self.has_engram_s1_in = bool(has_engram_s1_in)
        self.has_engram_s1_out = bool(has_engram_s1_out)
        self.has_engram_proj_out = bool(has_engram_proj_out)
        self.has_boundary_in = bool(has_boundary_in)

    def __call__(self, *args):
        cl = self.carry_layout
        n_c = cl.tensor_count
        pos = 0
        if self.has_boundary_in:
            boundary = ((args[0], args[1], args[2], args[3]), args[4])
            pos = 5
            dst_bundle = args[pos : pos + n_c]
            pos += n_c
            incoming = (args[0],)
            pre_mix = args[4]
        else:
            boundary = None
            src_bundle = args[pos : pos + n_c]
            pos += n_c
            dst_bundle = args[pos : pos + n_c]
            pos += n_c
            incoming, pre_mix = _unpack_incoming_from_carry(src_bundle, cl, self.in_mode)

        metadata, pos = _unpack_metadata(args, pos, self.meta_layout)
        indices, image_mask, pos = _unpack_geometry(args, pos, self.geom_layout)

        sel_dst = cands_dst = cand_counts_dst = None
        if self.has_selection:
            sel_dst = args[pos]
            pos += 1
            if self.has_candidates:
                cands_dst = args[pos]
                cand_counts_dst = args[pos + 1]
                pos += 2
            selection = (sel_dst, cands_dst, cand_counts_dst)
        else:
            selection = (None, None, None)

        window_cache = None
        if self.has_staging:
            window_cache = args[pos]
            pos += 1

        if self.has_mma_pads_slot:
            mma_pads = args[pos : pos + self.mma_pads_count]
            pos += self.mma_pads_count
        else:
            mma_pads = self.mma_pads_const

        aux_dst = None
        suffix_live = None
        if self.is_aux:
            aux_dst = args[pos]
            pos += 1
            if self.has_suffix_live:
                suffix_live = args[pos]
                pos += 1

        comp_vals_dst = comp_gates_dst = None
        if self.is_verify_r2_comp:
            comp_vals_dst = args[pos]
            comp_gates_dst = args[pos + 1]
            pos += 2

        engram_projected = None
        if self.has_engram_proj_in:
            engram_projected = args[pos]
            pos += 1

        engram_partial = None
        if self.has_engram_s1_in:
            engram_partial = args[pos]
            pos += 1

        eng_s1_dst = None
        if self.has_engram_s1_out:
            eng_s1_dst = args[pos]
            pos += 1

        eng_proj_dst = None
        if self.has_engram_proj_out:
            eng_proj_dst = args[pos]
            pos += 1

        if self.is_aux and not self.is_deferred_aux:
            feedback = incoming[0] if self.fused_feedback else _mean_four_streams_bf16(incoming[0])
            if suffix_live is not None:
                feedback = torch.where(suffix_live[:, None], feedback, 0)
            aux_dst.copy_(feedback)

        residual_handoff = [] if (self.is_aux and self.is_deferred_aux) else None
        engram_handoff = [] if self.has_engram_proj_out else None
        engram_stage1_handoff = [] if self.has_engram_s1_out else None

        layer_kw: dict[str, object] = {}
        if residual_handoff is not None:
            layer_kw["residual_handoff"] = residual_handoff
        if mma_pads is not None:
            layer_kw["mma_pads"] = mma_pads
        f_dst = _carry_fields(dst_bundle, cl)
        if self.out_mode == "mega_pn":
            layer_kw["mega_post_norm_out"] = (
                f_dst["residual"],
                f_dst["normalized"],
                f_dst["qkv_bases"],
                f_dst["pre_mix"],
            )
        elif self.out_mode == "mhc4" and getattr(self.layer, "cute_megakernel_full_layer", False):
            layer_kw["mega_out"] = (
                f_dst["mlp_out"],
                f_dst["residual"],
                f_dst["post"],
                f_dst["comb"],
                f_dst["pre_mix"],
            )

        out_incoming, out_mix, record, new_selection = self.layer(
            incoming,
            pre_mix,
            metadata,
            indices,
            selection,
            boundary=boundary,
            window_cache=window_cache,
            image_mask=image_mask,
            engram_projected=engram_projected,
            engram_handoff=engram_handoff,
            engram_partial=engram_partial,
            engram_stage1_handoff=engram_stage1_handoff,
            token_scale=metadata.steering_scale,
            **layer_kw,
        )
        _store_outgoing_to_carry(out_incoming, out_mix, dst_bundle, cl, self.out_mode)

        if self.is_aux and self.is_deferred_aux:
            aux_res = residual_handoff[0]
            feedback = aux_res if self.fused_feedback else _mean_four_streams_bf16(aux_res)
            if suffix_live is not None:
                feedback = torch.where(suffix_live[:, None], feedback, 0)
            aux_dst.copy_(feedback)

        if self.has_selection and new_selection is not None:
            new_sel, new_cands, new_counts = new_selection
            if new_sel is not None and new_sel is not sel_dst:
                sel_dst.copy_(new_sel)
            if self.has_candidates:
                if new_cands is not None and new_cands is not cands_dst:
                    cands_dst.copy_(new_cands)
                if new_counts is not None and new_counts is not cand_counts_dst:
                    cand_counts_dst.copy_(new_counts)

        if self.is_verify_r2_comp and record is not None and record[1] is not None:
            rec_vals, rec_gates = record[1]
            if rec_vals is not comp_vals_dst:
                comp_vals_dst.copy_(rec_vals)
            if rec_gates is not comp_gates_dst:
                comp_gates_dst.copy_(rec_gates)

        if eng_s1_dst is not None and engram_stage1_handoff:
            eng_s1_dst.copy_(engram_stage1_handoff[0])

        if eng_proj_dst is not None and engram_handoff:
            eng_proj_dst.copy_(engram_handoff[0])

        return None


def _infer_standard_carry_layout(
    layers, *, tokens: int, device: torch.device, hidden: int = 5120
) -> _CarryLayout:
    has_mhc4 = False
    has_deferred5 = False
    has_mega_pn = False
    qkv_dense_layout = None
    for layer in layers[:-1]:
        mode = _layer_out_mode(layer)
        if mode == "mhc4":
            has_mhc4 = True
        elif mode == "deferred5":
            has_deferred5 = True
        elif mode == "mega_pn":
            has_mega_pn = True
            next_hc = getattr(layer, "mega_post_norm_hc", None)
            if (
                qkv_dense_layout is None
                and next_hc is not None
                and getattr(next_hc, "emit_mxfp8_dense", False)
            ):
                qkv_dense_layout = getattr(next_hc, "dense_encoded_layout", None)
    return _CarryLayout(
        tokens=int(tokens),
        hidden=int(hidden),
        has_mhc4=has_mhc4,
        has_deferred5=has_deferred5,
        has_mega_pn=has_mega_pn,
        qkv_dense_layout=qkv_dense_layout,
        device=device,
    )


def _build_standard_body_stages(
    decoder,
    *,
    layer_indices: range,
    key_prefix: str,
    carry_layout: _CarryLayout,
    meta_layout: _MetadataLayout,
    geom_layout: _GeometryLayout,
    carry_slot_names: tuple[str, str],
    meta_slot: str,
    geom_slot: str,
    sel_slot: str | None,
    has_candidates: bool,
    candidate_width: int,
    staging_slot: str | None,
    mma_pad_specs: tuple[StageTensorSpec, ...],
    mma_pad_slot: str | None,
    aux_slot: str | None,
    suffix_live_slot: str | None,
    comp_rec_slot: str | None,
    verify_r2_comp_layers: tuple[int, ...],
    s1_prod_to_cons: dict[int, int],
    s2_prod_to_cons: dict[int, int],
    proj_prod_to_cons: dict[int, int],
    consumer_engram: dict[int, object],
    first_has_boundary_slot: str | None,
    boundary_specs: tuple[StageTensorSpec, ...],
    variant: str,
    base_exclude: tuple[str, ...],
    initial_parity: int = 0,
) -> tuple[list[CompiledStage], int, str]:
    """Build reusable ``CompiledStage``s for a contiguous slice of non-row-shard layers."""
    dev = carry_layout.device
    tokens = carry_layout.tokens
    carry_specs = carry_layout.specs()
    meta_specs = meta_layout.specs()
    geom_specs = geom_layout.specs()
    sel_specs: tuple[StageTensorSpec, ...] = ()
    if sel_slot is not None:
        if has_candidates:
            sel_specs = (
                StageTensorSpec((tokens, 512), torch.int32, dev),
                StageTensorSpec((tokens, candidate_width), torch.int32, dev),
                StageTensorSpec((tokens,), torch.int32, dev),
            )
        else:
            sel_specs = (StageTensorSpec((tokens, 512), torch.int32, dev),)
    staging_spec = decoder.staging_slice_spec(dev) if staging_slot is not None else None
    aux_slice_spec = None
    if aux_slot is not None:
        hid = carry_layout.hidden
        if decoder.concatenated_feedback and decoder.fused_feedback:
            aux_slice_spec = StageTensorSpec((tokens, 4, hid), torch.bfloat16, dev)
        else:
            aux_slice_spec = StageTensorSpec((tokens, hid), torch.bfloat16, dev)
    comp_rec_slice_specs = (
        StageTensorSpec((tokens, 512), torch.float32, dev),
        StageTensorSpec((tokens, 512), torch.float32, dev),
    )
    suffix_live_spec = StageTensorSpec((tokens,), torch.bool, dev)

    proj_cons_to_prod = {c: p for p, c in proj_prod_to_cons.items()}
    comp_map = {layer_idx: slot_idx for slot_idx, layer_idx in enumerate(verify_r2_comp_layers)}

    stages: list[CompiledStage] = []
    parity = initial_parity
    prev_out_mode = _layer_out_mode(decoder.layers[layer_indices.start - 1]) if layer_indices.start > 0 else "single"
    for pos_idx, idx in enumerate(layer_indices):
        layer = decoder.layers[idx]
        use_boundary_in = (pos_idx == 0 and first_has_boundary_slot is not None)
        in_mode = "single" if use_boundary_in else prev_out_mode
        out_mode = _layer_out_mode(layer)
        is_aux = idx in decoder.aux_layers
        in_len_not_one = (not use_boundary_in) and (in_mode != "single")
        is_deferred_aux = bool(is_aux and in_len_not_one)
        is_verify_r2_comp = idx in comp_map and comp_rec_slot is not None

        has_eng_proj_in = idx in proj_cons_to_prod
        has_eng_s1_in = idx in s2_prod_to_cons
        has_eng_s1_out = idx in s1_prod_to_cons
        has_eng_proj_out = idx in proj_prod_to_cons

        reads: list = []
        example_args: list[StageTensorSpec] = []
        drop_slots: list[str] = []

        src_slot = carry_slot_names[parity]
        dst_slot = carry_slot_names[1 - parity]
        if use_boundary_in:
            reads.append(first_has_boundary_slot)
            example_args.extend(boundary_specs)
            drop_slots.append(first_has_boundary_slot)
            reads.append(dst_slot)
            example_args.extend(carry_specs)
        else:
            reads.append(src_slot)
            example_args.extend(carry_specs)
            reads.append(dst_slot)
            example_args.extend(carry_specs)

        reads.append(meta_slot)
        example_args.extend(meta_specs)
        reads.append(geom_slot)
        example_args.extend(geom_specs)

        if sel_slot is not None:
            reads.append(sel_slot)
            example_args.extend(sel_specs)
        if staging_slot is not None and staging_spec is not None:
            reads.append(decoder.staging_slot_read(idx))
            example_args.append(staging_spec)
        if mma_pad_slot is not None and mma_pad_specs:
            reads.append(mma_pad_slot)
            example_args.extend(mma_pad_specs)
        if is_aux and aux_slot is not None and aux_slice_spec is not None:
            col = decoder.aux_layers.index(idx)
            reads.append((aux_slot, col))
            example_args.append(aux_slice_spec)
            if suffix_live_slot is not None:
                reads.append(suffix_live_slot)
                example_args.append(suffix_live_spec)
        if is_verify_r2_comp:
            reads.append((comp_rec_slot, comp_map[idx]))
            example_args.extend(comp_rec_slice_specs)
        if has_eng_proj_in:
            slot_name = f"eng_p_{idx}"
            reads.append(slot_name)
            example_args.append(StageTensorSpec((tokens, 25600), torch.bfloat16, dev))
            drop_slots.append(slot_name)
        if has_eng_s1_in:
            cons = s2_prod_to_cons[idx]
            slot_name = f"eng_s1_{cons}"
            reads.append(slot_name)
            example_args.append(_engram_stage1_spec(consumer_engram[cons], tokens, dev))
            drop_slots.append(slot_name)
        if has_eng_s1_out:
            cons = s1_prod_to_cons[idx]
            slot_name = f"eng_s1_{cons}"
            reads.append(slot_name)
            example_args.append(_engram_stage1_spec(consumer_engram[cons], tokens, dev))
        if has_eng_proj_out:
            cons = proj_prod_to_cons[idx]
            slot_name = f"eng_p_{cons}"
            reads.append(slot_name)
            example_args.append(StageTensorSpec((tokens, 25600), torch.bfloat16, dev))

        sig = _layer_structural_signature(
            layer,
            in_mode=in_mode,
            out_mode=out_mode,
            is_aux=is_aux,
            is_deferred_aux=is_deferred_aux,
            is_verify_r2_comp=is_verify_r2_comp,
            has_staging=staging_slot is not None,
            has_suffix_live=(is_aux and suffix_live_slot is not None),
            has_engram_proj_in=has_eng_proj_in,
            has_engram_s1_in=has_eng_s1_in,
            has_engram_s1_out=has_eng_s1_out,
            has_engram_proj_out=has_eng_proj_out,
        )
        sig = (
            *sig,
            bool(use_boundary_in),
            bool(has_candidates),
            int(candidate_width if has_candidates else 0),
            carry_layout.tensor_count,
            int(meta_layout.max_query_tokens),
            int(geom_layout.window_page_size),
            meta_layout.has_steering_scale,
            meta_layout.has_rotary_positions,
            geom_layout.has_image_mask,
            sel_slot is not None,
            len(mma_pad_specs),
            bool(getattr(decoder, "fused_feedback", False)),
        )
        role = _layer_role_label(layer, is_aux=is_aux, has_next_wg=False, row_shard=False)
        stage_key = f"{key_prefix}_{role}_{_short_sig_tag(sig)}"
        ns_exclude = _stage_namespace_exclude((layer,), base_exclude=base_exclude)

        stages.append(
            CompiledStage(
                key=stage_key,
                forward=_StandardLayerStage(
                    layer,
                    carry_layout=carry_layout,
                    meta_layout=meta_layout,
                    geom_layout=geom_layout,
                    in_mode=in_mode,
                    out_mode=out_mode,
                    has_selection=sel_slot is not None,
                    has_candidates=has_candidates,
                    has_staging=staging_slot is not None,
                    has_mma_pads_slot=mma_pad_slot is not None,
                    mma_pads_const=decoder._mma_pads,
                    mma_pads_count=len(mma_pad_specs),
                    is_aux=is_aux,
                    is_deferred_aux=is_deferred_aux,
                    fused_feedback=bool(decoder.fused_feedback),
                    has_suffix_live=(is_aux and suffix_live_slot is not None),
                    is_verify_r2_comp=is_verify_r2_comp,
                    has_engram_proj_in=has_eng_proj_in,
                    has_engram_s1_in=has_eng_s1_in,
                    has_engram_s1_out=has_eng_s1_out,
                    has_engram_proj_out=has_eng_proj_out,
                    has_boundary_in=use_boundary_in,
                ),
                example_args=tuple(example_args),
                variant=variant,
                namespace_exclude=ns_exclude,
                reads=tuple(reads),
                writes=(),
                drop_slots=tuple(drop_slots),
            )
        )
        parity = 1 - parity
        prev_out_mode = out_mode

    return stages, parity, prev_out_mode


# ---------------------------------------------------------------------------
# Family 1: Packed Speculative, Parallel Draft (speculative{b}x1), & Decode
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ProposalCarryLayout:
    """Static schema for ``_PackedProposalStage`` outputs (independent of target ``P``)."""

    batch: int
    drafts: int
    width: int
    prob_shape: tuple[int, ...]
    has_rotary_offsets: bool
    has_tile_masses: bool
    tile_masses_shape: tuple[int, ...]
    has_norm_stats: bool
    norm_stats_shape: tuple[int, ...]
    device: torch.device

    @property
    def stem_count(self) -> int:
        # slots, submitted, confidence, source_valid, before, active, candidates[, rotary_offsets]
        return 7 + (1 if self.has_rotary_offsets else 0)

    @property
    def verify_count(self) -> int:
        # probabilities, drafts, valid[, tile_masses][, norm_stats]
        return 3 + (1 if self.has_tile_masses else 0) + (1 if self.has_norm_stats else 0)

    def stem_specs(self) -> tuple[StageTensorSpec, ...]:
        d, b, w, depth = self.device, self.batch, self.width, self.drafts
        out = [
            StageTensorSpec((b,), torch.int64, d),
            StageTensorSpec((b,), torch.bool, d),
            StageTensorSpec((b, depth), torch.float32, d),
            StageTensorSpec((b,), torch.bool, d),
            StageTensorSpec((b,), torch.int64, d),
            StageTensorSpec((b,), torch.bool, d),
            StageTensorSpec((b, w), torch.int64, d),
        ]
        if self.has_rotary_offsets:
            out.append(StageTensorSpec((b,), torch.int64, d))
        return tuple(out)

    def verify_specs(self) -> tuple[StageTensorSpec, ...]:
        d, b, depth = self.device, self.batch, self.drafts
        out = [
            StageTensorSpec(self.prob_shape, torch.float32, d),
            StageTensorSpec((b, depth), torch.int64, d),
            StageTensorSpec((b, depth), torch.bool, d),
        ]
        if self.has_tile_masses:
            out.append(StageTensorSpec(self.tile_masses_shape, torch.float32, d))
        if self.has_norm_stats:
            out.append(StageTensorSpec(self.norm_stats_shape, torch.float32, d))
        return tuple(out)


class _PackedProposalStage:
    """Step A of ``PreparedPackedSpeculativeRound``: shared across all ``P`` for a given ``(B, d)``."""

    def __init__(self, packed: PreparedPackedSpeculativeRound, layout: _ProposalCarryLayout):
        # Store ONLY P-independent attributes so all rounds sharing (B, d) match guards identically.
        self.source = packed.source
        self.prefix_limits = packed.prefix_limits
        self.confidence_output = packed.confidence_output
        self.confidence_head = packed.confidence_head
        self.world = packed.world
        self.fuse_decode_prologue = packed.fuse_decode_prologue
        self.on_tokens_ready = packed.on_tokens_ready
        self.fused_gather = packed.fused_gather
        self.gather = packed.gather
        self.broadcast = packed.broadcast
        self.send_shape = getattr(packed, "send_shape", None)
        self.slot_offset = getattr(packed, "slot_offset", 0)
        self.pl_offset = getattr(packed, "pl_offset", 0)
        self.sv_offset = getattr(packed, "sv_offset", 0)
        self.sub_offset = getattr(packed, "sub_offset", 0)
        self.row_bytes = getattr(packed, "row_bytes", 0)
        self.layout = layout

    def __call__(self):
        s = self.source
        o, batch = s.owner, s.batch
        row_slots = o.inputs.row_slot_ids[:batch]
        row_gens = o.inputs.row_generations[:batch]
        prefix_lim = self.prefix_limits[:batch]
        q_lengths = o.inputs.query_lengths[:batch]
        can_fuse_prologue = bool(
            self.fuse_decode_prologue
            and row_slots.is_cuda
            and 0 < batch <= 64
            and row_slots.is_contiguous()
            and row_gens.is_contiguous()
            and prefix_lim.is_contiguous()
            and q_lengths.is_contiguous()
            and o.requests.generation.is_contiguous()
            and o.requests.status.is_contiguous()
        )
        block_b = max(16, triton.next_power_of_2(batch))
        if can_fuse_prologue:
            slots = torch.empty((batch,), dtype=torch.int64, device=row_slots.device)
            submitted = torch.empty((batch,), dtype=torch.bool, device=row_slots.device)
            torch.library.wrap_triton(_packed_round_prologue_kernel)[(1,)](
                row_slots,
                row_gens,
                o.inputs.live_rows,
                o.requests.generation,
                o.requests.status,
                prefix_lim,
                slots,
                submitted,
                q_lengths,
                B=batch,
                CAPACITY=o.requests.capacity,
                BLOCK_B=block_b,
                num_warps=1,
            )
        else:
            slots = row_slots.long()
            safe = slots.clamp(0, o.requests.capacity - 1)
            finished = (
                (slots >= 0)
                & (slots < o.requests.capacity)
                & (row_gens == o.requests.generation[safe])
                & (o.requests.status[safe] == 2)
            )
            submitted = (torch.arange(batch, device=slots.device) < o.inputs.live_rows) & ~finished
            q_lengths.copy_(prefix_lim)

        probabilities = torch.empty(s.probability_shape, dtype=torch.float32, device=slots.device)
        proposal = s.propose(advance_rng=False, probabilities=probabilities)
        s.commit_draft_rng(proposal=proposal)
        if self.on_tokens_ready is not None:
            self.on_tokens_ready(proposal.candidates, slots)
        confidence = proposal.confidence if self.confidence_head is None else self.confidence_head(proposal)
        depth = confidence.shape[1]
        cap, out_d = self.confidence_output.shape[1], self.confidence_output.shape[2]
        block_cap = triton.next_power_of_2(cap)
        if self.fused_gather and slots.is_cuda:
            send = torch.empty(self.send_shape, dtype=torch.uint8, device=slots.device)
            torch.library.wrap_triton(_pack_confidence_and_valid_kernel)[(1,)](
                confidence,
                proposal.active,
                slots,
                prefix_lim,
                submitted,
                send,
                confidence.stride(0),
                B=batch,
                D=depth,
                SLOT_OFFSET=self.slot_offset,
                PL_OFFSET=self.pl_offset,
                SV_OFFSET=self.sv_offset,
                SUB_OFFSET=self.sub_offset,
                BLOCK_B=triton.next_power_of_2(batch),
                num_warps=4,
            )
            received = self.gather(send.view(torch.bfloat16)).view(torch.uint8)
            masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
            source_valid = torch.empty((batch,), dtype=torch.bool, device=slots.device)
            torch.library.wrap_triton(_unpack_and_publish_confidence_kernel)[(1,)](
                received,
                submitted,
                o.frame,
                masked_conf,
                source_valid,
                self.confidence_output,
                B=batch,
                D=depth,
                CAP=cap,
                OUT_D=out_d,
                SLOT_OFFSET=self.slot_offset,
                PL_OFFSET=self.pl_offset,
                SV_OFFSET=self.sv_offset,
                SUB_OFFSET=self.sub_offset,
                ROW_BYTES=self.row_bytes,
                WORLD=self.world,
                BLOCK_CAP=block_cap,
                num_warps=4,
            )
            confidence = masked_conf
        elif self.broadcast is None:
            if slots.is_cuda and can_fuse_prologue:
                masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
                source_valid = torch.empty((batch,), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(1,)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=block_cap,
                    COMPUTE_VALID=True,
                    num_warps=4,
                )
                confidence = masked_conf
            else:
                source_valid = (
                    proposal.active
                    & torch.isfinite(confidence).all(1)
                    & (confidence >= 0).all(1)
                    & (confidence <= 1).all(1)
                )
                confidence = torch.where(submitted[:, None], confidence, 0.0)
                frame_mask = (torch.arange(2, device=slots.device) == o.frame.long().reshape(()))[:, None, None]
                new_frame = torch.zeros((cap, out_d), dtype=self.confidence_output.dtype, device=slots.device)
                new_frame[:batch, :depth].copy_(confidence)
                self.confidence_output.copy_(torch.where(frame_mask, new_frame[None, :, :], self.confidence_output))
        else:
            source_valid = (
                proposal.active
                & torch.isfinite(confidence).all(1)
                & (confidence >= 0).all(1)
                & (confidence <= 1).all(1)
            )
            self.broadcast((confidence,))
            if slots.is_cuda and can_fuse_prologue:
                masked_conf = torch.empty((batch, depth), dtype=torch.float32, device=slots.device)
                torch.library.wrap_triton(_mask_and_publish_confidence_kernel)[(1,)](
                    confidence,
                    proposal.active,
                    submitted,
                    o.frame,
                    masked_conf,
                    source_valid,
                    self.confidence_output,
                    confidence.stride(0),
                    B=batch,
                    D=depth,
                    CAP=cap,
                    OUT_D=out_d,
                    BLOCK_CAP=block_cap,
                    COMPUTE_VALID=False,
                    num_warps=4,
                )
                confidence = masked_conf
            else:
                confidence = torch.where(submitted[:, None], confidence, 0.0)
                frame_mask = (torch.arange(2, device=slots.device) == o.frame.long().reshape(()))[:, None, None]
                new_frame = torch.zeros((cap, out_d), dtype=self.confidence_output.dtype, device=slots.device)
                new_frame[:batch, :depth].copy_(confidence)
                self.confidence_output.copy_(torch.where(frame_mask, new_frame[None, :, :], self.confidence_output))

        stem_out = [slots, submitted, confidence, source_valid, proposal.before, proposal.active, proposal.candidates]
        if self.layout.has_rotary_offsets:
            stem_out.append(proposal.rotary_offsets)
        verify_out = [probabilities, proposal.drafts, proposal.valid]
        if self.layout.has_tile_masses:
            verify_out.append(proposal.tile_masses)
        if self.layout.has_norm_stats:
            verify_out.append(proposal.norm_stats)
        return tuple(stem_out) + tuple(verify_out)


class _PackedTargetStemStage:
    """Step B of ``PreparedPackedSpeculativeRound``: allocator + validation + Metadata.pack + L0."""

    def __init__(
        self,
        packed: PreparedPackedSpeculativeRound,
        *,
        prop_layout: _ProposalCarryLayout,
        carry_layout: _CarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        l0_out_mode: str,
        s1_prod_to_cons: dict[int, int],
        proj_prod_to_cons: dict[int, int],
        consumer_engram: dict[int, object],
        verify_r2_comp_layers: tuple[int, ...],
        has_selection: bool,
        has_candidates: bool,
        candidate_width: int,
        has_aux: bool,
    ):
        self.packed = packed
        self.prop_layout = prop_layout
        self.carry_layout = carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.l0_out_mode = l0_out_mode
        self.s1_prod_to_cons = s1_prod_to_cons
        self.proj_prod_to_cons = proj_prod_to_cons
        self.consumer_engram = consumer_engram
        self.verify_r2_comp_layers = verify_r2_comp_layers
        self.has_selection = has_selection
        self.has_candidates = has_candidates
        self.candidate_width = candidate_width
        self.has_aux = has_aux

    def __call__(self, *args):
        p = self.packed
        s, t = p.source, p.target
        o, batch, w = s.owner, s.batch, t.width
        slots = args[0]
        submitted = args[1]
        confidence = args[2]
        source_valid = args[3]
        before = args[4]
        active = args[5]
        candidates = args[6]
        rotary_offsets = args[7] if self.prop_layout.has_rotary_offsets else None

        row_slots = o.inputs.row_slot_ids[:batch]
        row_gens = o.inputs.row_generations[:batch]
        prefix_lim = p.prefix_limits[:batch]
        q_lengths = o.inputs.query_lengths[:batch]
        can_fuse_prologue = bool(
            p.fuse_decode_prologue
            and row_slots.is_cuda
            and 0 < batch <= 64
            and row_slots.is_contiguous()
            and row_gens.is_contiguous()
            and prefix_lim.is_contiguous()
            and q_lengths.is_contiguous()
            and o.requests.generation.is_contiguous()
            and o.requests.status.is_contiguous()
        )
        block_b = max(16, triton.next_power_of_2(batch))
        cap = p.confidence_output.shape[1]
        block_cap = triton.next_power_of_2(cap)

        admitted = p.allocator(confidence, slots, submitted, source_valid, prefix_lim, q_lengths)
        prepublished_raw_history = None
        if not p.fused_gather and p.validation is not None:
            stub_proposal = DraftProposalState(
                before, active, candidates, candidates[:, 1:], active[:, None], before, None
            )
            prepublished_raw_history = p._maybe_publish_early_engram(stub_proposal, admitted, row_slots, q_lengths)
            if can_fuse_prologue and p.validation_shape == (2, cap) and admitted.is_contiguous():
                validation = torch.empty(p.validation_shape, dtype=torch.bfloat16, device=slots.device)
                torch.library.wrap_triton(_build_validation_buf_kernel)[(1,)](
                    admitted, validation, B=batch, CAP=cap, BLOCK_CAP=max(16, block_cap), num_warps=1
                )
            else:
                validation = torch.zeros(p.validation_shape, dtype=torch.bfloat16, device=slots.device)
                validation[0, :batch].copy_(admitted)
            agreement = p.validation(validation)
            agr_row = agreement[0, :batch]
            if can_fuse_prologue and agr_row.is_contiguous():
                new_admitted = torch.empty((batch,), dtype=torch.bool, device=slots.device)
                torch.library.wrap_triton(_apply_validation_agreement_kernel)[(1,)](
                    admitted, submitted, agr_row, q_lengths, new_admitted,
                    B=batch, WORLD=p.world, BLOCK_B=block_b, num_warps=1,
                )
                admitted = new_admitted
            else:
                admitted = admitted & (~submitted | (agr_row == p.world)).all()
                q_lengths.copy_(torch.where(admitted, q_lengths, 0))

        pad = t.width - s.width
        if pad > 0:
            candidates_out = F.pad(candidates, (0, pad))
            eff_active = active & admitted
        else:
            candidates_out = candidates.clone()
            eff_active = active if can_fuse_prologue else (active & admitted)

        if (
            getattr(t, "fuse_decode_prologue", False)
            and row_slots.is_cuda
            and 0 < batch <= 64
            and row_slots.is_contiguous()
            and eff_active.is_contiguous()
            and q_lengths.is_contiguous()
            and admitted.is_contiguous()
        ):
            safe = torch.empty((batch,), dtype=torch.int64, device=row_slots.device)
            limits = torch.empty((batch,), dtype=q_lengths.dtype, device=row_slots.device)
            states = torch.empty((batch,), dtype=o.inputs.request_state_rows.dtype, device=row_slots.device)
            torch.library.wrap_triton(_verify_prologue_kernel)[(1,)](
                row_slots,
                eff_active,
                admitted,
                q_lengths,
                o.inputs.request_state_rows,
                safe,
                limits,
                states,
                o.inputs.request_state_rows.stride(0),
                B=batch,
                CAPACITY=o.requests.capacity,
                BLOCK_B=block_b,
                HAS_PROPOSAL_VALID=True,
                num_warps=1,
            )
        else:
            safe = row_slots.long().clamp(0, o.requests.capacity - 1)
            limits = torch.where(eff_active & admitted, q_lengths, 0)
            states = o.inputs.request_state_rows[safe, 0]

        metadata = Metadata.pack(
            before,
            limits,
            states,
            o.inputs.page_tables,
            candidates_out,
            o.inputs.live_rows,
            token_capacity=t.target_token_capacity,
            sample_count=batch * w,
            max_query_tokens=w,
            rotary_offset=rotary_offsets,
            steering_scales=getattr(o.inputs, "steering_scales", None),
            page_row_indices=safe,
        )

        (
            metadata,
            indices,
            image_mask,
            raw_history,
            staging,
            mma_pads,
            carry_a,
            carry_b,
            sel_tensors,
            comp_rec_tensors,
            aux_tensors,
            eng_s1_by_cons,
            eng_proj_by_cons,
        ) = _run_decoder_prologue_and_l0(
            t.decoder,
            metadata,
            prepublished_raw_history=prepublished_raw_history,
            carry_layout=self.carry_layout,
            l0_out_mode=self.l0_out_mode,
            s1_prod_to_cons=self.s1_prod_to_cons,
            proj_prod_to_cons=self.proj_prod_to_cons,
            consumer_engram=self.consumer_engram,
            verify_r2_comp_layers=self.verify_r2_comp_layers,
            has_selection=self.has_selection,
            has_candidates=self.has_candidates,
            candidate_width=self.candidate_width,
            has_aux=self.has_aux,
        )

        out: list[torch.Tensor] = [admitted, candidates_out]
        out.extend(carry_a)
        out.extend(carry_b)
        out.extend(_pack_metadata(metadata, self.meta_layout))
        out.extend(_pack_geometry(indices, image_mask, self.geom_layout))
        if raw_history is not None:
            out.append(raw_history)
        out.extend(sel_tensors)
        if staging is not None:
            out.append(staging)
        if mma_pads is not None:
            out.extend(mma_pads)
        out.extend(aux_tensors)
        out.extend(comp_rec_tensors)
        for cons in sorted(eng_s1_by_cons):
            out.append(eng_s1_by_cons[cons])
        for cons in sorted(eng_proj_by_cons):
            out.append(eng_proj_by_cons[cons])
        return tuple(out)


class _ParallelDraftStemStage:
    """Stem stage for ``speculative{b}x1`` (``PreparedParallelDraftRound``): propose + Metadata.pack + L0."""

    def __init__(
        self,
        round_: PreparedParallelDraftRound,
        *,
        prop_layout: _ProposalCarryLayout,
        carry_layout: _CarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        l0_out_mode: str,
        s1_prod_to_cons: dict[int, int],
        proj_prod_to_cons: dict[int, int],
        consumer_engram: dict[int, object],
        verify_r2_comp_layers: tuple[int, ...],
        has_selection: bool,
        has_candidates: bool,
        candidate_width: int,
        has_aux: bool,
    ):
        self.round_ = round_
        self.prop_layout = prop_layout
        self.carry_layout = carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.l0_out_mode = l0_out_mode
        self.s1_prod_to_cons = s1_prod_to_cons
        self.proj_prod_to_cons = proj_prod_to_cons
        self.consumer_engram = consumer_engram
        self.verify_r2_comp_layers = verify_r2_comp_layers
        self.has_selection = has_selection
        self.has_candidates = has_candidates
        self.candidate_width = candidate_width
        self.has_aux = has_aux

    def __call__(self):
        r = self.round_
        o, b, w = r.owner, r.batch, r.width
        dev = o.requests.histogram.device
        probabilities = torch.empty(r.probability_shape, dtype=torch.float32, device=dev)
        proposal = r.propose(probabilities=probabilities)
        row_slots = o.inputs.row_slot_ids[:b]
        query_limits = o.inputs.query_lengths[:b]
        if (
            getattr(r, "fuse_decode_prologue", False)
            and row_slots.is_cuda
            and 0 < b <= 64
            and row_slots.is_contiguous()
            and proposal.active.is_contiguous()
            and query_limits.is_contiguous()
        ):
            safe = torch.empty((b,), dtype=torch.int64, device=dev)
            limits = torch.empty((b,), dtype=query_limits.dtype, device=dev)
            states = torch.empty((b,), dtype=o.inputs.request_state_rows.dtype, device=dev)
            torch.library.wrap_triton(_verify_prologue_kernel)[(1,)](
                row_slots,
                proposal.active,
                proposal.active,
                query_limits,
                o.inputs.request_state_rows,
                safe,
                limits,
                states,
                o.inputs.request_state_rows.stride(0),
                B=b,
                CAPACITY=o.requests.capacity,
                BLOCK_B=max(16, triton.next_power_of_2(b)),
                HAS_PROPOSAL_VALID=False,
                num_warps=1,
            )
        else:
            safe = row_slots.long().clamp(0, o.requests.capacity - 1)
            limits = torch.where(proposal.active, query_limits, 0)
            states = o.inputs.request_state_rows[safe, 0]

        metadata = Metadata.pack(
            proposal.before,
            limits,
            states,
            o.inputs.page_tables,
            proposal.candidates,
            o.inputs.live_rows,
            token_capacity=r.target_token_capacity,
            sample_count=b * w,
            max_query_tokens=w,
            rotary_offset=proposal.rotary_offsets,
            steering_scales=getattr(o.inputs, "steering_scales", None),
            page_row_indices=safe,
        )

        (
            metadata,
            indices,
            image_mask,
            raw_history,
            staging,
            mma_pads,
            carry_a,
            carry_b,
            sel_tensors,
            comp_rec_tensors,
            aux_tensors,
            eng_s1_by_cons,
            eng_proj_by_cons,
        ) = _run_decoder_prologue_and_l0(
            r.decoder,
            metadata,
            carry_layout=self.carry_layout,
            l0_out_mode=self.l0_out_mode,
            s1_prod_to_cons=self.s1_prod_to_cons,
            proj_prod_to_cons=self.proj_prod_to_cons,
            consumer_engram=self.consumer_engram,
            verify_r2_comp_layers=self.verify_r2_comp_layers,
            has_selection=self.has_selection,
            has_candidates=self.has_candidates,
            candidate_width=self.candidate_width,
            has_aux=self.has_aux,
        )

        verify_out = [probabilities, proposal.drafts, proposal.valid]
        if self.prop_layout.has_tile_masses:
            verify_out.append(proposal.tile_masses)
        if self.prop_layout.has_norm_stats:
            verify_out.append(proposal.norm_stats)
        out: list[torch.Tensor] = [proposal.candidates, *verify_out]
        out.extend(carry_a)
        out.extend(carry_b)
        out.extend(_pack_metadata(metadata, self.meta_layout))
        out.extend(_pack_geometry(indices, image_mask, self.geom_layout))
        if raw_history is not None:
            out.append(raw_history)
        out.extend(sel_tensors)
        if staging is not None:
            out.append(staging)
        if mma_pads is not None:
            out.extend(mma_pads)
        out.extend(aux_tensors)
        out.extend(comp_rec_tensors)
        for cons in sorted(eng_s1_by_cons):
            out.append(eng_s1_by_cons[cons])
        for cons in sorted(eng_proj_by_cons):
            out.append(eng_proj_by_cons[cons])
        return tuple(out)


class _VerifyTailStage:
    """Tail stage for ``PreparedParallelDraftRound`` and ``PreparedPackedSpeculativeRound`` (L39 + verify + commit)."""

    def __init__(
        self,
        target: PreparedParallelDraftRound,
        *,
        prop_layout: _ProposalCarryLayout,
        carry_layout: _CarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        in_mode: str,
        has_admitted: bool,
        pad_width: int,
        has_raw_history: bool,
        has_selection: bool,
        has_candidates: bool,
        has_staging: bool,
        has_mma_pads_slot: bool,
        mma_pads_const,
        mma_pads_count: int,
        has_aux: bool,
        l39_is_aux: bool,
        l39_is_deferred_aux: bool,
        verify_r2_comp_layers: tuple[int, ...],
    ):
        self.target = target
        self.prop_layout = prop_layout
        self.carry_layout = carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.in_mode = in_mode
        self.has_admitted = bool(has_admitted)
        self.pad_width = int(pad_width)
        self.has_raw_history = bool(has_raw_history)
        self.has_selection = bool(has_selection)
        self.has_candidates = bool(has_candidates)
        self.has_staging = bool(has_staging)
        self.has_mma_pads_slot = bool(has_mma_pads_slot)
        self.mma_pads_const = mma_pads_const
        self.mma_pads_count = int(mma_pads_count)
        self.has_aux = bool(has_aux)
        self.l39_is_aux = bool(l39_is_aux)
        self.l39_is_deferred_aux = bool(l39_is_deferred_aux)
        self.verify_r2_comp_layers = verify_r2_comp_layers
        self._logprob_runtime_disjoint = bool(
            getattr(target, "_logprob_runtime_disjoint", True)
            if hasattr(target, "_logprob_runtime_disjoint")
            else (
                target.context is None
                or getattr(target.context, "gather", None) is None
                or target.owner.logprob_runtime is not getattr(target.context, "runtime", None)
            )
        )

    def __call__(self, *args):
        t = self.target
        decoder = t.decoder
        o, b, w = t.owner, t.batch, t.width
        pos = 0
        proposal_valid = None
        if self.has_admitted:
            proposal_valid = args[pos]
            pos += 1
        candidates = args[pos]
        pos += 1
        probabilities = args[pos]
        drafts = args[pos + 1]
        valid = args[pos + 2]
        pos += 3
        tile_masses = None
        if self.prop_layout.has_tile_masses:
            tile_masses = args[pos]
            pos += 1
        norm_stats = None
        if self.prop_layout.has_norm_stats:
            norm_stats = args[pos]
            pos += 1

        if self.pad_width > 0:
            drafts = F.pad(drafts, (0, self.pad_width))
            valid = F.pad(valid, (0, self.pad_width))
            probabilities = F.pad(probabilities, (0, 0, 0, self.pad_width))
            if tile_masses is not None:
                tile_masses = F.pad(tile_masses, (0, 0, 0, self.pad_width))
            if norm_stats is not None:
                norm_stats = F.pad(norm_stats, (0, 0, 0, self.pad_width))

        cl = self.carry_layout
        src_bundle = args[pos : pos + cl.tensor_count]
        pos += cl.tensor_count
        incoming, pre_mix = _unpack_incoming_from_carry(src_bundle, cl, self.in_mode)
        metadata, pos = _unpack_metadata(args, pos, self.meta_layout)
        indices, image_mask, pos = _unpack_geometry(args, pos, self.geom_layout)

        raw_history = None
        if self.has_raw_history:
            raw_history = args[pos]
            pos += 1

        if self.has_selection:
            sel = args[pos]
            pos += 1
            if self.has_candidates:
                cands = args[pos]
                cand_counts = args[pos + 1]
                pos += 2
                selection = (sel, cands, cand_counts)
            else:
                selection = (sel, None, None)
        else:
            selection = (None, None, None)

        staging = None
        if self.has_staging:
            staging = args[pos]
            pos += 1

        if self.has_mma_pads_slot:
            mma_pads = args[pos : pos + self.mma_pads_count]
            pos += self.mma_pads_count
        else:
            mma_pads = self.mma_pads_const

        aux_buf = None
        if self.has_aux:
            aux_buf = args[pos]
            pos += 1

        comp_rec = None
        if self.verify_r2_comp_layers:
            comp_rec = (args[pos], args[pos + 1])
            pos += 2

        last_idx = len(decoder.layers) - 1
        last_layer = decoder.layers[last_idx]
        if self.l39_is_aux and not self.l39_is_deferred_aux and aux_buf is not None:
            col = decoder.aux_layers.index(last_idx)
            fb = incoming[0] if decoder.fused_feedback else _mean_four_streams_bf16(incoming[0])
            aux_buf[col].copy_(fb)

        residual_handoff = [] if (self.l39_is_aux and self.l39_is_deferred_aux) else None
        l_kw: dict[str, object] = {}
        if residual_handoff is not None:
            l_kw["residual_handoff"] = residual_handoff
        if mma_pads is not None:
            l_kw["mma_pads"] = mma_pads

        incoming, pre_mix, _, _ = last_layer(
            incoming,
            pre_mix,
            metadata,
            indices,
            selection,
            boundary=None,
            window_cache=None if staging is None else staging[last_idx],
            image_mask=image_mask,
            token_scale=metadata.steering_scale,
            **l_kw,
        )
        if self.l39_is_aux and self.l39_is_deferred_aux and aux_buf is not None:
            col = decoder.aux_layers.index(last_idx)
            aux_res = residual_handoff[0]
            fb = aux_res if decoder.fused_feedback else _mean_four_streams_bf16(aux_res)
            aux_buf[col].copy_(fb)

        hidden, logits, auxiliary, records = _assemble_decoder_tail_outputs(
            decoder,
            metadata,
            metadata,
            indices,
            incoming,
            pre_mix,
            aux_buf,
            staging,
            comp_rec,
            self.verify_r2_comp_layers,
            raw_history,
        )

        target_op, _, verify_op, commit_op = t.operations
        row_slots = o.inputs.row_slot_ids[:b]
        query_limits = o.inputs.query_lengths[:b]
        start_fn = None if t.context is None else getattr(t.context, "start", None)
        early = None if start_fn is None else start_fn(auxiliary)
        pending_context = None
        pending_context_main = None
        if early is None and t.context is not None:
            if getattr(t, "overlap_context", False):
                pending_context = t.context.start_prepare(auxiliary, metadata)
            elif getattr(t, "overlap_context_main", False):
                pending_context_main = t.context.start_prepare_main(auxiliary)
        raw_lse = None
        use_compact = bool(getattr(t, "use_compact_target_logits", False))
        if t.vocabulary_parallel:
            deferred_norm = bool(getattr(t, "deferred_vocab_norm", False))
            target_tile_masses = (
                None if deferred_norm else torch.empty(t.target_mass_shape, dtype=torch.float32, device=logits.device)
            )
            target_norm_stats = (
                torch.empty(t.target_norm_stats_shape, dtype=torch.float32, device=logits.device)
                if deferred_norm
                else None
            )
            if getattr(target_op, "has_raw_lse", False):
                raw_lse = logits.new_empty((b, w), dtype=torch.float32)
            target_kwargs = {"raw_lse": raw_lse} if raw_lse is not None else {}
            if target_norm_stats is not None:
                target_kwargs["norm_stats"] = target_norm_stats
            if use_compact:
                target_probabilities, target_valid, _ = target_op.run(
                    logits,
                    drafts,
                    tile_masses=target_tile_masses,
                    token_limits=query_limits,
                    sample_indices=metadata.sample_indices,
                    sample_limits=metadata.lengths,
                    **target_kwargs,
                )
            else:
                target_probabilities, target_valid, _ = target_op.run(
                    logits.view(b, w, -1),
                    drafts,
                    tile_masses=target_tile_masses,
                    token_limits=query_limits,
                    **target_kwargs,
                )
            if getattr(t, "point_mass_proposal", False):
                draft_masses = None
                draft_stats = None
            elif deferred_norm:
                draft_masses = None
                draft_stats = (
                    torch.empty(t.draft_norm_stats_shape, dtype=torch.float32, device=logits.device)
                    if norm_stats is None
                    else norm_stats
                )
            elif tile_masses is None:
                draft_masses = torch.empty(t.draft_mass_shape, dtype=torch.float32, device=logits.device)
                draft_stats = None
            else:
                draft_masses = tile_masses
                draft_stats = None
            verify_norm_kw = (
                dict(draft_norm_stats=draft_stats, target_norm_stats=target_norm_stats)
                if deferred_norm
                else {}
            )
            if use_compact:
                acceptance = verify_op.run(
                    probabilities,
                    drafts,
                    target_probabilities,
                    valid,
                    target_valid,
                    token_limits=query_limits,
                    draft_tile_masses=draft_masses,
                    target_tile_masses=target_tile_masses,
                    sample_indices=metadata.sample_indices,
                    sample_limits=metadata.lengths,
                    **verify_norm_kw,
                )
            else:
                acceptance = verify_op.run(
                    probabilities,
                    drafts,
                    target_probabilities,
                    valid,
                    target_valid,
                    token_limits=query_limits,
                    draft_tile_masses=draft_masses,
                    target_tile_masses=target_tile_masses,
                    **verify_norm_kw,
                )
        else:
            target_scratch = {
                name: torch.empty(shape, dtype=dtype, device=logits.device)
                for name, (shape, dtype) in target_op.layout.items()
            }
            verify_scratch = {
                name: torch.empty(shape, dtype=dtype, device=logits.device)
                for name, (shape, dtype) in verify_op.layout.items()
            }
            target_op.run(target_scratch, logits.view(b, w, -1), candidates=drafts)
            acceptance = verify_op.run(
                verify_scratch,
                probabilities,
                target_scratch["probabilities"],
                target_scratch["valid"],
                disjoint=True,
                drafts=drafts,
                draft_valid=valid,
            )

        logprobs_obj = getattr(commit_op, "logprobs", None)
        can_overlap_logprobs = bool(
            logprobs_obj is not None
            and hasattr(logprobs_obj, "can_overlap")
            and logprobs_obj.can_overlap()
            and self._logprob_runtime_disjoint
            and logits.is_cuda
            and 0 < b <= 64
            and acceptance.valid.is_contiguous()
            and (proposal_valid is None or proposal_valid.is_contiguous())
            and row_slots.is_contiguous()
            and o.inputs.live_rows.is_contiguous()
            and o.completion is not None
            and o.completion.requested is not None
            and o.completion.requested.is_contiguous()
        )
        if can_overlap_logprobs:
            precomputed_gate = torch.empty((1,), dtype=torch.int32, device=logits.device)
            torch.library.wrap_triton(_verify_valid_and_logprobs_gate_kernel)[(1,)](
                acceptance.valid,
                acceptance.valid if proposal_valid is None else proposal_valid,
                o.completion.requested,
                row_slots,
                o.inputs.live_rows,
                precomputed_gate,
                BATCH=b,
                SLOTS=o.completion.records.shape[1],
                PAD=max(16, triton.next_power_of_2(b)),
                HAS_PROPOSAL_VALID=proposal_valid is not None,
                num_warps=1,
            )
            logprobs_obj.arm_overlap(precomputed_gate)
        elif proposal_valid is not None:
            acceptance.valid.logical_and_(proposal_valid)
        commit_kwargs = {"raw_lse": raw_lse} if raw_lse is not None else {}
        try:
            if use_compact:
                committed = commit_op(
                    logits,
                    acceptance=acceptance,
                    inputs=candidates,
                    sample_indices=metadata.sample_indices,
                    **commit_kwargs,
                )
            else:
                committed = commit_op(
                    logits.view(b, w, -1), acceptance=acceptance, inputs=candidates, **commit_kwargs
                )
            counts = committed.emitted_count
            pending_context_tail = None
            if (
                t.context is not None
                and pending_context_main is not None
                and getattr(t.context, "can_overlap_tail", lambda: False)()
            ):
                tail_deps = (
                    ()
                    if (can_overlap_logprobs or o.completion is None or o.completion.logprobs is None)
                    else (o.completion.logprobs,)
                )
                pending_context_tail = t.context.start_context_tail(
                    pending_context_main, counts, dependencies=tail_deps
                )
            fused_hidden_commit = w > 1 and getattr(decoder, "commits_hidden", False)
            if fused_hidden_commit:
                decoder.commit(counts, records, metadata, hidden=hidden, last_hidden=o.pool.last_hidden, width=w)
            else:
                if w > 1:
                    decoder.commit(counts, records, metadata)
                rows = torch.arange(b, device=hidden.device)
                if getattr(decoder, "compact_head", False):
                    idx_h = (metadata.query_start_loc[:-1] + (counts - 1).clamp_min(0)).long().clamp(0, hidden.shape[0] - 1)
                    selected_hidden = hidden[idx_h]
                elif use_compact:
                    last_indices = metadata.sample_indices.view(b, w)[rows, (counts - 1).long().clamp_min(0)]
                    selected_hidden = hidden[last_indices]
                else:
                    selected_hidden = hidden.view(b, w, o.weights.config.text["hidden_size"])[
                        rows, (counts - 1).long().clamp_min(0)
                    ]
                save_hidden(selected_hidden, o.pool.last_hidden, metadata.state_rows, counts > 0)
            if t.context is not None:
                context_angles = records[3] if isinstance(records, tuple) and len(records) >= 4 else None
                if pending_context_tail is not None:
                    t.context.finish_context_tail(
                        pending_context_tail,
                        counts,
                        metadata,
                        dependencies=(o.pool.last_hidden,),
                        **({} if context_angles is None else {"angles": context_angles}),
                    )
                elif pending_context_main is not None:
                    deps = (
                        (o.pool.last_hidden,)
                        if (can_overlap_logprobs or o.completion is None or o.completion.logprobs is None)
                        else (o.completion.logprobs, o.pool.last_hidden)
                    )
                    t.context.commit_prepared_main(
                        pending_context_main,
                        counts,
                        metadata,
                        dependencies=deps,
                        **({} if context_angles is None else {"angles": context_angles}),
                    )
                elif pending_context is not None:
                    t.context.commit_prepared(pending_context, counts, metadata)
                else:
                    extra = {}
                    if early is not None:
                        extra["pending"] = early
                    if context_angles is not None:
                        extra["angles"] = context_angles
                    t.context(auxiliary, counts, metadata, **extra)
        finally:
            if can_overlap_logprobs:
                logprobs_obj.join_overlap(o.pool.last_hidden)


def _snapshot_proposal_layout(source: PreparedParallelDraftRound) -> _ProposalCarryLayout:
    dev = source.owner.requests.histogram.device
    has_rotary = hasattr(source.owner.pool, "rotary_offset") or (
        hasattr(source.owner.pool, "layout")
        and getattr(source.owner.pool.layout, "has_region", lambda _k: False)("rotary_offset")
    )
    vp = bool(getattr(source, "vocabulary_parallel", False))
    deferred_norm = bool(getattr(source, "deferred_vocab_norm", False))
    has_draft = getattr(source, "draft", None) is not None
    has_tile_masses = bool(
        vp and has_draft and not deferred_norm and getattr(source, "draft_mass_shape", None) is not None
    )
    has_norm_stats = bool(
        vp and has_draft and deferred_norm and getattr(source, "draft_norm_stats_shape", None) is not None
    )
    return _ProposalCarryLayout(
        batch=int(source.batch),
        drafts=int(source.width - 1),
        width=int(source.width),
        prob_shape=tuple(source.probability_shape),
        has_rotary_offsets=bool(has_rotary),
        has_tile_masses=has_tile_masses,
        tile_masses_shape=tuple(source.draft_mass_shape) if has_tile_masses else (),
        has_norm_stats=has_norm_stats,
        norm_stats_shape=tuple(source.draft_norm_stats_shape) if has_norm_stats else (),
        device=dev,
    )


def _raw_history_spec(decoder, batch: int, device: torch.device) -> StageTensorSpec | None:
    tr = getattr(decoder, "table_requests", None)
    if tr is None:
        return None
    width = int(getattr(tr, "history_width", 0) or getattr(tr, "order", 0) or 3)
    return StageTensorSpec((batch, width), torch.int64, device)


def _build_verify_or_packed_stages(
    *,
    packed: PreparedPackedSpeculativeRound | None,
    target: PreparedParallelDraftRound,
    prop_layout: _ProposalCarryLayout,
    meta_layout: _MetadataLayout,
    geom_layout: _GeometryLayout,
    base_exclude: tuple[str, ...],
    variant: str,
) -> tuple[CompiledStage, ...] | None:
    decoder = target.decoder
    if (
        len(decoder.layers) < 3
        or getattr(target, "sparse_verification", False)
        or getattr(decoder, "_offload_runtime", None) is not None
        or getattr(decoder, "dfly2_indices", False)
        or (packed is not None and getattr(packed, "_can_defer_early_prefetch", False))
    ):
        return None
    dev = meta_layout.device
    tokens = meta_layout.tokens
    carry_layout = _infer_standard_carry_layout(
        decoder.layers, tokens=tokens, device=dev, hidden=_decoder_hidden(decoder)
    )
    l0_out_mode = _layer_out_mode(decoder.layers[0])
    s1_prod_to_cons, s2_prod_to_cons, proj_prod_to_cons, consumer_engram = _engram_side_maps(decoder)
    verify_r2_comp_layers = tuple(
        i
        for i, layer in enumerate(decoder.layers)
        if (
            getattr(layer.attention, "mode", None) == "verify"
            and getattr(layer.attention, "global_kv", None) is not None
            and getattr(layer.attention.global_kv.compressor, "ratio", 0) == 2
        )
    )
    has_selection = _decoder_uses_selection(decoder.layers)
    has_candidates = _decoder_uses_candidates(decoder.layers)
    candidate_width = _candidate_width_for_decoder(decoder) if has_candidates else 0
    has_aux = bool(decoder.aux_layers)
    raw_hist_spec = _raw_history_spec(decoder, meta_layout.rows, dev)

    mma_pad_specs = (
        tuple(StageTensorSpec(tuple(shape), dtype, dev) for shape, dtype in decoder.mma_pad_layouts)
        if decoder._mma_pads is None and decoder.mma_pad_layouts
        else ()
    )

    stages: list[CompiledStage] = []
    if packed is not None:
        source = packed.source
        draft = getattr(source, "draft", None)
        draft_uses_cute = bool(
            draft is not None
            and (
                any(getattr(layer, "cute_megakernel", None) is not None for layer in getattr(draft, "layers", ()))
                or getattr(draft, "cute_megakernel", None) is not None
            )
        )
        prop_exclude = tuple(
            sorted(
                set(base_exclude)
                | {"steering", "tiered_moe_offload", "tiered_moe_weights"}
                | (set() if draft_uses_cute else {"cute_megakernel"})
            )
        )
        prop_sig = (
            prop_layout.batch,
            prop_layout.drafts,
            prop_layout.width,
            prop_layout.prob_shape,
            prop_layout.has_rotary_offsets,
            prop_layout.has_tile_masses,
            prop_layout.has_norm_stats,
            bool(packed.fused_gather),
            packed.confidence_head is not None,
            packed.broadcast is not None,
            bool(packed.fuse_decode_prologue),
        )
        stages.append(
            CompiledStage(
                key=f"ds41_proposal_b{prop_layout.batch}_d{prop_layout.drafts}_{_short_sig_tag(prop_sig)}",
                forward=_PackedProposalStage(packed, prop_layout),
                example_args=None,
                variant=variant,
                namespace_exclude=prop_exclude,
                writes=(("prop_stem", prop_layout.stem_count), ("prop_verify", prop_layout.verify_count)),
            )
        )

    stem_writes: list[tuple[str, int]] = []
    if packed is not None:
        stem_writes.append(("verify_head", 2))
    else:
        stem_writes.append(("verify_head", 1))
        stem_writes.append(("prop_verify", prop_layout.verify_count))
    stem_writes.append(("carry_a", carry_layout.tensor_count))
    stem_writes.append(("carry_b", carry_layout.tensor_count))
    stem_writes.append(("meta", meta_layout.tensor_count))
    stem_writes.append(("geom", geom_layout.tensor_count))
    if raw_hist_spec is not None:
        stem_writes.append(("raw_hist", 1))
    if has_selection:
        stem_writes.append(("sel", 3 if has_candidates else 1))
    if decoder.staging_shape is not None:
        stem_writes.append(("staging", 1))
    if mma_pad_specs:
        stem_writes.append(("mma_pads", len(mma_pad_specs)))
    if has_aux:
        stem_writes.append(("aux", 1))
    if verify_r2_comp_layers:
        stem_writes.append(("comp_rec", 2))
    for cons in sorted(s1_prod_to_cons.values()):
        stem_writes.append((f"eng_s1_{cons}", 1))
    for cons in sorted(proj_prod_to_cons.values()):
        stem_writes.append((f"eng_p_{cons}", 1))

    stem_ns_exclude = _stage_namespace_exclude((decoder.layers[0],), base_exclude=base_exclude)
    if packed is not None:
        stem_sig = (
            "packed_stem",
            target.batch,
            target.width,
            tokens,
            packed.source.width,
            bool(packed.fused_gather),
            packed.validation is not None,
            bool(packed.early_engram_publish),
            l0_out_mode,
            carry_layout.tensor_count,
            raw_hist_spec is not None,
            has_selection,
            has_candidates,
            candidate_width,
            has_aux,
            decoder.staging_shape is not None,
            meta_layout.has_steering_scale,
            meta_layout.has_rotary_positions,
            geom_layout.has_image_mask,
            len(mma_pad_specs),
            bool(getattr(decoder, "defer_l15_engram_publish", False)),
            bool(getattr(decoder, "hoist_decode_l1_engram", False)),
            getattr(decoder, "_host_rows_task", None) is not None,
            bool(getattr(decoder, "concatenated_feedback", False)),
            bool(getattr(decoder, "fused_feedback", False)),
            len(verify_r2_comp_layers),
            _layer_structural_signature(decoder.layers[0], in_mode="single", out_mode=l0_out_mode),
        )
        stages.append(
            CompiledStage(
                key=f"ds41_packed_stem_b{target.batch}_w{target.width}_p{tokens}_{_short_sig_tag(stem_sig)}",
                forward=_PackedTargetStemStage(
                    packed,
                    prop_layout=prop_layout,
                    carry_layout=carry_layout,
                    meta_layout=meta_layout,
                    geom_layout=geom_layout,
                    l0_out_mode=l0_out_mode,
                    s1_prod_to_cons=s1_prod_to_cons,
                    proj_prod_to_cons=proj_prod_to_cons,
                    consumer_engram=consumer_engram,
                    verify_r2_comp_layers=verify_r2_comp_layers,
                    has_selection=has_selection,
                    has_candidates=has_candidates,
                    candidate_width=candidate_width,
                    has_aux=has_aux,
                ),
                example_args=prop_layout.stem_specs(),
                variant=variant,
                namespace_exclude=stem_ns_exclude,
                reads=("prop_stem",),
                writes=tuple(stem_writes),
                drop_slots=("prop_stem",),
            )
        )
    else:
        stem_sig = (
            "spec_stem",
            target.batch,
            target.width,
            tokens,
            l0_out_mode,
            carry_layout.tensor_count,
            raw_hist_spec is not None,
            has_selection,
            has_candidates,
            candidate_width,
            has_aux,
            decoder.staging_shape is not None,
            meta_layout.has_steering_scale,
            meta_layout.has_rotary_positions,
            geom_layout.has_image_mask,
            len(mma_pad_specs),
            bool(getattr(decoder, "defer_l15_engram_publish", False)),
            bool(getattr(decoder, "hoist_decode_l1_engram", False)),
            getattr(decoder, "_host_rows_task", None) is not None,
            bool(getattr(decoder, "concatenated_feedback", False)),
            bool(getattr(decoder, "fused_feedback", False)),
            len(verify_r2_comp_layers),
            _layer_structural_signature(decoder.layers[0], in_mode="single", out_mode=l0_out_mode),
        )
        stages.append(
            CompiledStage(
                key=f"ds41_spec_stem_b{target.batch}_w{target.width}_p{tokens}_{_short_sig_tag(stem_sig)}",
                forward=_ParallelDraftStemStage(
                    target,
                    prop_layout=prop_layout,
                    carry_layout=carry_layout,
                    meta_layout=meta_layout,
                    geom_layout=geom_layout,
                    l0_out_mode=l0_out_mode,
                    s1_prod_to_cons=s1_prod_to_cons,
                    proj_prod_to_cons=proj_prod_to_cons,
                    consumer_engram=consumer_engram,
                    verify_r2_comp_layers=verify_r2_comp_layers,
                    has_selection=has_selection,
                    has_candidates=has_candidates,
                    candidate_width=candidate_width,
                    has_aux=has_aux,
                ),
                example_args=None,
                variant=variant,
                namespace_exclude=stem_ns_exclude,
                writes=tuple(stem_writes),
            )
        )

    body_key_prefix = f"ds41_tgt_{decoder.mode}_b{target.batch}_w{target.width}_p{tokens}"
    body_stages, parity, last_in_mode = _build_standard_body_stages(
        decoder,
        layer_indices=range(1, len(decoder.layers) - 1),
        key_prefix=body_key_prefix,
        carry_layout=carry_layout,
        meta_layout=meta_layout,
        geom_layout=geom_layout,
        carry_slot_names=("carry_a", "carry_b"),
        meta_slot="meta",
        geom_slot="geom",
        sel_slot="sel" if has_selection else None,
        has_candidates=has_candidates,
        candidate_width=candidate_width,
        staging_slot="staging" if decoder.staging_shape is not None else None,
        mma_pad_specs=mma_pad_specs,
        mma_pad_slot="mma_pads" if mma_pad_specs else None,
        aux_slot="aux" if has_aux else None,
        suffix_live_slot=None,
        comp_rec_slot="comp_rec" if verify_r2_comp_layers else None,
        verify_r2_comp_layers=verify_r2_comp_layers,
        s1_prod_to_cons=s1_prod_to_cons,
        s2_prod_to_cons=s2_prod_to_cons,
        proj_prod_to_cons=proj_prod_to_cons,
        consumer_engram=consumer_engram,
        first_has_boundary_slot=None,
        boundary_specs=(),
        variant=variant,
        base_exclude=base_exclude,
        initial_parity=0,
    )
    stages.extend(body_stages)

    last_idx = len(decoder.layers) - 1
    l39_is_aux = last_idx in decoder.aux_layers
    l39_is_deferred_aux = bool(l39_is_aux and last_in_mode != "single")
    tail_src_slot = ("carry_a", "carry_b")[parity]
    tail_reads: list[str] = ["verify_head", "prop_verify", tail_src_slot, "meta", "geom"]
    tail_specs: list[StageTensorSpec] = []
    if packed is not None:
        tail_specs.append(StageTensorSpec((target.batch,), torch.bool, dev))
    tail_specs.append(StageTensorSpec((target.batch, target.width), torch.int64, dev))
    tail_specs.extend(prop_layout.verify_specs())
    tail_specs.extend(carry_layout.specs())
    tail_specs.extend(meta_layout.specs())
    tail_specs.extend(geom_layout.specs())
    if raw_hist_spec is not None:
        tail_reads.append("raw_hist")
        tail_specs.append(raw_hist_spec)
    if has_selection:
        tail_reads.append("sel")
        if has_candidates:
            tail_specs.extend(
                (
                    StageTensorSpec((tokens, 512), torch.int32, dev),
                    StageTensorSpec((tokens, candidate_width), torch.int32, dev),
                    StageTensorSpec((tokens,), torch.int32, dev),
                )
            )
        else:
            tail_specs.append(StageTensorSpec((tokens, 512), torch.int32, dev))
    if decoder.staging_shape is not None:
        tail_reads.append("staging")
        tail_specs.append(StageTensorSpec(decoder.staging_shape, torch.uint8, dev))
    if mma_pad_specs:
        tail_reads.append("mma_pads")
        tail_specs.extend(mma_pad_specs)
    if has_aux:
        tail_reads.append("aux")
        n_aux = len(decoder.aux_layers)
        hid = carry_layout.hidden
        if decoder.concatenated_feedback and decoder.fused_feedback:
            tail_specs.append(StageTensorSpec((n_aux, tokens, 4, hid), torch.bfloat16, dev))
        else:
            tail_specs.append(StageTensorSpec((n_aux, tokens, hid), torch.bfloat16, dev))
    if verify_r2_comp_layers:
        tail_reads.append("comp_rec")
        n_comp = len(verify_r2_comp_layers)
        tail_specs.append(StageTensorSpec((n_comp, tokens, 512), torch.float32, dev))
        tail_specs.append(StageTensorSpec((n_comp, tokens, 512), torch.float32, dev))

    tail_drop = tuple(dict.fromkeys([*tail_reads, "carry_a", "carry_b"]))
    pad_width = 0 if packed is None else (target.width - packed.source.width)
    tail_sig = (
        "packed_tail" if packed is not None else "spec_tail",
        target.batch,
        target.width,
        tokens,
        pad_width,
        last_in_mode,
        carry_layout.tensor_count,
        bool(target.vocabulary_parallel),
        bool(getattr(target, "use_compact_target_logits", False)),
        bool(getattr(target, "deferred_vocab_norm", False)),
        target.context is not None,
        bool(getattr(target, "overlap_context", False)),
        bool(getattr(target, "overlap_context_main", False)),
        raw_hist_spec is not None,
        has_selection,
        has_candidates,
        candidate_width,
        has_aux,
        l39_is_aux,
        l39_is_deferred_aux,
        decoder.staging_shape is not None,
        meta_layout.has_steering_scale,
        meta_layout.has_rotary_positions,
        geom_layout.has_image_mask,
        len(mma_pad_specs),
        bool(getattr(decoder, "defer_l15_engram_publish", False)),
        getattr(decoder, "_host_rows_task", None) is not None,
        bool(getattr(decoder, "concatenated_feedback", False)),
        bool(getattr(decoder, "fused_feedback", False)),
        len(verify_r2_comp_layers),
        _layer_structural_signature(
            decoder.layers[last_idx],
            in_mode=last_in_mode,
            out_mode="single",
            is_aux=l39_is_aux,
            is_deferred_aux=l39_is_deferred_aux,
        ),
    )
    tail_ns_exclude = _stage_namespace_exclude((decoder.layers[last_idx],), base_exclude=base_exclude)
    stages.append(
        CompiledStage(
            key=f"ds41_verify_tail_b{target.batch}_w{target.width}_p{tokens}_{_short_sig_tag(tail_sig)}",
            forward=_VerifyTailStage(
                target,
                prop_layout=prop_layout,
                carry_layout=carry_layout,
                meta_layout=meta_layout,
                geom_layout=geom_layout,
                in_mode=last_in_mode,
                has_admitted=packed is not None,
                pad_width=pad_width,
                has_raw_history=raw_hist_spec is not None,
                has_selection=has_selection,
                has_candidates=has_candidates,
                has_staging=decoder.staging_shape is not None,
                has_mma_pads_slot=bool(mma_pad_specs),
                mma_pads_const=decoder._mma_pads,
                mma_pads_count=len(mma_pad_specs),
                has_aux=has_aux,
                l39_is_aux=l39_is_aux,
                l39_is_deferred_aux=l39_is_deferred_aux,
                verify_r2_comp_layers=verify_r2_comp_layers,
            ),
            example_args=tuple(tail_specs),
            variant=variant,
            namespace_exclude=tail_ns_exclude,
            reads=tuple(tail_reads),
            writes=None,
            drop_slots=tail_drop,
        )
    )
    return tuple(stages)


class StagedPackedSpeculativeForward(_StagedForwardBase):
    """Family 1: ``packed-speculative{b}x6-drafts{d}-tokens{p}`` with shared ``(B, d)`` proposals."""

    def __init__(
        self,
        forward: PreparedPackedSpeculativeRound,
        *,
        name: str,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        super().__init__(forward, name=name, policy=policy)
        target = forward.target
        self._prop_layout = _snapshot_proposal_layout(forward.source)
        self._meta_layout = _MetadataLayout.from_round(
            target, has_rotary_positions=self._prop_layout.has_rotary_offsets
        )
        decoder = target.decoder
        has_image_mask = any(layer.has_image_mask for layer in decoder.layers)
        self._geom_layout = _GeometryLayout.from_window_metadata(
            decoder.window_metadata,
            tokens=self._meta_layout.tokens,
            has_image_mask=has_image_mask,
            device=self._meta_layout.device,
        )

    def _build_stages(self) -> tuple[CompiledStage, ...] | None:
        base_exclude = tuple(getattr(self.forward, "compilation_namespace_exclude", ()))
        variant = getattr(self.forward, "compilation_variant", "shared")
        return _build_verify_or_packed_stages(
            packed=self.forward,
            target=self.forward.target,
            prop_layout=self._prop_layout,
            meta_layout=self._meta_layout,
            geom_layout=self._geom_layout,
            base_exclude=base_exclude,
            variant=variant,
        )


class StagedParallelDraftForward(_StagedForwardBase):
    """Family 1: ``speculative{b}x1`` (``PreparedParallelDraftRound``)."""

    def __init__(
        self,
        forward: PreparedParallelDraftRound,
        *,
        name: str,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        super().__init__(forward, name=name, policy=policy)
        self._prop_layout = _snapshot_proposal_layout(forward)
        self._meta_layout = _MetadataLayout.from_round(
            forward, has_rotary_positions=self._prop_layout.has_rotary_offsets
        )
        decoder = forward.decoder
        has_image_mask = any(layer.has_image_mask for layer in decoder.layers)
        self._geom_layout = _GeometryLayout.from_window_metadata(
            decoder.window_metadata,
            tokens=self._meta_layout.tokens,
            has_image_mask=has_image_mask,
            device=self._meta_layout.device,
        )

    def _build_stages(self) -> tuple[CompiledStage, ...] | None:
        base_exclude = tuple(getattr(self.forward, "compilation_namespace_exclude", ()))
        variant = getattr(self.forward, "compilation_variant", "shared")
        return _build_verify_or_packed_stages(
            packed=None,
            target=self.forward,
            prop_layout=self._prop_layout,
            meta_layout=self._meta_layout,
            geom_layout=self._geom_layout,
            base_exclude=base_exclude,
            variant=variant,
        )


# ---------------------------------------------------------------------------
# Family 1 (plain decode) + Family 2 (non-DMA prefill + shared suffix128)
# ---------------------------------------------------------------------------


class _GenerationStemStage:
    """Stem stage for plain ``decode{b}`` and short non-DMA ``prefill{128,256,512}``."""

    def __init__(
        self,
        gen: PreparedGeneration,
        *,
        carry_layout: _CarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        l0_out_mode: str,
        s1_prod_to_cons: dict[int, int],
        proj_prod_to_cons: dict[int, int],
        consumer_engram: dict[int, object],
        has_selection: bool,
        has_candidates: bool,
        candidate_width: int,
        has_aux: bool,
    ):
        self.gen = gen
        self.carry_layout = carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.l0_out_mode = l0_out_mode
        self.s1_prod_to_cons = s1_prod_to_cons
        self.proj_prod_to_cons = proj_prod_to_cons
        self.consumer_engram = consumer_engram
        self.has_selection = has_selection
        self.has_candidates = has_candidates
        self.candidate_width = candidate_width
        self.has_aux = has_aux
        self._publish_grammar = bool(
            gen.sample and getattr(gen.batch.requests, "grammar_delivery", None) is not None
        )

    def __call__(self):
        g = self.gen
        validation, present = g.batch.validate()
        metadata = g.batch.begin(g.validation(validation), present=present)
        if self._publish_grammar:
            b = g.batch.inputs
            publish_single_token_grammar_proposals(
                g.batch.requests,
                b.row_slot_ids[: g._rows],
                b.row_generations[: g._rows],
                b.live_rows,
                g.sequence,
            )
        (
            metadata,
            indices,
            image_mask,
            raw_history,
            staging,
            mma_pads,
            carry_a,
            carry_b,
            sel_tensors,
            _comp_rec_tensors,
            aux_tensors,
            eng_s1_by_cons,
            eng_proj_by_cons,
        ) = _run_decoder_prologue_and_l0(
            g.decoder,
            metadata,
            carry_layout=self.carry_layout,
            l0_out_mode=self.l0_out_mode,
            s1_prod_to_cons=self.s1_prod_to_cons,
            proj_prod_to_cons=self.proj_prod_to_cons,
            consumer_engram=self.consumer_engram,
            verify_r2_comp_layers=(),
            has_selection=self.has_selection,
            has_candidates=self.has_candidates,
            candidate_width=self.candidate_width,
            has_aux=self.has_aux,
        )

        out: list[torch.Tensor] = []
        out.extend(carry_a)
        out.extend(carry_b)
        out.extend(_pack_metadata(metadata, self.meta_layout))
        out.extend(_pack_geometry(indices, image_mask, self.geom_layout))
        if raw_history is not None:
            out.append(raw_history)
        out.extend(sel_tensors)
        if staging is not None:
            out.append(staging)
        if mma_pads is not None:
            out.extend(mma_pads)
        out.extend(aux_tensors)
        for cons in sorted(eng_s1_by_cons):
            out.append(eng_s1_by_cons[cons])
        for cons in sorted(eng_proj_by_cons):
            out.append(eng_proj_by_cons[cons])
        return tuple(out)


class _GenerationTailStage:
    """Tail stage for plain ``decode{b}``, ``prefill128``, and shared ``suffix128``.

    When ``is_shared_suffix128=True``, ``batch.finish`` and ``table_requests.commit`` already ran
    in ``boundary_{C}``, so this stage depends ONLY on 128-token suffix objects and is 100% shared
    across all packed prefills.
    """

    def __init__(
        self,
        gen: PreparedGeneration,
        *,
        carry_layout: _CarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        in_mode: str,
        has_raw_history: bool,
        has_selection: bool,
        has_candidates: bool,
        has_mma_pads_slot: bool,
        mma_pads_const,
        mma_pads_count: int,
        has_aux: bool,
        l39_is_aux: bool,
        l39_is_deferred_aux: bool,
        is_shared_suffix128: bool,
    ):
        decoder = gen.decoder
        self.last_layer = decoder.layers[-1]
        self.norm_weight = decoder.weights.norm
        self.rms_norm_eps = decoder.weights.config.text["rms_norm_eps"]
        self.head = decoder.head
        self.compact_head = bool(decoder.compact_head)
        self.compact_logits = bool(decoder.compact_logits)
        self.mode = decoder.mode
        self.last_hidden = decoder.pool.last_hidden
        self.aux_layers = tuple(decoder.aux_layers)
        self.concatenated_feedback = bool(decoder.concatenated_feedback)
        self.fused_feedback = bool(decoder.fused_feedback)
        self.last_idx = len(decoder.layers) - 1
        self.sample = bool(gen.sample)
        self.completion = gen.completion
        self.context = gen.context
        self.is_shared_suffix128 = bool(is_shared_suffix128)
        self.batch = None if is_shared_suffix128 else gen.batch
        self.table_requests = None if is_shared_suffix128 else decoder.table_requests

        self.carry_layout = carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.in_mode = in_mode
        self.has_raw_history = bool(has_raw_history and not is_shared_suffix128)
        self.has_selection = bool(has_selection)
        self.has_candidates = bool(has_candidates)
        self.has_mma_pads_slot = bool(has_mma_pads_slot)
        self.mma_pads_const = mma_pads_const
        self.mma_pads_count = int(mma_pads_count)
        self.has_aux = bool(has_aux)
        self.l39_is_aux = bool(l39_is_aux)
        self.l39_is_deferred_aux = bool(l39_is_deferred_aux)

    def __call__(self, *args):
        cl = self.carry_layout
        pos = 0
        src_bundle = args[pos : pos + cl.tensor_count]
        pos += cl.tensor_count
        incoming, pre_mix = _unpack_incoming_from_carry(src_bundle, cl, self.in_mode)
        metadata, pos = _unpack_metadata(args, pos, self.meta_layout)
        indices, image_mask, pos = _unpack_geometry(args, pos, self.geom_layout)

        raw_history = None
        if self.has_raw_history:
            raw_history = args[pos]
            pos += 1

        if self.has_selection:
            sel = args[pos]
            pos += 1
            if self.has_candidates:
                cands = args[pos]
                cand_counts = args[pos + 1]
                pos += 2
                selection = (sel, cands, cand_counts)
            else:
                selection = (sel, None, None)
        else:
            selection = (None, None, None)

        if self.has_mma_pads_slot:
            mma_pads = args[pos : pos + self.mma_pads_count]
            pos += self.mma_pads_count
        else:
            mma_pads = self.mma_pads_const

        aux_buf = None
        suffix_live = None
        if self.has_aux:
            aux_buf = args[pos]
            pos += 1
            if self.is_shared_suffix128 and self.l39_is_aux:
                suffix_live = args[pos]
                pos += 1

        if self.l39_is_aux and not self.l39_is_deferred_aux and aux_buf is not None:
            col = self.aux_layers.index(self.last_idx)
            fb = incoming[0] if self.fused_feedback else _mean_four_streams_bf16(incoming[0])
            if suffix_live is not None:
                fb = torch.where(suffix_live[:, None], fb, 0)
            aux_buf[col].copy_(fb)

        residual_handoff = [] if (self.l39_is_aux and self.l39_is_deferred_aux) else None
        l_kw: dict[str, object] = {}
        if residual_handoff is not None:
            l_kw["residual_handoff"] = residual_handoff
        if mma_pads is not None:
            l_kw["mma_pads"] = mma_pads

        incoming, pre_mix, _, _ = self.last_layer(
            incoming,
            pre_mix,
            metadata,
            indices,
            selection,
            boundary=None,
            window_cache=None,
            image_mask=image_mask,
            token_scale=metadata.steering_scale,
            **l_kw,
        )
        if self.l39_is_aux and self.l39_is_deferred_aux and aux_buf is not None:
            col = self.aux_layers.index(self.last_idx)
            aux_res = residual_handoff[0]
            fb = aux_res if self.fused_feedback else _mean_four_streams_bf16(aux_res)
            if suffix_live is not None:
                fb = torch.where(suffix_live[:, None], fb, 0)
            aux_buf[col].copy_(fb)

        (residual,) = incoming
        auxiliary = None
        if aux_buf is not None:
            num_aux = len(self.aux_layers)
            if self.concatenated_feedback:
                values = tuple(aux_buf[c] for c in range(num_aux))
                auxiliary = (
                    concatenate_stream_means(values)
                    if self.fused_feedback
                    else torch.cat(values, dim=1).to(torch.bfloat16)
                )
            else:
                auxiliary = torch.cat([aux_buf[c] for c in range(num_aux)], dim=1).to(torch.bfloat16)

        samples = metadata.sample_indices
        hidden = _collapse_and_normalize(
            residual, pre_mix, self.norm_weight, self.rms_norm_eps, samples=None if self.compact_head else samples
        )
        logits = self.head(
            hidden, row_indices=samples if (self.compact_head and not self.compact_logits) else None
        )
        if self.mode != "verify":
            if self.compact_head and not self.compact_logits:
                hidden = hidden[samples]
            if not self.is_shared_suffix128 and self.table_requests is not None and raw_history is not None:
                self.table_requests.commit(metadata.lengths, raw_history, metadata)

        if self.sample:
            save_hidden(hidden, self.last_hidden, metadata.state_rows, metadata.lengths > 0)
            if not self.is_shared_suffix128 and self.batch is not None:
                self.batch.finish(metadata)
            self.completion.run(logits)
        else:
            if not self.is_shared_suffix128 and self.batch is not None:
                self.batch.finish(metadata)
            self.completion.record_completion()
        if self.context is not None:
            self.context(auxiliary, metadata.lengths, metadata)


class _NonDmaBoundaryStage:
    """Transition stage at ``decoder_start`` (L20.boundary) for packed non-DMA prefill (256/512).

    Runs ``L20.boundary``, ``table_requests.commit``, and ``batch.finish``, drops all ``C``-sized
    encoder slots, and emits only the compact 128-token ``suffix128`` carry bundle.
    """

    def __init__(
        self,
        gen: PreparedGeneration,
        *,
        enc_carry_layout: _CarryLayout,
        enc_meta_layout: _MetadataLayout,
        enc_geom_layout: _GeometryLayout,
        enc_in_mode: str,
        has_raw_history: bool,
        suffix_carry_layout: _CarryLayout,
        suffix_meta_layout: _MetadataLayout,
        suffix_geom_layout: _GeometryLayout,
        suffix_has_selection: bool,
        suffix_has_candidates: bool,
        suffix_candidate_width: int,
        suffix_has_aux: bool,
    ):
        self.gen = gen
        self.enc_carry_layout = enc_carry_layout
        self.enc_meta_layout = enc_meta_layout
        self.enc_geom_layout = enc_geom_layout
        self.enc_in_mode = enc_in_mode
        self.has_raw_history = bool(has_raw_history)
        self.suffix_carry_layout = suffix_carry_layout
        self.suffix_meta_layout = suffix_meta_layout
        self.suffix_geom_layout = suffix_geom_layout
        self.suffix_has_selection = bool(suffix_has_selection)
        self.suffix_has_candidates = bool(suffix_has_candidates)
        self.suffix_candidate_width = int(suffix_candidate_width)
        self.suffix_has_aux = bool(suffix_has_aux)

    def __call__(self, *args):
        g = self.gen
        decoder = g.decoder
        decoder_start = decoder.weights.config.decoder_start
        layer20 = decoder.layers[decoder_start]

        pos = 0
        enc_bundle = args[pos : pos + self.enc_carry_layout.tensor_count]
        pos += self.enc_carry_layout.tensor_count
        incoming, pre_mix = _unpack_incoming_from_carry(enc_bundle, self.enc_carry_layout, self.enc_in_mode)
        source_metadata, pos = _unpack_metadata(args, pos, self.enc_meta_layout)
        enc_indices, _, pos = _unpack_geometry(args, pos, self.enc_geom_layout)
        raw_history = args[pos] if self.has_raw_history else None

        token_scale = source_metadata.steering_scale
        suffix, state, attn_mix = layer20.boundary(
            incoming, pre_mix, source_metadata, enc_indices, layer20.attention.selectors[0]
        )
        suffix_metadata = suffix.metadata
        if token_scale is not None:
            suffix_metadata = replace(suffix_metadata, steering_scale=suffix.gather(token_scale))
        suffix_indices = decoder.suffix_window_metadata(suffix_metadata, replay_start=suffix.replay_start)
        has_image_mask = self.suffix_geom_layout.has_image_mask
        suffix_image_mask = torch.ops.flare.snapshot(suffix_metadata.token_ids >= 129280) if has_image_mask else None

        if raw_history is not None:
            decoder.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
        g.batch.finish(source_metadata)

        dev = suffix_metadata.token_ids.device
        s_carry_a = self.suffix_carry_layout.allocate(dev)
        s_carry_b = self.suffix_carry_layout.allocate(dev)
        out: list[torch.Tensor] = [state[0], state[1], state[2], state[3], attn_mix]
        out.extend(s_carry_a)
        out.extend(s_carry_b)
        out.extend(_pack_metadata(suffix_metadata, self.suffix_meta_layout))
        out.extend(_pack_geometry(suffix_indices, suffix_image_mask, self.suffix_geom_layout))
        out.append(suffix.live)
        if self.suffix_has_selection:
            s_tok = self.suffix_carry_layout.tokens
            out.append(torch.empty((s_tok, 512), dtype=torch.int32, device=dev))
            if self.suffix_has_candidates:
                out.append(torch.empty((s_tok, self.suffix_candidate_width), dtype=torch.int32, device=dev))
                out.append(torch.empty((s_tok,), dtype=torch.int32, device=dev))
        if self.suffix_has_aux:
            n_aux = len(decoder.aux_layers)
            s_tok = self.suffix_carry_layout.tokens
            out.append(torch.empty((n_aux, s_tok, self.suffix_carry_layout.hidden), dtype=torch.bfloat16, device=dev))
        return tuple(out)


def _suffix128_boundary_writes_and_stages(
    gen: PreparedGeneration,
    *,
    suffix_meta_layout: _MetadataLayout,
    suffix_geom_layout: _GeometryLayout,
    base_exclude: tuple[str, ...],
) -> tuple[tuple[tuple[str, int], ...], list[CompiledStage], _CarryLayout, bool, bool, int, bool]:
    """Build the 100% capacity-independent ``suffix128`` stage pipeline (L20..L39 + tail)."""
    decoder = gen.decoder
    decoder_start = decoder.weights.config.decoder_start
    suffix_layers = decoder.layers[decoder_start:]
    dev = suffix_meta_layout.device
    s_tok = suffix_meta_layout.tokens
    s_hid = _decoder_hidden(decoder)
    suffix_carry_layout = _infer_standard_carry_layout(suffix_layers, tokens=s_tok, device=dev, hidden=s_hid)
    suffix_has_selection = _decoder_uses_selection(suffix_layers)
    suffix_has_candidates = _decoder_uses_candidates(suffix_layers)
    suffix_candidate_width = _candidate_width_for_decoder(decoder) if suffix_has_candidates else 0
    suffix_has_aux = bool(decoder.aux_layers)

    boundary_specs = (
        StageTensorSpec((s_tok, 4, s_hid), torch.bfloat16, dev),
        StageTensorSpec((s_tok, 4), torch.float32, dev),
        StageTensorSpec((s_tok, 4, 4), torch.float32, dev),
        StageTensorSpec((s_tok, s_hid), torch.bfloat16, dev),
        StageTensorSpec((s_tok, 4), torch.float32, dev),
    )

    writes: list[tuple[str, int]] = [
        ("s_bndry", len(boundary_specs)),
        ("s_carry_a", suffix_carry_layout.tensor_count),
        ("s_carry_b", suffix_carry_layout.tensor_count),
        ("s_meta", suffix_meta_layout.tensor_count),
        ("s_geom", suffix_geom_layout.tensor_count),
        ("s_live", 1),
    ]
    if suffix_has_selection:
        writes.append(("s_sel", 3 if suffix_has_candidates else 1))
    if suffix_has_aux:
        writes.append(("s_aux", 1))

    suffix_variant = "shared"
    suffix_base_exclude = tuple(sorted(set(base_exclude) | {"cute_megakernel"}))

    body_stages, parity, last_in_mode = _build_standard_body_stages(
        decoder,
        layer_indices=range(decoder_start, len(decoder.layers) - 1),
        key_prefix=f"ds41_suffix{s_tok}",
        carry_layout=suffix_carry_layout,
        meta_layout=suffix_meta_layout,
        geom_layout=suffix_geom_layout,
        carry_slot_names=("s_carry_a", "s_carry_b"),
        meta_slot="s_meta",
        geom_slot="s_geom",
        sel_slot="s_sel" if suffix_has_selection else None,
        has_candidates=suffix_has_candidates,
        candidate_width=suffix_candidate_width,
        staging_slot=None,
        mma_pad_specs=(),
        mma_pad_slot=None,
        aux_slot="s_aux" if suffix_has_aux else None,
        suffix_live_slot="s_live",
        comp_rec_slot=None,
        verify_r2_comp_layers=(),
        s1_prod_to_cons={},
        s2_prod_to_cons={},
        proj_prod_to_cons={},
        consumer_engram={},
        first_has_boundary_slot="s_bndry",
        boundary_specs=boundary_specs,
        variant=suffix_variant,
        base_exclude=suffix_base_exclude,
        initial_parity=0,
    )

    last_idx = len(decoder.layers) - 1
    l39_is_aux = last_idx in decoder.aux_layers
    l39_is_deferred_aux = bool(l39_is_aux and last_in_mode != "single")
    tail_src_slot = ("s_carry_a", "s_carry_b")[parity]
    tail_reads: list[str] = [tail_src_slot, "s_meta", "s_geom"]
    tail_specs: list[StageTensorSpec] = [
        *suffix_carry_layout.specs(),
        *suffix_meta_layout.specs(),
        *suffix_geom_layout.specs(),
    ]
    if suffix_has_selection:
        tail_reads.append("s_sel")
        if suffix_has_candidates:
            tail_specs.extend(
                (
                    StageTensorSpec((s_tok, 512), torch.int32, dev),
                    StageTensorSpec((s_tok, suffix_candidate_width), torch.int32, dev),
                    StageTensorSpec((s_tok,), torch.int32, dev),
                )
            )
        else:
            tail_specs.append(StageTensorSpec((s_tok, 512), torch.int32, dev))
    if suffix_has_aux:
        tail_reads.append("s_aux")
        tail_specs.append(StageTensorSpec((len(decoder.aux_layers), s_tok, s_hid), torch.bfloat16, dev))
        if l39_is_aux:
            tail_reads.append("s_live")
            tail_specs.append(StageTensorSpec((s_tok,), torch.bool, dev))

    tail_drop = tuple(dict.fromkeys([*tail_reads, "s_carry_a", "s_carry_b", "s_live"]))
    tail_sig = (
        "suffix_tail",
        s_tok,
        last_in_mode,
        bool(gen.sample),
        gen.context is not None,
        bool(getattr(decoder, "compact_head", False)),
        bool(getattr(decoder, "compact_logits", False)),
        bool(getattr(decoder, "concatenated_feedback", False)),
        bool(getattr(decoder, "fused_feedback", False)),
        suffix_carry_layout.tensor_count,
        suffix_has_selection,
        suffix_has_candidates,
        suffix_candidate_width,
        bool(suffix_has_aux),
        bool(l39_is_aux),
        bool(l39_is_deferred_aux),
        suffix_meta_layout.has_steering_scale,
        suffix_geom_layout.has_image_mask,
        _layer_structural_signature(
            decoder.layers[last_idx],
            in_mode=last_in_mode,
            out_mode="single",
            is_aux=l39_is_aux,
            is_deferred_aux=l39_is_deferred_aux,
            has_suffix_live=l39_is_aux,
        ),
    )
    tail_ns_exclude = _stage_namespace_exclude((decoder.layers[last_idx],), base_exclude=suffix_base_exclude)
    tail_stage = CompiledStage(
        key=f"ds41_suffix{s_tok}_tail_{_short_sig_tag(tail_sig)}",
        forward=_GenerationTailStage(
            gen,
            carry_layout=suffix_carry_layout,
            meta_layout=suffix_meta_layout,
            geom_layout=suffix_geom_layout,
            in_mode=last_in_mode,
            has_raw_history=False,
            has_selection=suffix_has_selection,
            has_candidates=suffix_has_candidates,
            has_mma_pads_slot=False,
            mma_pads_const=None,
            mma_pads_count=0,
            has_aux=suffix_has_aux,
            l39_is_aux=l39_is_aux,
            l39_is_deferred_aux=l39_is_deferred_aux,
            is_shared_suffix128=True,
        ),
        example_args=tuple(tail_specs),
        variant=suffix_variant,
        namespace_exclude=tail_ns_exclude,
        reads=tuple(tail_reads),
        writes=None,
        drop_slots=tail_drop,
    )
    return (
        tuple(writes),
        [*body_stages, tail_stage],
        suffix_carry_layout,
        suffix_has_selection,
        suffix_has_candidates,
        suffix_candidate_width,
        suffix_has_aux,
    )


class StagedNonDmaGenerationForward(_StagedForwardBase):
    """Family 1 (plain ``decode{b}``) & Family 2 (short non-DMA ``prefill128/256/512`` + shared ``suffix128``)."""

    def __init__(
        self,
        forward: PreparedGeneration,
        *,
        name: str,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        super().__init__(forward, name=name, policy=policy)
        decoder = forward.decoder
        self._meta_layout = _MetadataLayout.from_batch(forward.batch)
        has_image_mask = any(layer.has_image_mask for layer in decoder.layers)
        self._geom_layout = _GeometryLayout.from_window_metadata(
            decoder.window_metadata,
            tokens=self._meta_layout.tokens,
            has_image_mask=has_image_mask,
            device=self._meta_layout.device,
        )
        self._has_packing = decoder.packing is not None
        self._suffix_meta_layout = None
        self._suffix_geom_layout = None
        if self._has_packing:
            dec_start = int(decoder.weights.config.decoder_start)
            suf_has_image_mask = any(layer.has_image_mask for layer in decoder.layers[dec_start:])
            self._suffix_meta_layout = _MetadataLayout.for_suffix(self._meta_layout, decoder.packing)
            self._suffix_geom_layout = _GeometryLayout.from_window_metadata(
                decoder.suffix_window_metadata,
                tokens=self._suffix_meta_layout.tokens,
                has_image_mask=suf_has_image_mask,
                device=self._suffix_meta_layout.device,
            )

    def _build_stages(self) -> tuple[CompiledStage, ...] | None:
        gen = self.forward
        decoder = gen.decoder
        if (
            len(decoder.layers) < 3
            or getattr(decoder, "encoder_only", False)
            or getattr(decoder, "scoring", None) is not None
            or getattr(decoder, "window_commit", None) is not None
            or getattr(decoder, "_offload_runtime", None) is not None
            or getattr(decoder, "dfly2_indices", False)
            or getattr(decoder, "row_shard_roce", False)
            or any(getattr(layer, "pipelined_ffn", False) for layer in decoder.layers)
        ):
            return None
        if decoder.engram_overlaps or decoder.engram_projects or decoder.ffn_engram_overlaps:
            return None

        dev = self._meta_layout.device
        tokens = self._meta_layout.tokens
        base_exclude = tuple(getattr(gen, "compilation_namespace_exclude", ()))
        variant = getattr(gen, "compilation_variant", "shared")
        raw_hist_spec = _raw_history_spec(decoder, self._meta_layout.rows, dev)
        s1_prod_to_cons, s2_prod_to_cons, proj_prod_to_cons, consumer_engram = _engram_side_maps(decoder)

        if self._has_packing:
            decoder_start = decoder.weights.config.decoder_start
            enc_layers = decoder.layers[:decoder_start]
            if len(enc_layers) < 2:
                return None
            enc_carry_layout = _infer_standard_carry_layout(
                [*enc_layers, decoder.layers[decoder_start]], tokens=tokens, device=dev, hidden=_decoder_hidden(decoder)
            )
            l0_out_mode = _layer_out_mode(enc_layers[0])
            enc_has_sel = _decoder_uses_selection(enc_layers)
            enc_has_cands = _decoder_uses_candidates(enc_layers)
            enc_cand_w = _candidate_width_for_decoder(decoder) if enc_has_cands else 0
            enc_base_exclude = tuple(sorted(set(base_exclude) | {"cute_megakernel"}))

            stem_writes: list[tuple[str, int]] = [
                ("carry_a", enc_carry_layout.tensor_count),
                ("carry_b", enc_carry_layout.tensor_count),
                ("meta", self._meta_layout.tensor_count),
                ("geom", self._geom_layout.tensor_count),
            ]
            if raw_hist_spec is not None:
                stem_writes.append(("raw_hist", 1))
            if enc_has_sel:
                stem_writes.append(("sel", 3 if enc_has_cands else 1))
            for cons in sorted(s1_prod_to_cons.values()):
                stem_writes.append((f"eng_s1_{cons}", 1))
            for cons in sorted(proj_prod_to_cons.values()):
                stem_writes.append((f"eng_p_{cons}", 1))

            stem_sig = (
                "nondma_enc_stem",
                tokens,
                self._meta_layout.max_query_tokens,
                self._geom_layout.window_page_size,
                l0_out_mode,
                enc_carry_layout.tensor_count,
                raw_hist_spec is not None,
                enc_has_sel,
                enc_has_cands,
                enc_cand_w,
                self._meta_layout.has_steering_scale,
                self._meta_layout.has_rotary_positions,
                self._geom_layout.has_image_mask,
                getattr(decoder.table_requests, "lookahead_inputs", None) is not None,
                getattr(decoder, "vision", None) is not None,
                bool(getattr(decoder, "defer_l15_engram_publish", False)),
                bool(gen.sample and getattr(gen.batch.requests, "grammar_delivery", None) is not None),
                getattr(decoder, "_host_rows_task", None) is not None,
                bool(getattr(decoder, "concatenated_feedback", False)),
                bool(getattr(decoder, "fused_feedback", False)),
                _layer_structural_signature(enc_layers[0], in_mode="single", out_mode=l0_out_mode),
            )
            stages: list[CompiledStage] = [
                CompiledStage(
                    key=f"ds41_prefill_enc_stem_c{tokens}_{_short_sig_tag(stem_sig)}",
                    forward=_GenerationStemStage(
                        gen,
                        carry_layout=enc_carry_layout,
                        meta_layout=self._meta_layout,
                        geom_layout=self._geom_layout,
                        l0_out_mode=l0_out_mode,
                        s1_prod_to_cons=s1_prod_to_cons,
                        proj_prod_to_cons=proj_prod_to_cons,
                        consumer_engram=consumer_engram,
                        has_selection=enc_has_sel,
                        has_candidates=enc_has_cands,
                        candidate_width=enc_cand_w,
                        has_aux=False,
                    ),
                    example_args=None,
                    variant="shared",
                    namespace_exclude=_stage_namespace_exclude((enc_layers[0],), base_exclude=enc_base_exclude),
                    writes=tuple(stem_writes),
                )
            ]
            enc_body, parity, last_enc_mode = _build_standard_body_stages(
                decoder,
                layer_indices=range(1, decoder_start),
                key_prefix=f"ds41_prefill_enc_c{tokens}",
                carry_layout=enc_carry_layout,
                meta_layout=self._meta_layout,
                geom_layout=self._geom_layout,
                carry_slot_names=("carry_a", "carry_b"),
                meta_slot="meta",
                geom_slot="geom",
                sel_slot="sel" if enc_has_sel else None,
                has_candidates=enc_has_cands,
                candidate_width=enc_cand_w,
                staging_slot=None,
                mma_pad_specs=(),
                mma_pad_slot=None,
                aux_slot=None,
                suffix_live_slot=None,
                comp_rec_slot=None,
                verify_r2_comp_layers=(),
                s1_prod_to_cons=s1_prod_to_cons,
                s2_prod_to_cons=s2_prod_to_cons,
                proj_prod_to_cons=proj_prod_to_cons,
                consumer_engram=consumer_engram,
                first_has_boundary_slot=None,
                boundary_specs=(),
                variant="shared",
                base_exclude=enc_base_exclude,
                initial_parity=0,
            )
            stages.extend(enc_body)

            (
                suffix_writes,
                suffix_stages,
                suffix_carry_layout,
                suffix_has_sel,
                suffix_has_cands,
                suffix_cand_w,
                suffix_has_aux,
            ) = _suffix128_boundary_writes_and_stages(
                gen,
                suffix_meta_layout=self._suffix_meta_layout,
                suffix_geom_layout=self._suffix_geom_layout,
                base_exclude=base_exclude,
            )
            bndry_src = ("carry_a", "carry_b")[parity]
            bndry_reads = [bndry_src, "meta", "geom"]
            bndry_specs = [*enc_carry_layout.specs(), *self._meta_layout.specs(), *self._geom_layout.specs()]
            if raw_hist_spec is not None:
                bndry_reads.append("raw_hist")
                bndry_specs.append(raw_hist_spec)
            bndry_drop = ["carry_a", "carry_b", "meta", "geom"]
            if raw_hist_spec is not None:
                bndry_drop.append("raw_hist")
            if enc_has_sel:
                bndry_drop.append("sel")
            bndry_sig = (
                "nondma_bndry",
                tokens,
                last_enc_mode,
                self._suffix_meta_layout.tokens,
                enc_carry_layout.tensor_count,
                suffix_carry_layout.tensor_count,
                raw_hist_spec is not None,
                enc_has_sel,
                suffix_has_sel,
                suffix_has_cands,
                suffix_cand_w,
                suffix_has_aux,
                self._meta_layout.has_steering_scale,
                self._geom_layout.has_image_mask,
                self._suffix_meta_layout.has_steering_scale,
                self._suffix_geom_layout.has_image_mask,
            )
            stages.append(
                CompiledStage(
                    key=f"ds41_nondma_boundary_c{tokens}_{_short_sig_tag(bndry_sig)}",
                    forward=_NonDmaBoundaryStage(
                        gen,
                        enc_carry_layout=enc_carry_layout,
                        enc_meta_layout=self._meta_layout,
                        enc_geom_layout=self._geom_layout,
                        enc_in_mode=last_enc_mode,
                        has_raw_history=raw_hist_spec is not None,
                        suffix_carry_layout=suffix_carry_layout,
                        suffix_meta_layout=self._suffix_meta_layout,
                        suffix_geom_layout=self._suffix_geom_layout,
                        suffix_has_selection=suffix_has_sel,
                        suffix_has_candidates=suffix_has_cands,
                        suffix_candidate_width=suffix_cand_w,
                        suffix_has_aux=suffix_has_aux,
                    ),
                    example_args=tuple(bndry_specs),
                    variant="shared",
                    namespace_exclude=_ALL_NS_EXCLUDE,
                    reads=tuple(bndry_reads),
                    writes=suffix_writes,
                    drop_slots=tuple(bndry_drop),
                )
            )
            stages.extend(suffix_stages)
            return tuple(stages)

        # Unpacked full 40-layer forward: plain decode{b} OR prefill128.
        carry_layout = _infer_standard_carry_layout(
            decoder.layers, tokens=tokens, device=dev, hidden=_decoder_hidden(decoder)
        )
        l0_out_mode = _layer_out_mode(decoder.layers[0])
        has_sel = _decoder_uses_selection(decoder.layers)
        has_cands = _decoder_uses_candidates(decoder.layers)
        cand_w = _candidate_width_for_decoder(decoder) if has_cands else 0
        has_aux = bool(decoder.aux_layers)
        mma_pad_specs = (
            tuple(StageTensorSpec(tuple(shape), dtype, dev) for shape, dtype in decoder.mma_pad_layouts)
            if decoder._mma_pads is None and decoder.mma_pad_layouts
            else ()
        )

        stem_writes = [
            ("carry_a", carry_layout.tensor_count),
            ("carry_b", carry_layout.tensor_count),
            ("meta", self._meta_layout.tensor_count),
            ("geom", self._geom_layout.tensor_count),
        ]
        if raw_hist_spec is not None:
            stem_writes.append(("raw_hist", 1))
        if has_sel:
            stem_writes.append(("sel", 3 if has_cands else 1))
        if mma_pad_specs:
            stem_writes.append(("mma_pads", len(mma_pad_specs)))
        if has_aux:
            stem_writes.append(("aux", 1))
        for cons in sorted(s1_prod_to_cons.values()):
            stem_writes.append((f"eng_s1_{cons}", 1))
        for cons in sorted(proj_prod_to_cons.values()):
            stem_writes.append((f"eng_p_{cons}", 1))

        stem_sig = (
            decoder.mode,
            self._meta_layout.rows,
            tokens,
            self._meta_layout.max_query_tokens,
            self._geom_layout.window_page_size,
            l0_out_mode,
            carry_layout.tensor_count,
            raw_hist_spec is not None,
            has_sel,
            has_cands,
            cand_w,
            has_aux,
            self._meta_layout.has_steering_scale,
            self._meta_layout.has_rotary_positions,
            self._geom_layout.has_image_mask,
            getattr(decoder.table_requests, "lookahead_inputs", None) is not None,
            len(mma_pad_specs),
            getattr(decoder, "vision", None) is not None,
            bool(getattr(decoder, "defer_l15_engram_publish", False)),
            bool(getattr(decoder, "hoist_decode_l1_engram", False)),
            getattr(decoder, "_host_rows_task", None) is not None,
            bool(getattr(decoder, "concatenated_feedback", False)),
            bool(getattr(decoder, "fused_feedback", False)),
            _layer_structural_signature(decoder.layers[0], in_mode="single", out_mode=l0_out_mode),
        )
        stages = [
            CompiledStage(
                key=f"ds41_{decoder.mode}_stem_r{self._meta_layout.rows}_t{tokens}_{_short_sig_tag(stem_sig)}",
                forward=_GenerationStemStage(
                    gen,
                    carry_layout=carry_layout,
                    meta_layout=self._meta_layout,
                    geom_layout=self._geom_layout,
                    l0_out_mode=l0_out_mode,
                    s1_prod_to_cons=s1_prod_to_cons,
                    proj_prod_to_cons=proj_prod_to_cons,
                    consumer_engram=consumer_engram,
                    has_selection=has_sel,
                    has_candidates=has_cands,
                    candidate_width=cand_w,
                    has_aux=has_aux,
                ),
                example_args=None,
                variant=variant,
                namespace_exclude=_stage_namespace_exclude((decoder.layers[0],), base_exclude=base_exclude),
                writes=tuple(stem_writes),
            )
        ]

        body_stages, parity, last_in_mode = _build_standard_body_stages(
            decoder,
            layer_indices=range(1, len(decoder.layers) - 1),
            key_prefix=f"ds41_{decoder.mode}_r{self._meta_layout.rows}_t{tokens}",
            carry_layout=carry_layout,
            meta_layout=self._meta_layout,
            geom_layout=self._geom_layout,
            carry_slot_names=("carry_a", "carry_b"),
            meta_slot="meta",
            geom_slot="geom",
            sel_slot="sel" if has_sel else None,
            has_candidates=has_cands,
            candidate_width=cand_w,
            staging_slot=None,
            mma_pad_specs=mma_pad_specs,
            mma_pad_slot="mma_pads" if mma_pad_specs else None,
            aux_slot="aux" if has_aux else None,
            suffix_live_slot=None,
            comp_rec_slot=None,
            verify_r2_comp_layers=(),
            s1_prod_to_cons=s1_prod_to_cons,
            s2_prod_to_cons=s2_prod_to_cons,
            proj_prod_to_cons=proj_prod_to_cons,
            consumer_engram=consumer_engram,
            first_has_boundary_slot=None,
            boundary_specs=(),
            variant=variant,
            base_exclude=base_exclude,
            initial_parity=0,
        )
        stages.extend(body_stages)

        last_idx = len(decoder.layers) - 1
        l39_is_aux = last_idx in decoder.aux_layers
        l39_is_deferred_aux = bool(l39_is_aux and last_in_mode != "single")
        tail_src = ("carry_a", "carry_b")[parity]
        tail_reads = [tail_src, "meta", "geom"]
        tail_specs = [*carry_layout.specs(), *self._meta_layout.specs(), *self._geom_layout.specs()]
        if raw_hist_spec is not None:
            tail_reads.append("raw_hist")
            tail_specs.append(raw_hist_spec)
        if has_sel:
            tail_reads.append("sel")
            if has_cands:
                tail_specs.extend(
                    (
                        StageTensorSpec((tokens, 512), torch.int32, dev),
                        StageTensorSpec((tokens, cand_w), torch.int32, dev),
                        StageTensorSpec((tokens,), torch.int32, dev),
                    )
                )
            else:
                tail_specs.append(StageTensorSpec((tokens, 512), torch.int32, dev))
        if mma_pad_specs:
            tail_reads.append("mma_pads")
            tail_specs.extend(mma_pad_specs)
        if has_aux:
            tail_reads.append("aux")
            n_aux = len(decoder.aux_layers)
            hid = carry_layout.hidden
            if decoder.concatenated_feedback and decoder.fused_feedback:
                tail_specs.append(StageTensorSpec((n_aux, tokens, 4, hid), torch.bfloat16, dev))
            else:
                tail_specs.append(StageTensorSpec((n_aux, tokens, hid), torch.bfloat16, dev))

        tail_drop = tuple(dict.fromkeys([*tail_reads, "carry_a", "carry_b"]))
        tail_sig = (
            decoder.mode,
            self._meta_layout.rows,
            tokens,
            self._meta_layout.max_query_tokens,
            self._geom_layout.window_page_size,
            last_in_mode,
            carry_layout.tensor_count,
            bool(gen.sample),
            gen.context is not None,
            bool(getattr(decoder, "compact_head", False)),
            bool(getattr(decoder, "compact_logits", False)),
            bool(getattr(decoder, "concatenated_feedback", False)),
            bool(getattr(decoder, "fused_feedback", False)),
            raw_hist_spec is not None,
            has_sel,
            has_cands,
            cand_w,
            has_aux,
            l39_is_aux,
            l39_is_deferred_aux,
            len(mma_pad_specs),
            self._meta_layout.has_steering_scale,
            self._meta_layout.has_rotary_positions,
            self._geom_layout.has_image_mask,
            _layer_structural_signature(
                decoder.layers[last_idx],
                in_mode=last_in_mode,
                out_mode="single",
                is_aux=l39_is_aux,
                is_deferred_aux=l39_is_deferred_aux,
            ),
        )
        stages.append(
            CompiledStage(
                key=f"ds41_{decoder.mode}_tail_r{self._meta_layout.rows}_t{tokens}_{_short_sig_tag(tail_sig)}",
                forward=_GenerationTailStage(
                    gen,
                    carry_layout=carry_layout,
                    meta_layout=self._meta_layout,
                    geom_layout=self._geom_layout,
                    in_mode=last_in_mode,
                    has_raw_history=raw_hist_spec is not None,
                    has_selection=has_sel,
                    has_candidates=has_cands,
                    has_mma_pads_slot=bool(mma_pad_specs),
                    mma_pads_const=decoder._mma_pads,
                    mma_pads_count=len(mma_pad_specs),
                    has_aux=has_aux,
                    l39_is_aux=l39_is_aux,
                    l39_is_deferred_aux=l39_is_deferred_aux,
                    is_shared_suffix128=False,
                ),
                example_args=tuple(tail_specs),
                variant=variant,
                namespace_exclude=_stage_namespace_exclude((decoder.layers[last_idx],), base_exclude=base_exclude),
                reads=tuple(tail_reads),
                writes=None,
                drop_slots=tail_drop,
            )
        )
        return tuple(stages)


# ---------------------------------------------------------------------------
# Family 3: Row-Sharded DMA Prefill (prefill768..18432 & terminal_prefill6144..18432)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RowShardCarryLayout:
    """Single-buffered row-sharded DMA carry layout (0 MiB extra peak vs monolithic)."""

    shard_tokens: int
    half_tokens: int
    world_size: int
    hidden: int
    uses_non_zero_copy_paced: bool
    device: torch.device

    @property
    def tensor_count(self) -> int:
        return 12 if self.uses_non_zero_copy_paced else 11

    def specs(self) -> tuple[StageTensorSpec, ...]:
        d, st, h, hid = self.device, self.shard_tokens, self.half_tokens, self.hidden
        out = [
            StageTensorSpec((st, 4, hid), torch.bfloat16, d),  # 0: res_a
            StageTensorSpec((st, 4, hid), torch.bfloat16, d),  # 1: res_b
            StageTensorSpec((st, hid), torch.bfloat16, d),     # 2: mlp_a
            StageTensorSpec((st, 4), torch.float32, d),        # 3: post_a
            StageTensorSpec((st, 4, 4), torch.float32, d),     # 4: comb_a
            StageTensorSpec((st, 4), torch.float32, d),        # 5: mix_a
        ]
        if self.uses_non_zero_copy_paced:
            half_rows = self.world_size * (st // 2)
            out.append(StageTensorSpec((half_rows, hid), torch.bfloat16, d))  # 6: partial_b_0
            out.append(StageTensorSpec((half_rows, hid), torch.bfloat16, d))  # 7: partial_b_1
            out.append(StageTensorSpec((st // 2, hid), torch.bfloat16, d))    # 8: mlp_b_out (half0)
        else:
            out.append(StageTensorSpec((h, hid), torch.bfloat16, d))          # 6: partial_b
            out.append(StageTensorSpec((st, hid), torch.bfloat16, d))         # 7: mlp_b_out
        out.extend(
            (
                StageTensorSpec((st, 4), torch.float32, d),    # post_b
                StageTensorSpec((st, 4, 4), torch.float32, d), # comb_b
                StageTensorSpec((st, 4), torch.float32, d),    # mix_b
            )
        )
        return tuple(out)

    def allocate(self, device: torch.device | None = None) -> tuple[torch.Tensor, ...]:
        d = self.device if device is None else device
        return tuple(torch.empty(spec.shape, dtype=spec.dtype, device=d) for spec in self.specs())


def _rs_carry_unpack(bundle: tuple[torch.Tensor, ...], layout: _RowShardCarryLayout) -> dict[str, object]:
    if layout.uses_non_zero_copy_paced:
        return {
            "res_a": bundle[0],
            "res_b": bundle[1],
            "mlp_a": bundle[2],
            "post_a": bundle[3],
            "comb_a": bundle[4],
            "mix_a": bundle[5],
            "partial_b_0": bundle[6],
            "partial_b_1": bundle[7],
            "mlp_b_out": bundle[8],
            "post_b": bundle[9],
            "comb_b": bundle[10],
            "mix_b": bundle[11],
        }
    return {
        "res_a": bundle[0],
        "res_b": bundle[1],
        "mlp_a": bundle[2],
        "post_a": bundle[3],
        "comb_a": bundle[4],
        "mix_a": bundle[5],
        "partial_b": bundle[6],
        "mlp_b_out": bundle[7],
        "post_b": bundle[8],
        "comb_b": bundle[9],
        "mix_b": bundle[10],
    }


def _rs_reconstruct_incoming(
    cf: dict[str, object],
    *,
    in_mode: str,
    prev_pace_mlp_b: bool,
    prev_pace_mlp_b_zero_copy: bool,
    prev_cr_mlp_1a,
    prev_cr_mlp_1b,
) -> tuple[tuple, tuple[torch.Tensor, torch.Tensor]]:
    pre_mix = (cf["mix_a"], cf["mix_b"])
    if in_mode == "rs_two":
        return (cf["res_a"], cf["res_b"]), pre_mix
    if in_mode == "rs_eight_sync":
        return (
            cf["mlp_a"],
            cf["res_a"],
            cf["post_a"],
            cf["comb_a"],
            cf["mlp_b_out"],
            cf["res_b"],
            cf["post_b"],
            cf["comb_b"],
        ), pre_mix
    if prev_pace_mlp_b:
        if prev_pace_mlp_b_zero_copy:
            p0 = PendingReduceScatter(cf["partial_b"], cf["mlp_b_out"], [cf["partial_b"]])
            p_mlp_b = _PacedPendingMlpB(p0, cf["partial_b"], prev_cr_mlp_1a, prev_cr_mlp_1b, zero_copy=True)
        else:
            p0 = PendingReduceScatter(cf["partial_b_0"], cf["mlp_b_out"], [cf["partial_b_0"]])
            p_mlp_b = _PacedPendingMlpB(p0, cf["partial_b_1"], prev_cr_mlp_1a, prev_cr_mlp_1b, zero_copy=False)
    else:
        p_mlp_b = PendingReduceScatter(cf["partial_b"], cf["mlp_b_out"], [cf["partial_b"]])
    if in_mode == "rs_post_a_deferred_b":
        return (cf["res_a"], p_mlp_b, cf["res_b"], cf["post_b"], cf["comb_b"]), pre_mix
    return (
        cf["mlp_a"],
        cf["res_a"],
        cf["post_a"],
        cf["comb_a"],
        p_mlp_b,
        cf["res_b"],
        cf["post_b"],
        cf["comb_b"],
    ), pre_mix


def _rs_store_outgoing(incoming: tuple, next_mix: tuple, cf: dict[str, object], *, out_mode: str) -> None:
    nm_a, nm_b = next_mix
    if nm_a is not cf["mix_a"]:
        cf["mix_a"].copy_(nm_a)
    if nm_b is not cf["mix_b"]:
        cf["mix_b"].copy_(nm_b)
    if out_mode == "rs_two":
        out_a, out_b = incoming
        if out_a is not cf["res_a"]:
            cf["res_a"].copy_(out_a)
        if out_b is not cf["res_b"]:
            cf["res_b"].copy_(out_b)
        return
    if out_mode == "rs_post_a_deferred_b":
        out_a, _p_mlp_b, res_b, post_b, comb_b = incoming
        if out_a is not cf["res_a"]:
            cf["res_a"].copy_(out_a)
        if res_b is not cf["res_b"]:
            cf["res_b"].copy_(res_b)
        if post_b is not cf["post_b"]:
            cf["post_b"].copy_(post_b)
        if comb_b is not cf["comb_b"]:
            cf["comb_b"].copy_(comb_b)
        return
    mlp_a, res_a, post_a, comb_a, mlp_b_or_p, res_b, post_b, comb_b = incoming
    if mlp_a is not cf["mlp_a"]:
        cf["mlp_a"].copy_(mlp_a)
    if res_a is not cf["res_a"]:
        cf["res_a"].copy_(res_a)
    if post_a is not cf["post_a"]:
        cf["post_a"].copy_(post_a)
    if comb_a is not cf["comb_a"]:
        cf["comb_a"].copy_(comb_a)
    if out_mode == "rs_eight_sync" and isinstance(mlp_b_or_p, torch.Tensor) and mlp_b_or_p is not cf["mlp_b_out"]:
        cf["mlp_b_out"].copy_(mlp_b_or_p)
    if res_b is not cf["res_b"]:
        cf["res_b"].copy_(res_b)
    if post_b is not cf["post_b"]:
        cf["post_b"].copy_(post_b)
    if comb_b is not cf["comb_b"]:
        cf["comb_b"].copy_(comb_b)


def _rs_early_woa_mode(
    decoder,
    layer_index: int,
    next_layer_index: int | None,
    *,
    policy: DeepSeek41TP3Policy | None = None,
) -> str:
    """Mirror ``decoder.py`` statically to determine whether ``layer_index`` prefetches ``wo_a``."""
    wg = getattr(decoder, "weight_gather", None)
    if wg is None or next_layer_index is None:
        return "none"
    layer = decoder.layers[layer_index]
    if not _wg_phased_enabled(wg, layer=layer, policy=policy):
        return "none"
    if not bool(getattr(layer, "early_woa_ffnb", False)):
        return "none"
    has_eng_work = bool(
        decoder.ffn_engram_overlaps.get(layer_index)
        or decoder.ffn_proj_weight_overlaps.get(layer_index)
        or decoder.ffn_engram_blk0_prefetches.get(layer_index)
    )
    if has_eng_work:
        return "none"
    if hasattr(wg, "wait_wob") and next_layer_index in getattr(wg, "replicated_wob", ()):
        return "rep"
    if (
        bool(getattr(layer, "early_woa_ffnb_nonrep", False))
        and hasattr(wg, "start_wo_a")
        and hasattr(wg, "wait_wo_a")
        and hasattr(wg, "assemble_wo_a_from_pending")
        and hasattr(wg, "start_wo_b_only")
        and hasattr(wg, "finish_wo_b_only")
        and hasattr(wg, "assemble_wo_weights")
    ):
        return "nonrep"
    return "none"


def _collective_output_spec(cr_op, device: torch.device) -> StageTensorSpec:
    inner = getattr(cr_op, "all_to_all", None) or getattr(cr_op, "gather", None) or getattr(cr_op, "reduce", None)
    if inner is not None and hasattr(inner, "output_layout"):
        shape, _, dtype = inner.output_layout
        return StageTensorSpec(tuple(shape), dtype, device)
    raise ValueError(f"cannot infer output StageTensorSpec for concurrent collective {type(cr_op).__name__}")


@dataclass(frozen=True)
class _EngramL1PayloadLayout:
    """Static schema for ``L0 -> L1`` Engram handoff slot ``eng_l1`` in row-sharded DMA.

    Stores only plain ``int``/``bool`` counts (never ``StageTensorSpec`` instances) so
    ``forward_metadata`` serialization during AOT compilation never replaces layout fields
    with ``FakeTensor``s and causes ``BindingMismatch`` on load-time guard checks.
    """

    n_chunks: int
    n_pw: int
    has_projected: bool
    n_blk0: int
    n_blk1: int
    use_gather: bool = True

    @property
    def is_empty(self) -> bool:
        return self.tensor_count == 0

    @property
    def tensor_count(self) -> int:
        return self.n_chunks + self.n_pw + (1 if self.has_projected else 0) + self.n_blk0 + self.n_blk1


def _infer_engram_l1_layout(
    decoder,
    device: torch.device,
    *,
    policy: DeepSeek41TP3Policy | None = None,
) -> tuple[_EngramL1PayloadLayout, tuple[StageTensorSpec, ...]]:
    if 1 not in decoder.engram_consumers:
        return _EngramL1PayloadLayout(0, 0, False, 0, 0), ()
    layer0 = decoder.layers[0]

    has_projected = 0 in decoder.engram_projects and decoder.engram_projects[0][0] == 1
    if has_projected:
        eng_proj_obj = decoder.engram_projects[0][1]
        proj_rows = int(
            getattr(eng_proj_obj, "mix_tokens", 0)
            or (2 * getattr(decoder, "shard_tokens", 0))
            or getattr(layer0, "tokens", 0)
            or (2 * decoder.half_tokens)
        )
        return (
            _EngramL1PayloadLayout(0, 0, True, 0, 0),
            (StageTensorSpec((proj_rows, 25600), torch.bfloat16, device),),
        )

    chunks = [
        _collective_output_spec(cr_part, device)
        for consumer, _prep, cr_part, _bound, _use_g in decoder.ffn_engram_overlaps.get(0, ())
        if consumer == 1
    ]
    pw_chunks = [
        _collective_output_spec(cr_pw, device)
        for _half, consumer, cr_pw, _eng, _bound in decoder.ffn_proj_weight_overlaps.get(0, ())
        if consumer == 1
    ]

    blk0_specs: tuple[StageTensorSpec, ...] = ()
    blk1_specs: tuple[StageTensorSpec, ...] = ()
    blk_prefs = [eng for consumer, eng in decoder.ffn_engram_blk0_prefetches.get(0, ()) if consumer == 1]
    if blk_prefs:
        eng_b = blk_prefs[0]
        cr_pb = getattr(eng_b, "cr_proj_block_packed", None)
        if cr_pb is not None and getattr(eng_b, "proj_stream_k", 1) > 1:
            if getattr(eng_b, "has_stream_dual_k6144", False):
                full_cols = int(eng_b.world_size * eng_b.local_cols)
                full_ktiles = int(eng_b.world_size * eng_b.proj_stream_k_tiles_local)
                blk_pair = (
                    StageTensorSpec((int(eng_b.proj_stream_block_out), full_cols), torch.uint8, device),
                    StageTensorSpec(
                        (1, int(eng_b.proj_stream_block_m_tiles), full_ktiles, 32, 4, 4), torch.uint8, device
                    ),
                )
            else:
                blk_pair = (_collective_output_spec(cr_pb, device),)
            blk0_specs = blk_pair
            early_woa_l0 = _rs_early_woa_mode(decoder, 0, 1, policy=policy) != "none"
            wg = getattr(decoder, "weight_gather", None)
            phased_next = _wg_phased_enabled(wg, layer=layer0, policy=policy)
            prefetch_next = wg is not None
            blk0_in_mla_b = bool(
                getattr(layer0, "engram_early_kconcat_prefetch", False)
                and getattr(layer0, "engram_dma_opt", False)
                and getattr(layer0, "row_shard_attention", False)
            )
            blk0_dma_only = (
                getattr(layer0, "engram_prefetch_blk0_mode_val", 0) == 3
                and not (prefetch_next and not phased_next)
                and not early_woa_l0
            )
            if blk0_in_mla_b and blk0_dma_only and not early_woa_l0 and getattr(eng_b, "proj_stream_k", 1) >= 2:
                blk1_specs = blk_pair

    use_gather = bool(decoder.engram_consumers[1][1])
    layout = _EngramL1PayloadLayout(
        len(chunks), len(pw_chunks), False, len(blk0_specs), len(blk1_specs), use_gather=use_gather
    )
    specs = (*chunks, *pw_chunks, *blk0_specs, *blk1_specs)
    return layout, specs


def _pack_engram_l1_state(st: dict, layout: _EngramL1PayloadLayout) -> tuple[torch.Tensor, ...]:
    if layout.is_empty:
        return ()
    if layout.has_projected:
        return (st["projected"],)
    out: list[torch.Tensor] = list(st["chunks"])
    out.extend(st.get("proj_weight_chunks", ()))
    if layout.n_blk0:
        b0 = st["prefetched_blk0"]
        out.extend(b0 if isinstance(b0, tuple) else (b0,))
    if layout.n_blk1:
        b1 = st["prefetched_blk1"]
        out.extend(b1 if isinstance(b1, tuple) else (b1,))
    return tuple(out)


def _unpack_engram_l1_state(args: tuple, pos: int, layout: _EngramL1PayloadLayout) -> tuple[dict, int]:
    if layout.is_empty:
        return {}, pos
    if layout.has_projected:
        return {"engram_projected": args[pos]}, pos + 1
    n_c = layout.n_chunks
    chunks = list(args[pos : pos + n_c])
    cur = pos + n_c
    pw = None
    if layout.n_pw:
        n_pw = layout.n_pw
        pw = list(args[cur : cur + n_pw])
        cur += n_pw
    blk0 = None
    if layout.n_blk0:
        n_b0 = layout.n_blk0
        blk0 = args[cur] if n_b0 == 1 else tuple(args[cur : cur + n_b0])
        cur += n_b0
    blk1 = None
    if layout.n_blk1:
        n_b1 = layout.n_blk1
        blk1 = args[cur] if n_b1 == 1 else tuple(args[cur : cur + n_b1])
        cur += n_b1
    if layout.use_gather:
        res: dict[str, object] = {"engram_gathered": chunks}
    else:
        res = {"engram_projected": torch.cat(chunks, dim=0).view(-1, 25600)}
    if pw is not None:
        res["engram_proj_weight_chunks"] = pw
    if blk0 is not None:
        res["engram_prefetched_blk0"] = blk0
    if blk1 is not None:
        res["engram_prefetched_blk1"] = blk1
    return res, cur


class _RowShardStemStage:
    """Row-sharded DMA stem: ``batch.validate + batch.begin + embed + window_metadata + shard_inputs + L0``."""

    def __init__(
        self,
        gen: PreparedGeneration,
        *,
        rs_carry_layout: _RowShardCarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        shard_layout: _ShardInputsLayout | None,
        l0_out_mode: str,
        has_wg: bool,
        wg_alloc_woa: bool,
        l0_early_woa_out: bool,
        eng_l1_layout: _EngramL1PayloadLayout,
        has_raw_history: bool,
    ):
        self.batch = gen.batch
        self.validation = gen.validation
        self.decoder = gen.decoder
        self._publish_grammar = bool(
            gen.sample and getattr(gen.batch.requests, "grammar_delivery", None) is not None
        )
        self._rows = int(gen._rows)
        self.sequence = gen.sequence
        self.layer0 = gen.decoder.layers[0]
        self.has_image_mask = bool(geom_layout.has_image_mask)
        self.rs_carry_layout = rs_carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.shard_layout = shard_layout
        self.l0_out_mode = l0_out_mode
        self.has_wg = bool(has_wg)
        self.wg_alloc_woa = bool(wg_alloc_woa)
        self.l0_early_woa_out = bool(l0_early_woa_out)
        self.eng_l1_layout = eng_l1_layout
        self.has_raw_history = bool(has_raw_history)
        dec = gen.decoder
        enc_count = len(dec.layers) if dec.encoder_only else int(dec.weights.config.decoder_start)
        self.enc_count = int(enc_count)
        self.eng1_expected_chunks = int(dec.engram_consumers[1][0]) if 1 in dec.engram_consumers else None
        self.l0_ffn_engram_overlaps = tuple(
            (prep, cr_p, bound, use_g)
            for c, prep, cr_p, bound, use_g in dec.ffn_engram_overlaps.get(0, ())
            if c == 1 and self.eng1_expected_chunks is not None
        )
        self.l0_ffn_pw_overlaps = tuple(
            (half_idx, cr_pw, eng_pw, bound)
            for half_idx, c, cr_pw, eng_pw, bound in dec.ffn_proj_weight_overlaps.get(0, ())
            if c == 1 and self.eng1_expected_chunks is not None
        )
        self.l0_ffn_blk0_prefetches = tuple(
            eng_b0
            for c, eng_b0 in dec.ffn_engram_blk0_prefetches.get(0, ())
            if c == 1 and self.eng1_expected_chunks is not None
        )
        ep0 = dec.engram_projects.get(0)
        self.l0_engram_project = (
            ep0[1] if (ep0 is not None and ep0[0] == 1 and self.eng1_expected_chunks is not None) else None
        )

    def __call__(self):
        validation, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation), present=present)
        if self._publish_grammar:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[: self._rows],
                b.row_generations[: self._rows],
                b.live_rows,
                self.sequence,
            )
        decoder = self.decoder
        token_scale = getattr(metadata, "steering_scale", None)
        if getattr(decoder.weights, "steering", None) is not None and token_scale is None:
            raise ValueError("steering-enabled decoder requires per-token scale metadata")
        dev = metadata.token_ids.device

        defer_l15_publish = bool(getattr(decoder, "defer_l15_engram_publish", False))
        if defer_l15_publish:
            raw_history = decoder.table_requests.publish_first_layer(metadata)
        else:
            raw_history = decoder.table_requests(metadata)

        weight_gather = getattr(decoder, "weight_gather", None)
        weight_channel_token = None
        cur_pending_w = None
        if weight_gather is not None:
            weight_channel_token = torch.empty(1, dtype=torch.int32, device=dev)
            start_l0 = getattr(weight_gather, "start_qb", None)
            if start_l0 is None:
                start_l0 = weight_gather.start_all
            cur_pending_w = start_l0(0, [metadata.token_ids], channel_token=weight_channel_token)

        has_image_mask = self.has_image_mask
        incoming, pre_mix = _unpack_embed_incoming(decoder, metadata)
        indices = decoder.window_metadata(metadata)

        shard_inputs = None
        if getattr(decoder, "row_shard_attention", False) and isinstance(indices, AttentionGeometry):
            ra, rb = decoder.shard_rows_a, decoder.shard_rows_b
            rank_slot = getattr(decoder, "_shard_rank", None)
            if getattr(decoder, "is_asym_row_shard", False):
                h_s = decoder.half_tokens
                s0_s = decoder._rank_row_offset
                st_s = decoder.shard_tokens

                def _shard_pair(tensor, *, realized=False):
                    base = tensor if realized else torch.ops.flare.snapshot(tensor)
                    return base[s0_s : s0_s + st_s], base[h_s + s0_s : h_s + s0_s + st_s]

            elif rank_slot is not None:
                rank_h = rank_slot.handle
                world_s = decoder.world_size
                st_s = decoder.shard_tokens

                def _shard_pair(tensor, *, realized=False):
                    base = tensor if realized else torch.ops.flare.snapshot(tensor)
                    v = base.view(2, world_s, st_s, *tensor.shape[1:])
                    return v[0].select(0, rank_h), v[1].select(0, rank_h)

            else:
                def _shard_pair(tensor, *, realized=False):
                    return torch.index_select(tensor, 0, ra), torch.index_select(tensor, 0, rb)

            angles_realized = bool(getattr(indices, "angles_realized", False))
            sh_angles = {
                key: _shard_pair(val, realized=angles_realized)
                for key, val in (indices.angles or {}).items()
                if key[1] == 0
            }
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
                if not _compressed_mla_supports_request_ids():
                    sh_pt = (
                        torch.index_select(metadata.token_page_table, 0, ra),
                        torch.index_select(metadata.token_page_table, 0, rb),
                    )
                active_a = r2.lengths[: decoder.half_tokens].amax().view(1)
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

        deferred_src_b = None

        image_mask = torch.ops.flare.snapshot(metadata.token_ids >= 129280) if has_image_mask else None

        rs_carry = self.rs_carry_layout.allocate(dev)
        cf = _rs_carry_unpack(rs_carry, self.rs_carry_layout)
        wg_a: tuple[torch.Tensor, ...] = ()
        wg_b: tuple[torch.Tensor, ...] = ()
        out_next_qb = None
        out_next_woa = None
        if self.has_wg and weight_gather is not None:
            qb_a = weight_gather.allocate_qb_buffers(dev)
            qb_b = weight_gather.allocate_qb_buffers(dev)
            if self.wg_alloc_woa:
                woa_a = weight_gather.allocate_woa_buffers(dev)
                woa_b = weight_gather.allocate_woa_buffers(dev)
                wg_a = (*qb_a, *woa_a)
                wg_b = (*qb_b, *woa_b)
                if self.l0_early_woa_out:
                    out_next_woa = woa_a
            else:
                wg_a = qb_a
                wg_b = qb_b
            out_next_qb = qb_a

        eng1_state = (
            {
                "partial": None,
                "chunks": [],
                "proj_weight_chunks": [],
                "expected_chunks": self.eng1_expected_chunks,
            }
            if self.eng1_expected_chunks is not None
            else None
        )
        ffn_engram_overlaps = (
            tuple((prep, cr_p, bound, eng1_state, use_g) for prep, cr_p, bound, use_g in self.l0_ffn_engram_overlaps)
            if len(self.l0_ffn_engram_overlaps) > 0
            else None
        )
        ffn_pw_overlaps = (
            tuple((half_idx, cr_pw, eng_pw, bound, eng1_state) for half_idx, cr_pw, eng_pw, bound in self.l0_ffn_pw_overlaps)
            if len(self.l0_ffn_pw_overlaps) > 0
            else None
        )
        ffn_blk0_prefetches = (
            tuple((eng_b0, eng1_state) for eng_b0 in self.l0_ffn_blk0_prefetches)
            if len(self.l0_ffn_blk0_prefetches) > 0
            else None
        )
        engram_project = (self.l0_engram_project, eng1_state) if self.l0_engram_project is not None else None

        layer0 = self.layer0
        layer0_kw: dict[str, object] = {
            "out_mlp_a": cf["mlp_a"],
            "out_mlp_b_src": (
                (cf["partial_b_0"], cf["partial_b_1"])
                if self.rs_carry_layout.uses_non_zero_copy_paced
                else cf["partial_b"]
            ),
            "out_mlp_b_dst": cf["mlp_b_out"],
        }
        if shard_inputs is not None:
            layer0_kw["shard_inputs"] = shard_inputs
        if deferred_src_b is not None:
            layer0_kw["deferred_src_b"] = deferred_src_b
        if ffn_engram_overlaps:
            layer0_kw["ffn_engram_overlaps"] = ffn_engram_overlaps
        if ffn_pw_overlaps:
            layer0_kw["ffn_proj_weight_overlaps"] = ffn_pw_overlaps
        if ffn_blk0_prefetches:
            layer0_kw["ffn_engram_blk0_prefetches"] = ffn_blk0_prefetches
        if engram_project is not None:
            layer0_kw["engram_project"] = engram_project
        if self.has_wg and weight_gather is not None:
            decoder_start = decoder.weights.config.decoder_start
            next_idx = 1 if (decoder_start is None or 1 < decoder_start) else None
            layer0_kw.update(
                weight_gather=weight_gather,
                attn_weights=None,
                pending_attn_weights=cur_pending_w,
                next_layer_index=next_idx,
                weight_channel_token=weight_channel_token,
                weight_handoff=[] if next_idx is not None else None,
                out_next_qb=out_next_qb,
                out_next_woa=out_next_woa,
            )

        incoming, pre_mix, _, _ = layer0(
            incoming,
            pre_mix,
            metadata,
            indices,
            ((None, None), None, None),
            image_mask=image_mask,
            token_scale=token_scale,
            **layer0_kw,
        )
        _rs_store_outgoing(incoming, pre_mix, cf, out_mode=self.l0_out_mode)

        if defer_l15_publish:
            l15_anchor = next((t for t in incoming if isinstance(t, torch.Tensor)), None)
            decoder.table_requests.publish_remaining_layers(metadata, raw_history, anchor=l15_anchor)
            l15_release = (
                decoder.table_requests.release_anchor()
                if hasattr(decoder.table_requests, "release_anchor")
                else None
            )
            if isinstance(l15_anchor, torch.Tensor) and isinstance(l15_release, torch.Tensor):
                _engram_order_after([l15_anchor], [l15_release])

        s_tok = self.rs_carry_layout.shard_tokens
        rs_sel = (
            torch.empty((s_tok, 512), dtype=torch.int32, device=dev),
            torch.empty((s_tok, 512), dtype=torch.int32, device=dev),
        )

        out: list[torch.Tensor] = list(rs_carry)
        out.extend(_pack_metadata(metadata, self.meta_layout))
        out.extend(_pack_geometry(indices, image_mask, self.geom_layout))
        if self.shard_layout is not None and shard_inputs is not None:
            out.extend(_pack_shard_inputs(shard_inputs, self.shard_layout))
        if self.has_raw_history and raw_history is not None:
            out.append(raw_history)
        out.extend(rs_sel)
        if self.has_wg and weight_channel_token is not None:
            out.append(weight_channel_token)
            out.extend(wg_a)
            out.extend(wg_b)
        if not self.eng_l1_layout.is_empty:
            out.extend(_pack_engram_l1_state(eng1_state, self.eng_l1_layout))
        return tuple(out)


class _RowShardLayerStage:
    """Reusable single-layer row-sharded DMA encoder stage (``writes=()``, ``isolate_outputs=False``)."""

    def __init__(
        self,
        layer,
        *,
        bound_wg,
        prev_cr_mlp_1a,
        prev_cr_mlp_1b,
        rs_carry_layout: _RowShardCarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        shard_layout: _ShardInputsLayout | None,
        in_mode: str,
        out_mode: str,
        prev_defer_mlp_b: bool,
        prev_pace_mlp_b: bool,
        prev_pace_mlp_b_zero_copy: bool,
        has_wg: bool,
        wg_has_woa_slots: bool,
        has_next_wg: bool,
        has_early_woa_in: bool,
        cur_woa_waited: bool,
        early_woa_out: bool,
        eng_l1_layout: _EngramL1PayloadLayout | None,
    ):
        self.layer = layer
        self.bound_wg = bound_wg
        self.prev_cr_mlp_1a = prev_cr_mlp_1a
        self.prev_cr_mlp_1b = prev_cr_mlp_1b
        self.rs_carry_layout = rs_carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.shard_layout = shard_layout
        self.in_mode = in_mode
        self.out_mode = out_mode
        self.prev_defer_mlp_b = bool(prev_defer_mlp_b)
        self.prev_pace_mlp_b = bool(prev_pace_mlp_b)
        self.prev_pace_mlp_b_zero_copy = bool(prev_pace_mlp_b_zero_copy)
        self.has_wg = bool(has_wg)
        self.wg_has_woa_slots = bool(wg_has_woa_slots)
        self.has_next_wg = bool(has_next_wg)
        self.has_early_woa_in = bool(has_early_woa_in)
        self.cur_woa_waited = bool(cur_woa_waited)
        self.early_woa_out = bool(early_woa_out)
        self.eng_l1_layout = eng_l1_layout

    def __call__(self, *args):
        pos = 0
        n_rs = self.rs_carry_layout.tensor_count
        rs_carry = args[pos : pos + n_rs]
        pos += n_rs
        cf = _rs_carry_unpack(rs_carry, self.rs_carry_layout)
        metadata, pos = _unpack_metadata(args, pos, self.meta_layout)
        indices, image_mask, pos = _unpack_geometry(args, pos, self.geom_layout)
        shard_inputs = None
        if self.shard_layout is not None:
            shard_inputs, pos = _unpack_shard_inputs(args, pos, self.shard_layout)

        sel_a_dst, sel_b_dst = args[pos], args[pos + 1]
        pos += 2

        weight_channel_token = None
        cur_attn_weights = None
        out_next_qb = None
        out_next_woa = None
        if self.has_wg:
            weight_channel_token = args[pos]
            pos += 1
            wg_len = 4 if self.wg_has_woa_slots else 2
            cur_wg = args[pos : pos + wg_len]
            pos += wg_len
            nxt_wg = args[pos : pos + wg_len] if self.has_next_wg else None
            if self.has_next_wg:
                pos += wg_len
            cur_attn_weights = self.bound_wg.make_cur_phased_qb(
                cur_wg[0],
                cur_wg[1],
                woa_vals=cur_wg[2] if (self.has_early_woa_in and self.wg_has_woa_slots) else None,
                woa_sc=cur_wg[3] if (self.has_early_woa_in and self.wg_has_woa_slots) else None,
                woa_waited=self.cur_woa_waited,
            )
            if self.has_next_wg and nxt_wg is not None:
                out_next_qb = (nxt_wg[0], nxt_wg[1])
                if self.early_woa_out and self.wg_has_woa_slots:
                    out_next_woa = (nxt_wg[2], nxt_wg[3])

        eng_kw: dict[str, object] = {}
        if self.eng_l1_layout is not None and not self.eng_l1_layout.is_empty:
            eng_kw, pos = _unpack_engram_l1_state(args, pos, self.eng_l1_layout)

        incoming, pre_mix = _rs_reconstruct_incoming(
            cf,
            in_mode=self.in_mode,
            prev_pace_mlp_b=self.prev_pace_mlp_b,
            prev_pace_mlp_b_zero_copy=self.prev_pace_mlp_b_zero_copy,
            prev_cr_mlp_1a=self.prev_cr_mlp_1a,
            prev_cr_mlp_1b=self.prev_cr_mlp_1b,
        )

        layer_kw: dict[str, object] = {
            "out_mlp_a": cf["mlp_a"],
            "out_mlp_b_src": (
                (cf["partial_b_0"], cf["partial_b_1"])
                if self.rs_carry_layout.uses_non_zero_copy_paced
                else cf["partial_b"]
            ),
            "out_mlp_b_dst": cf["mlp_b_out"],
            **eng_kw,
        }
        if shard_inputs is not None:
            layer_kw["shard_inputs"] = shard_inputs
        if self.has_wg:
            layer_kw.update(
                weight_gather=self.bound_wg,
                attn_weights=cur_attn_weights,
                pending_attn_weights=None,
                next_layer_index=BOUND_NEXT_LAYER if self.has_next_wg else None,
                weight_channel_token=weight_channel_token,
                weight_handoff=[] if self.has_next_wg else None,
                out_next_qb=out_next_qb,
                out_next_woa=out_next_woa,
            )

        out_incoming, out_mix, _, new_selection = self.layer(
            incoming,
            pre_mix,
            metadata,
            indices,
            ((sel_a_dst, sel_b_dst), None, None),
            image_mask=image_mask,
            token_scale=metadata.steering_scale,
            **layer_kw,
        )
        _rs_store_outgoing(out_incoming, out_mix, cf, out_mode=self.out_mode)

        if new_selection is not None and isinstance(new_selection[0], tuple):
            new_sel_a, new_sel_b = new_selection[0]
            if new_sel_a is not None and new_sel_a is not sel_a_dst:
                sel_a_dst.copy_(new_sel_a)
            if new_sel_b is not None and new_sel_b is not sel_b_dst:
                sel_b_dst.copy_(new_sel_b)

        return None


class _RowShardEngramPairStage:
    """Fused two-layer row-sharded stage (e.g. ``L13 + L14``) keeping Engram A2A/blk0/1 stage-local."""

    def __init__(
        self,
        layer_a,
        layer_b,
        *,
        bound_wg_a,
        bound_wg_b,
        prev_cr_mlp_1a,
        prev_cr_mlp_1b,
        rs_carry_layout: _RowShardCarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        shard_layout: _ShardInputsLayout | None,
        in_mode_a: str,
        out_mode_b: str,
        prev_defer_mlp_b: bool,
        prev_pace_mlp_b: bool,
        prev_pace_mlp_b_zero_copy: bool,
        has_wg: bool,
        wg_has_woa_slots: bool,
        has_next_wg_b: bool,
        has_early_woa_in_a: bool,
        cur_woa_waited_a: bool,
        early_woa_out_a: bool,
        early_woa_out_b: bool,
        ffn_engram_overlaps_a: tuple,
        ffn_pw_overlaps_a: tuple,
        ffn_blk0_prefetches_a: tuple,
        engram_project_a,
        expected_chunks_b: int,
        use_gather_b: bool,
    ):
        self.layer_a = layer_a
        self.layer_b = layer_b
        self.bound_wg_a = bound_wg_a
        self.bound_wg_b = bound_wg_b
        self.prev_cr_mlp_1a = prev_cr_mlp_1a
        self.prev_cr_mlp_1b = prev_cr_mlp_1b
        self.rs_carry_layout = rs_carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.shard_layout = shard_layout
        self.in_mode_a = in_mode_a
        self.out_mode_b = out_mode_b
        self.prev_defer_mlp_b = bool(prev_defer_mlp_b)
        self.prev_pace_mlp_b = bool(prev_pace_mlp_b)
        self.prev_pace_mlp_b_zero_copy = bool(prev_pace_mlp_b_zero_copy)
        self.has_wg = bool(has_wg)
        self.wg_has_woa_slots = bool(wg_has_woa_slots)
        self.has_next_wg_b = bool(has_next_wg_b)
        self.has_early_woa_in_a = bool(has_early_woa_in_a)
        self.cur_woa_waited_a = bool(cur_woa_waited_a)
        self.early_woa_out_a = bool(early_woa_out_a)
        self.early_woa_out_b = bool(early_woa_out_b)
        self.ffn_engram_overlaps_a = ffn_engram_overlaps_a
        self.ffn_pw_overlaps_a = ffn_pw_overlaps_a
        self.ffn_blk0_prefetches_a = ffn_blk0_prefetches_a
        self.engram_project_a = engram_project_a
        self.expected_chunks_b = int(expected_chunks_b)
        self.use_gather_b = bool(use_gather_b)

    def __call__(self, *args):
        pos = 0
        n_rs = self.rs_carry_layout.tensor_count
        rs_carry = args[pos : pos + n_rs]
        pos += n_rs
        cf = _rs_carry_unpack(rs_carry, self.rs_carry_layout)
        metadata, pos = _unpack_metadata(args, pos, self.meta_layout)
        indices, image_mask, pos = _unpack_geometry(args, pos, self.geom_layout)
        shard_inputs = None
        if self.shard_layout is not None:
            shard_inputs, pos = _unpack_shard_inputs(args, pos, self.shard_layout)

        sel_a_dst, sel_b_dst = args[pos], args[pos + 1]
        pos += 2

        weight_channel_token = None
        cur_wg = mid_wg = None
        if self.has_wg:
            weight_channel_token = args[pos]
            pos += 1
            wg_len = 4 if self.wg_has_woa_slots else 2
            cur_wg = args[pos : pos + wg_len]
            pos += wg_len
            mid_wg = args[pos : pos + wg_len]
            pos += wg_len

        incoming, pre_mix = _rs_reconstruct_incoming(
            cf,
            in_mode=self.in_mode_a,
            prev_pace_mlp_b=self.prev_pace_mlp_b,
            prev_pace_mlp_b_zero_copy=self.prev_pace_mlp_b_zero_copy,
            prev_cr_mlp_1a=self.prev_cr_mlp_1a,
            prev_cr_mlp_1b=self.prev_cr_mlp_1b,
        )

        eng_state = {
            "partial": None,
            "chunks": [],
            "proj_weight_chunks": [],
            "expected_chunks": self.expected_chunks_b,
        }
        ffn_eng_a = (
            tuple((prep, cr_p, bound, eng_state, use_g) for prep, cr_p, bound, use_g in self.ffn_engram_overlaps_a)
            if self.ffn_engram_overlaps_a
            else None
        )
        ffn_pw_a = (
            tuple((half_idx, cr_pw, eng_pw, bound, eng_state) for half_idx, cr_pw, eng_pw, bound in self.ffn_pw_overlaps_a)
            if self.ffn_pw_overlaps_a
            else None
        )
        ffn_blk0_a = (
            tuple((eng_b0, eng_state) for eng_b0 in self.ffn_blk0_prefetches_a)
            if self.ffn_blk0_prefetches_a
            else None
        )
        eng_proj_a = (self.engram_project_a, eng_state) if self.engram_project_a is not None else None

        kw_a: dict[str, object] = {
            "out_mlp_a": cf["mlp_a"],
            "out_mlp_b_src": (
                (cf["partial_b_0"], cf["partial_b_1"])
                if self.rs_carry_layout.uses_non_zero_copy_paced
                else cf["partial_b"]
            ),
            "out_mlp_b_dst": cf["mlp_b_out"],
        }
        if shard_inputs is not None:
            kw_a["shard_inputs"] = shard_inputs
        if ffn_eng_a:
            kw_a["ffn_engram_overlaps"] = ffn_eng_a
        if ffn_pw_a:
            kw_a["ffn_proj_weight_overlaps"] = ffn_pw_a
        if ffn_blk0_a:
            kw_a["ffn_engram_blk0_prefetches"] = ffn_blk0_a
        if eng_proj_a is not None:
            kw_a["engram_project"] = eng_proj_a
        if self.has_wg:
            cur_attn_a = self.bound_wg_a.make_cur_phased_qb(
                cur_wg[0],
                cur_wg[1],
                woa_vals=cur_wg[2] if (self.has_early_woa_in_a and self.wg_has_woa_slots) else None,
                woa_sc=cur_wg[3] if (self.has_early_woa_in_a and self.wg_has_woa_slots) else None,
                woa_waited=self.cur_woa_waited_a,
            )
            kw_a.update(
                weight_gather=self.bound_wg_a,
                attn_weights=cur_attn_a,
                pending_attn_weights=None,
                next_layer_index=BOUND_NEXT_LAYER,
                weight_channel_token=weight_channel_token,
                weight_handoff=[],
                out_next_qb=(mid_wg[0], mid_wg[1]),
                out_next_woa=(mid_wg[2], mid_wg[3]) if (self.early_woa_out_a and self.wg_has_woa_slots) else None,
            )

        incoming, pre_mix, _, selection = self.layer_a(
            incoming,
            pre_mix,
            metadata,
            indices,
            ((sel_a_dst, sel_b_dst), None, None),
            image_mask=image_mask,
            token_scale=metadata.steering_scale,
            **kw_a,
        )

        kw_b: dict[str, object] = {
            "out_mlp_a": cf["mlp_a"],
            "out_mlp_b_src": (
                (cf["partial_b_0"], cf["partial_b_1"])
                if self.rs_carry_layout.uses_non_zero_copy_paced
                else cf["partial_b"]
            ),
            "out_mlp_b_dst": cf["mlp_b_out"],
        }
        if shard_inputs is not None:
            kw_b["shard_inputs"] = shard_inputs
        if "projected" in eng_state:
            kw_b["engram_projected"] = eng_state["projected"]
        elif self.use_gather_b:
            kw_b["engram_gathered"] = eng_state["chunks"]
        elif eng_state["chunks"]:
            kw_b["engram_projected"] = torch.cat(eng_state["chunks"], dim=0).view(incoming[0].shape[0], 25600)
        if eng_state.get("proj_weight_chunks"):
            kw_b["engram_proj_weight_chunks"] = eng_state["proj_weight_chunks"]
        if eng_state.get("prefetched_blk0") is not None:
            kw_b["engram_prefetched_blk0"] = eng_state["prefetched_blk0"]
        if eng_state.get("prefetched_blk1") is not None:
            kw_b["engram_prefetched_blk1"] = eng_state["prefetched_blk1"]

        if self.has_wg:
            cur_attn_b = self.bound_wg_b.make_cur_phased_qb(
                mid_wg[0],
                mid_wg[1],
                woa_vals=mid_wg[2] if (self.early_woa_out_a and self.wg_has_woa_slots) else None,
                woa_sc=mid_wg[3] if (self.early_woa_out_a and self.wg_has_woa_slots) else None,
                woa_waited=bool(self.bound_wg_b._cur.static_wob is not None),
            )
            kw_b.update(
                weight_gather=self.bound_wg_b,
                attn_weights=cur_attn_b,
                pending_attn_weights=None,
                next_layer_index=BOUND_NEXT_LAYER if self.has_next_wg_b else None,
                weight_channel_token=weight_channel_token,
                weight_handoff=[] if self.has_next_wg_b else None,
                out_next_qb=(cur_wg[0], cur_wg[1]) if self.has_next_wg_b else None,
                out_next_woa=(cur_wg[2], cur_wg[3])
                if (self.has_next_wg_b and self.early_woa_out_b and self.wg_has_woa_slots)
                else None,
            )

        out_incoming, out_mix, _, new_selection = self.layer_b(
            incoming,
            pre_mix,
            metadata,
            indices,
            selection,
            image_mask=image_mask,
            token_scale=metadata.steering_scale,
            **kw_b,
        )
        _rs_store_outgoing(out_incoming, out_mix, cf, out_mode=self.out_mode_b)

        if new_selection is not None and isinstance(new_selection[0], tuple):
            new_sel_a, new_sel_b = new_selection[0]
            if new_sel_a is not None and new_sel_a is not sel_a_dst:
                sel_a_dst.copy_(new_sel_a)
            if new_sel_b is not None and new_sel_b is not sel_b_dst:
                sel_b_dst.copy_(new_sel_b)

        return None


class _RowShardEncoderOnlyTailStage:
    """Tail stage for ``encoder_only=True`` row-sharded prefills (``prefill6144..18432``)."""

    def __init__(
        self,
        gen: PreparedGeneration,
        *,
        rs_carry_layout: _RowShardCarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        in_mode: str,
        prev_pace_mlp_b: bool,
        prev_pace_mlp_b_zero_copy: bool,
        prev_cr_mlp_1a,
        prev_cr_mlp_1b,
        has_raw_history: bool,
    ):
        self.encoder_boundary = gen.decoder.encoder_boundary
        self.table_requests = gen.decoder.table_requests
        self.batch = gen.batch
        self.completion = gen.completion
        self.rs_carry_layout = rs_carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.in_mode = in_mode
        self.prev_pace_mlp_b = bool(prev_pace_mlp_b)
        self.prev_pace_mlp_b_zero_copy = bool(prev_pace_mlp_b_zero_copy)
        self.prev_cr_mlp_1a = prev_cr_mlp_1a
        self.prev_cr_mlp_1b = prev_cr_mlp_1b
        self.has_raw_history = bool(has_raw_history)

    def __call__(self, *args):
        pos = 0
        n_rs = self.rs_carry_layout.tensor_count
        rs_carry = args[pos : pos + n_rs]
        pos += n_rs
        cf = _rs_carry_unpack(rs_carry, self.rs_carry_layout)
        metadata, pos = _unpack_metadata(args, pos, self.meta_layout)
        indices, _, pos = _unpack_geometry(args, pos, self.geom_layout)
        raw_history = args[pos] if self.has_raw_history else None

        incoming, pre_mix = _rs_reconstruct_incoming(
            cf,
            in_mode=self.in_mode,
            prev_pace_mlp_b=self.prev_pace_mlp_b,
            prev_pace_mlp_b_zero_copy=self.prev_pace_mlp_b_zero_copy,
            prev_cr_mlp_1a=self.prev_cr_mlp_1a,
            prev_cr_mlp_1b=self.prev_cr_mlp_1b,
        )
        self.encoder_boundary(incoming, pre_mix, metadata, indices)
        if raw_history is not None:
            self.table_requests.commit(metadata.lengths, raw_history, metadata)
        self.batch.finish(metadata)
        self.completion.record_completion()


class _RowShardBoundaryStage:
    """Boundary stage at L20.boundary for packed row-sharded prefills."""

    def __init__(
        self,
        gen: PreparedGeneration,
        *,
        rs_carry_layout: _RowShardCarryLayout,
        meta_layout: _MetadataLayout,
        geom_layout: _GeometryLayout,
        in_mode: str,
        prev_pace_mlp_b: bool,
        prev_pace_mlp_b_zero_copy: bool,
        prev_cr_mlp_1a,
        prev_cr_mlp_1b,
        has_raw_history: bool,
        suffix_carry_layout: _CarryLayout,
        suffix_meta_layout: _MetadataLayout,
        suffix_geom_layout: _GeometryLayout,
        suffix_has_selection: bool,
        suffix_has_candidates: bool,
        suffix_candidate_width: int,
        suffix_has_aux: bool,
    ):
        self.gen = gen
        self.rs_carry_layout = rs_carry_layout
        self.meta_layout = meta_layout
        self.geom_layout = geom_layout
        self.in_mode = in_mode
        self.prev_pace_mlp_b = bool(prev_pace_mlp_b)
        self.prev_pace_mlp_b_zero_copy = bool(prev_pace_mlp_b_zero_copy)
        self.prev_cr_mlp_1a = prev_cr_mlp_1a
        self.prev_cr_mlp_1b = prev_cr_mlp_1b
        self.has_raw_history = bool(has_raw_history)
        self.suffix_carry_layout = suffix_carry_layout
        self.suffix_meta_layout = suffix_meta_layout
        self.suffix_geom_layout = suffix_geom_layout
        self.suffix_has_selection = bool(suffix_has_selection)
        self.suffix_has_candidates = bool(suffix_has_candidates)
        self.suffix_candidate_width = int(suffix_candidate_width)
        self.suffix_has_aux = bool(suffix_has_aux)

    def __call__(self, *args):
        g = self.gen
        decoder = g.decoder
        decoder_start = decoder.weights.config.decoder_start
        layer20 = decoder.layers[decoder_start]

        pos = 0
        n_rs = self.rs_carry_layout.tensor_count
        rs_carry = args[pos : pos + n_rs]
        pos += n_rs
        cf = _rs_carry_unpack(rs_carry, self.rs_carry_layout)
        source_metadata, pos = _unpack_metadata(args, pos, self.meta_layout)
        enc_indices, _, pos = _unpack_geometry(args, pos, self.geom_layout)
        raw_history = args[pos] if self.has_raw_history else None

        incoming, pre_mix = _rs_reconstruct_incoming(
            cf,
            in_mode=self.in_mode,
            prev_pace_mlp_b=self.prev_pace_mlp_b,
            prev_pace_mlp_b_zero_copy=self.prev_pace_mlp_b_zero_copy,
            prev_cr_mlp_1a=self.prev_cr_mlp_1a,
            prev_cr_mlp_1b=self.prev_cr_mlp_1b,
        )
        token_scale = source_metadata.steering_scale
        suffix, state, attn_mix = layer20.boundary(
            incoming, pre_mix, source_metadata, enc_indices, layer20.attention.selectors[0]
        )
        suffix_metadata = suffix.metadata
        if token_scale is not None:
            suffix_metadata = replace(suffix_metadata, steering_scale=suffix.gather(token_scale))
        suffix_indices = decoder.suffix_window_metadata(suffix_metadata, replay_start=suffix.replay_start)
        has_image_mask = self.suffix_geom_layout.has_image_mask
        suffix_image_mask = torch.ops.flare.snapshot(suffix_metadata.token_ids >= 129280) if has_image_mask else None

        if raw_history is not None:
            decoder.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
        g.batch.finish(source_metadata)

        dev = suffix_metadata.token_ids.device
        s_carry_a = self.suffix_carry_layout.allocate(dev)
        s_carry_b = self.suffix_carry_layout.allocate(dev)
        out: list[torch.Tensor] = [state[0], state[1], state[2], state[3], attn_mix]
        out.extend(s_carry_a)
        out.extend(s_carry_b)
        out.extend(_pack_metadata(suffix_metadata, self.suffix_meta_layout))
        out.extend(_pack_geometry(suffix_indices, suffix_image_mask, self.suffix_geom_layout))
        out.append(suffix.live)
        if self.suffix_has_selection:
            s_tok = self.suffix_carry_layout.tokens
            out.append(torch.empty((s_tok, 512), dtype=torch.int32, device=dev))
            if self.suffix_has_candidates:
                out.append(torch.empty((s_tok, self.suffix_candidate_width), dtype=torch.int32, device=dev))
                out.append(torch.empty((s_tok,), dtype=torch.int32, device=dev))
        if self.suffix_has_aux:
            n_aux = len(decoder.aux_layers)
            s_tok = self.suffix_carry_layout.tokens
            out.append(torch.empty((n_aux, s_tok, self.suffix_carry_layout.hidden), dtype=torch.bfloat16, device=dev))
        return tuple(out)


class _RowShardMonolithicEncoderBoundaryStage:
    """Fallback non-staged encoder + boundary when ``C > policy.prefill.staged_row_shard_max_tokens``
    so ``terminal_prefill{C}`` STILL shares ``suffix128``.
    """

    def __init__(
        self,
        gen: PreparedGeneration,
        *,
        suffix_carry_layout: _CarryLayout,
        suffix_meta_layout: _MetadataLayout,
        suffix_geom_layout: _GeometryLayout,
        suffix_has_selection: bool,
        suffix_has_candidates: bool,
        suffix_candidate_width: int,
        suffix_has_aux: bool,
    ):
        self.gen = gen
        self.suffix_carry_layout = suffix_carry_layout
        self.suffix_meta_layout = suffix_meta_layout
        self.suffix_geom_layout = suffix_geom_layout
        self.suffix_has_selection = bool(suffix_has_selection)
        self.suffix_has_candidates = bool(suffix_has_candidates)
        self.suffix_candidate_width = int(suffix_candidate_width)
        self.suffix_has_aux = bool(suffix_has_aux)
        self._publish_grammar = bool(
            gen.sample and getattr(gen.batch.requests, "grammar_delivery", None) is not None
        )

    def __call__(self):
        g = self.gen
        decoder = g.decoder
        decoder_start = decoder.weights.config.decoder_start
        validation, present = g.batch.validate()
        source_metadata = g.batch.begin(g.validation(validation), present=present)
        if self._publish_grammar:
            b = g.batch.inputs
            publish_single_token_grammar_proposals(
                g.batch.requests,
                b.row_slot_ids[: g._rows],
                b.row_generations[: g._rows],
                b.live_rows,
                g.sequence,
            )
        dev = source_metadata.token_ids.device

        token_scale = getattr(source_metadata, "steering_scale", None)
        defer_l15_publish = bool(getattr(decoder, "defer_l15_engram_publish", False))
        raw_history = (
            decoder.table_requests.publish_first_layer(source_metadata)
            if defer_l15_publish
            else decoder.table_requests(source_metadata)
        )
        weight_gather = getattr(decoder, "weight_gather", None)
        weight_channel_token = torch.empty(1, dtype=torch.int32, device=dev) if weight_gather is not None else None
        cur_pending_w = None
        cur_attn_weights = None
        if weight_gather is not None:
            start_l0 = getattr(weight_gather, "start_qb", None)
            if start_l0 is None:
                start_l0 = weight_gather.start_all
            cur_pending_w = start_l0(0, [source_metadata.token_ids], channel_token=weight_channel_token)
        incoming, pre_mix = _unpack_embed_incoming(decoder, source_metadata)
        indices = decoder.window_metadata(source_metadata)
        has_image_mask = any(layer.has_image_mask for layer in decoder.layers)
        image_mask = torch.ops.flare.snapshot(source_metadata.token_ids >= 129280) if has_image_mask else None
        selection = ((None, None), None, None) if getattr(decoder, "row_shard_attention", False) else (None, None, None)
        engram_states = {
            c: {"partial": None, "chunks": [], "proj_weight_chunks": [], "expected_chunks": decoder.engram_consumers[c][0]}
            for c in decoder.engram_consumers
        }
        for index in range(decoder_start):
            layer = decoder.layers[index]
            engram_projected = engram_gathered = engram_proj_weight_chunks = engram_prefetched_blk0 = engram_prefetched_blk1 = None
            if index in engram_states:
                st = engram_states.pop(index)
                engram_proj_weight_chunks = st.get("proj_weight_chunks") or None
                engram_prefetched_blk0 = st.get("prefetched_blk0")
                engram_prefetched_blk1 = st.get("prefetched_blk1")
                if "projected" in st:
                    engram_projected = st["projected"]
                elif decoder.engram_consumers[index][1]:
                    engram_gathered = st["chunks"]
                else:
                    engram_projected = torch.cat(st["chunks"], dim=0).view(incoming[0].shape[0], 25600)
            layer_kw: dict[str, object] = {}
            if index in decoder.ffn_engram_overlaps:
                layer_kw["ffn_engram_overlaps"] = tuple(
                    (prep, cr_p, bound, engram_states[c], use_g)
                    for c, prep, cr_p, bound, use_g in decoder.ffn_engram_overlaps[index]
                )
            if index in decoder.ffn_proj_weight_overlaps:
                layer_kw["ffn_proj_weight_overlaps"] = tuple(
                    (hi, cr_pw, eng_pw, bound, engram_states[c])
                    for hi, c, cr_pw, eng_pw, bound in decoder.ffn_proj_weight_overlaps[index]
                )
            if index in decoder.ffn_engram_blk0_prefetches:
                layer_kw["ffn_engram_blk0_prefetches"] = tuple(
                    (eng_b0, engram_states[c]) for c, eng_b0 in decoder.ffn_engram_blk0_prefetches[index]
                )
            if engram_proj_weight_chunks is not None:
                layer_kw["engram_proj_weight_chunks"] = engram_proj_weight_chunks
            if engram_prefetched_blk0 is not None:
                layer_kw["engram_prefetched_blk0"] = engram_prefetched_blk0
            if engram_prefetched_blk1 is not None:
                layer_kw["engram_prefetched_blk1"] = engram_prefetched_blk1
            engram_project = (
                (decoder.engram_projects[index][1], engram_states[decoder.engram_projects[index][0]])
                if index in decoder.engram_projects
                else None
            )
            weight_handoff = None
            if weight_gather is not None:
                next_idx = index + 1 if index + 1 < decoder_start else None
                weight_handoff = [] if next_idx is not None else None
                layer_kw.update(
                    weight_gather=weight_gather,
                    attn_weights=cur_attn_weights,
                    pending_attn_weights=cur_pending_w,
                    next_layer_index=next_idx,
                    weight_channel_token=weight_channel_token,
                    weight_handoff=weight_handoff,
                )
            incoming, pre_mix, _, selection = layer(
                incoming,
                pre_mix,
                source_metadata,
                indices,
                selection,
                image_mask=image_mask,
                engram_projected=engram_projected,
                engram_gathered=engram_gathered,
                engram_project=engram_project,
                token_scale=token_scale,
                **layer_kw,
            )
            if defer_l15_publish and index == 0:
                l15_anchor = next((t for t in incoming if isinstance(t, torch.Tensor)), None)
                decoder.table_requests.publish_remaining_layers(source_metadata, raw_history, anchor=l15_anchor)
                l15_release = (
                    decoder.table_requests.release_anchor()
                    if hasattr(decoder.table_requests, "release_anchor")
                    else None
                )
                if isinstance(l15_anchor, torch.Tensor) and isinstance(l15_release, torch.Tensor):
                    _engram_order_after([l15_anchor], [l15_release])
            if weight_gather is not None:
                cur_pending_w = None
                cur_attn_weights = weight_handoff[0] if weight_handoff else None

        layer20 = decoder.layers[decoder_start]
        suffix, state, attn_mix = layer20.boundary(
            incoming, pre_mix, source_metadata, indices, layer20.attention.selectors[0]
        )
        suffix_metadata = suffix.metadata
        if token_scale is not None:
            suffix_metadata = replace(suffix_metadata, steering_scale=suffix.gather(token_scale))
        suffix_indices = decoder.suffix_window_metadata(suffix_metadata, replay_start=suffix.replay_start)
        suffix_image_mask = (
            torch.ops.flare.snapshot(suffix_metadata.token_ids >= 129280)
            if self.suffix_geom_layout.has_image_mask
            else None
        )
        if raw_history is not None:
            decoder.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
        g.batch.finish(source_metadata)

        s_carry_a = self.suffix_carry_layout.allocate(dev)
        s_carry_b = self.suffix_carry_layout.allocate(dev)
        out: list[torch.Tensor] = [state[0], state[1], state[2], state[3], attn_mix]
        out.extend(s_carry_a)
        out.extend(s_carry_b)
        out.extend(_pack_metadata(suffix_metadata, self.suffix_meta_layout))
        out.extend(_pack_geometry(suffix_indices, suffix_image_mask, self.suffix_geom_layout))
        out.append(suffix.live)
        if self.suffix_has_selection:
            s_tok = self.suffix_carry_layout.tokens
            out.append(torch.empty((s_tok, 512), dtype=torch.int32, device=dev))
            if self.suffix_has_candidates:
                out.append(torch.empty((s_tok, self.suffix_candidate_width), dtype=torch.int32, device=dev))
                out.append(torch.empty((s_tok,), dtype=torch.int32, device=dev))
        if self.suffix_has_aux:
            n_aux = len(decoder.aux_layers)
            s_tok = self.suffix_carry_layout.tokens
            out.append(torch.empty((n_aux, s_tok, self.suffix_carry_layout.hidden), dtype=torch.bfloat16, device=dev))
        return tuple(out)


class StagedRowShardPrefillForward(_StagedForwardBase):
    """Family 3: Row-sharded DMA prefill (``prefill768..18432`` & ``terminal_prefill6144..18432``)."""

    def __init__(
        self,
        forward: PreparedGeneration,
        *,
        name: str,
        policy: DeepSeek41TP3Policy | None = None,
    ):
        super().__init__(forward, name=name, policy=policy)
        decoder = forward.decoder
        self._meta_layout = _MetadataLayout.from_batch(forward.batch)
        enc_count_init = len(decoder.layers) if decoder.encoder_only else int(decoder.weights.config.decoder_start)
        enc_has_image_mask = any(layer.has_image_mask for layer in decoder.layers[:enc_count_init])
        self._geom_layout = _GeometryLayout.from_window_metadata(
            decoder.window_metadata,
            tokens=self._meta_layout.tokens,
            has_image_mask=enc_has_image_mask,
            device=self._meta_layout.device,
        )
        self._shard_layout = None
        if getattr(decoder, "row_shard_attention", False):
            from hyperflare_recipes.components.compressed_mla import (
                supports_request_ids as _compressed_mla_supports_request_ids,
            )

            angles_dict = getattr(decoder.window_metadata, "angles", None) or {}
            sh_angle_keys = tuple(sorted(k for k in angles_dict if k[1] == 0))
            has_r2 = 2 in self._geom_layout.ratio_ids
            self._shard_layout = _ShardInputsLayout(
                shard_tokens=int(decoder.shard_tokens),
                width=int(decoder.window_metadata.width),
                blocks=self._meta_layout.blocks,
                angle_keys=sh_angle_keys,
                has_r2=has_r2,
                has_page_table=bool(has_r2 and not _compressed_mla_supports_request_ids()),
                device=self._meta_layout.device,
            )
        self._has_packing = decoder.packing is not None
        self._suffix_meta_layout = None
        self._suffix_geom_layout = None
        if self._has_packing:
            dec_start = int(decoder.weights.config.decoder_start)
            suf_has_image_mask = any(layer.has_image_mask for layer in decoder.layers[dec_start:])
            self._suffix_meta_layout = _MetadataLayout.for_suffix(self._meta_layout, decoder.packing)
            self._suffix_geom_layout = _GeometryLayout.from_window_metadata(
                decoder.suffix_window_metadata,
                tokens=self._suffix_meta_layout.tokens,
                has_image_mask=suf_has_image_mask,
                device=self._suffix_meta_layout.device,
            )

    def _build_stages(self) -> tuple[CompiledStage, ...] | None:
        gen = self.forward
        decoder = gen.decoder
        if (
            getattr(decoder, "_offload_runtime", None) is not None
            or getattr(decoder, "dfly2_indices", False)
            or getattr(decoder, "row_shard_roce", False)
        ):
            return None
        tokens = self._meta_layout.tokens
        max_tokens = _policy_row_shard_max_tokens(self._policy)
        if max_tokens <= 0:
            return None
        base_exclude = tuple(getattr(gen, "compilation_namespace_exclude", ()))
        enc_variant = (
            getattr(gen, "compilation_variant", "shared")
            if getattr(decoder, "is_asym_row_shard", False)
            else "shared"
        )
        enc_base_exclude = tuple(sorted(set(base_exclude) | {"cute_megakernel"}))

        if tokens > max_tokens:
            # Keep >= 18432 terminal_prefill monolithic so its ~31 MiB isolated suffix carry
            # never adds on top of the ~930 MiB peak encoder pool (pool0 <= 962 MiB).
            if decoder.encoder_only or not self._has_packing or tokens >= 18432:
                return None
            (
                suffix_writes,
                suffix_stages,
                suffix_carry_layout,
                suffix_has_sel,
                suffix_has_cands,
                suffix_cand_w,
                suffix_has_aux,
            ) = _suffix128_boundary_writes_and_stages(
                gen,
                suffix_meta_layout=self._suffix_meta_layout,
                suffix_geom_layout=self._suffix_geom_layout,
                base_exclude=base_exclude,
            )
            mono_sig = (
                "rs_mono_enc_bndry",
                tokens,
                self._suffix_meta_layout.tokens,
                getattr(decoder.table_requests, "lookahead_inputs", None) is not None,
                bool(getattr(decoder, "defer_l15_engram_publish", False)),
                getattr(decoder, "vision", None) is not None,
                suffix_carry_layout.tensor_count,
                suffix_has_sel,
                suffix_has_cands,
                suffix_cand_w,
                suffix_has_aux,
                self._meta_layout.has_steering_scale,
                self._geom_layout.has_image_mask,
                self._suffix_meta_layout.has_steering_scale,
                self._suffix_geom_layout.has_image_mask,
            )
            mono_stage = CompiledStage(
                key=f"ds41_rs_mono_enc_c{tokens}_{_short_sig_tag(mono_sig)}",
                forward=_RowShardMonolithicEncoderBoundaryStage(
                    gen,
                    suffix_carry_layout=suffix_carry_layout,
                    suffix_meta_layout=self._suffix_meta_layout,
                    suffix_geom_layout=self._suffix_geom_layout,
                    suffix_has_selection=suffix_has_sel,
                    suffix_has_candidates=suffix_has_cands,
                    suffix_candidate_width=suffix_cand_w,
                    suffix_has_aux=suffix_has_aux,
                ),
                example_args=None,
                variant=enc_variant,
                namespace_exclude=enc_base_exclude,
                writes=suffix_writes,
            )
            return (mono_stage, *suffix_stages)

        if not getattr(decoder, "row_shard_attention", False):
            # Per-layer row-shard staging carries shard-sized (sel_a_dst, sel_b_dst)
            # selection tuples consumed only by row-sharded attention layers.
            return None

        decoder_start = decoder.weights.config.decoder_start
        enc_count = len(decoder.layers) if decoder.encoder_only else int(decoder_start)
        if enc_count < 2:
            return None
        enc_layers = decoder.layers[:enc_count]
        dev = self._meta_layout.device
        wg = getattr(decoder, "weight_gather", None)
        has_wg = (
            wg is not None
            and _wg_phased_enabled(wg, layer=enc_layers[0], policy=self._policy)
            and hasattr(wg, "bind_layer")
        )
        if wg is not None and not has_wg:
            return None

        uses_non_zc_paced = any(
            getattr(layer, "pace_mlp_b", False) and not getattr(layer, "pace_mlp_b_zero_copy", False)
            for layer in enc_layers
        )
        rs_carry_layout = _RowShardCarryLayout(
            shard_tokens=int(decoder.shard_tokens),
            half_tokens=int(decoder.half_tokens),
            world_size=int(decoder.world_size),
            hidden=_decoder_hidden(decoder),
            uses_non_zero_copy_paced=uses_non_zc_paced,
            device=dev,
        )

        early_woa_modes = [
            _rs_early_woa_mode(decoder, i, i + 1 if i + 1 < enc_count else None, policy=self._policy)
            for i in range(enc_count)
        ]
        wg_alloc_woa = bool(has_wg and any(m != "none" for m in early_woa_modes))

        wg_specs: tuple[StageTensorSpec, ...] = ()
        if has_wg:
            g = wg.geom
            qb_specs = (
                StageTensorSpec((g.full_q_rows, g.q_lora_rank), torch.float8_e4m3fn, dev),
                StageTensorSpec((1, g.full_q_m_tiles, g.q_k_tiles, 32, 4, 4), torch.uint8, dev),
            )
            if wg_alloc_woa:
                woa_specs = (
                    StageTensorSpec((g.o_groups, g.o_lora_rank, g.group_width), torch.float8_e4m3fn, dev),
                    StageTensorSpec((g.o_groups, g.wo_a_m_tiles, g.wo_a_k_tiles, 32, 4, 4), torch.uint8, dev),
                )
                wg_specs = (*qb_specs, *woa_specs)
            else:
                wg_specs = qb_specs

        raw_hist_spec = _raw_history_spec(decoder, self._meta_layout.rows, dev)
        eng_l1_layout, eng_l1_specs = _infer_engram_l1_layout(decoder, dev, policy=self._policy)
        l0_out_mode = _row_shard_out_mode(enc_layers[0])

        has_lookahead = getattr(decoder.table_requests, "lookahead_inputs", None) is not None
        stem_writes: list[tuple[str, int]] = [
            ("rs_carry", rs_carry_layout.tensor_count),
            ("rs_meta", self._meta_layout.tensor_count),
            ("rs_geom", self._geom_layout.tensor_count),
        ]
        if self._shard_layout is not None:
            stem_writes.append(("rs_shard", self._shard_layout.tensor_count))
        if raw_hist_spec is not None:
            stem_writes.append(("rs_raw_hist", 1))
        stem_writes.append(("rs_sel", 2))
        if has_wg:
            stem_writes.append(("wg_tok", 1))
            stem_writes.append(("wg_a", len(wg_specs)))
            stem_writes.append(("wg_b", len(wg_specs)))
        if not eng_l1_layout.is_empty:
            stem_writes.append(("eng_l1", eng_l1_layout.tensor_count))

        stem_sig = (
            "rs_stem",
            tokens,
            rs_carry_layout.shard_tokens,
            rs_carry_layout.uses_non_zero_copy_paced,
            self._shard_layout is not None,
            getattr(decoder, "vision", None) is not None,
            l0_out_mode,
            has_wg,
            wg_alloc_woa,
            early_woa_modes[0],
            has_lookahead,
            bool(getattr(decoder, "defer_l15_engram_publish", False)),
            bool(gen.sample and getattr(gen.batch.requests, "grammar_delivery", None) is not None),
            bool(getattr(decoder, "decollide_l0_h2d", False)),
            bool(getattr(decoder, "l0_decouple_qb", False)),
            eng_l1_layout.tensor_count,
            raw_hist_spec is not None,
            self._meta_layout.has_steering_scale,
            self._geom_layout.has_image_mask,
            _layer_structural_signature(
                enc_layers[0],
                in_mode="rs_two",
                out_mode=l0_out_mode,
                has_next_wg=has_wg,
                wg_early_woa_out=early_woa_modes[0],
            ),
        )
        stages: list[CompiledStage] = [
            CompiledStage(
                key=f"ds41_rs_stem_c{tokens}_{_short_sig_tag(stem_sig)}",
                forward=_RowShardStemStage(
                    gen,
                    rs_carry_layout=rs_carry_layout,
                    meta_layout=self._meta_layout,
                    geom_layout=self._geom_layout,
                    shard_layout=self._shard_layout,
                    l0_out_mode=l0_out_mode,
                    has_wg=has_wg,
                    wg_alloc_woa=wg_alloc_woa,
                    l0_early_woa_out=early_woa_modes[0] != "none",
                    eng_l1_layout=eng_l1_layout,
                    has_raw_history=raw_hist_spec is not None,
                ),
                example_args=None,
                variant=enc_variant,
                namespace_exclude=_stage_namespace_exclude((enc_layers[0],), base_exclude=enc_base_exclude),
                writes=tuple(stem_writes),
            )
        ]

        rs_carry_specs = rs_carry_layout.specs()
        meta_specs = self._meta_layout.specs()
        geom_specs = self._geom_layout.specs()
        shard_specs = () if self._shard_layout is None else self._shard_layout.specs()
        sel_specs = (
            StageTensorSpec((rs_carry_layout.shard_tokens, 512), torch.int32, dev),
            StageTensorSpec((rs_carry_layout.shard_tokens, 512), torch.int32, dev),
        )
        wg_tok_spec = StageTensorSpec((1,), torch.int32, dev)

        idx = 1
        wg_parity = 0
        prev_out_mode = l0_out_mode
        while idx < enc_count:
            layer = enc_layers[idx]
            prev_layer = enc_layers[idx - 1]
            consumers_from_idx = {
                c for c, *_ in decoder.ffn_engram_overlaps.get(idx, ())
            } | {
                c for _hi, c, *_ in decoder.ffn_proj_weight_overlaps.get(idx, ())
            } | {
                c for c, _eng in decoder.ffn_engram_blk0_prefetches.get(idx, ())
            }
            if idx in decoder.engram_projects:
                consumers_from_idx.add(decoder.engram_projects[idx][0])

            if consumers_from_idx and consumers_from_idx != {idx + 1}:
                return None

            if consumers_from_idx == {idx + 1} and (idx + 1) < enc_count:
                layer_a, layer_b = enc_layers[idx], enc_layers[idx + 1]
                next_idx_b = idx + 2 if (idx + 2) < enc_count else None
                bound_a = wg.bind_layer(idx, idx + 1) if has_wg else None
                bound_b = wg.bind_layer(idx + 1, next_idx_b) if has_wg else None
                out_mode_a = _row_shard_out_mode(layer_a)
                out_mode_b = _row_shard_out_mode(layer_b)
                in_woa_a = early_woa_modes[idx - 1]
                out_woa_a = early_woa_modes[idx]
                out_woa_b = early_woa_modes[idx + 1]

                cur_wg_slot = "wg_a" if wg_parity == 0 else "wg_b"
                mid_wg_slot = "wg_b" if wg_parity == 0 else "wg_a"
                reads = ["rs_carry", "rs_meta", "rs_geom"]
                ex_args = [*rs_carry_specs, *meta_specs, *geom_specs]
                if self._shard_layout is not None:
                    reads.append("rs_shard")
                    ex_args.extend(shard_specs)
                reads.append("rs_sel")
                ex_args.extend(sel_specs)
                drop_slots: list[str] = []
                if has_wg:
                    reads.extend(["wg_tok", cur_wg_slot, mid_wg_slot])
                    ex_args.extend([wg_tok_spec, *wg_specs, *wg_specs])
                    if next_idx_b is None:
                        drop_slots.extend(["wg_tok", "wg_a", "wg_b"])

                sig_a = _layer_structural_signature(
                    layer_a,
                    in_mode=prev_out_mode,
                    out_mode=out_mode_a,
                    prev_defer_mlp_b=bool(getattr(prev_layer, "defer_mlp_b", False)),
                    prev_pace_mlp_b=bool(getattr(prev_layer, "pace_mlp_b", False)),
                    prev_pace_mlp_b_zero_copy=bool(getattr(prev_layer, "pace_mlp_b_zero_copy", False)),
                    has_next_wg=has_wg,
                    wg_cur_static_wob=bool(has_wg and idx in getattr(wg, "replicated_wob", ())),
                    wg_next_static_wob=bool(has_wg and (idx + 1) in getattr(wg, "replicated_wob", ())),
                    wg_has_early_woa_in=(in_woa_a != "none"),
                    wg_cur_woa_waited=(in_woa_a == "rep"),
                    wg_early_woa_out=out_woa_a,
                )
                sig_b = _layer_structural_signature(
                    layer_b,
                    in_mode=out_mode_a,
                    out_mode=out_mode_b,
                    prev_defer_mlp_b=bool(getattr(layer_a, "defer_mlp_b", False)),
                    prev_pace_mlp_b=bool(getattr(layer_a, "pace_mlp_b", False)),
                    prev_pace_mlp_b_zero_copy=bool(getattr(layer_a, "pace_mlp_b_zero_copy", False)),
                    has_next_wg=bool(has_wg and next_idx_b is not None),
                    wg_cur_static_wob=bool(has_wg and (idx + 1) in getattr(wg, "replicated_wob", ())),
                    wg_next_static_wob=bool(has_wg and next_idx_b is not None and next_idx_b in getattr(wg, "replicated_wob", ())),
                    wg_has_early_woa_in=(out_woa_a != "none"),
                    wg_cur_woa_waited=(out_woa_a == "rep"),
                    wg_early_woa_out=out_woa_b,
                    engram_in_kind="pair_local",
                )
                pair_sig = (
                    "rs_eng_pair",
                    tokens,
                    rs_carry_layout.uses_non_zero_copy_paced,
                    self._meta_layout.has_steering_scale,
                    self._geom_layout.has_image_mask,
                    self._shard_layout is not None,
                    wg_alloc_woa,
                    sig_a,
                    sig_b,
                )
                ffn_eng_a = tuple(
                    (prep, cr_p, bound, use_g)
                    for c, prep, cr_p, bound, use_g in decoder.ffn_engram_overlaps.get(idx, ())
                    if c == idx + 1
                )
                ffn_pw_a = tuple(
                    (hi, cr_pw, eng_pw, bound)
                    for hi, c, cr_pw, eng_pw, bound in decoder.ffn_proj_weight_overlaps.get(idx, ())
                    if c == idx + 1
                )
                ffn_blk0_a = tuple(
                    eng_b0 for c, eng_b0 in decoder.ffn_engram_blk0_prefetches.get(idx, ()) if c == idx + 1
                )
                eng_proj_a = (
                    decoder.engram_projects[idx][1]
                    if idx in decoder.engram_projects and decoder.engram_projects[idx][0] == idx + 1
                    else None
                )
                exp_chunks, use_gather = decoder.engram_consumers.get(idx + 1, (0, True))
                stages.append(
                    CompiledStage(
                        key=f"ds41_rs_c{tokens}_enc_r2_engram_pair_{_short_sig_tag(pair_sig)}",
                        forward=_RowShardEngramPairStage(
                            layer_a,
                            layer_b,
                            bound_wg_a=bound_a,
                            bound_wg_b=bound_b,
                            prev_cr_mlp_1a=getattr(prev_layer, "cr_mlp_1a", None),
                            prev_cr_mlp_1b=getattr(prev_layer, "cr_mlp_1b", None),
                            rs_carry_layout=rs_carry_layout,
                            meta_layout=self._meta_layout,
                            geom_layout=self._geom_layout,
                            shard_layout=self._shard_layout,
                            in_mode_a=prev_out_mode,
                            out_mode_b=out_mode_b,
                            prev_defer_mlp_b=bool(getattr(prev_layer, "defer_mlp_b", False)),
                            prev_pace_mlp_b=bool(getattr(prev_layer, "pace_mlp_b", False)),
                            prev_pace_mlp_b_zero_copy=bool(getattr(prev_layer, "pace_mlp_b_zero_copy", False)),
                            has_wg=has_wg,
                            wg_has_woa_slots=wg_alloc_woa,
                            has_next_wg_b=(next_idx_b is not None),
                            has_early_woa_in_a=(in_woa_a != "none"),
                            cur_woa_waited_a=(in_woa_a == "rep"),
                            early_woa_out_a=(out_woa_a != "none"),
                            early_woa_out_b=(out_woa_b != "none"),
                            ffn_engram_overlaps_a=ffn_eng_a,
                            ffn_pw_overlaps_a=ffn_pw_a,
                            ffn_blk0_prefetches_a=ffn_blk0_a,
                            engram_project_a=eng_proj_a,
                            expected_chunks_b=exp_chunks,
                            use_gather_b=use_gather,
                        ),
                        example_args=tuple(ex_args),
                        variant=enc_variant,
                        namespace_exclude=_stage_namespace_exclude((layer_a, layer_b), base_exclude=enc_base_exclude),
                        reads=tuple(reads),
                        writes=(),
                        drop_slots=tuple(drop_slots),
                    )
                )
                prev_out_mode = out_mode_b
                idx += 2
                continue

            next_idx = idx + 1 if (idx + 1) < enc_count else None
            bound_wg = wg.bind_layer(idx, next_idx) if has_wg else None
            out_mode = _row_shard_out_mode(layer)
            in_woa = early_woa_modes[idx - 1]
            out_woa = early_woa_modes[idx]
            cur_wg_slot = "wg_a" if wg_parity == 0 else "wg_b"
            nxt_wg_slot = "wg_b" if wg_parity == 0 else "wg_a"

            reads = ["rs_carry", "rs_meta", "rs_geom"]
            ex_args = [*rs_carry_specs, *meta_specs, *geom_specs]
            if self._shard_layout is not None:
                reads.append("rs_shard")
                ex_args.extend(shard_specs)
            reads.append("rs_sel")
            ex_args.extend(sel_specs)
            drop_slots = []
            if has_wg:
                reads.append("wg_tok")
                ex_args.append(wg_tok_spec)
                reads.append(cur_wg_slot)
                ex_args.extend(wg_specs)
                if next_idx is not None:
                    reads.append(nxt_wg_slot)
                    ex_args.extend(wg_specs)
                else:
                    drop_slots.extend(["wg_tok", "wg_a", "wg_b"])
            has_eng_l1 = (idx == 1 and not eng_l1_layout.is_empty)
            if has_eng_l1:
                reads.append("eng_l1")
                ex_args.extend(eng_l1_specs)
                drop_slots.append("eng_l1")

            sig = (
                *_layer_structural_signature(
                    layer,
                    in_mode=prev_out_mode,
                    out_mode=out_mode,
                    prev_defer_mlp_b=bool(getattr(prev_layer, "defer_mlp_b", False)),
                    prev_pace_mlp_b=bool(getattr(prev_layer, "pace_mlp_b", False)),
                    prev_pace_mlp_b_zero_copy=bool(getattr(prev_layer, "pace_mlp_b_zero_copy", False)),
                    has_next_wg=bool(has_wg and next_idx is not None),
                    wg_cur_static_wob=bool(has_wg and idx in getattr(wg, "replicated_wob", ())),
                    wg_next_static_wob=bool(has_wg and next_idx is not None and next_idx in getattr(wg, "replicated_wob", ())),
                    wg_has_early_woa_in=(in_woa != "none"),
                    wg_cur_woa_waited=(in_woa == "rep"),
                    wg_early_woa_out=out_woa,
                    engram_in_kind=f"l1_{eng_l1_layout.tensor_count}" if has_eng_l1 else "none",
                ),
                rs_carry_layout.uses_non_zero_copy_paced,
                self._meta_layout.has_steering_scale,
                self._geom_layout.has_image_mask,
                self._shard_layout is not None,
                wg_alloc_woa,
            )
            role = _layer_role_label(layer, is_aux=False, has_next_wg=(next_idx is not None), row_shard=True)
            stage_key = f"ds41_rs_c{tokens}_{role}_{_short_sig_tag(sig)}"
            stages.append(
                CompiledStage(
                    key=stage_key,
                    forward=_RowShardLayerStage(
                        layer,
                        bound_wg=bound_wg,
                        prev_cr_mlp_1a=getattr(prev_layer, "cr_mlp_1a", None),
                        prev_cr_mlp_1b=getattr(prev_layer, "cr_mlp_1b", None),
                        rs_carry_layout=rs_carry_layout,
                        meta_layout=self._meta_layout,
                        geom_layout=self._geom_layout,
                        shard_layout=self._shard_layout,
                        in_mode=prev_out_mode,
                        out_mode=out_mode,
                        prev_defer_mlp_b=bool(getattr(prev_layer, "defer_mlp_b", False)),
                        prev_pace_mlp_b=bool(getattr(prev_layer, "pace_mlp_b", False)),
                        prev_pace_mlp_b_zero_copy=bool(getattr(prev_layer, "pace_mlp_b_zero_copy", False)),
                        has_wg=has_wg,
                        wg_has_woa_slots=wg_alloc_woa,
                        has_next_wg=(next_idx is not None),
                        has_early_woa_in=(in_woa != "none"),
                        cur_woa_waited=(in_woa == "rep"),
                        early_woa_out=(out_woa != "none"),
                        eng_l1_layout=eng_l1_layout if has_eng_l1 else None,
                    ),
                    example_args=tuple(ex_args),
                    variant=enc_variant,
                    namespace_exclude=_stage_namespace_exclude((layer,), base_exclude=enc_base_exclude),
                    reads=tuple(reads),
                    writes=(),
                    drop_slots=tuple(drop_slots),
                )
            )
            wg_parity = 1 - wg_parity
            prev_out_mode = out_mode
            idx += 1

        last_enc = enc_layers[-1]
        tail_reads = ["rs_carry", "rs_meta", "rs_geom"]
        tail_specs = [*rs_carry_specs, *meta_specs, *geom_specs]
        if raw_hist_spec is not None:
            tail_reads.append("rs_raw_hist")
            tail_specs.append(raw_hist_spec)
        drop_all_enc = ["rs_carry", "rs_meta", "rs_geom", "rs_sel"]
        if self._shard_layout is not None:
            drop_all_enc.append("rs_shard")
        if raw_hist_spec is not None:
            drop_all_enc.append("rs_raw_hist")

        if decoder.encoder_only:
            enc_tail_sig = (
                "rs_enc_only_tail",
                tokens,
                rs_carry_layout.shard_tokens,
                prev_out_mode,
                bool(getattr(last_enc, "pace_mlp_b", False)),
                bool(getattr(last_enc, "pace_mlp_b_zero_copy", False)),
                rs_carry_layout.uses_non_zero_copy_paced,
                rs_carry_layout.tensor_count,
                bool(getattr(decoder.encoder_boundary, "shard_csa1", False)),
                bool(getattr(decoder.encoder_boundary, "val_uses_separate_dma", False)),
                raw_hist_spec is not None,
                self._meta_layout.has_steering_scale,
                self._geom_layout.has_image_mask,
            )
            stages.append(
                CompiledStage(
                    key=f"ds41_rs_enc_tail_c{tokens}_{_short_sig_tag(enc_tail_sig)}",
                    forward=_RowShardEncoderOnlyTailStage(
                        gen,
                        rs_carry_layout=rs_carry_layout,
                        meta_layout=self._meta_layout,
                        geom_layout=self._geom_layout,
                        in_mode=prev_out_mode,
                        prev_pace_mlp_b=bool(getattr(last_enc, "pace_mlp_b", False)),
                        prev_pace_mlp_b_zero_copy=bool(getattr(last_enc, "pace_mlp_b_zero_copy", False)),
                        prev_cr_mlp_1a=getattr(last_enc, "cr_mlp_1a", None),
                        prev_cr_mlp_1b=getattr(last_enc, "cr_mlp_1b", None),
                        has_raw_history=raw_hist_spec is not None,
                    ),
                    example_args=tuple(tail_specs),
                    variant=enc_variant,
                    namespace_exclude=_ALL_NS_EXCLUDE,
                    reads=tuple(tail_reads),
                    writes=None,
                    drop_slots=tuple(drop_all_enc),
                )
            )
            return tuple(stages)

        (
            suffix_writes,
            suffix_stages,
            suffix_carry_layout,
            suffix_has_sel,
            suffix_has_cands,
            suffix_cand_w,
            suffix_has_aux,
        ) = _suffix128_boundary_writes_and_stages(
            gen,
            suffix_meta_layout=self._suffix_meta_layout,
            suffix_geom_layout=self._suffix_geom_layout,
            base_exclude=base_exclude,
        )
        bndry_sig = (
            "rs_bndry",
            tokens,
            rs_carry_layout.shard_tokens,
            prev_out_mode,
            bool(getattr(last_enc, "pace_mlp_b", False)),
            bool(getattr(last_enc, "pace_mlp_b_zero_copy", False)),
            rs_carry_layout.uses_non_zero_copy_paced,
            rs_carry_layout.tensor_count,
            bool(getattr(decoder.layers[decoder.weights.config.decoder_start].boundary, "shard_csa1", False)),
            bool(getattr(decoder.layers[decoder.weights.config.decoder_start].boundary, "val_uses_separate_dma", False)),
            self._suffix_meta_layout.tokens,
            raw_hist_spec is not None,
            suffix_carry_layout.tensor_count,
            suffix_has_sel,
            suffix_has_cands,
            suffix_cand_w,
            suffix_has_aux,
            self._meta_layout.has_steering_scale,
            self._geom_layout.has_image_mask,
            self._suffix_meta_layout.has_steering_scale,
            self._suffix_geom_layout.has_image_mask,
        )
        stages.append(
            CompiledStage(
                key=f"ds41_rs_boundary_c{tokens}_{_short_sig_tag(bndry_sig)}",
                forward=_RowShardBoundaryStage(
                    gen,
                    rs_carry_layout=rs_carry_layout,
                    meta_layout=self._meta_layout,
                    geom_layout=self._geom_layout,
                    in_mode=prev_out_mode,
                    prev_pace_mlp_b=bool(getattr(last_enc, "pace_mlp_b", False)),
                    prev_pace_mlp_b_zero_copy=bool(getattr(last_enc, "pace_mlp_b_zero_copy", False)),
                    prev_cr_mlp_1a=getattr(last_enc, "cr_mlp_1a", None),
                    prev_cr_mlp_1b=getattr(last_enc, "cr_mlp_1b", None),
                    has_raw_history=raw_hist_spec is not None,
                    suffix_carry_layout=suffix_carry_layout,
                    suffix_meta_layout=self._suffix_meta_layout,
                    suffix_geom_layout=self._suffix_geom_layout,
                    suffix_has_selection=suffix_has_sel,
                    suffix_has_candidates=suffix_has_cands,
                    suffix_candidate_width=suffix_cand_w,
                    suffix_has_aux=suffix_has_aux,
                ),
                example_args=tuple(tail_specs),
                variant=enc_variant,
                namespace_exclude=_ALL_NS_EXCLUDE,
                reads=tuple(tail_reads),
                writes=suffix_writes,
                drop_slots=tuple(drop_all_enc),
            )
        )
        stages.extend(suffix_stages)
        return tuple(stages)


# ---------------------------------------------------------------------------
# Entry point for deepseek41/bootstrap.py
# ---------------------------------------------------------------------------


def wrap_staged_forward(
    forward,
    *,
    kind: str,
    name: str,
    encoder_only: bool = False,
    policy: DeepSeek41TP3Policy | None = None,
):
    """Wrap a DS41 catalog forward in its ``CompiledStage`` pipeline when policy-enabled.

    Returns ``forward`` untouched when ``policy.prefill.staged_compile`` is ``False`` or
    for unsupported maintenance / scored-prefill / TieredMoE / DFly2 / RoCE forwards.
    """
    resolved = _resolve_policy(forward, policy)
    if not _policy_staged_compile_enabled(resolved):
        return forward
    if kind == "vision" and isinstance(forward, PreparedVisionGeneration):
        return StagedVisionForward(forward, name=name, policy=resolved)
    if kind == "speculative" and isinstance(forward, PreparedPackedSpeculativeRound):
        decoder = getattr(getattr(forward, "target", None), "decoder", None)
        if (
            decoder is None
            or getattr(decoder, "_offload_runtime", None) is not None
            or getattr(decoder, "dfly2_indices", False)
            or getattr(forward, "_can_defer_early_prefetch", False)
        ):
            return forward
        return StagedPackedSpeculativeForward(forward, name=name, policy=resolved)
    if kind == "speculative" and isinstance(forward, PreparedParallelDraftRound):
        decoder = getattr(forward, "decoder", None)
        if (
            getattr(forward, "proposal_only", False)
            or decoder is None
            or getattr(forward, "sparse_verification", False)
            or getattr(decoder, "_offload_runtime", None) is not None
            or getattr(decoder, "dfly2_indices", False)
        ):
            return forward
        return StagedParallelDraftForward(forward, name=name, policy=resolved)
    if kind in ("decode", "prefill", "terminal_prefill") and isinstance(forward, PreparedGeneration):
        decoder = getattr(forward, "decoder", None)
        if (
            decoder is None
            or getattr(decoder, "scoring", None) is not None
            or getattr(decoder, "_offload_runtime", None) is not None
            or getattr(decoder, "dfly2_indices", False)
            or getattr(decoder, "row_shard_roce", False)
        ):
            return forward
        if getattr(decoder, "row_shard_dma", False):
            return StagedRowShardPrefillForward(forward, name=name, policy=resolved)
        if encoder_only or getattr(decoder, "encoder_only", False):
            return forward
        return StagedNonDmaGenerationForward(forward, name=name, policy=resolved)
    return forward
