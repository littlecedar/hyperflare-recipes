# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract, validation, and subspace-projection tests for recipe steering sidecars."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, RotaryBatchInputs
from hyperflare_recipes.components.steering import (
    bind_steering_contract,
    gather_token_steering_scale,
    project_subspace_steering,
)
from hyperflare_recipes.recipes.deepseek41 import contract as ds_contract
from hyperflare_recipes.recipes.deepseek41.decoder import PreparedLayer as DeepSeekPreparedLayer
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar as DeepSeekSteeringSidecar,
    steer_attention as ds_steer_attention,
    steer_shared_expert as ds_steer_shared,
)
from hyperflare_recipes.recipes.qwen38 import contract as qw_contract
from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs as QwenDecoderInputs
from hyperflare_recipes.recipes.qwen38.recipe import Qwen38Parameters
from hyperflare_recipes.recipes.qwen38.steering import (
    SUBSPACE_RANK as QW_RANK,
    SteeringSidecar as QwenSteeringSidecar,
    steer_attention as qw_steer_attention,
)

DS_HIDDEN = 5120
QW_HIDDEN = 2560

EXPECTED_TEXT_FORWARD_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
)
EXPECTED_NON_STEERED_KINDS = ("init", "restore", "snapshot", "vision")


def _write_deepseek_sidecar(
    path: Path,
    *,
    layers: range = range(4, 37),
    bad_norm: bool = False,
    nonpos_alpha: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        vec = torch.randn((DS_HIDDEN,), generator=g, dtype=torch.float32)
        vec = (vec / vec.norm()).to(torch.bfloat16)
        vec = (vec.float() / vec.float().norm()).to(torch.bfloat16)
        if bad_norm and layer == layers[0]:
            vec = vec * 2.0
        gain = torch.ones((DS_HIDDEN,), dtype=torch.bfloat16) + 0.02 * torch.randn(
            (DS_HIDDEN,), generator=g, dtype=torch.bfloat16
        )
        alpha = 0.0 if (nonpos_alpha and layer == layers[-1]) else (0.65 + 0.005 * layer)
        tensors[f"layers.{layer}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
        tensors[f"layers.{layer}.direction"] = vec
        tensors[f"layers.{layer}.attn_row_gain"] = gain
    save_file(tensors, str(path))
    return path


def _write_qwen_sidecar(
    path: Path,
    *,
    num_layers: int = 48,
    bad_ortho: bool = False,
    neg_strength: bool = False,
    all_zero: bool = False,
    zero_basis_with_pos_strength: bool = False,
) -> Path:
    g = torch.Generator().manual_seed(1234)
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(num_layers):
        raw = torch.randn((QW_RANK, QW_HIDDEN), generator=g, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw.t(), mode="reduced")
        basis = q.t().contiguous()
        if bad_ortho and layer == 5:
            basis[1] = basis[0]
        if zero_basis_with_pos_strength and layer == 2:
            basis.zero_()
        if all_zero:
            strength = 0.0
        elif neg_strength and layer == 3:
            strength = -0.5
        else:
            strength = 0.0 if layer == 0 else (0.15 + 0.01 * layer)
        tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        tensors[f"layers.{layer}.basis"] = basis
    save_file(tensors, str(path))
    return path


def test_paged_batch_and_decoder_suffix_padding_and_live_scales() -> None:
    dev = torch.device("cpu")
    b_off = BatchInputs.allocate(16, 4, dev, capacity=4, steering=False)
    assert "steering_scales" not in b_off.buffers()
    r_off = RotaryBatchInputs.allocate(16, 4, dev, capacity=4)
    assert "prefill_positions" in r_off.buffers()
    assert "steering_scales" not in r_off.buffers()

    b_on = BatchInputs.allocate(16, 4, dev, capacity=4, steering=True)
    assert b_on.buffers()["steering_scales"].shape == (4,)
    assert b_on.buffers()["steering_scales"].dtype == torch.float32

    meta = Metadata.allocate(8, 2, 4, dev, steering=True)
    assert meta.steering_scale is not None and meta.steering_scale.shape == (8, 1)
    starts = torch.tensor([0, 10], dtype=torch.int64)
    lengths = torch.tensor([3, 2], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.zeros((2, 4), dtype=torch.int32)
    tokens = torch.arange(6, dtype=torch.int64).view(2, 3)
    scales = torch.tensor([0.25, 0.75], dtype=torch.float32)
    meta.set(starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32), steering_scales=scales)
    expected = torch.tensor([0.25, 0.25, 0.25, 0.75, 0.75, 0.0, 0.0, 0.0], dtype=torch.float32)
    assert torch.equal(meta.steering_scale.squeeze(1), expected)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, torch.tensor([2], dtype=torch.int32),
        token_capacity=8, steering_scales=scales,
    )
    assert packed.steering_scale is not None
    assert torch.equal(packed.steering_scale.squeeze(1), expected)

    # Full suffix window (10 live tokens > window 8): all 8 suffix positions carry the request scale.
    prefill_full = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_full.set(
        torch.tensor([0]), torch.tensor([10], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(10, dtype=torch.int64).view(1, 10),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_full = PreparedDecoderSuffix(prefill_full, window=8).begin(prefill_full)
    assert suffix_full.metadata.steering_scale is not None
    assert torch.equal(suffix_full.metadata.steering_scale.squeeze(1), torch.full((8,), 0.5, dtype=torch.float32))

    # Partial suffix window (5 live tokens < window 8): positions 0..4 carry 0.5 and padded positions 5..7 are 0.0.
    prefill_short = Metadata.allocate(16, 1, 4, dev, steering=True)
    prefill_short.set(
        torch.tensor([0]), torch.tensor([5], dtype=torch.int32), torch.tensor([1]),
        torch.zeros((1, 4), dtype=torch.int32), torch.arange(5, dtype=torch.int64).view(1, 5),
        torch.tensor([1], dtype=torch.int32), steering_scales=torch.tensor([0.5], dtype=torch.float32),
    )
    suffix_short = PreparedDecoderSuffix(prefill_short, window=8).begin(prefill_short)
    assert suffix_short.metadata.steering_scale is not None
    assert torch.equal(
        suffix_short.metadata.steering_scale.squeeze(1),
        torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=torch.float32),
    )


def test_deepseek41_sidecar_validation_layer_scale_guard_and_partial_sum_linearity(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_ok.safetensors", layers=range(4, 12))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    assert set(sc.layers) == set(range(4, 12))

    bad_key_path = tmp_path / "bad_key.safetensors"
    save_file({"unexpected.tensor": torch.zeros(4)}, str(bad_key_path))
    with pytest.raises(ValueError, match="unexpected DeepSeek V4.1 steering sidecar tensor key"):
        DeepSeekSteeringSidecar.load(bad_key_path, torch.device("cpu"), hidden_size=DS_HIDDEN)
    with pytest.raises(ValueError, match="non-unit-norm"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_n.safetensors", bad_norm=True), torch.device("cpu"), hidden_size=DS_HIDDEN)
    with pytest.raises(ValueError, match="non-positive-alpha"):
        DeepSeekSteeringSidecar.load(_write_deepseek_sidecar(tmp_path / "bad_a.safetensors", nonpos_alpha=True), torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[6]
    # Execute PreparedLayer.__call__ up to the steering scale check when metadata omits steering_scale.
    stub_layer = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=False,
        attention_hc=lambda res, pre_mix=None: (res, res, res, res),
        attention=lambda norm, meta, sel, indices=None, window_cache=None: (norm, (), sel),
        has_image_mask=False,
        steering=layer,
    )
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer.__call__(
            stub_layer,
            (torch.zeros((2, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((2, 4), dtype=torch.float32),
            SimpleNamespace(steering_scale=None),
            None,
            None,
            boundary=((torch.zeros((2, DS_HIDDEN)),) * 4, torch.zeros((2, 4))),
        )
    g = torch.Generator().manual_seed(42)
    attn_out = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    scales = torch.tensor([-0.0, 0.0, 0.5, 1.0], dtype=torch.float32)
    ts = gather_token_steering_scale(scales, torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    original_attn = attn_out.clone()
    steered_attn = ds_steer_attention(attn_out, layer, ts)
    assert steered_attn is not attn_out
    assert torch.equal(attn_out.view(torch.uint16), original_attn.view(torch.uint16))
    assert torch.equal(steered_attn[0].view(torch.uint16), attn_out[0].view(torch.uint16))
    assert torch.equal(steered_attn[1].view(torch.uint16), attn_out[1].view(torch.uint16))
    assert not torch.equal(steered_attn[3].view(torch.uint16), attn_out[3].view(torch.uint16))

    # Compare projection before and after summing four FP32 partials within floating-point tolerance.
    partials_fp32 = [torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.float32) for _ in range(4)]
    sum_then_steer = ds_steer_shared(sum(partials_fp32), layer, ts)
    steer_then_sum = sum(ds_steer_shared(p_r, layer, ts) for p_r in partials_fp32)
    assert torch.allclose(sum_then_steer, steer_then_sum, atol=1e-4, rtol=1e-4)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    DeepSeek41Parameters(steering_sidecar=str(syn)).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True).validate(ctx)
    DeepSeek41Parameters(steering_sidecar=str(syn), row_shard_prefill=True, row_shard_attention=True).validate(ctx)
    with pytest.raises(UsageError, match="does not exist"):
        DeepSeek41Parameters(steering_sidecar=str(tmp_path / "nope.safetensors")).validate(ctx)


def test_deepseek41_row_shard_dma_roce_and_ffn_gathered_steering(tmp_path: Path) -> None:
    syn = _write_deepseek_sidecar(tmp_path / "ds_rs.safetensors", layers=range(4, 8))
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[6]
    g = torch.Generator().manual_seed(777)

    # 1. _run_ffn_gathered must bypass supports_residual when steering is active so routed output is untouched.
    tokens = 8
    half = 4
    s_tok = 2
    routed_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    shared_fixed = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    ts_half = torch.tensor([[0.0], [0.5], [1.0], [0.0]], dtype=torch.float32)

    class _ResidualShared:
        supports_residual = True

        def __init__(self, out: torch.Tensor) -> None:
            self.out = out
            self.saw_residual = False

        def __call__(self, x: torch.Tensor, *, encoded_bases=None, residual=None) -> torch.Tensor:
            if residual is not None:
                self.saw_residual = True
                return self.out + residual
            return self.out

    shared_mock = _ResidualShared(shared_fixed)
    ffn_stub = SimpleNamespace(
        steering=layer,
        ffn_packed_gather=False,
        ffn_quantizer_plan=None,
        experts=lambda vals, rids, rw, **kw: routed_fixed,
        shared=shared_mock,
    )
    meta_packed = torch.zeros((half, 8), dtype=torch.bfloat16)
    vals_bf16 = torch.randn((half, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="requires per-token scale"):
        DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=None)
    out_steered, _ = DeepSeekPreparedLayer._run_ffn_gathered(ffn_stub, vals_bf16, meta_packed, token_scale=ts_half)
    assert not shared_mock.saw_residual
    expected_partial = routed_fixed + ds_steer_shared(shared_fixed, layer, ts_half)
    assert torch.equal(out_steered.view(torch.uint16), expected_partial.view(torch.uint16))

    # 2. _run_row_shard_dma (row_shard_attention=True & False): verify real gather_token_steering_scale
    #    with distinct per-request scales and a mixed live/padded trailing B shard (row 6 live, row 7 padded -> 0.0).
    req_scales = torch.tensor([0.25, 1.0, 0.5], dtype=torch.float32)
    tok_reqs = torch.tensor([0, 1, 2, 0, 1, 2, 1, 2], dtype=torch.int32)
    tok_pos = torch.tensor([0, 1, 0, 2, 3, 4, 5, -1], dtype=torch.int32)
    ts_full = gather_token_steering_scale(req_scales, tok_reqs, tok_pos >= 0)
    assert ts_full[6].item() == 1.0
    assert ts_full[7].item() == 0.0
    rank = 1
    shard_rows_a = torch.arange(rank * s_tok, (rank + 1) * s_tok, dtype=torch.int64)
    shard_rows_b = torch.arange(half + rank * s_tok, half + (rank + 1) * s_tok, dtype=torch.int64)
    raw_att_a = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_att_b = torch.randn((s_tok, DS_HIDDEN), generator=g, dtype=torch.bfloat16)

    for use_row_shard_attn in (True, False):
        seen_ffn_hc_att: list[torch.Tensor] = []
        seen_ffn_scales: list[torch.Tensor] = []

        class _MockCR:
            def __init__(self, out: torch.Tensor) -> None:
                self._out = out

            def start(self, x, *, dependencies=(), copy_input=False, anchors=()):
                return SimpleNamespace(output=self._out)

            def finish(self, pending, dep):
                return pending.output

        def _ffn_hc(att, res, post, comb, *, pre_mix=None, pre_out=None):
            seen_ffn_hc_att.append(att)
            return res, post, comb, att

        def _run_ffn_gathered(vals, meta, *, token_scale=None):
            seen_ffn_scales.append(token_scale)
            return torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16), None

        attn_obj = SimpleNamespace(
            mode="decode",
            init_window_cache=lambda meta, dev: None,
            run_shard_qkv_q=lambda norm, **kw: (norm, norm, None),
            run_shard_mla_wo=lambda q, wv, *a, half_idx=0, **kw: raw_att_a if half_idx == 0 else raw_att_b,
            run_half=lambda src, *a, half_idx=0, **kw: raw_att_a if half_idx == 0 else raw_att_b,
        )
        dma_stub = SimpleNamespace(
            shard_tokens=s_tok,
            half_tokens=half,
            steering=layer,
            incoming_post=None,
            engram=None,
            has_image_mask=False,
            shard_rows_a=shard_rows_a,
            shard_rows_b=shard_rows_b,
            shard_offset_a=torch.tensor([rank * s_tok], dtype=torch.int32),
            shard_offset_b=torch.tensor([half + rank * s_tok], dtype=torch.int32),
            ffn_packed_gather=True,
            row_shard_attention=use_row_shard_attn,
            pipelined_attn="full",
            pipelined_attn_hc=False,
            p2p_kv_gather=False,
            defer_mlp_b=False,
            post=None,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            _prepare_attn_shard=lambda x: x,
            _unpack_attn_gathered=lambda x: (x, None),
            attention=attn_obj,
            cr_kv_gather_0=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_kv_gather_1=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
            cr_attn_gather_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_attn_gather_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_att_0=_MockCR(raw_att_a),
            cr_att_1=_MockCR(raw_att_b),
            ffn_hc=_ffn_hc,
            _prepare_ffn_shard=lambda norm, mask, valid: norm,
            cr_ffn_packed_0=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_ffn_packed_1=_MockCR(torch.zeros((half, DS_HIDDEN), dtype=torch.bfloat16)),
            _run_ffn_gathered=_run_ffn_gathered,
            cr_mlp_0=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            cr_mlp_1=_MockCR(torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
        )
        meta_missing = SimpleNamespace(steering_scale=None, live_counts=torch.tensor([tokens], dtype=torch.int32))
        with pytest.raises(ValueError, match="requires per-token scale"):
            DeepSeekPreparedLayer._run_row_shard_dma(
                dma_stub,
                (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
                (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
                meta_missing, None, None,
            )
        meta_ok = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_dma(
            dma_stub,
            (torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16), torch.zeros((s_tok, DS_HIDDEN), dtype=torch.bfloat16)),
            (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
            meta_ok, None, None,
        )
        assert len(seen_ffn_hc_att) == 2
        assert torch.equal(
            seen_ffn_hc_att[0].view(torch.uint16),
            ds_steer_attention(raw_att_a, layer, ts_full[shard_rows_a]).view(torch.uint16),
        )
        assert torch.equal(
            seen_ffn_hc_att[1].view(torch.uint16),
            ds_steer_attention(raw_att_b, layer, ts_full[shard_rows_b]).view(torch.uint16),
        )
        # Rank 1's B shard covers global row 6 (live, scale 1.0) and row 7 (padded, token_positions == -1 -> 0.0).
        assert not torch.equal(seen_ffn_hc_att[1][0].view(torch.uint16), raw_att_b[0].view(torch.uint16))
        assert torch.equal(seen_ffn_hc_att[1][1].view(torch.uint16), raw_att_b[1].view(torch.uint16))
        assert len(seen_ffn_scales) == 2
        assert torch.equal(seen_ffn_scales[0], ts_full[:half])
        assert torch.equal(seen_ffn_scales[1], ts_full[half:])

    # 3. _run_row_shard_roce (row_shard_attn=True & False): verify shard_rows attention & real 2-shard
    #    gathered FFN multiplication with full token_scale.
    roce_rows = torch.arange(2, 6, dtype=torch.int64)
    raw_roce_att = torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_routed = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    roce_shared = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    for use_roce_attn in (True, False):
        seen_roce_att: list[torch.Tensor] = []
        seen_roce_mlp_in: list[torch.Tensor] = []
        roce_shared_mock = _ResidualShared(roce_shared)
        roce_stub = SimpleNamespace(
            shard_tokens=4,
            steering=layer,
            engram=None,
            row_shard_attn=use_roce_attn,
            has_image_mask=False,
            shard_rows=roce_rows,
            shard_offset=torch.tensor([2], dtype=torch.int32),
            post=None,
            ffn_packed_gather=False,
            ffn_quantizer_plan=None,
            ffn_shared_encoded=False,
            routed_meta=None,
            experts=lambda vals, *a, **kw: roce_routed,
            shared=roce_shared_mock,
            attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, src, src, src),
            attn_gather=lambda x: x,
            attention=lambda norm, *a, **kw: (raw_roce_att, (), None),
            attention_reduce=lambda x: x,
            ffn_hc=lambda att, r, p, c, *, pre_mix=None, pre_out=None: (seen_roce_att.append(att) or (r, p, c, att)),
            _prepare_ffn_shard=lambda norm, mask, valid: (norm, norm),
            ffn_vals_gather=lambda x: torch.cat([x, x], dim=0),
            ffn_meta_gather=lambda x: torch.cat([x, x], dim=0),
            mlp_reduce=lambda x: (seen_roce_mlp_in.append(x) or x[:4]),
        )
        roce_stub._run_ffn_gathered = lambda vf, mf, *, token_scale=None, _s=roce_stub: DeepSeekPreparedLayer._run_ffn_gathered(
            _s, vf, mf, token_scale=token_scale
        )
        meta_roce = SimpleNamespace(steering_scale=ts_full, live_counts=torch.tensor([tokens], dtype=torch.int32))
        DeepSeekPreparedLayer._run_row_shard_roce(
            roce_stub,
            (torch.zeros((4, DS_HIDDEN), dtype=torch.bfloat16),),
            torch.zeros((4, 4), dtype=torch.float32),
            meta_roce, None, None,
        )
        assert len(seen_roce_att) == 1
        assert torch.equal(
            seen_roce_att[0].view(torch.uint16),
            ds_steer_attention(raw_roce_att, layer, ts_full[roce_rows]).view(torch.uint16),
        )
        assert not roce_shared_mock.saw_residual
        assert len(seen_roce_mlp_in) == 1
        expected_roce_mlp = roce_routed + ds_steer_shared(roce_shared, layer, ts_full)
        assert torch.equal(seen_roce_mlp_in[0].view(torch.uint16), expected_roce_mlp.view(torch.uint16))
        # Live row 6 differs from unsteered partial; trailing padded row 7 preserves unsteered bits identically.
        assert not torch.equal(seen_roce_mlp_in[0][6].view(torch.uint16), (roce_routed + roce_shared)[6].view(torch.uint16))
        assert torch.equal(seen_roce_mlp_in[0][7:].view(torch.uint16), (roce_routed + roce_shared)[7:].view(torch.uint16))


def test_qwen38_sidecar_validation_nonzero_basis_and_rank2_projection(tmp_path: Path) -> None:
    syn = _write_qwen_sidecar(tmp_path / "qw_ok.safetensors")
    sc = QwenSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=QW_HIDDEN)
    assert len(sc.layers) == 48
    assert sc.layers[0].strength == 0.0

    with pytest.raises(ValueError, match="orthogonal"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_o.safetensors", bad_ortho=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="negative-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "bad_s.safetensors", neg_strength=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="at least one positive-strength"):
        QwenSteeringSidecar.load(_write_qwen_sidecar(tmp_path / "zero.safetensors", all_zero=True), torch.device("cpu"), hidden_size=QW_HIDDEN)
    with pytest.raises(ValueError, match="all-zero basis"):
        QwenSteeringSidecar.load(
            _write_qwen_sidecar(tmp_path / "zero_basis.safetensors", zero_basis_with_pos_strength=True),
            torch.device("cpu"),
            hidden_size=QW_HIDDEN,
        )

    layer = sc.layers[7]
    scales = torch.tensor([-0.0, 1.0, 0.0, 0.5], dtype=torch.float32)
    req_ids = torch.tensor([0, 3, -1, 99, 1, 1], dtype=torch.int32)
    query_pos = torch.tensor([0, 5, -1, -1, 2, -1], dtype=torch.int32)
    ts = gather_token_steering_scale(scales, req_ids, query_pos >= 0)
    # Last token has req_ids==1 (scale 1.0) but query_pos==-1 (padded), so its scale is masked to 0.0.
    assert torch.equal(ts.squeeze(1), torch.tensor([0.0, 0.5, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32))

    g = torch.Generator().manual_seed(99)
    replicated_out = torch.randn((6, QW_HIDDEN), generator=g, dtype=torch.bfloat16)
    original_out = replicated_out.clone()
    out = qw_steer_attention(replicated_out, layer, ts)
    assert out is not replicated_out
    assert torch.equal(replicated_out.view(torch.uint16), original_out.view(torch.uint16))
    for r in (0, 2, 3, 5):
        assert torch.equal(out[r].view(torch.uint16), replicated_out[r].view(torch.uint16))

    q = layer.basis
    p_mat = torch.eye(QW_HIDDEN, dtype=torch.float32) - layer.strength * (q.t() @ q)
    out_fp32 = project_subspace_steering(replicated_out.float(), q, layer.strength, ts)
    assert torch.allclose(out_fp32[4], replicated_out[4].float() @ p_mat.t(), atol=1e-5, rtol=1e-5)

    ctx = ParameterContext(gpus=(), world_size=4, checkpoint=None, root=None)
    Qwen38Parameters(steering_sidecar=str(syn)).validate(ctx)
    with pytest.raises(UsageError, match="cannot accompany --shard-hyperconnections"):
        Qwen38Parameters(steering_sidecar=str(syn), shard_hyperconnections=True).validate(ctx)


def _build_deepseek_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `deepseek41/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = BatchInputs.allocate(64, 8, dev, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    buffers["cache.layer0.kv"] = torch.zeros((4, 16), dtype=torch.uint8)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_inputs = (*inp.buffers(), "sampling_grammar_mask")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    resume_inputs = (*row_inputs, "steering_scales", "sampling_grammar_mask") if steering else (*row_inputs, "sampling_grammar_mask")
    maintenance_base = tuple(c.text_inputs("init").keys())

    sigs: dict[str, SimpleNamespace] = {}
    for k in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed"):
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=True,
            inputs=forward_inputs, outputs=(),
        )
    sigs["ds_resume"] = SimpleNamespace(
        name="ds_resume", kind="resume", batch_size=4, token_count=1,
        token_capacity=1, speculation_enabled=False,
        inputs=resume_inputs, outputs=(),
    )
    for k in ("init", "restore", "snapshot"):
        fields = row_inputs if k == "snapshot" else maintenance_base
        sigs[f"ds_{k}"] = SimpleNamespace(
            name=f"ds_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=(*fields, "page_tables"), outputs=(),
        )
    sigs["ds_vision"] = SimpleNamespace(
        name="ds_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def _build_qwen_bootstrap_signatures(steering: bool) -> tuple[dict[str, SimpleNamespace], dict[str, torch.Tensor]]:
    """Construct hand-built signatures mirroring the field lists in `qwen38/bootstrap.py`."""
    dev = torch.device("cpu")
    inp = QwenDecoderInputs.allocate(dev, context=4096, tokens=64, capacity=4, steering=steering)
    buffers = dict(inp.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    for k in ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens"):
        buffers[k] = torch.zeros(4, dtype=torch.int32)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)

    forward_fields = (*inp.buffers(), "sampling_grammar_mask")
    state_fields = ("state_source_slots", "state_destination_slots", "state_qsa_slots", "state_accepted_tokens")
    admission_fields = tuple(k for k in c.text_inputs("init") if k not in state_fields)
    snapshot_fields = tuple(f for f in forward_fields if f != "steering_scales")

    sigs: dict[str, SimpleNamespace] = {}
    for k in EXPECTED_TEXT_FORWARD_KINDS:
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=64,
            token_capacity=6, speculation_enabled=(k != "resume"),
            inputs=forward_fields, outputs=(),
        )
    for k in ("init", "restore", "snapshot"):
        fields = state_fields + (snapshot_fields if k == "snapshot" else ("request_state_rows", *admission_fields))
        if k == "restore":
            fields += ("page_tables",)
        sigs[f"qw_{k}"] = SimpleNamespace(
            name=f"qw_{k}", kind=k, batch_size=4, token_count=1,
            token_capacity=1, speculation_enabled=False,
            inputs=fields, outputs=(),
        )
    sigs["qw_vision"] = SimpleNamespace(
        name="qw_vision", kind="vision", batch_size=1, token_count=256,
        token_capacity=1, speculation_enabled=False,
        inputs=("vision_patches",), outputs=(),
    )
    return sigs, buffers


def test_deepseek41_and_qwen38_contracts_bind_text_forwards_and_exclude_maintenance() -> None:
    pool_qw = SimpleNamespace(
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8))
    )
    sigs_qw_off, bufs_qw_off = _build_qwen_bootstrap_signatures(steering=False)
    mc_qw_off = qw_contract.prepare(sigs_qw_off, bufs_qw_off, pool_qw, page_tokens=64, draft_lag=1, steering=False)
    assert "core_parameters" not in mc_qw_off
    for g in mc_qw_off["graphs"]:
        assert all(b["buffer"] != "steering_scales" for b in g["inputs"])

    sigs_qw_on, bufs_qw_on = _build_qwen_bootstrap_signatures(steering=True)
    mc_qw_on = qw_contract.prepare(sigs_qw_on, bufs_qw_on, pool_qw, page_tokens=64, draft_lag=1, steering=True)
    assert mc_qw_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_qw = {sigs_qw_on[g["graph"]].kind: g for g in mc_qw_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_qw[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["source"] == p.CORE_PARAMETER and sb[0]["indexing"] == p.SUBMISSION_ROW
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_qw[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    pool_ds = SimpleNamespace(
        pages={"layer0.kv": torch.zeros((4, 16), dtype=torch.uint8)},
        config=SimpleNamespace(text={"compress_ratios": [1]}),
        layout=SimpleNamespace(row_bytes=64, region=lambda _n: SimpleNamespace(offset=0, nbytes=8)),
    )
    sigs_ds_off, bufs_ds_off = _build_deepseek_bootstrap_signatures(steering=False)
    mc_ds_off = ds_contract.prepare(sigs_ds_off, bufs_ds_off, pool_ds, page_tokens=128, draft_lag=0, steering=False)
    assert "core_parameters" not in mc_ds_off

    sigs_ds_on, bufs_ds_on = _build_deepseek_bootstrap_signatures(steering=True)
    mc_ds_on = ds_contract.prepare(sigs_ds_on, bufs_ds_on, pool_ds, page_tokens=128, draft_lag=0, steering=True)
    assert mc_ds_on["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind_ds = {sigs_ds_on[g["graph"]].kind: g for g in mc_ds_on["graphs"]}
    for fk in EXPECTED_TEXT_FORWARD_KINDS:
        sb = [b for b in by_kind_ds[fk]["inputs"] if b["buffer"] == "steering_scales"]
        assert len(sb) == 1 and sb[0]["parameter"] == "steering_scale"
    for mk in EXPECTED_NON_STEERED_KINDS:
        assert [b for b in by_kind_ds[mk]["inputs"] if b["buffer"] == "steering_scales"] == []

    assert bind_steering_contract({"prefill": {}}, enabled=False) == ()


def test_deepseek41_pre_allreduce_attention_linearity_and_split_mhc_fused_path(tmp_path: Path) -> None:
    """Verify steer_attention linearity in real arithmetic and two-layer linked ffn_fused_mhc handoff."""
    from hyperflare_recipes.components.mhc_overlap import link_fused_mhc_layers

    syn = _write_deepseek_sidecar(tmp_path / "ds_fused.safetensors")
    sc = DeepSeekSteeringSidecar.load(syn, torch.device("cpu"), hidden_size=DS_HIDDEN)
    layer = sc.layers[4]
    g = torch.Generator().manual_seed(2026)

    # 1. Device mismatch fails loudly rather than silently launching cross-device pointers
    with pytest.raises(ValueError, match="same device"):
        project_subspace_steering(
            torch.zeros((2, DS_HIDDEN), dtype=torch.bfloat16),
            layer.direction.to("meta"),
            layer.alpha_tensor,
            torch.zeros((2, 1), dtype=torch.float32),
        )

    # 2. Pre-AllReduce algebraic linearity in real arithmetic (FP32) + BF16 -0.0/0.0 bit preservation
    partials = [torch.randn((4, DS_HIDDEN), generator=g, dtype=torch.bfloat16) for _ in range(4)]
    partials[0][0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    scales = torch.tensor([[0.0], [-0.0], [0.5], [1.0]], dtype=torch.float32)

    pre_sum_fp32 = sum(
        project_subspace_steering(
            p.float(), layer.direction, layer.alpha_tensor, scales, gain_delta=layer.attention_gain_delta
        )
        for p in partials
    )
    post_sum_fp32 = project_subspace_steering(
        sum(p.float() for p in partials),
        layer.direction,
        layer.alpha_tensor,
        scales,
        gain_delta=layer.attention_gain_delta,
    )
    assert torch.allclose(pre_sum_fp32, post_sum_fp32, atol=1e-5, rtol=1e-5)

    steered_p0 = ds_steer_attention(partials[0], layer, scales)
    assert torch.equal(steered_p0[:2].view(torch.uint16), partials[0][:2].view(torch.uint16))
    assert not torch.equal(steered_p0[3].view(torch.uint16), partials[0][3].view(torch.uint16))

    # 3. Two actually linked layers through real `link_fused_mhc_layers([layer0, layer1])`:
    #    layer0 (steered) sets `defer_mlp_reduce = True`, feeds steered `attended` into `ffn_fused_mhc`,
    #    and hands `(routed, steered_shared, residual, post, comb)` into layer1's `attn_fused_mhc`.
    tokens = 4
    raw_attended_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_routed_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_shared_0 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    raw_attended_1 = torch.randn((tokens, DS_HIDDEN), generator=g, dtype=torch.bfloat16)
    res_in = torch.zeros((tokens, 4, DS_HIDDEN), dtype=torch.bfloat16)
    norm_in = torch.zeros((tokens, DS_HIDDEN), dtype=torch.bfloat16)
    post_t = torch.zeros((tokens, 4), dtype=torch.float32)
    comb_t = torch.zeros((tokens, 4), dtype=torch.float32)
    mix_t = torch.zeros((tokens, 4), dtype=torch.float32)

    shared_runtime = object()
    seen_l0_fused_x: list[torch.Tensor] = []
    seen_l1_attn_sum: list[torch.Tensor] = []

    class _MockAttnFusedMhc:
        runtime = shared_runtime

        def __call__(self, prev_routed, prev_res, prev_post, prev_comb, *, pre_mix, input_addend=None):
            assert input_addend is not None
            seen_l1_attn_sum.append(prev_routed + input_addend)
            return prev_res, norm_in, None, None

    layer0 = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        carry=False,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=True,
        attn_fused_mhc=None,
        ffn_fused_mhc=lambda x, r, p, c, *, pre_mix, dependencies=(): (seen_l0_fused_x.append(x) or (r, norm_in, None, None)),
        fused_mhc_runtime=shared_runtime,
        defer_mlp_reduce=False,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=layer,
        concurrent_shared=None,
        post=None,
        attention_hc=SimpleNamespace(
            post_y_norm=lambda *a, **kw: (res_in, norm_in, None, None),
            start_sinkhorn=lambda r, dep, *, anchors=(): "attn_tok_0",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        attention=lambda norm, meta, sel, **kw: (raw_attended_0, (), sel),
        ffn_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep, *, anchors=(): "ffn_tok_0",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        router_projection=lambda x: x,
        router=lambda logits, **kw: SimpleNamespace(ids=None, weights=None, selected_logits=None),
        experts=lambda norm, ids, w, **kw: raw_routed_0,
        shared=lambda norm: raw_shared_0,
    )
    layer1 = SimpleNamespace(
        row_shard_dma=False,
        row_shard_roce=False,
        engram=None,
        carry=True,
        pipelined_ffn=False,
        pipelined_attn=None,
        pipelined_attn_hc=False,
        split_mhc=True,
        attn_fused_mhc=_MockAttnFusedMhc(),
        ffn_fused_mhc=lambda x, r, p, c, *, pre_mix, dependencies=(): (r, norm_in, None, None),
        fused_mhc_runtime=shared_runtime,
        defer_mlp_reduce=False,
        has_image_mask=False,
        has_valid_tokens=False,
        steering=None,
        concurrent_shared=None,
        post=None,
        attention_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep, *, anchors=(): "attn_tok_1",
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        attention=lambda norm, meta, sel, **kw: (raw_attended_1, (), sel),
        ffn_hc=SimpleNamespace(
            start_sinkhorn=lambda r, dep, *extra, anchors=(): SimpleNamespace(pre_out=None),
            finish_sinkhorn=lambda tok, dep: (post_t, comb_t, mix_t),
        ),
        router_projection=lambda x: x,
        router=lambda logits, **kw: SimpleNamespace(ids=None, weights=None, selected_logits=None),
        experts=lambda norm, ids, w, **kw: raw_routed_0,
        shared=lambda norm: raw_shared_0,
        mlp_reduce=lambda x, dependencies=(): x,
    )

    link_fused_mhc_layers([layer0, layer1])
    assert layer0.defer_mlp_reduce is True
    assert layer1.defer_mlp_reduce is False

    meta = SimpleNamespace(steering_scale=scales, token_ids=torch.zeros(tokens, dtype=torch.int64))
    incoming_01, mix_01, _, _ = DeepSeekPreparedLayer.__call__(layer0, (res_in,), mix_t, meta, None, None)
    assert len(seen_l0_fused_x) == 1
    expected_att_0 = ds_steer_attention(raw_attended_0, layer, scales)
    assert torch.equal(seen_l0_fused_x[0].view(torch.uint16), expected_att_0.view(torch.uint16))
    assert len(incoming_01) == 5

    DeepSeekPreparedLayer.__call__(layer1, incoming_01, mix_01, meta, None, None)
    assert len(seen_l1_attn_sum) == 1
    expected_l1_sum = raw_routed_0 + ds_steer_shared(raw_shared_0, layer, scales)
    assert torch.equal(seen_l1_attn_sum[0].view(torch.uint16), expected_l1_sum.view(torch.uint16))
    assert torch.equal(seen_l1_attn_sum[0][:2].view(torch.uint16), (raw_routed_0 + raw_shared_0)[:2].view(torch.uint16))
    assert not torch.equal(seen_l1_attn_sum[0][3].view(torch.uint16), (raw_routed_0 + raw_shared_0)[3].view(torch.uint16))


def test_triton_subspace_steering_sm120_offline_compile() -> None:
    """Compile all production sm_120 Triton steering specializations (including gain-only) on CPU."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.components.steering import _project_subspace_steering_kernel

    target = GPUTarget("cuda", 120, 32)
    signature = {
        "InPtr": "*bf16",
        "OutPtr": "*bf16",
        "BasisPtr": "*fp32",
        "ReadBasisPtr": "*fp32",
        "GainPtr": "*fp32",
        "ScalePtr": "*fp32",
        "StrengthPtr": "*fp32",
        "strength": "fp64",  # Whole-forward compilation may widen Python floats.
        "in_row_stride": "i32",
        "out_row_stride": "i32",
        "basis_row_stride": "i32",
        "read_basis_row_stride": "i32",
        "scale_row_stride": "i32",
        "strength_stride": "i32",
    }
    for hidden, rank, has_strength, has_gain, tensor_strength in (
        (5120, 1, True, True, True),
        (5120, 1, True, False, True),
        (5120, 1, True, True, False),
        (5120, 1, True, False, False),
        (5120, 1, False, True, False),
        (2560, 2, True, False, False),
        (4096, 1, True, False, False),
        (4096, 2, True, False, False),
        (4096, 3, True, False, False),
        (4096, 3, True, False, True),
    ):
        for in_ptr, out_ptr in (("*bf16", "*bf16"), ("constexpr", "*bf16"), ("*bf16", "*fp16"), ("*bf16", "*fp32")):
            variant_signature = signature | {"InPtr": in_ptr, "OutPtr": out_ptr}
            constexprs = {
                "HIDDEN": hidden,
                "RANK": rank,
                "HAS_STRENGTH": has_strength,
                "STRENGTH_IS_TENSOR": tensor_strength,
                "HAS_GAIN": has_gain,
                "BLOCK_D": 1024,
            }
            if in_ptr == "constexpr":
                constexprs["InPtr"] = None
            src = ASTSource(
                fn=_project_subspace_steering_kernel,
                signature=variant_signature,
                constexprs=constexprs,
            )
            compiled = triton.compile(src, target=target, options={"num_warps": 8})
            assert compiled.asm.get("ptx")


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity check")
def test_triton_subspace_steering_cuda_matches_torch_reference(
    monkeypatch: pytest.MonkeyPatch, inplace: bool,
) -> None:
    import hyperflare_recipes.components.steering as st_mod

    ref_fn = st_mod._project_subspace_steering_torch
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(777)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("CUDA BF16 Triton test unexpectedly fell back to PyTorch reference")

    for hidden, rank, strength, has_gain, asymmetric in (
        (5120, 1, 1.35, True, False),
        (5120, 1, 1.35, False, False),
        (5120, 1, 0.0, True, False),
        (2560, 2, 1.35, False, False),
        (4096, 3, 1.35, False, False),
        (4096, 3, torch.tensor([0.5, 1.0, 1.5], device=dev), False, False),
        (4096, 3, torch.tensor([0.5, 1.0, 1.5], device=dev), True, True),
    ):
        # Include row-strided non-contiguous x (sliced from wider stride) and explicit BF16 NaN payload
        backing = torch.randn((34, hidden), generator=g, device=dev, dtype=torch.bfloat16)
        x = backing[::2]
        x[0] = torch.tensor(-0.0, device=dev, dtype=torch.bfloat16)
        x[1, 0] = torch.tensor(0x7FC1, device=dev, dtype=torch.uint16).view(torch.bfloat16)
        raw_b = torch.randn((rank, hidden), generator=g, device=dev, dtype=torch.float32)
        basis, _ = torch.linalg.qr(raw_b.t(), mode="reduced")
        basis = basis.t().contiguous()
        read_basis = torch.randn((rank, hidden), generator=g, device=dev, dtype=torch.float32) if asymmetric else None
        gain = torch.randn((hidden,), generator=g, device=dev, dtype=torch.float32) * 0.05 if has_gain else None
        scales = torch.tensor(
            [[0.0], [-0.0], [0.25], [0.5], [1.0]] + [[float(i % 3) * 0.5] for i in range(12)],
            device=dev,
            dtype=torch.float32,
        )
        basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
        x_orig = backing.clone()[::2]
        out_torch = ref_fn(
            x_orig, basis_2d, strength, scales, gain_delta=gain,
            read_input=x_orig if asymmetric else None, read_basis=read_basis, inplace=False,
        )
        with monkeypatch.context() as mp:
            mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
            out_triton = project_subspace_steering(
                x, basis, strength, scales, gain_delta=gain,
                read_input=x if asymmetric else None, read_basis=read_basis, inplace=inplace,
            )
        assert (out_triton is x) == inplace
        if not inplace:
            assert torch.equal(x.view(torch.uint16), x_orig.view(torch.uint16))
        if rank == 1 and strength != 0.0:
            alpha = torch.tensor([strength], device=dev, dtype=torch.float32)
            with monkeypatch.context() as mp:
                mp.setattr(st_mod, "_project_subspace_steering_torch", _forbid_fallback)
                bound = project_subspace_steering(x_orig.clone(), basis, alpha, scales, gain_delta=gain, inplace=True)
            assert torch.equal(bound.view(torch.uint16), out_triton.view(torch.uint16))
        zero_rows = (scales[:, 0] == 0.0)
        nz_rows = ~zero_rows
        assert torch.equal(out_triton[zero_rows].view(torch.uint16), x_orig[zero_rows].view(torch.uint16))
        assert not torch.equal(out_triton[nz_rows].view(torch.uint16), x_orig[nz_rows].view(torch.uint16))
        assert torch.allclose(out_triton[nz_rows].float(), out_torch[nz_rows].float(), atol=1e-4, rtol=2 * (2**-7))

    # Capture rank-3 vector-strength projection and replay live scales in both ownership modes.
    x_g = torch.randn((4, 5120), generator=g, device=dev, dtype=torch.bfloat16)
    x_g_orig = x_g.clone()
    b_g = torch.randn((3, 5120), generator=g, device=dev, dtype=torch.float32)
    b_g = torch.linalg.qr(b_g.t(), mode="reduced").Q.t().contiguous()
    strength_g = torch.tensor([0.5, 1.0, 1.5], device=dev, dtype=torch.float32)
    gd_g = torch.randn((5120,), generator=g, device=dev, dtype=torch.float32) * 0.05
    s_g = torch.zeros((4, 1), device=dev, dtype=torch.float32)
    # Warmup before capture
    _ = project_subspace_steering(x_g, b_g, strength_g, s_g, gain_delta=gd_g, inplace=inplace)
    torch.cuda.synchronize()
    x_g.copy_(x_g_orig)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_g = project_subspace_steering(x_g, b_g, strength_g, s_g, gain_delta=gd_g, inplace=inplace)
    assert (out_g is x_g) == inplace
    x_g.copy_(x_g_orig)
    s_g.fill_(0.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g.view(torch.uint16), x_g_orig.view(torch.uint16))
    x_g.copy_(x_g_orig)
    s_g.copy_(torch.tensor([[0.0], [1.0], [0.5], [1.0]], device=dev, dtype=torch.float32))
    graph.replay()
    torch.cuda.synchronize()
    ref_g = ref_fn(x_g_orig, b_g, strength_g, s_g, gain_delta=gd_g, inplace=False)
    assert torch.equal(out_g[0].view(torch.uint16), x_g_orig[0].view(torch.uint16))
    assert not torch.equal(out_g[1].view(torch.uint16), x_g_orig[1].view(torch.uint16))
    assert torch.allclose(out_g[1:].float(), ref_g[1:].float(), atol=1e-4, rtol=2 * (2**-7))


def test_metadata_pack_seams_fast_path_forwards_steering_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """SM103 fused seams metadata pack must populate steering_scale for live rows and zero padded rows."""
    import hyperflare_recipes.components.sm103_inkling2_seams_kernel as seams_mod

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    calls: list[int] = []

    def _fake_launch(
        starts, lengths, state_rows, pages, tokens, live_rows, rotary_offset,
        out_token_ids, out_sample_indices, out_query_start_loc, out_state_rows,
        out_starts, out_lengths, out_requests, out_positions, out_page_table,
        out_token_page_table, out_live_counts, out_rotary_positions,
    ) -> None:
        calls.append(1)
        out_token_ids.copy_(torch.tensor([10, 11, 20, 0, 0], dtype=torch.int64))
        out_sample_indices.copy_(torch.tensor([1, 2], dtype=torch.int64))
        out_query_start_loc.copy_(torch.tensor([0, 2, 3], dtype=torch.int32))
        out_state_rows.copy_(state_rows)
        out_starts.copy_(starts)
        out_lengths.copy_(lengths.to(torch.int32))
        out_requests.copy_(torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64))
        out_positions.copy_(torch.tensor([5, 6, 9, -1, -1], dtype=torch.int64))
        out_page_table.copy_(pages)
        if out_token_page_table is not None:
            out_token_page_table.copy_(pages[out_requests])
        out_live_counts.copy_(torch.tensor([3, 2], dtype=torch.int32))

    monkeypatch.setattr(
        seams_mod,
        "loaded_if_ready",
        lambda _device: SimpleNamespace(launch_fused_metadata_pack_pdl=_fake_launch),
    )

    starts = torch.tensor([5, 9], dtype=torch.int64)
    lengths = torch.tensor([2, 1], dtype=torch.int32)
    state_rows = torch.tensor([1, 2], dtype=torch.int64)
    pages = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    tokens = torch.tensor([[10, 11], [20, 0]], dtype=torch.int64).as_subclass(_FakeCudaTensor)
    live_rows = torch.tensor(2, dtype=torch.int32)
    scales = torch.tensor([0.25, 0.8], dtype=torch.float32)

    packed = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=5, steering_scales=scales,
    )
    assert len(calls) == 1
    assert packed.steering_scale is not None
    assert torch.equal(
        packed.steering_scale,
        torch.tensor([[0.25], [0.25], [0.8], [0.0], [0.0]], dtype=torch.float32),
    )

    unsteered = Metadata.pack(
        starts, lengths, state_rows, pages, tokens, live_rows,
        token_capacity=5, steering_scales=None,
    )
    assert len(calls) == 2
    assert unsteered.steering_scale is None


def test_tiered_moe_offload_and_steering_sidecar_coexist_on_preparation_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combined --tiered-moe-offload and --steering-sidecar configs preserve properties and disjoint identity keys."""
    from dataclasses import replace
    import json

    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment
    from hyperflare_recipes.parameters import TieredMoeOffloadParameters
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.qwen38 import bootstrap as qw_bootstrap

    qw_sidecar = _write_qwen_sidecar(tmp_path / "qw_steer.safetensors", num_layers=4)
    ds_sidecar = _write_deepseek_sidecar(tmp_path / "ds_steer.safetensors", layers=range(4, 6))

    # 1. Qwen3.8 combined config + _identity payload verification
    qw_offload = TieredMoeOffloadParameters(
        enabled=True,
        offloaded_expert_bytes=67_947_724_800,
        default_predictor_model="qwen38",
    )
    qw_params = replace(
        Qwen38Parameters(),
        tiered_moe_offload=qw_offload,
        steering_sidecar=str(qw_sidecar),
    )
    qw_params.validate(ParameterContext(world_size=1))
    qw_cfg = qw_bootstrap.PreparationConfig(parameters=qw_params)
    assert qw_cfg.tiered_moe_offload.enabled is True
    assert qw_cfg.steering_sidecar == str(qw_sidecar)

    captured_payloads: list[dict] = []
    real_dumps = json.dumps

    def _capture_dumps(obj, *args, **kwargs):
        if isinstance(obj, dict) and "checkpoint" in obj:
            captured_payloads.append(dict(obj))
        return real_dumps(obj, *args, **kwargs)

    manifest = SimpleNamespace(
        headers_sha256="hdr-sha",
        metadata_sha256={"config.json": "cfg-sha"},
    )
    qw_hex = "ab" * 32
    with monkeypatch.context() as mp:
        mp.setattr(qw_bootstrap.json, "dumps", _capture_dumps)
        id_both = qw_bootstrap._identity(manifest, 1, config=qw_cfg, steering_sha256=qw_hex)
        id_no_steer = qw_bootstrap._identity(manifest, 1, config=qw_cfg, steering_sha256=None)
        qw_cfg_no_offload = qw_bootstrap.PreparationConfig(
            parameters=replace(qw_params, tiered_moe_offload=replace(qw_offload, enabled=False))
        )
        id_no_offload = qw_bootstrap._identity(manifest, 1, config=qw_cfg_no_offload, steering_sha256=qw_hex)

    assert id_both != id_no_steer
    assert id_both != id_no_offload
    both_payload = captured_payloads[0]
    assert both_payload["steering_sidecar_sha256"] == qw_hex
    assert both_payload["tiered_moe_offload"] == "learned"
    assert "qwen38/model.safetensors" in both_payload["tiered_moe_weights"]

    # 2. DeepSeek-V4.1 combined config (TP2 + --tiered-moe-offload + --steering-sidecar)
    ds_offload = TieredMoeOffloadParameters(
        enabled=True,
        offloaded_expert_bytes=288_777_830_400,
        default_predictor_model="deepseek41",
    )
    ds_params = replace(
        DeepSeek41Parameters(),
        tiered_moe_offload=ds_offload,
        steering_sidecar=str(ds_sidecar),
        row_shard_prefill=False,
    )
    ds_params.validate(ParameterContext(world_size=2))
    ds_cfg = ds_bootstrap.PreparationConfig(devices=(0, 1), parameters=ds_params)
    assert ds_cfg.tiered_moe_offload.enabled is True
    assert ds_cfg.steering_sidecar == str(ds_sidecar)

    ds_tiered_fields = TieredMoeAttachment.identity_fields_for(ds_cfg.tiered_moe_offload)
    assert set(ds_tiered_fields) == {"tiered_moe_offload", "tiered_moe_weights"}
    assert "steering_sidecar_sha256" not in ds_tiered_fields
    assert ds_tiered_fields["tiered_moe_offload"] == "learned"
    assert "deepseek41/model.safetensors" in ds_tiered_fields["tiered_moe_weights"]
    ds_identity_payload = {
        "contract": "deepseek41.graph-inputs.v1",
        **ds_tiered_fields,
        "steering_sidecar_sha256": "cd" * 32,
    }
    assert set(ds_identity_payload) == {
        "contract",
        "tiered_moe_offload",
        "tiered_moe_weights",
        "steering_sidecar_sha256",
    }


def test_deepseek41_sm103_reference_rejects_steering_sidecar(tmp_path: Path) -> None:
    """DeepSeek V4.1 SM103 TP1 reference preparation must explicitly reject --steering-sidecar."""
    from dataclasses import replace

    from hyperflare_recipes.components.expert_placement import ExpertPlacement
    from hyperflare_recipes.recipes.deepseek41 import bootstrap as ds_bootstrap
    from hyperflare_recipes.recipes.deepseek41.sm103 import SM103Config

    syn = _write_deepseek_sidecar(tmp_path / "ds_sm103.safetensors")
    sm103_gpu = SimpleNamespace(capability=(10, 3))
    with pytest.raises(UsageError, match="reference SM103 preparation does not support --steering-sidecar"):
        DeepSeek41Parameters(steering_sidecar=str(syn)).validate(
            ParameterContext(gpus=(sm103_gpu,), world_size=1, checkpoint=None, root=None)
        )

    target = ExpertPlacement(384, tuple(range(160, 384)), tuple(range(256)))
    draft = ExpertPlacement(128, (), tuple(range(128)))
    placements = tuple((f"layers.{i}.ffn", target) for i in range(40)) + tuple(
        (f"mtp.{i}.ffn", draft) for i in range(3)
    )
    sm103_cfg = SM103Config(placements)

    # Without steering_sidecar, SM103 TP1 reference PreparationConfig constructs cleanly.
    ok_cfg = ds_bootstrap.PreparationConfig(
        devices=(0,),
        kernel_cache=tmp_path,
        sm103=sm103_cfg,
        parameters=replace(DeepSeek41Parameters(), row_shard_prefill=False, expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None)),
    )
    assert ok_cfg.steering_sidecar is None

    # With steering_sidecar, PreparationConfig must fail closed instead of silently dropping it.
    with pytest.raises(ValueError, match="reference SM103 preparation does not support --steering-sidecar"):
        ds_bootstrap.PreparationConfig(
            devices=(0,),
            kernel_cache=tmp_path,
            sm103=sm103_cfg,
            parameters=replace(
                DeepSeek41Parameters(),
                row_shard_prefill=False,
                expert_scale_compression=replace(DeepSeek41Parameters().expert_scale_compression, encoding=None),
                steering_sidecar=str(syn),
            ),
        )


def test_prepared_batch_begin_skips_steering_gather_for_validator_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedBatch.begin skips steering_scale gather when Metadata was allocated without steering, even after functional()."""
    import hyperflare_recipes.components.paged_batch as pb

    device = torch.device("cpu")
    capacity = 4
    tokens = 4
    blocks = 2
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, steering=True)
    inputs.steering_scales.copy_(torch.tensor([0.25, 0.75, 0.0, 0.5], dtype=torch.float32))
    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    inputs.row_generations[:2].copy_(torch.tensor([1, 1], dtype=torch.int32))
    inputs.page_tables[0, 0] = 0
    inputs.page_tables[1, 0] = 1
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=32,
        generation=torch.tensor([1, 1, 0, 0], dtype=torch.int32),
        status=torch.zeros(capacity, dtype=torch.int32),
        error_code=torch.zeros(capacity, dtype=torch.int32),
    )
    pool = SimpleNamespace(
        capacity=capacity,
        state_rows=capacity,
        backing=SimpleNamespace(nbytes=0),
    )
    shard = SimpleNamespace(world_size=1)
    monkeypatch.setattr(
        pb,
        "PreparedTokenState",
        lambda *a, **kw: SimpleNamespace(
            prepare=lambda: None,
            functional=lambda: None,
            consume=lambda *x: None,
            gather=lambda: (
                torch.tensor([5, 6], dtype=torch.int64),
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([1, 1], dtype=torch.int32),
            ),
        ),
    )

    validator_meta = Metadata.allocate(tokens, 2, blocks, device, steering=False)
    steered_meta = Metadata.allocate(tokens, 2, blocks, device, steering=True)
    validator_batch = pb.PreparedBatch(inputs, requests, validator_meta, pool=pool, mode="decode", shard=shard).functional()
    steered_batch = pb.PreparedBatch(inputs, requests, steered_meta, pool=pool, mode="decode", shard=shard).functional()
    assert validator_batch.metadata is None
    assert steered_batch.metadata is None

    gather_calls = 0
    orig_gather = pb.gather_token_steering_scale

    def spy_gather(*args, **kwargs):
        nonlocal gather_calls
        gather_calls += 1
        return orig_gather(*args, **kwargs)

    monkeypatch.setattr(pb, "gather_token_steering_scale", spy_gather)

    totals = torch.zeros((1, 2 * capacity), dtype=torch.bfloat16)
    totals[0, capacity : capacity + 2] = 1.0
    present = torch.tensor([True, True, False, False])

    out_validator = validator_batch.begin(totals, present=present)
    assert out_validator.steering_scale is None
    assert gather_calls == 0

    out_steered = steered_batch.begin(totals, present=present)
    assert gather_calls == 1
    assert out_steered.steering_scale is not None
    assert out_steered.steering_scale.shape == (tokens, 1)
    assert torch.allclose(out_steered.steering_scale[:2, 0], torch.tensor([0.25, 0.75]))
    assert torch.all(out_steered.steering_scale[2:, 0] == 0.0)


def test_sidecar_loaders_require_hidden_size_and_check_layer_count_before_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sidecar loaders require explicit hidden_size, check layer_count before allocating buffers, and support Qwen4 hidden_size=2048."""
    import hyperflare_recipes.recipes.deepseek41.steering as ds_steering_mod
    import hyperflare_recipes.recipes.qwen38.steering as qw_steering_mod

    ds_path = _write_deepseek_sidecar(tmp_path / "ds_req.safetensors")
    qw_path = _write_qwen_sidecar(tmp_path / "qw_req.safetensors")

    with pytest.raises(TypeError):
        DeepSeekSteeringSidecar.load(ds_path, torch.device("cpu"))
    with pytest.raises(TypeError):
        QwenSteeringSidecar.load(qw_path, torch.device("cpu"))

    def fail_alloc(*_args, **_kwargs):
        raise AssertionError("persistent_copy should not run when layer_count validation fails")

    monkeypatch.setattr(ds_steering_mod, "persistent_copy", fail_alloc)
    monkeypatch.setattr(qw_steering_mod, "persistent_copy", fail_alloc)

    with pytest.raises(ValueError, match="layer outside the DeepSeek V4.1 decoder"):
        DeepSeekSteeringSidecar.load(ds_path, torch.device("cpu"), hidden_size=DS_HIDDEN, layer_count=6)
    with pytest.raises(ValueError, match="layer outside the Qwen decoder"):
        QwenSteeringSidecar.load(qw_path, torch.device("cpu"), hidden_size=QW_HIDDEN, layer_count=3)

    monkeypatch.undo()
    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY

    qw4_hidden = QWEN4_35B_GEOMETRY.hidden_size
    assert qw4_hidden == 2048
    g = torch.Generator().manual_seed(77)
    b0 = torch.randn(qw4_hidden, generator=g, dtype=torch.float32)
    b0 = b0 / b0.norm()
    basis = torch.stack((b0, torch.zeros(qw4_hidden, dtype=torch.float32)), dim=0).to(torch.bfloat16)
    qw4_path = tmp_path / "qw4_sidecar.safetensors"
    save_file(
        {
            "layers.5.strength": torch.tensor(0.8, dtype=torch.float32),
            "layers.5.basis": basis,
        },
        str(qw4_path),
    )
    sc_qw4 = QwenSteeringSidecar.load(qw4_path, torch.device("cpu"), hidden_size=qw4_hidden, layer_count=40)
    assert list(sc_qw4.layers) == [5]
    assert sc_qw4.layers[5].basis.shape == (QW_RANK, qw4_hidden)


def test_gather_token_steering_scale_handles_empty_scales() -> None:
    """Empty steering_scales returns zero per-token scales without IndexError."""
    scales = torch.empty(0, dtype=torch.float32)
    rows = torch.tensor([0, 1, -1], dtype=torch.int64)
    out = gather_token_steering_scale(scales, rows, torch.tensor([True, True, False]))
    assert out.shape == (3, 1) and out.dtype == torch.float32
    assert torch.equal(out, torch.zeros((3, 1), dtype=torch.float32))


def test_prepared_batch_begin_rejects_missing_steering_scales_when_steered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PreparedBatch.begin fails closed when steering metadata is enabled but inputs lack steering_scales."""
    import hyperflare_recipes.components.paged_batch as pb

    device = torch.device("cpu")
    capacity = 4
    tokens = 4
    blocks = 2
    inputs = BatchInputs.allocate(tokens, blocks, device, capacity=capacity, steering=False)
    inputs.live_rows.fill_(2)
    inputs.row_slot_ids[:2].copy_(torch.tensor([0, 1], dtype=torch.int32))
    inputs.row_generations[:2].copy_(torch.tensor([1, 1], dtype=torch.int32))
    requests = SimpleNamespace(
        capacity=capacity,
        vocab_size=32,
        generation=torch.tensor([1, 1, 0, 0], dtype=torch.int32),
        status=torch.zeros(capacity, dtype=torch.int32),
        error_code=torch.zeros(capacity, dtype=torch.int32),
    )
    pool = SimpleNamespace(capacity=capacity, state_rows=capacity, backing=SimpleNamespace(nbytes=0))
    shard = SimpleNamespace(world_size=1)
    monkeypatch.setattr(
        pb,
        "PreparedTokenState",
        lambda *a, **kw: SimpleNamespace(
            prepare=lambda: None,
            functional=lambda: None,
            consume=lambda *x: None,
            gather=lambda: (
                torch.tensor([5, 6], dtype=torch.int64),
                torch.tensor([0, 0], dtype=torch.int64),
                torch.tensor([1, 1], dtype=torch.int32),
                torch.tensor([1, 1], dtype=torch.int32),
            ),
        ),
    )
    steered_meta = Metadata.allocate(tokens, 2, blocks, device, steering=True)
    batch = pb.PreparedBatch(inputs, requests, steered_meta, pool=pool, mode="decode", shard=shard).functional()
    totals = torch.zeros((1, 2 * capacity), dtype=torch.bfloat16)
    totals[0, capacity : capacity + 2] = 1.0
    present = torch.tensor([True, True, False, False])
    with pytest.raises(ValueError, match="steering metadata requires submission-row steering scales"):
        batch.begin(totals, present=present)


def _make_qwen38_decoder_stub(
    *,
    steered_layers: tuple[int, ...] = (0, 1, 3),
    row_shard_dma: bool = False,
    pipelined_prefill: bool = False,
    last_layer_single_row_tail: bool = False,
    qsa_row_gather: bool = False,
    has_combine_mix: bool = False,
    tokens: int = 8,
    hidden_size: int = 8,
    hc_count: int = 4,
):
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder
    from hyperflare_recipes.recipes.qwen38.steering import LayerSteering, SteeringSidecar

    residual_width = hc_count * hidden_size
    half = tokens // 2
    shard_tokens = half // 2
    shard_offset_a = 1
    shard_offset_b = half + 1

    class _FakeHC:
        def __init__(self, combine_mix: bool = False):
            self.has_combine_mix = combine_mix
            self.has_combine_mix_mlp = False

        def mix_runtime(self, residual, normalized=None):
            rows = residual.shape[0]
            mixed = residual[:, :hidden_size].clone()
            inj = torch.ones((rows, hc_count), dtype=torch.bfloat16)
            return mixed, inj

        def combine_norm_runtime(self, residual, block, injection):
            out = residual.clone()
            out[:, :hidden_size] = out[:, :hidden_size] + block
            return out, out[:, :hidden_size].clone()

        def combine_mix_runtime(self, residual, block, injection):
            out = residual.clone()
            out[:, :hidden_size] = out[:, :hidden_size] + block
            return out, out[:, :hidden_size].clone(), injection

        def combine_runtime(self, residual, block, injection):
            out = residual.clone()
            out[:, :hidden_size] = out[:, :hidden_size] + block
            return out

    class _FakeGDN:
        sharded = None

        def __call__(self, mixed, *, records=None, metadata=None, partitions=None):
            return torch.ones((mixed.shape[0], hidden_size), dtype=torch.bfloat16)

        def project_input_runtime(self, attn_full, *, input_encoded_bases=None, precomputed_ba=None):
            t = attn_full.clone()
            return (t, t, t, t, t, t)

        def finish_sequence_runtime(self, *args, qkvz=None, ba=None, metadata=None, input_dependencies=()):
            return torch.ones((qkvz.shape[0], hidden_size), dtype=torch.bfloat16)

    class _FakeQSA:
        def __init__(self, row_gather: bool):
            self.sharded = SimpleNamespace(mode="row") if row_gather else None

        def __call__(self, mixed, qsa_meta, *, input_encoded_bases=None):
            return torch.ones((mixed.shape[0], hidden_size), dtype=torch.bfloat16)

        def pre_gather_runtime(self, mixed, qsa_meta, *, input_encoded_bases=None):
            return SimpleNamespace(send=mixed.clone(), rows=mixed.shape[0])

        def gather_row_runtime(self, stage, *, gather_dependencies=()):
            return stage.send

        def attend_project_runtime(self, stage, gathered):
            return torch.ones((stage.rows, hidden_size), dtype=torch.bfloat16)

        def post_gather_runtime(self, stage, *, gather_dependencies=()):
            return torch.ones((stage.rows, hidden_size), dtype=torch.bfloat16)

    class _FakeMoE:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __call__(self, mixed, *, num_valid_tokens=None, combine_output=True, pending_pred_out=None):
            out = torch.zeros((mixed.shape[0], hidden_size), dtype=torch.bfloat16)
            return out if combine_output else (out, out)

        def local_shared_runtime(self, src):
            return torch.zeros((src.shape[0], hidden_size), dtype=torch.bfloat16)

    class _FakeCR:
        def __init__(self, *, rows_out: int | None = None, slice_indices: torch.Tensor | None = None):
            self.rows_out = rows_out
            self.slice_indices = slice_indices

        def start(self, x, *, dependencies=(), anchors=()):
            return x

        def finish(self, pending, dep, *, dependencies=()):
            if self.slice_indices is not None:
                return torch.index_select(pending, 0, self.slice_indices)
            if self.rows_out is not None and pending.shape[0] != self.rows_out:
                return torch.ones((self.rows_out, pending.shape[1]), dtype=pending.dtype)
            return pending

        def __call__(self, x, *, dependencies=()):
            return x

    layer_map = {}
    for layer_idx in steered_layers:
        basis = torch.zeros((2, hidden_size), dtype=torch.float32)
        basis[0, 0] = 1.0
        basis[1, 1] = 1.0
        layer_map[layer_idx] = LayerSteering(strength=0.5, basis=basis)
    sidecar = SteeringSidecar(layers=layer_map, sha256=b"" * 32)

    dec = qwen_decoder.PreparedDecoder.__new__(qwen_decoder.PreparedDecoder)
    dec.geometry = SimpleNamespace(
        hidden_size=hidden_size,
        residual_width=residual_width,
        hc_count=hc_count,
        linear_num_value_heads=2,
        num_experts_per_tok=2,
    )
    dec.weights = SimpleNamespace(steering=sidecar)
    dec.tokens = tokens
    dec.half_tokens = half
    dec.shard_tokens = shard_tokens
    dec.shard_offset_a = shard_offset_a
    dec.shard_offset_b = shard_offset_b
    dec.shard_rows_a = torch.arange(shard_offset_a, shard_offset_a + shard_tokens, dtype=torch.int64)
    dec.shard_rows_b = torch.arange(shard_offset_b, shard_offset_b + shard_tokens, dtype=torch.int64)
    dec.row_shard_dma = row_shard_dma
    dec.pipelined_prefill = pipelined_prefill
    dec.last_layer_single_row_tail = last_layer_single_row_tail
    dec.sample = True
    dec._single_row_final_mixer = last_layer_single_row_tail
    dec._single_row_residual = False
    dec._tiered_moe = None
    dec.embedding_injection = None
    dec.record_layout = None
    dec.context_capture = None
    dec.context_capture_reduce = None
    dec.context_layers = ()
    dec.sharded_context_layers = ()
    dec.capture_mixed_input = False
    dec.layer_outputs = None
    dec.residual_output = None
    dec.reductions = ()
    dec.ple = SimpleNamespace(
        publish_lookahead=lambda ple_meta: None,
        embedding_lookup=SimpleNamespace(publish=lambda ple_meta: None),
        add_to_residual=lambda res, ple_meta, parts=None: (res, None),
    )
    dec.embedding = lambda *, token_ids, num_rows: torch.ones((tokens, hidden_size), dtype=torch.bfloat16)
    dec.final_mixer = _FakeHC()
    dec.scoring = None
    dec.state = SimpleNamespace(finish_runtime=lambda rt, h, r: h)
    dec.lm_head = lambda s: s
    dec.sampler = None
    dec.layers = [
        (_FakeHC(has_combine_mix), _FakeGDN(), _FakeHC(), _FakeMoE()),
        (_FakeHC(has_combine_mix), _FakeGDN(), _FakeHC(), _FakeMoE()),
        (_FakeHC(has_combine_mix), _FakeGDN(), _FakeHC(), _FakeMoE()),
        (_FakeHC(has_combine_mix), _FakeQSA(qsa_row_gather), _FakeHC(), _FakeMoE()),
    ]
    dec._tail_pack_cols = hidden_size + residual_width + hc_count
    dec._tail_reductions = (_FakeCR(), _FakeCR())
    dec.row_shard_att_pack = tuple(SimpleNamespace(mode="bf16") for _ in dec.layers)
    dec.row_shard_ffn_pack = tuple("bf16" for _ in dec.layers)
    dec._prepare_ffn_shard = lambda moe, mixed_shard: mixed_shard
    dec._run_ffn_gathered = lambda moe, packed_full: torch.zeros((packed_full.shape[0], hidden_size), dtype=torch.bfloat16)
    dec.final_res_gather_a = _FakeCR(rows_out=half)
    dec.final_res_gather_b = _FakeCR(rows_out=half)
    dec.final_row_reduce = None
    dec.final_hidden_gather_a = _FakeCR(rows_out=half)
    dec.final_hidden_gather_b = _FakeCR(rows_out=half)

    if row_shard_dma:
        local_slice_a = dec.shard_rows_a
        local_slice_b = dec.shard_rows_b - half
        dec.pipelined_reductions = [
            (_FakeCR(), _FakeCR(), _FakeCR(), _FakeCR()),
            *(
                (
                    _FakeCR(rows_out=half),
                    _FakeCR(rows_out=half),
                    _FakeCR(slice_indices=local_slice_a),
                    _FakeCR(slice_indices=local_slice_b),
                    _FakeCR(rows_out=half),
                    _FakeCR(rows_out=half),
                    _FakeCR(slice_indices=local_slice_a),
                    _FakeCR(slice_indices=local_slice_b),
                )
                for _ in range(1, len(dec.layers))
            ),
        ]
    elif pipelined_prefill:
        dec.pipelined_reductions = [(_FakeCR(), _FakeCR(), _FakeCR(), _FakeCR()) for _ in dec.layers]
    else:
        dec.pipelined_reductions = ()
    return dec


def _make_qwen38_runtime(
    *,
    tokens: int = 8,
    live_tokens: int = 6,
    request_ids: list[int] | None = None,
    steering_scales: list[float] | None = None,
):
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata

    req = torch.tensor(
        request_ids if request_ids is not None else [0, 0, 1, 1, 2, 2, 3, 3],
        dtype=torch.int64,
    )
    pos = torch.tensor(
        [i if i < live_tokens else -1 for i in range(tokens)],
        dtype=torch.int64,
    )
    gdn = DeltaMetadata(
        query_start_loc=torch.tensor([0, live_tokens], dtype=torch.int32),
        convolution_slots=torch.tensor([0], dtype=torch.int32),
        fresh=torch.tensor([1], dtype=torch.int32),
        accepted_tokens=torch.tensor([0], dtype=torch.int32),
        state_indices=torch.tensor([0], dtype=torch.int32),
        initial_state_indices=torch.tensor([0], dtype=torch.int32),
        final_state_indices=torch.tensor([0], dtype=torch.int32),
        checkpoint_state_indices=torch.tensor([0], dtype=torch.int32),
        checkpoint_offsets=torch.tensor([0], dtype=torch.int32),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([live_tokens], dtype=torch.int32),
    )
    qsa = QSAMetadata.allocate(tokens=tokens, batch=1, context=64, device=torch.device("cpu"))
    qsa.query_positions.copy_(pos)
    qsa.rope_positions.copy_(pos[:, None])
    qsa.request_ids.copy_(req)
    qsa.query_start_loc.copy_(torch.tensor([0, live_tokens], dtype=torch.int32))
    qsa.sequence_lengths.fill_(live_tokens)
    qsa.is_prefilling.fill_(True)
    inputs = (
        None
        if steering_scales is None
        else SimpleNamespace(steering_scales=torch.tensor(steering_scales, dtype=torch.float32))
    )
    return SimpleNamespace(
        ple=SimpleNamespace(token_ids=torch.arange(tokens, dtype=torch.int64)),
        gdn=gdn,
        qsa=qsa,
        inputs=inputs,
        capture_metadata=None,
    )


@pytest.mark.parametrize("has_combine_mix", [False, True])
@pytest.mark.parametrize("single_row_tail", [False, True])
def test_qwen38_decoder_call_applies_steering_and_validates_scales(
    monkeypatch: pytest.MonkeyPatch,
    has_combine_mix: bool,
    single_row_tail: bool,
) -> None:
    """Qwen3.8 PreparedDecoder.__call__ enforces steering_scales and steers normal + single-row tail paths."""
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder

    dec = _make_qwen38_decoder_stub(
        steered_layers=(0, 1, 3),
        has_combine_mix=has_combine_mix,
        last_layer_single_row_tail=single_row_tail,
    )

    # Missing inputs or missing steering_scales fails closed before layer execution.
    with pytest.raises(ValueError, match="steering-enabled Qwen decoder requires submission-row steering_scales"):
        dec(_make_qwen38_runtime(steering_scales=None))
    missing_attr_rt = _make_qwen38_runtime(steering_scales=[0.25, 0.5, 0.75, 1.0])
    missing_attr_rt.inputs = SimpleNamespace(steering_scales=None)
    with pytest.raises(ValueError, match="steering-enabled Qwen decoder requires submission-row steering_scales"):
        dec(missing_attr_rt)

    recorded: list[tuple[int, list[float], torch.Tensor]] = []
    orig_steer = qwen_decoder.steer_attention

    def spy_steer(output, layer_steering, token_scale):
        steered = orig_steer(output, layer_steering, token_scale)
        layer_idx = next(idx for idx, val in dec.weights.steering.layers.items() if val is layer_steering)
        recorded.append((layer_idx, token_scale.squeeze(1).tolist(), steered))
        return steered

    monkeypatch.setattr(qwen_decoder, "steer_attention", spy_steer)
    rt = _make_qwen38_runtime(live_tokens=5, steering_scales=[0.2, 0.4, 0.6, 0.8])
    dec(rt)

    expected_full = [0.2, 0.2, 0.4, 0.4, 0.6, 0.0, 0.0, 0.0]
    assert [idx for idx, _, _ in recorded] == [0, 1, 3]
    assert recorded[0][1] == pytest.approx(expected_full)
    assert recorded[1][1] == pytest.approx(expected_full)
    # Layer 3 is the last layer: single-row tail slices token_scale at last_idx = live_tokens - 1 = 4.
    expected_l3 = [expected_full[4]] if single_row_tail else expected_full
    assert recorded[2][1] == pytest.approx(expected_l3)
    # Real steer_attention numerically removes 0.5 * s along basis rows 0 and 1 (from 1.0 -> 1.0 - 0.5*s).
    for _, scales, steered in recorded:
        for row_idx, s in enumerate(scales):
            assert steered[row_idx, 0].item() == pytest.approx(1.0 - 0.5 * s, abs=1e-2)
            assert steered[row_idx, 2].item() == pytest.approx(1.0, abs=1e-2)


@pytest.mark.parametrize("single_row_tail", [False, True])
def test_qwen38_decoder_run_pipelined_applies_steering_and_single_row_tail(
    monkeypatch: pytest.MonkeyPatch,
    single_row_tail: bool,
) -> None:
    """Qwen3.8 _run_pipelined aligns token_scale[:h], token_scale[h:], and last_idx single-row tail."""
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder

    dec = _make_qwen38_decoder_stub(
        steered_layers=(0, 1, 3),
        pipelined_prefill=True,
        last_layer_single_row_tail=single_row_tail,
    )
    recorded: list[tuple[int, list[float]]] = []
    orig_steer = qwen_decoder.steer_attention

    def spy_steer(output, layer_steering, token_scale):
        layer_idx = next(idx for idx, val in dec.weights.steering.layers.items() if val is layer_steering)
        recorded.append((layer_idx, token_scale.squeeze(1).tolist()))
        return orig_steer(output, layer_steering, token_scale)

    monkeypatch.setattr(qwen_decoder, "steer_attention", spy_steer)
    rt = _make_qwen38_runtime(live_tokens=6, steering_scales=[0.1, 0.3, 0.5, 0.9])
    dec(rt)

    expected_full = [0.1, 0.1, 0.3, 0.3, 0.5, 0.5, 0.0, 0.0]
    expected = [
        (0, expected_full[:4]),
        (0, expected_full[4:]),
        (1, expected_full[:4]),
        (1, expected_full[4:]),
    ]
    if single_row_tail:
        expected.append((3, [expected_full[5]]))
    else:
        expected.extend([(3, expected_full[:4]), (3, expected_full[4:])])
    assert [idx for idx, _ in recorded] == [idx for idx, _ in expected]
    for (_, got), (_, want) in zip(recorded, expected, strict=True):
        assert got == pytest.approx(want)


@pytest.mark.parametrize("qsa_row_gather", [False, True])
@pytest.mark.parametrize("single_row_tail", [False, True])
def test_qwen38_decoder_run_row_shard_dma_applies_steering_across_all_branches(
    monkeypatch: pytest.MonkeyPatch,
    qsa_row_gather: bool,
    single_row_tail: bool,
) -> None:
    """Qwen3.8 _run_row_shard_dma aligns layer-0 halves, sharded GDN/QSA scale_a/scale_b, and single-row tail."""
    from hyperflare_recipes.recipes.qwen38 import decoder as qwen_decoder

    dec = _make_qwen38_decoder_stub(
        steered_layers=(0, 1, 3),
        row_shard_dma=True,
        qsa_row_gather=qsa_row_gather,
        last_layer_single_row_tail=single_row_tail,
    )
    recorded: list[tuple[int, list[float]]] = []
    orig_steer = qwen_decoder.steer_attention

    def spy_steer(output, layer_steering, token_scale):
        layer_idx = next(idx for idx, val in dec.weights.steering.layers.items() if val is layer_steering)
        recorded.append((layer_idx, token_scale.squeeze(1).tolist()))
        return orig_steer(output, layer_steering, token_scale)

    monkeypatch.setattr(qwen_decoder, "steer_attention", spy_steer)
    rt = _make_qwen38_runtime(
        live_tokens=7,
        request_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        steering_scales=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    dec(rt)

    expected_full = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.0]
    # shard_rows_a = [1, 2] -> [0.2, 0.3]; shard_rows_b = [5, 6] -> [0.6, 0.7]
    expected_scale_a = [expected_full[1], expected_full[2]]
    expected_scale_b = [expected_full[5], expected_full[6]]
    expected = [
        (0, expected_full[:4]),
        (0, expected_full[4:]),
        (1, expected_scale_a),
        (1, expected_scale_b),
    ]
    if single_row_tail:
        # last_idx = live_tokens - 1 = 6
        expected.append((3, [expected_full[6]]))
    else:
        expected.extend([(3, expected_scale_a), (3, expected_scale_b)])
    assert [idx for idx, _ in recorded] == [idx for idx, _ in expected]
    for (_, got), (_, want) in zip(recorded, expected, strict=True):
        assert got == pytest.approx(want)


def test_qwen38_staged_compilation_disabled_when_steering_active() -> None:
    """Qwen3.8 per-layer staged compilation falls back to monolithic PreparedDecoder when steering is active."""
    from hyperflare_recipes.recipes.qwen38.staged import (
        _decoder_can_stage,
        build_decoder_stages,
        build_speculative_stages,
    )

    unsteered = _make_qwen38_decoder_stub(steered_layers=(0,))
    unsteered.weights = SimpleNamespace(steering=None)
    unsteered._functional_requested = True
    unsteered.state = SimpleNamespace(gdn_partitions=None, ple_partitions=None, inputs=object())
    assert _decoder_can_stage(unsteered) is True

    steered = _make_qwen38_decoder_stub(steered_layers=(0,))
    steered._functional_requested = True
    steered.state = SimpleNamespace(gdn_partitions=None, ple_partitions=None, inputs=object())
    assert steered.weights.steering is not None
    assert _decoder_can_stage(steered) is False
    assert build_decoder_stages(steered) is None
    assert build_speculative_stages(SimpleNamespace(decoder=steered, state=steered.state)) is None

    # Fail closed instead of silently bypassing steering if weights.steering attribute is absent.
    malformed = _make_qwen38_decoder_stub(steered_layers=(0,))
    malformed.weights = SimpleNamespace()
    malformed._functional_requested = True
    malformed.state = SimpleNamespace(gdn_partitions=None, ple_partitions=None, inputs=object())
    with pytest.raises(AttributeError):
        _decoder_can_stage(malformed)


def _write_glp_gguf(
    path: Path,
    directions: dict[int, torch.Tensor],
    *,
    meta_overrides: dict[str, object] | None = None,
    extra_tensors: dict[str, tuple[int, tuple[int, ...], bytes]] | None = None,
    gguf_version: int = 3,
    alignment: int = 32,
) -> Path:
    """Build a GGUF v3 GLP control-vector file for fail-closed loader tests."""
    import hashlib
    import struct

    def _pack_str(text: str) -> bytes:
        encoded = text.encode("utf-8")
        return struct.pack("<Q", len(encoded)) + encoded

    def _pack_kv(key: str, value: object) -> bytes:
        if isinstance(value, str):
            return _pack_str(key) + struct.pack("<I", 8) + _pack_str(value)
        if isinstance(value, bool):
            return _pack_str(key) + struct.pack("<I?", 7, value)
        if isinstance(value, int):
            return _pack_str(key) + struct.pack("<II", 4, value)
        if isinstance(value, float):
            return _pack_str(key) + struct.pack("<If", 6, value)
        if isinstance(value, (list, tuple)):
            if all(isinstance(v, str) for v in value):
                body = b"".join(_pack_str(v) for v in value)
                return _pack_str(key) + struct.pack("<IIQ", 9, 8, len(value)) + body
            body = struct.pack(f"<{len(value)}i", *value)
            return _pack_str(key) + struct.pack("<IIQ", 9, 5, len(value)) + body
        raise TypeError(f"unsupported test GGUF metadata type: {type(value)}")

    raw_blobs: dict[int, bytes] = {
        layer: vec.detach().cpu().to(torch.float32).contiguous().numpy().tobytes()
        for layer, vec in sorted(directions.items())
    }
    hasher = hashlib.sha256()
    for layer in sorted(raw_blobs):
        hasher.update(raw_blobs[layer])

    meta: dict[str, object] = {
        "general.architecture": "controlvector",
        "general.alignment": alignment,
        "controlvector.model_hint": "deepseek_v41",
        "glp.mode": "project",
        "glp.spec_version": 3,
        "glp.hook_point": "hc_fold_pre_engram",
        "glp.alpha_default": 1.0,
        "glp.rank": 1,
        "glp.layer_ids_zero_based": ",".join(str(layer) for layer in sorted(raw_blobs)),
        "glp.content_sha256": hasher.hexdigest(),
    }
    if meta_overrides:
        for k, v in meta_overrides.items():
            if v is None:
                meta.pop(k, None)
            else:
                meta[k] = v

    tensor_entries: list[tuple[str, int, tuple[int, ...], bytes]] = [
        (f"direction.{layer}", 0, (int(directions[layer].numel()),), raw_blobs[layer])
        for layer in sorted(raw_blobs)
    ]
    if extra_tensors:
        for name, (ggml_dtype, dims, blob) in extra_tensors.items():
            tensor_entries.append((name, ggml_dtype, dims, blob))

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", gguf_version, len(tensor_entries), len(meta))
    for k, v in meta.items():
        header += _pack_kv(k, v)

    data_chunks = bytearray()
    for name, ggml_dtype, dims, blob in tensor_entries:
        pad = (-len(data_chunks)) % alignment
        if pad:
            data_chunks += b"\x00" * pad
        rel_offset = len(data_chunks)
        header += _pack_str(name)
        header += struct.pack("<I", len(dims))
        header += struct.pack(f"<{len(dims)}Q", *dims)
        header += struct.pack("<IQ", ggml_dtype, rel_offset)
        data_chunks += blob

    header_pad = (-len(header)) % alignment
    if header_pad:
        header += b"\x00" * header_pad
    path.write_bytes(bytes(header) + bytes(data_chunks))
    return path


def _unit_vec(hidden: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    v = torch.randn((hidden,), generator=g, dtype=torch.float32)
    return v / v.norm()


def test_deepseek41_glp_v3_gguf_validation_gates_and_layer_mapping(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    """GLP v3 GGUF loader enforces all conformance gates and maps fold + companion o_proj sites."""
    from hyperflare_recipes.recipes.deepseek41.steering import (
        GLP_SCALE_MAXIMUM,
        GLP_V3_FORMAT,
        SteeringSidecar as DeepSeekSteeringSidecar,
    )
    from ignition.preparation.rebuild_manifest import declare_weights, weight_payload_declaration

    hidden = 16
    dirs = {layer: _unit_vec(hidden, 100 + layer) for layer in range(1, 31)}
    good_path = _write_glp_gguf(tmp_path / "glp-l1-30.gguf", dirs)
    sidecar = DeepSeekSteeringSidecar.load(good_path, torch.device("cpu"), hidden_size=hidden, layer_count=40)

    assert sidecar.format == GLP_V3_FORMAT
    assert sidecar.scale_maximum == pytest.approx(GLP_SCALE_MAXIMUM)
    assert set(sidecar.layers) == set(range(0, 31))

    # Layer 0: companion attention writer for direction.1 only.
    l0 = sidecar.layers[0]
    assert l0.has_attention and not l0.has_shared and not l0.has_fold
    assert l0.attention_gain_delta is None
    assert torch.allclose(l0.direction, dirs[1])
    assert l0.alpha_tensor.item() == pytest.approx(1.0)

    # Interior layers 1..29: companion attention writer for k+1 AND fold steering for k.
    for k in (1, 14, 29):
        lk = sidecar.layers[k]
        assert lk.has_attention and not lk.has_shared and lk.has_fold
        assert lk.attention_gain_delta is None
        assert torch.allclose(lk.direction, dirs[k + 1])
        assert torch.allclose(lk.fold_direction, dirs[k])

    # Layer 30: fold steering for direction.30 only (no direction.31 companion).
    l30 = sidecar.layers[30]
    assert not l30.has_attention and not l30.has_shared and l30.has_fold
    assert l30.direction is None and l30.alpha_tensor is None
    assert torch.allclose(l30.fold_direction, dirs[30])

    # Layers 31..39 remain unsteered.
    for k in range(31, 40):
        assert k not in sidecar.layers

    # Persistent weight manifest handles optional None fields on LayerSteering.
    from dataclasses import dataclass as _dataclass

    @_dataclass
    class _WeightsStub:
        steering: DeepSeekSteeringSidecar
        layers: tuple = ()

    manifest = declare_weights(_WeightsStub(steering=sidecar), components=("steering",))
    payload = weight_payload_declaration(manifest)
    view_names = {entry["name"] for entry in payload["views"]}
    # Layer 0 has attn only (2 tensors), L1..L29 have attn+fold (29 * 4 = 116), L30 has fold only (2) -> 120 tensors.
    assert len(view_names) == 120
    assert "weights.steering.layers[0].direction" in view_names
    assert "weights.steering.layers[0].fold_direction" not in view_names
    assert "weights.steering.layers[1].fold_direction" in view_names
    assert "weights.steering.layers[30].fold_direction" in view_names
    assert "weights.steering.layers[30].direction" not in view_names

    # Optional glp.alpha_default, glp.dir_scales, and glp.layer_scales combine cleanly.
    scaled_path = _write_glp_gguf(
        tmp_path / "glp-scaled.gguf",
        {1: dirs[1], 2: dirs[2], 3: dirs[3]},
        meta_overrides={
            "glp.alpha_default": 1.5,
            "glp.dir_scales": "0.5",
            "glp.layer_scales": "1:2.0,2:0.0,3:0.5",
            "glp.derived_at": "post_layer",
        },
    )
    with caplog.at_level("WARNING"):
        scaled = DeepSeekSteeringSidecar.load(scaled_path, torch.device("cpu"), hidden_size=hidden, layer_count=40)
    assert "transferred GLP vector" in caplog.text
    assert set(scaled.layers) == {0, 1, 2, 3}
    assert scaled.layers[0].alpha_tensor.item() == pytest.approx(1.5 * 0.5 * 2.0)
    assert scaled.layers[1].fold_alpha_tensor.item() == pytest.approx(1.5 * 0.5 * 2.0)
    assert not scaled.layers[1].has_attention  # layer 2 scaled to 0.0 -> companion absent
    assert not scaled.layers[2].has_fold
    assert scaled.layers[2].has_attention
    assert scaled.layers[2].alpha_tensor.item() == pytest.approx(1.5 * 0.5 * 0.5)
    assert scaled.layers[3].fold_alpha_tensor.item() == pytest.approx(1.5 * 0.5 * 0.5)

    # Fail-closed conformance gates.
    bad_magic = tmp_path / "bad-magic.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(ValueError, match="bad magic"):
        DeepSeekSteeringSidecar.load(bad_magic, torch.device("cpu"), hidden_size=hidden, layer_count=40)

    small_dirs = {1: dirs[1], 2: dirs[2]}
    reject_cases = [
        ("v2.gguf", small_dirs, {"gguf_version": 2}, "GGUF version"),
        ("no-mode.gguf", small_dirs, {"meta_overrides": {"glp.mode": None}}, "glp.mode"),
        ("add-mode.gguf", small_dirs, {"meta_overrides": {"glp.mode": "add"}}, "glp.mode"),
        ("spec-v2.gguf", small_dirs, {"meta_overrides": {"glp.spec_version": 2}}, "glp.spec_version"),
        ("spec-v4.gguf", small_dirs, {"meta_overrides": {"glp.spec_version": 4}}, "glp.spec_version"),
        ("bad-hook.gguf", small_dirs, {"meta_overrides": {"glp.hook_point": "post_layer"}}, "glp.hook_point"),
        ("clamp.gguf", small_dirs, {"meta_overrides": {"glp.clamp": "zero"}}, "glp.clamp"),
        ("stream.gguf", small_dirs, {"meta_overrides": {"glp.stream_convention": "sum"}}, "glp.stream_convention"),
        ("v4-bias.gguf", small_dirs, {"meta_overrides": {"glp.layer_biases": "1:0.1"}}, "glp.layer_biases"),
        ("rank2.gguf", small_dirs, {"meta_overrides": {"glp.rank": 2}}, "glp.rank"),
        ("wrong-hint.gguf", small_dirs, {"meta_overrides": {"controlvector.model_hint": "deepseek_v42"}}, "model_hint"),
        ("bad-ids.gguf", small_dirs, {"meta_overrides": {"glp.layer_ids_zero_based": "1,3"}}, "layer_ids_zero_based"),
        ("bad-sha.gguf", small_dirs, {"meta_overrides": {"glp.content_sha256": "0" * 64}}, "content_sha256"),
        ("zero-alpha.gguf", small_dirs, {"meta_overrides": {"glp.alpha_default": 0.0}}, "alpha_default"),
        ("dir0.gguf", {0: dirs[1], 1: dirs[2]}, {}, "direction.0"),
        ("oob.gguf", {40: dirs[1]}, {}, "outside the 40-layer"),
        ("bad-norm.gguf", {1: dirs[1] * 0.9}, {}, "refusing to renormalize"),
        ("nan-dir.gguf", {1: torch.full((hidden,), float("nan"))}, {}, "finite and unit-norm"),
        ("wrong-width.gguf", {1: _unit_vec(hidden + 4, 9)}, {}, "expected"),
        (
            "probe.gguf",
            small_dirs,
            {"extra_tensors": {"probe.1": (0, (hidden,), dirs[1].numpy().tobytes())}},
            "probe.1",
        ),
        (
            "rank-key.gguf",
            small_dirs,
            {"extra_tensors": {"direction.1.0": (0, (hidden,), dirs[1].numpy().tobytes())}},
            "direction.1.0",
        ),
        (
            "f16.gguf",
            {},
            {"extra_tensors": {"direction.1": (1, (hidden,), b"\x00" * (hidden * 2))}},
            "must be F32",
        ),
    ]
    for fname, case_dirs, kwargs, match in reject_cases:
        bad_file = _write_glp_gguf(tmp_path / fname, case_dirs, **kwargs)
        with pytest.raises(ValueError, match=match):
            DeepSeekSteeringSidecar.load(bad_file, torch.device("cpu"), hidden_size=hidden, layer_count=40)


def test_project_hc_mean_steering_math_and_zero_scale_bit_preservation() -> None:
    """project_hc_mean_steering shifts the 4-copy mean along d, preserves copy diffs, and keeps zero rows bit-exact."""
    from hyperflare_recipes.components.steering import project_hc_mean_steering

    hidden = 32
    d = _unit_vec(hidden, 42)
    g = torch.Generator().manual_seed(99)
    folded = torch.randn((5, 4, hidden), generator=g, dtype=torch.bfloat16)
    folded[0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    folded[1, 2, 3] = torch.tensor(0x7FC1, dtype=torch.uint16).view(torch.bfloat16)
    scales = torch.tensor([[0.0], [-0.0], [0.5], [1.0], [2.5]], dtype=torch.float32)

    out = project_hc_mean_steering(folded, d, 1.25, scales, inplace=False)
    # Disabled rows keep exact bit patterns (signed zero and NaN payload).
    assert torch.equal(out[0].view(torch.uint16), folded[0].view(torch.uint16))
    assert torch.equal(out[1].view(torch.uint16), folded[1].view(torch.uint16))

    # Active rows match exact 4-copy mean projection broadcast across copies.
    for row in (2, 3, 4):
        x_f = folded[row].float()
        h = x_f.mean(dim=0)
        eff_alpha = float(scales[row, 0].item()) * 1.25
        expected = (x_f - eff_alpha * torch.dot(h, d) * d).to(torch.bfloat16)
        assert torch.equal(out[row].view(torch.uint16), expected.view(torch.uint16))
        # Inter-copy differences are invariant up to BF16 rounding of the common shift.
        orig_diff = x_f[3] - x_f[0]
        new_diff = out[row, 3].float() - out[row, 0].float()
        assert torch.allclose(new_diff, orig_diff, atol=3e-2, rtol=2e-2)

    # In-place matches out-of-place bit-for-bit.
    folded_ip = folded.clone()
    out_ip = project_hc_mean_steering(folded_ip, d, torch.tensor([1.25], dtype=torch.float32), scales, inplace=True)
    assert out_ip is folded_ip
    assert torch.equal(out_ip.view(torch.uint16), out.view(torch.uint16))


@pytest.mark.parametrize("arch", [120, 121])
def test_triton_hc_mean_steering_sm120_sm121_offline_compile(arch: int) -> None:
    """Compile sm_120 and sm_121 (DGX Spark GB10) Triton HC-mean steering kernels offline."""
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from hyperflare_recipes.components.steering import _project_hc_mean_steering_kernel

    target = GPUTarget("cuda", arch, 32)
    base_sig = {
        "InPtr": "*bf16",
        "OutPtr": "*bf16",
        "DirPtr": "*fp32",
        "ScalePtr": "*fp32",
        "StrengthPtr": "*fp32",
        "strength": "fp64",
        "in_row_stride": "i32",
        "in_copy_stride": "i32",
        "out_row_stride": "i32",
        "out_copy_stride": "i32",
        "scale_row_stride": "i32",
    }
    for in_ptr, out_ptr in (("*bf16", "*bf16"), ("constexpr", "*bf16"), ("*bf16", "*fp16"), ("*bf16", "*fp32")):
        for tensor_strength in (True, False):
            sig = base_sig | {"InPtr": in_ptr, "OutPtr": out_ptr}
            constexprs = {
                "COPIES": 4,
                "HIDDEN": 5120,
                "STRENGTH_IS_TENSOR": tensor_strength,
                "BLOCK_D": 1024,
            }
            if in_ptr == "constexpr":
                constexprs["InPtr"] = None
            src = ASTSource(fn=_project_hc_mean_steering_kernel, signature=sig, constexprs=constexprs)
            compiled = triton.compile(src, target=target, options={"num_warps": 8})
            assert compiled.asm.get("ptx")


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton HC-mean parity check")
def test_triton_hc_mean_steering_cuda_matches_torch_reference(
    monkeypatch: pytest.MonkeyPatch, inplace: bool,
) -> None:
    """CUDA Triton HC-mean kernel matches the PyTorch reference across strided [T,4,5120] tensors and scales."""
    import hyperflare_recipes.components.steering as st_mod

    ref_fn = st_mod._project_hc_mean_steering_torch
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(2026)

    def _forbid_fallback(*args, **kwargs):
        raise AssertionError("CUDA BF16 HC-mean Triton test unexpectedly fell back to PyTorch reference")

    hidden = 5120
    backing = torch.randn((24, 4, hidden), generator=g, device=dev, dtype=torch.bfloat16)
    x = backing[::2]
    x[0] = torch.tensor(-0.0, device=dev, dtype=torch.bfloat16)
    x[1, 3, 7] = torch.tensor(0x7FC1, device=dev, dtype=torch.uint16).view(torch.bfloat16)
    d = torch.randn((hidden,), generator=g, device=dev, dtype=torch.float32)
    d = (d / d.norm()).contiguous()
    scales = torch.tensor(
        [[0.0], [-0.0], [0.25], [1.0], [2.5], [4.0]] + [[float(i % 4)] for i in range(6)],
        device=dev,
        dtype=torch.float32,
    )
    for strength in (1.0, torch.tensor([1.35], device=dev, dtype=torch.float32)):
        x_in = x.clone()
        out_torch = ref_fn(x_in.clone(), d, strength, scales, inplace=False)
        with monkeypatch.context() as mp:
            mp.setattr(st_mod, "_project_hc_mean_steering_torch", _forbid_fallback)
            out_triton = st_mod.project_hc_mean_steering(x_in, d, strength, scales, inplace=inplace)
        if inplace:
            assert out_triton is x_in
        assert torch.equal(out_triton[:2].view(torch.uint16), x[:2].view(torch.uint16))
        max_err = (out_triton[2:].float() - out_torch[2:].float()).abs().max().item()
        assert max_err <= 2e-2


def test_deepseek41_glp_v3_multilayer_fold_pre_engram_and_companion_o_proj(tmp_path: Path) -> None:
    """DeepSeek V4.1 GLP v3 steers companion o_proj (k->k+1) and post-FFN fold strictly before next-layer Engram."""
    from hyperflare_recipes.recipes.deepseek41.contract import prepare as prepare_deepseek_contract
    from hyperflare_recipes.recipes.deepseek41.staged import _layer_steering_sig
    from hyperflare_recipes.recipes.deepseek41.steering import (
        LayerSteering as DeepSeekLayerSteering,
        SteeringSidecar as DeepSeekSteeringSidecar,
        steer_attention as ds_steer_attention,
        steer_hc_fold as ds_steer_hc_fold,
    )
    from ignition.preparation import runtime_core_pb2 as p

    hidden = 16
    tokens = 4
    d1 = _unit_vec(hidden, 501)
    d2 = _unit_vec(hidden, 502)
    gguf_path = _write_glp_gguf(tmp_path / "glp-l1-2.gguf", {1: d1, 2: d2})
    sidecar = DeepSeekSteeringSidecar.load(gguf_path, torch.device("cpu"), hidden_size=hidden, layer_count=4)

    # Staged structural signatures separate attn-only, attn+fold, fold-only, and unsteered layers.
    sigs = [_layer_steering_sig(sidecar.layers.get(idx)) for idx in range(4)]
    assert sigs == [
        (True, False, False, False),   # L0: companion o_proj only
        (True, False, False, True),    # L1: companion o_proj + fold
        (False, False, False, True),   # L2: fold only
        (False, False, False, False),  # L3: unsteered
    ]

    # Contract widens steering_scale to [0.0, 4.0] for GLP v3 while keeping [0.0, 1.0] default.
    pool = SimpleNamespace(
        pages={"layer0.kv": torch.zeros((4, 16), dtype=torch.uint8)},
        geometry=SimpleNamespace(layers={0: SimpleNamespace(ratio=1)}),
        layout=SimpleNamespace(row_bytes=64, region=lambda _name: SimpleNamespace(offset=0, nbytes=4)),
    )
    signatures, buffers = _build_deepseek_bootstrap_signatures(steering=True)
    glp_contract = prepare_deepseek_contract(
        signatures, buffers, pool, page_tokens=128, draft_lag=None,
        steering=True, steering_scale_maximum=sidecar.scale_maximum,
    )
    assert glp_contract["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 4.0}}
    ]
    by_kind_glp = {signatures[g["graph"]].kind: g for g in glp_contract["graphs"]}
    sb = [b for b in by_kind_glp["decode"]["inputs"] if b["buffer"] == "steering_scales"]
    assert len(sb) == 1 and sb[0]["source"] == p.CORE_PARAMETER and sb[0]["parameter"] == "steering_scale"

    # Multi-layer forward: L0 -> L1 -> L2 (with Engram on L2 observing L1's post-fold-steered output).
    g = torch.Generator().manual_seed(314)
    scales = torch.tensor([[0.0], [-0.0], [1.0], [2.5]], dtype=torch.float32)
    meta = SimpleNamespace(steering_scale=scales, token_ids=torch.zeros((tokens,), dtype=torch.int64))
    engram_seen: list[torch.Tensor] = []
    shared_saw_residual: list[bool] = []

    def _make_layer(idx: int, steering: DeepSeekLayerSteering | None, *, with_engram: bool = False):
        raw_att = torch.randn((tokens, hidden), generator=g, dtype=torch.bfloat16)
        raw_routed = torch.randn((tokens, hidden), generator=g, dtype=torch.bfloat16)
        raw_shared = torch.randn((tokens, hidden), generator=g, dtype=torch.bfloat16)
        attn_seen: list[torch.Tensor] = []

        class _Shared:
            supports_residual = True

            def __call__(self, _norm, residual=None):
                shared_saw_residual.append(residual is not None)
                return raw_shared if residual is None else (residual + raw_shared)

        class _Engram:
            def __call__(self, folded, _meta):
                engram_seen.append(folded.clone())
                return folded + 0.125

        def _attn_hc(folded, *, pre_mix, pre_out):
            pre_out.copy_(pre_mix)
            return folded, torch.ones((tokens, 4), dtype=torch.bfloat16), torch.ones((tokens, 4, 4), dtype=torch.bfloat16), folded.mean(dim=1)

        def _ffn_hc(att_out, res, post, comb, *, pre_mix, pre_out):
            attn_seen.append(att_out.clone())
            pre_out.copy_(pre_mix)
            return res + att_out.unsqueeze(1), post, comb, att_out

        def _post(mlp_out, res, _post, _comb):
            return res + mlp_out.unsqueeze(1)

        layer = DeepSeekPreparedLayer.__new__(DeepSeekPreparedLayer)
        layer.steering = steering
        layer.engram = _Engram() if with_engram else None
        layer.attention_hc = _attn_hc
        layer.attention = lambda _norm, _m, _sel, indices=None, window_cache=None: (raw_att, (None, None), None)
        layer.attention_reduce = lambda x, **kw: x
        layer.ffn_hc = _ffn_hc
        layer.has_image_mask = False
        layer.has_valid_tokens = False
        layer.router_projection = lambda norm: norm
        layer.router = lambda logits, **kw: SimpleNamespace(
            ids=torch.zeros((tokens, 1), dtype=torch.int32),
            weights=torch.ones((tokens, 1), dtype=torch.float32),
            selected_logits=None,
        )
        layer.concurrent_shared = None
        layer.experts = lambda *a, **kw: raw_routed
        layer.shared = _Shared()
        layer.mlp_reduce = lambda x, **kw: x
        layer.post = _post
        return layer, raw_att, raw_routed, raw_shared, attn_seen

    l0, att0, r0, s0, seen0 = _make_layer(0, sidecar.layers[0])
    l1, att1, r1, s1, seen1 = _make_layer(1, sidecar.layers[1])
    l2, att2, r2, s2, seen2 = _make_layer(2, sidecar.layers[2], with_engram=True)

    x0 = torch.randn((tokens, 4, hidden), generator=g, dtype=torch.bfloat16)
    x0[0] = torch.tensor(-0.0, dtype=torch.bfloat16)
    x0[1, 1, 2] = torch.tensor(0x7FC1, dtype=torch.uint16).view(torch.bfloat16)
    mix = torch.zeros((tokens, 4), dtype=torch.bfloat16)

    inc1, mix1, _, _ = DeepSeekPreparedLayer.__call__(l0, (x0,), mix, meta, None, None)
    inc2, mix2, _, _ = DeepSeekPreparedLayer.__call__(l1, inc1, mix1, meta, None, None)
    inc3, _, _, _ = DeepSeekPreparedLayer.__call__(l2, inc2, mix2, meta, None, None)

    # All three GLP layers leave shared-expert steering disabled so supports_residual stays active.
    assert shared_saw_residual == [True, True, True]

    # Check exact companion o_proj sites: L0 uses d1, L1 uses d2, L2 is unsteered.
    expected_att0 = ds_steer_attention(att0, sidecar.layers[0], scales)
    expected_att1 = ds_steer_attention(att1, sidecar.layers[1], scales)
    assert torch.equal(seen0[0].view(torch.uint16), expected_att0.view(torch.uint16))
    assert torch.equal(seen1[0].view(torch.uint16), expected_att1.view(torch.uint16))
    assert torch.equal(seen2[0].view(torch.uint16), att2.view(torch.uint16))

    # Check exact fold sites: L0 is NOT fold-steered; L1 fold is steered along d1 strictly BEFORE L2 Engram;
    # L2 fold is steered along d2.
    expected_inc1 = x0 + expected_att0.unsqueeze(1) + (r0 + s0).unsqueeze(1)
    assert torch.equal(inc1[0].view(torch.uint16), expected_inc1.view(torch.uint16))

    expected_l1_pre_fold = expected_inc1 + expected_att1.unsqueeze(1) + (r1 + s1).unsqueeze(1)
    expected_inc2 = ds_steer_hc_fold(expected_l1_pre_fold, sidecar.layers[1], scales)
    assert torch.equal(inc2[0].view(torch.uint16), expected_inc2.view(torch.uint16))
    assert len(engram_seen) == 1
    assert torch.equal(engram_seen[0].view(torch.uint16), expected_inc2.view(torch.uint16))

    expected_l2_pre_fold = (expected_inc2 + 0.125) + att2.unsqueeze(1) + (r2 + s2).unsqueeze(1)
    expected_inc3 = ds_steer_hc_fold(expected_l2_pre_fold, sidecar.layers[2], scales)
    assert torch.equal(inc3[0].view(torch.uint16), expected_inc3.view(torch.uint16))

    # Unsteered stock parity on scale == 0.0 / -0.0 rows across the entire 3-layer chain.
    unsteered_meta = SimpleNamespace(steering_scale=torch.zeros_like(scales), token_ids=meta.token_ids)
    for lyr in (l0, l1, l2):
        lyr.steering = None
    u1, um1, _, _ = DeepSeekPreparedLayer.__call__(l0, (x0,), mix, unsteered_meta, None, None)
    u2, um2, _, _ = DeepSeekPreparedLayer.__call__(l1, u1, um1, unsteered_meta, None, None)
    u3, _, _, _ = DeepSeekPreparedLayer.__call__(l2, u2, um2, unsteered_meta, None, None)
    assert torch.equal(inc3[0][:2].view(torch.uint16), u3[0][:2].view(torch.uint16))
    assert not torch.equal(inc3[0][2:].view(torch.uint16), u3[0][2:].view(torch.uint16))

    # Fail-closed guard: fold-steered layer refuses deferred post (self.post is None).
    l1.steering = sidecar.layers[1]
    l1.post = None
    with pytest.raises(ValueError, match="defer_post=False"):
        DeepSeekPreparedLayer.__call__(l1, inc1, mix1, meta, None, None)


def test_deepseek41_glp_v3_row_shard_roce_and_dma_apply_fold_steering(tmp_path: Path) -> None:
    """Row-sharded RoCE and DMA paths apply GLP fold steering with shard-indexed token scales and fail closed if deferred."""
    from hyperflare_recipes.recipes.deepseek41.steering import (
        SteeringSidecar as DeepSeekSteeringSidecar,
        steer_attention as ds_steer_attention,
        steer_hc_fold as ds_steer_hc_fold,
    )

    hidden = 16
    tokens = 4
    d1 = _unit_vec(hidden, 601)
    d2 = _unit_vec(hidden, 602)
    gguf_path = _write_glp_gguf(tmp_path / "glp-rs.gguf", {1: d1, 2: d2})
    sidecar = DeepSeekSteeringSidecar.load(gguf_path, torch.device("cpu"), hidden_size=hidden, layer_count=4)
    st1 = sidecar.layers[1]

    g = torch.Generator().manual_seed(603)
    scales = torch.tensor([[0.0], [1.0], [0.0], [2.0]], dtype=torch.float32)
    meta = SimpleNamespace(
        steering_scale=scales,
        token_ids=torch.zeros((tokens,), dtype=torch.int64),
        live_counts=torch.tensor([tokens], dtype=torch.int32),
    )
    shard_rows = torch.tensor([1, 3], dtype=torch.int64)
    raw_att = torch.randn((2, hidden), generator=g, dtype=torch.bfloat16)
    raw_mlp = torch.randn((2, hidden), generator=g, dtype=torch.bfloat16)
    res_in = torch.randn((2, 4, hidden), generator=g, dtype=torch.bfloat16)
    pre_mix = torch.zeros((2, 4), dtype=torch.bfloat16)

    att_seen: list[torch.Tensor] = []
    roce_layer = DeepSeekPreparedLayer.__new__(DeepSeekPreparedLayer)
    roce_layer.steering = st1
    roce_layer.shard_tokens = 2
    roce_layer.shard_rows = shard_rows
    roce_layer.shard_offset = torch.tensor([0], dtype=torch.int32)
    roce_layer.engram = None
    roce_layer.row_shard_attn = True
    roce_layer.has_image_mask = False
    roce_layer.has_valid_tokens = False
    roce_layer.attention_hc = lambda x, pre_mix, pre_out: (x, pre_mix, pre_mix, x.mean(dim=1))
    roce_layer.attention = lambda _norm, _m, _sel, indices=None, window_cache=None: (raw_att, (None, None), None)

    def _roce_ffn_hc(att, res, post, comb, *, pre_mix, pre_out):
        att_seen.append(att.clone())
        return res + att.unsqueeze(1), post, comb, att

    roce_layer.ffn_hc = _roce_ffn_hc
    roce_layer._prepare_ffn_shard = lambda norm, _m, _v: (norm, norm)
    roce_layer.ffn_vals_gather = lambda x: torch.cat([x, x], dim=0)
    roce_layer.ffn_meta_gather = lambda x: torch.cat([x, x], dim=0)
    roce_layer._run_ffn_gathered = lambda vals, meta_full, **kw: (raw_mlp, None)
    roce_layer.mlp_reduce = lambda p, **kw: p
    roce_layer.post = lambda mlp, res, _p, _c: res + mlp.unsqueeze(1)

    inc_r, _, _, _ = DeepSeekPreparedLayer._run_row_shard_roce(roce_layer, (res_in,), pre_mix, meta, None, None)
    shard_scales = torch.index_select(scales, 0, shard_rows)
    exp_att = ds_steer_attention(raw_att, st1, shard_scales)
    assert torch.equal(att_seen[0].view(torch.uint16), exp_att.view(torch.uint16))
    exp_folded = ds_steer_hc_fold(res_in + exp_att.unsqueeze(1) + raw_mlp.unsqueeze(1), st1, shard_scales)
    assert torch.equal(inc_r[0].view(torch.uint16), exp_folded.view(torch.uint16))

    # Row-shard RoCE fails closed if post is deferred on a fold-steered layer.
    roce_layer.post = None
    with pytest.raises(ValueError, match="defer_post=False"):
        DeepSeekPreparedLayer._run_row_shard_roce(roce_layer, (res_in,), pre_mix, meta, None, None)

    # Row-shard DMA applies GLP fold steering to both halves (shard_rows_a and shard_rows_b) and refuses defer_mlp_b.
    class _MockCR:
        def __init__(self, out: torch.Tensor) -> None:
            self._out = out

        def start(self, x, *, dependencies=(), copy_input=False, anchors=()):
            return SimpleNamespace(output=self._out)

        def finish(self, pending, dep):
            return pending.output

    s_tok, half = 1, 2
    rows_a = torch.tensor([1], dtype=torch.int64)
    rows_b = torch.tensor([3], dtype=torch.int64)
    att_a = torch.randn((s_tok, hidden), generator=g, dtype=torch.bfloat16)
    att_b = torch.randn((s_tok, hidden), generator=g, dtype=torch.bfloat16)
    mlp_a = torch.randn((s_tok, hidden), generator=g, dtype=torch.bfloat16)
    mlp_b = torch.randn((s_tok, hidden), generator=g, dtype=torch.bfloat16)
    src_a = torch.randn((s_tok, 4, hidden), generator=g, dtype=torch.bfloat16)
    src_b = torch.randn((s_tok, 4, hidden), generator=g, dtype=torch.bfloat16)
    dma_stub = SimpleNamespace(
        shard_tokens=s_tok,
        half_tokens=half,
        steering=st1,
        incoming_post=None,
        engram=None,
        has_image_mask=False,
        shard_rows_a=rows_a,
        shard_rows_b=rows_b,
        shard_offset_a=torch.tensor([1], dtype=torch.int32),
        shard_offset_b=torch.tensor([3], dtype=torch.int32),
        ffn_packed_gather=True,
        row_shard_attention=True,
        pipelined_attn="full",
        pipelined_attn_hc=False,
        p2p_kv_gather=False,
        defer_mlp_b=False,
        attention_hc=lambda src, *, pre_mix=None, pre_out=None: (src, pre_mix, pre_mix, src.mean(dim=1)),
        attention=SimpleNamespace(
            mode="decode",
            init_window_cache=lambda _m, _d: None,
            run_shard_qkv_q=lambda norm, **kw: (norm, norm, None),
            run_shard_mla_wo=lambda q, wv, *a, half_idx=0, **kw: att_a if half_idx == 0 else att_b,
        ),
        cr_kv_gather_0=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
        cr_kv_gather_1=_MockCR(torch.zeros((half, 512), dtype=torch.bfloat16)),
        ffn_hc=lambda att, res, post, comb, *, pre_mix=None, pre_out=None: (res + att.unsqueeze(1), post, comb, att),
        _prepare_ffn_shard=lambda norm, _m, _v: norm,
        cr_ffn_packed_0=_MockCR(torch.zeros((half, hidden), dtype=torch.bfloat16)),
        cr_ffn_packed_1=_MockCR(torch.zeros((half, hidden), dtype=torch.bfloat16)),
        _run_ffn_gathered=lambda vals, mf, *, token_scale=None: (torch.zeros((half, hidden), dtype=torch.bfloat16), None),
        cr_mlp_0=_MockCR(mlp_a),
        cr_mlp_1=_MockCR(mlp_b),
        post=lambda mlp, res, _p, _c: res + mlp.unsqueeze(1),
    )
    (out_a, out_b), _, _, _ = DeepSeekPreparedLayer._run_row_shard_dma(
        dma_stub,
        (src_a, src_b),
        (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
        meta, None, None,
    )
    exp_a = ds_steer_hc_fold(
        src_a + ds_steer_attention(att_a, st1, scales[rows_a]).unsqueeze(1) + mlp_a.unsqueeze(1),
        st1,
        scales[rows_a],
    )
    exp_b = ds_steer_hc_fold(
        src_b + ds_steer_attention(att_b, st1, scales[rows_b]).unsqueeze(1) + mlp_b.unsqueeze(1),
        st1,
        scales[rows_b],
    )
    assert torch.equal(out_a.view(torch.uint16), exp_a.view(torch.uint16))
    assert torch.equal(out_b.view(torch.uint16), exp_b.view(torch.uint16))

    dma_stub.defer_mlp_b = True
    with pytest.raises(ValueError, match="defer_mlp_b=False"):
        DeepSeekPreparedLayer._run_row_shard_dma(
            dma_stub,
            (src_a, src_b),
            (torch.zeros((s_tok, 4), dtype=torch.float32), torch.zeros((s_tok, 4), dtype=torch.float32)),
            meta, None, None,
        )
