# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 PCIe row-sharded encoder prefill eligibility, shard clamping, and Engram selection."""

from dataclasses import dataclass, replace
import os
from types import SimpleNamespace

import pytest
import torch

from b12x.comm import pcie
from hyperflare_recipes.components.mhc import MHCScratch
from hyperflare_recipes.components.mlp import MLPScratch
from hyperflare_recipes.components.moe import RouteRecord, RouterScratch
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention, decoder, engram as ds_engram, recipe as ds_recipe
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    PreparationConfig,
    _prefill_dma_tokens,
    _prefill_uses_dma,
)
from ignition.planning import Gpu, Plan, UsageError
from ignition.preparation.scratch import ScratchArena

_RUN_CUDA_TESTS = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1"


def _sm120_gpus(count: int, capability: tuple[int, int] = (12, 0)) -> tuple[Gpu, ...]:
    return tuple(
        Gpu(i, "NVIDIA RTX PRO 6000 Blackwell", f"GPU-{i}", 96 << 30, 90 << 30, capability)
        for i in range(count)
    )


def _make_plan(*, gpus: tuple[Gpu, ...], row_shard_prefill: bool) -> Plan:
    from dataclasses import replace

    return Plan(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        gpus=gpus,
        parameters=replace(ds_recipe.RECIPE.parameters, row_shard_prefill=row_shard_prefill),
        cache_target=8192,
        cache_states=256,
        pages=1024,
        weights_bytes=1,
        graph_bytes=1,
    )


def test_recipe_and_plan_gate_row_shard_prefill_to_tp4(monkeypatch):
    from dataclasses import replace

    assert ds_recipe.RECIPE.parameters.row_shard_prefill_world_sizes == (2, 4)

    default_cfg = PreparationConfig()
    assert default_cfg.row_shard_prefill is False
    assert PreparationConfig(
        parameters=replace(ds_recipe.RECIPE.parameters, row_shard_prefill=True),
    ).row_shard_prefill is True
    for invalid in (1, 0, "true", None):
        with pytest.raises(TypeError, match="row_shard_prefill must be a boolean"):
            replace(ds_recipe.RECIPE.parameters, row_shard_prefill=invalid)

    for world in (2, 4):
        valid_plan = _make_plan(gpus=_sm120_gpus(world), row_shard_prefill=True)
        assert valid_plan.parameters.row_shard_prefill is True

    valid_plan = _make_plan(gpus=_sm120_gpus(4), row_shard_prefill=True)

    captured = {}

    def fake_prepare_group(snapshot, config, prepare_rank, **kwargs):
        captured["config"] = config
        return "prepared"

    import ignition.preparation.rank_group as rank_group

    monkeypatch.setattr(rank_group, "prepare_group", fake_prepare_group)
    result = ds_recipe.prepare(
        "/tmp/snapshot",
        valid_plan,
        compile_forwards=True,
        kernel_cache=None,
        progress=None,
    )
    assert result == "prepared"
    assert captured["config"].row_shard_prefill is True

    monkeypatch.setattr(ds_recipe.DeepSeek41Parameters, "_pcie_dcp_supports_tp3", staticmethod(lambda: False))
    for world in (3, 6):
        with pytest.raises(UsageError, match="--row-shard-prefill is not supported at TP"):
            _make_plan(gpus=_sm120_gpus(world), row_shard_prefill=True)

    monkeypatch.setattr(ds_recipe.DeepSeek41Parameters, "_pcie_dcp_supports_tp3", staticmethod(lambda: True))
    tp3_plan = _make_plan(gpus=_sm120_gpus(3), row_shard_prefill=True)
    assert tp3_plan.parameters.row_shard_prefill is True
    with pytest.raises(UsageError, match="--row-shard-prefill is not supported at TP"):
        _make_plan(gpus=_sm120_gpus(6), row_shard_prefill=True)

    with pytest.raises(UsageError, match="not qualified on SM103"):
        _make_plan(gpus=_sm120_gpus(4, capability=(10, 3)), row_shard_prefill=True)


class _FakeDmaRuntime:
    def __init__(self, world_size: int = 4, *, max_bytes: int = 64 << 20, shard_capacity: int = 16 << 20,
                 with_surfaces: bool = True):
        self.world_size = world_size
        self.max_bytes = max_bytes
        self.shard_capacity = shard_capacity
        if with_surfaces:
            self.should_reduce_scatter = lambda tensor: True
            self.should_all_gather = lambda tensor: True

    def should_allreduce(self, tensor):
        return True


def _build_decoder_for_eligibility(
    monkeypatch,
    *,
    tokens: int = 1024,
    rank: int = 0,
    world_size: int = 4,
    mode: str = "prefill",
    row_shard_prefill: bool = True,
    overlap: bool = True,
    scoring=None,
    runtime="default",
    encoder_only: bool = True,
):
    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaRuntime)
    if runtime == "default":
        runtime = _FakeDmaRuntime(world_size=world_size)

    built_layers = []
    built_boundaries = []
    layer_inputs = []

    class FakeTableRequests:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, metadata):
            return "history"

        def commit(self, lengths, raw_history, metadata):
            pass

    class FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            idx = torch.arange(token_ids.numel(), dtype=torch.float32)
            out = torch.zeros((token_ids.numel(), 5120), dtype=torch.bfloat16)
            out[:, 0] = (idx // 256).to(torch.bfloat16)
            out[:, 1] = (idx % 256).to(torch.bfloat16)
            return out

    class FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata, **kwargs):
            return "indices"

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = kwargs["pipelined_ffn"]
            self.pipelined_attn = kwargs["pipelined_attn"]
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.shard_rows = kwargs["shard_rows"]
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())
            self.post = None if kwargs["defer_post"] else object()
            self.cr_mlp_1 = SimpleNamespace(reduce=SimpleNamespace(plan=SimpleNamespace()))
            self.attention_hc = SimpleNamespace(plan=None)
            built_layers.append(self)

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            if self.index == 0:
                layer_inputs.append((incoming, pre_mix))
            return incoming, pre_mix, f"rec{self.index}", selection

    class FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.packing = packing
            self.row_shard_dma = kwargs.get("row_shard_dma", False)
            built_boundaries.append(self)

        def __call__(self, incoming, pre_mix, metadata, indices, indexer=None):
            if self.packing is None:
                return None, None, None
            suffix = self.packing.begin(metadata)
            zeros_4d = torch.zeros((128, 4, 5120), dtype=torch.bfloat16)
            state = (
                zeros_4d,
                torch.zeros((128, 4), dtype=torch.float32),
                torch.zeros((128, 4, 4), dtype=torch.float32),
                torch.zeros((128, 5120), dtype=torch.bfloat16),
            )
            return suffix, state, torch.zeros((128, 4), dtype=torch.float32)

    monkeypatch.setattr(decoder, "PreparedTableRequests", FakeTableRequests)
    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "AttentionIndices", FakeIndices)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda *args, **kwargs: setattr(args[0], "head", lambda h, **kw: torch.zeros((1, 16))))

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    layers = tuple(
        FakeLayerWeights(engram=None, attention={"compressor": object()} if i % 2 else {})
        for i in range(40)
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=20)),
            text={"compress_ratios": [0, 0, *([2] * 18), *([1] * 20)], "rms_norm_eps": 1e-6},
            draft=SimpleNamespace(target_layers=(35,)),
        ),
        draft=None,
        layers=layers,
        shard=TensorParallelShard(rank, world_size),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
        attention=SimpleNamespace(output=torch.zeros((tokens, 5120), dtype=torch.bfloat16)),
        attention_output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(normalized=torch.zeros((tokens, 5120), dtype=torch.bfloat16)),
        hidden=torch.zeros((1, 5120), dtype=torch.bfloat16),
        local_logits=torch.zeros((1, 16), dtype=torch.float32),
        logits=torch.zeros((1, 16), dtype=torch.float32),
    )
    rows = 1 if mode == "prefill" else tokens
    metadata = Metadata.allocate(tokens, rows, max(2, tokens // 128 + 2), "cpu")
    metadata.lengths.fill_(tokens)
    metadata.live_counts.copy_(torch.tensor([tokens, rows], dtype=torch.int32))
    arena = ScratchArena("cpu", overlap=overlap)
    scoring_obj = None if scoring is None else SimpleNamespace(prepare=lambda *a, **kw: (lambda x: None))

    dec = decoder.PreparedDecoder(
        weights,
        None,
        scratch,
        metadata,
        None,
        mode=mode,
        runtime=runtime,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name=f"test_{tokens}",
        workspace=arena,
        scoring=scoring_obj,
        encoder_only=encoder_only,
        row_shard_prefill=row_shard_prefill,
    )
    return dec, metadata, built_layers, built_boundaries, layer_inputs


@pytest.mark.parametrize("tokens", [1024, 4096])
def test_prepared_decoder_row_shard_eligibility_and_embedding_partition(monkeypatch, tokens):
    half = tokens // 2
    shard_tokens = half // 4
    for rank in range(4):
        dec, metadata, built_layers, built_boundaries, layer_inputs = _build_decoder_for_eligibility(
            monkeypatch, tokens=tokens, rank=rank, encoder_only=True
        )
        assert dec.row_shard_dma is True
        assert dec.half_tokens == half
        assert dec.shard_tokens == shard_tokens
        s0 = rank * shard_tokens
        assert dec.shard_rows_a.tolist() == list(range(s0, s0 + shard_tokens))
        assert dec.shard_rows_b.tolist() == list(range(half + s0, half + s0 + shard_tokens))
        assert dec.shard_offset_a.tolist() == [s0]
        assert dec.shard_offset_b.tolist() == [half + s0]
        assert len(built_layers) == 20 and all(layer.row_shard_dma for layer in built_layers)
        assert len(built_boundaries) == 1 and built_boundaries[0].row_shard_dma is True

        dec(metadata)
        (res_a, res_b), (pre_mix_a, pre_mix_b) = layer_inputs[0]
        assert res_a.shape == (shard_tokens, 4, 5120)
        assert res_b.shape == (shard_tokens, 4, 5120)
        decoded_a = (res_a[:, 0, 0].float() * 256.0 + res_a[:, 0, 1].float()).to(torch.int64).tolist()
        decoded_b = (res_b[:, 0, 0].float() * 256.0 + res_b[:, 0, 1].float()).to(torch.int64).tolist()
        assert decoded_a == list(range(s0, s0 + shard_tokens))
        assert decoded_b == list(range(half + s0, half + s0 + shard_tokens))
        assert torch.all(pre_mix_a[:, 0] == 1.0) and torch.all(pre_mix_a[:, 1:] == 0.0)
        assert torch.all(pre_mix_b[:, 0] == 1.0) and torch.all(pre_mix_b[:, 1:] == 0.0)

    # Terminal prefill (encoder + bounded 128-row decoder suffix) row-shards encoder layers 0..19 only.
    term_dec, _, term_layers, term_boundaries, _ = _build_decoder_for_eligibility(
        monkeypatch, tokens=tokens, rank=1, encoder_only=False
    )
    assert term_dec.row_shard_dma is True
    assert all(layer.row_shard_dma for layer in term_layers[:20])
    assert all(not layer.row_shard_dma for layer in term_layers[20:])
    assert len(term_boundaries) == 1 and term_boundaries[0].row_shard_dma is True


@pytest.mark.parametrize(
    "override",
    [
        {"row_shard_prefill": False},
        {"tokens": 512},
        {"tokens": 1536},  # >= 1024 and divisible by 8, but per-rank half-shard 192 % 128 != 0
        {"scoring": True},
        {"mode": "decode", "tokens": 32, "encoder_only": False},
        {"overlap": False},
        {"world_size": 1, "rank": 0},
        {"runtime": None},
        {"runtime": "no_surfaces"},
        {"runtime": "tiny_capacity"},
    ],
)
def test_prepared_decoder_rejects_ineligible_row_shard_configurations(monkeypatch, override):
    kwargs = dict(tokens=1024, rank=0, world_size=4, mode="prefill", row_shard_prefill=True, overlap=True)
    kwargs.update(override)
    if kwargs.get("runtime") == "no_surfaces":
        kwargs["runtime"] = _FakeDmaRuntime(world_size=4, with_surfaces=False)
    elif kwargs.get("runtime") == "tiny_capacity":
        kwargs["runtime"] = _FakeDmaRuntime(world_size=4, max_bytes=1024)
    if kwargs.get("scoring"):
        kwargs["encoder_only"] = False

    dec, _, built_layers, built_boundaries, _ = _build_decoder_for_eligibility(monkeypatch, **kwargs)
    assert dec.row_shard_dma is False
    assert dec.shard_tokens == 0
    assert dec.shard_rows_a is None and dec.shard_offset_a is None
    assert all(not layer.row_shard_dma for layer in built_layers)
    assert all(not boundary.row_shard_dma for boundary in built_boundaries)


def test_prepared_layer_row_shard_clamps_partial_tails_and_reconstructs_mxfp8_scales():
    tokens, world, hidden, top_k = 1024, 4, 256, 6
    half = tokens // 2
    shard_tokens = half // world

    class PassCollective:
        def __init__(self, fn):
            self.fn = fn

        def start(self, source, *, dependencies=(), anchors=()):
            out = self.fn(source)
            return SimpleNamespace(source=source, output=out, dependencies=dependencies)

        def finish(self, pending, dependency):
            return pending.output

    router_calls = []

    def make_rank_layer(rank: int):
        layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
        s0 = rank * shard_tokens
        layer.row_shard_dma = True
        layer.pipelined_attn_hc = False
        layer.pipelined_attn = "full"
        layer.defer_mlp_b = False
        layer.half_tokens = half
        layer.shard_tokens = shard_tokens
        layer.shard_rows_a = torch.arange(s0, s0 + shard_tokens, dtype=torch.int64)
        layer.shard_rows_b = torch.arange(half + s0, half + s0 + shard_tokens, dtype=torch.int64)
        layer.shard_offset_a = torch.tensor([s0], dtype=torch.int32)
        layer.shard_offset_b = torch.tensor([half + s0], dtype=torch.int32)
        layer.engram = None
        layer.has_image_mask = True
        layer.attn_quantizer_plan = None
        layer.attn_local_shapes = None
        layer.attn_vals_bf16_cols = 0
        layer.ffn_quantizer_plan = None
        layer.ffn_local_shapes = None
        layer.ffn_meta_scale_cols = 0

        layer.attention_hc = lambda src, *, pre_mix, pre_out: (
            src,
            torch.zeros((shard_tokens, 4), dtype=torch.float32),
            torch.zeros((shard_tokens, 4, 4), dtype=torch.float32),
            src[:, 0, :],
        )
        layer.cr_attn_gather_0 = PassCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_attn_gather_1 = PassCollective(lambda sh: sh.repeat(world, 1))
        layer.attention = SimpleNamespace(
            mode="prefill",
            init_window_cache=lambda metadata, dev: "wc",
            run_half=lambda norm, metadata, selection, **kw: norm,
            commit=lambda lengths, records, metadata: None,
        )
        layer.cr_att_0 = PassCollective(lambda full: full[s0 : s0 + shard_tokens].clone())
        layer.cr_att_1 = PassCollective(lambda full: full[s0 : s0 + shard_tokens].clone())
        layer.ffn_hc = lambda att, res, post, comb, *, pre_mix, pre_out: (res, post, comb, att)
        layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 384), dtype=torch.float32)

        def fake_router(logits, *, image_mask=None, num_valid_tokens=None):
            valid = int(num_valid_tokens.item())
            router_calls.append((rank, valid, image_mask.clone()))
            ids = torch.full((logits.shape[0], top_k), rank + 10, dtype=torch.int32)
            weights = torch.full((logits.shape[0], top_k), 0.12345679 + rank * 0.01, dtype=torch.float32)
            if valid < logits.shape[0]:
                ids[valid:].fill_(-1)
                weights[valid:].zero_()
            return RouterScratch(torch.zeros_like(weights), ids, weights)

        layer.router = fake_router
        layer.cr_ffn_vals_0 = PassCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_meta_0 = PassCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_vals_1 = PassCollective(lambda sh: sh.repeat(world, 1))
        layer.cr_ffn_meta_1 = PassCollective(lambda sh: sh.repeat(world, 1))
        layer.experts = lambda vals, ids, weights, **kw: vals
        layer.shared = lambda vals, **kw: vals
        layer.cr_mlp_0 = PassCollective(lambda full: full[s0 : s0 + shard_tokens].clone())
        layer.cr_mlp_1 = PassCollective(lambda full: full[s0 : s0 + shard_tokens].clone())
        layer.post = lambda mlp_sh, res, post, comb: res
        return layer

    metadata = Metadata.allocate(tokens, 1, 10, "cpu")
    # Place synthetic image tokens (>= 129280) at distinctive indices across both microbatch halves.
    image_positions = {0, 127, 128, 255, 300, 511, 512, 640, 900, 1023}
    metadata.token_ids.copy_(
        torch.tensor([130000 if idx in image_positions else (idx % 1000) for idx in range(tokens)], dtype=torch.int64)
    )

    rank_layers = [make_rank_layer(rank) for rank in range(world)]
    for live in (0, 1, 127, 128, 129, 300, 512, 513, 700, 1023, 1024):
        metadata.live_counts[0] = live
        metadata.lengths[0] = live
        router_calls.clear()
        for rank, layer in enumerate(rank_layers):
            inc_a = torch.ones((shard_tokens, 4, hidden), dtype=torch.bfloat16)
            inc_b = torch.ones((shard_tokens, 4, hidden), dtype=torch.bfloat16)
            pm_a = torch.zeros((shard_tokens, 4), dtype=torch.float32)
            pm_b = torch.zeros((shard_tokens, 4), dtype=torch.float32)
            (_, _), _, _, _ = layer._run_row_shard_dma(
                (inc_a, inc_b), (pm_a, pm_b), metadata, "indices", ("sel", None, None)
            )

        for rank in range(world):
            call_a = router_calls[2 * rank]
            call_b = router_calls[2 * rank + 1]
            expected_a = max(0, min(shard_tokens, live - rank * shard_tokens))
            expected_b = max(0, min(shard_tokens, live - (half + rank * shard_tokens)))
            assert call_a[0] == rank and call_a[1] == expected_a
            assert call_b[0] == rank and call_b[1] == expected_b
            s0 = rank * shard_tokens
            expected_mask_a = torch.tensor([idx in image_positions for idx in range(s0, s0 + shard_tokens)])
            expected_mask_b = torch.tensor([idx in image_positions for idx in range(half + s0, half + s0 + shard_tokens)])
            assert torch.equal(call_a[2], expected_mask_a)
            assert torch.equal(call_b[2], expected_mask_b)

    # Verify _run_ffn_gathered MXFP8 scale tile reconstruction and RouteRecord unpacking directly.
    mxfp8_layer = make_rank_layer(0)
    mxfp8_layer.ffn_quantizer_plan = object()
    scale_cols_u8 = hidden // 32
    mxfp8_layer.ffn_meta_scale_cols = scale_cols_u8 // 2  # uint8 pairs packed as BF16 columns

    full_vals_fp8 = torch.ones((half, hidden), dtype=torch.float8_e4m3fn)
    # Unique scale byte per (row, scale_col) to verify exact MMA tile transpose.
    srows_2d = ((torch.arange(half * scale_cols_u8, dtype=torch.int64) % 251) + 1).to(torch.uint8).reshape(half, scale_cols_u8)
    expected_ids = ((torch.arange(half * top_k, dtype=torch.int32) * 5) % 384).reshape(half, top_k)
    expected_weights = torch.linspace(0.05123457, 0.91234565, half * top_k, dtype=torch.float32).reshape(half, top_k)
    route_rec = RouteRecord.empty(half, top_k, "cpu")
    route_rec.write(expected_ids, expected_weights)
    meta_full = torch.cat((srows_2d.view(torch.bfloat16), route_rec.packed), dim=1)

    seen_experts, seen_shared = [], []

    def capture_experts(vals, ids, weights, **kwargs):
        seen_experts.append((vals, ids.clone(), weights.clone(), kwargs))
        return torch.ones((half, hidden), dtype=torch.bfloat16)

    def capture_shared(vals, **kwargs):
        seen_shared.append((vals, kwargs))
        return torch.full((half, hidden), 2.0, dtype=torch.bfloat16)

    mxfp8_layer.experts = capture_experts
    mxfp8_layer.shared = capture_shared
    summed, unpacked_ids = mxfp8_layer._run_ffn_gathered(full_vals_fp8.view(torch.bfloat16), meta_full)
    assert torch.all(summed == 3.0)
    assert torch.equal(unpacked_ids, expected_ids)
    exp_vals, exp_ids, exp_weights, exp_kw = seen_experts[0]
    assert exp_vals.dtype == torch.float8_e4m3fn and exp_vals.shape == (half, hidden)
    assert torch.equal(exp_ids, expected_ids)
    assert torch.equal(exp_weights.view(torch.int32), expected_weights.view(torch.int32))
    assert torch.equal(exp_kw["a_scales"], srows_2d.view(1, half, scale_cols_u8))

    sh_vals, sh_kw = seen_shared[0]
    bases_vals, bases_srows, bases_smma = sh_kw["encoded_bases"]
    assert sh_vals.dtype == torch.float8_e4m3fn
    assert torch.equal(bases_srows, srows_2d.view(1, half, scale_cols_u8))
    assert bases_smma.shape == (1, half // 128, hidden // 128, 32, 4, 4)
    # Spot-check tile mapping: row = m_tile*128 + r_outer*32 + r_inner, col = k_tile*4 + c_inner.
    for m_tile in range(half // 128):
        for k_tile in range(hidden // 128):
            for r_outer in range(4):
                for c_inner in range(4):
                    rows_idx = m_tile * 128 + r_outer * 32 + torch.arange(32)
                    col_idx = k_tile * 4 + c_inner
                    assert torch.equal(bases_smma[0, m_tile, k_tile, :, r_outer, c_inner], srows_2d[rows_idx, col_idx])


def test_prepared_engram_row_shard_eligibility_and_owner_row_selection(monkeypatch):
    monkeypatch.setattr(pcie, "DmaAllReduce", _FakeDmaRuntime)

    class FakeLookup:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, source, count):
            return torch.zeros((source.shape[0], 6144), dtype=torch.bfloat16)

    class FakeAllGather:
        def __init__(self, source, output, **kwargs):
            self.source_shape = tuple(source.shape)
            self.output_shape = tuple(output.shape)

        def functional(self, **kwargs):
            return self

    class FakeChunkedAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    projection_shapes = []

    class FakeQuantizedProjection:
        def __init__(self, source, weight, output, **kwargs):
            self.weight = weight
            projection_shapes.append((kwargs["name"], tuple(source.shape), tuple(output.shape)))

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            # Deterministic linear map from [rows, 6144] -> [rows, 25600] preserving row identity.
            row_tag = x[:, :1].float()
            return row_tag.expand(x.shape[0], 25600).to(torch.bfloat16).contiguous()

    mix_caps = []

    def fake_mix_plan(caps, *, invocation):
        mix_caps.append(caps.max_tokens)
        return SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs))

    def fake_run_engram_mix(source_2d, projected, norm_weight, *, eps, plan, out, token_mask):
        delta = torch.where(token_mask[:, None], projected[:, : source_2d.shape[1]], torch.zeros_like(source_2d))
        out.copy_(source_2d + delta)

    monkeypatch.setattr(ds_engram, "PreparedEngramLookup", FakeLookup)
    monkeypatch.setattr(ds_engram, "PreparedAllGather", FakeAllGather)
    monkeypatch.setattr(ds_engram, "PreparedChunkedAllReduce", FakeChunkedAllReduce)
    monkeypatch.setattr(ds_engram, "QuantizedProjection", FakeQuantizedProjection)
    monkeypatch.setattr(ds_engram.hyperconnection, "plan", fake_mix_plan)
    monkeypatch.setattr(ds_engram.hyperconnection, "run_engram_mix", fake_run_engram_mix)
    monkeypatch.setattr(ds_engram, "declare", lambda session, reqs: None)

    tokens, world = 1024, 4
    half = tokens // 2
    shard_rows = half // world
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    weights_full = {
        "projection_full": "proj_full_w",
        "projection": "proj_sharded_w",
        "weight": torch.ones(5120, dtype=torch.bfloat16),
    }

    def build_engram(*, tok: int, rank: int, w_size: int, runtime, weights, row_shard):
        tables = SimpleNamespace(
            columns=torch.arange(0, 6144 // w_size, dtype=torch.int64),
            shard=TensorParallelShard(rank, w_size),
            inputs={2: object()},
            token_map=(0, 1),
            geometry=object(),
            readiness_runtime=None,
        )
        meta = Metadata.allocate(tok, 1, 10, "cpu")
        scratch = ds_engram.EngramScratch.allocate(tok, "cpu", world=w_size)
        src = torch.zeros((tok, 4, 5120), dtype=torch.bfloat16)
        out = torch.zeros((tok, 4, 5120), dtype=torch.bfloat16)
        return (
            ds_engram.PreparedEngram(
                2, weights, tables, src, out, meta, pool,
                scratch=scratch, session=None, name=f"l2_r{rank}", workspace=None,
                runtime=runtime, row_shard=row_shard,
            ),
            meta,
        )

    dma_rt = _FakeDmaRuntime(world_size=world)

    # Reference full-chunk Engram (row_shard=None).
    projection_shapes.clear()
    mix_caps.clear()
    full_engram, meta = build_engram(
        tok=tokens, rank=0, w_size=world, runtime=dma_rt, weights=weights_full, row_shard=None
    )
    assert full_engram.use_all_gather is True
    assert full_engram.row_shard is None and full_engram.row_shard_indices is None
    assert projection_shapes[-1][1][0] == tokens and mix_caps[-1] == tokens

    # Populate distinct gathered head activations, padded tail positions (-1), and image tokens (>= 129280).
    meta.positions.copy_(torch.tensor([idx if idx < 700 else -1 for idx in range(tokens)], dtype=torch.int64))
    meta.token_ids.copy_(
        torch.tensor([130000 if idx in (5, 140, 520, 680) else (idx % 1000) for idx in range(tokens)], dtype=torch.int64)
    )
    # Chunk shape from PreparedAllGather is [world, tokens, 6144 // world].
    gathered_chunk = (
        torch.arange(tokens, dtype=torch.float32)[None, :, None]
        .expand(world, tokens, 6144 // world)
        .to(torch.bfloat16)
        .contiguous()
    )
    full_source = (
        (torch.arange(tokens, dtype=torch.float32)[:, None, None] * 2.0)
        .expand(tokens, 4, 5120)
        .to(torch.bfloat16)
        .contiguous()
    )
    expected_mixed = full_engram.mix(full_source, full_engram.project_gathered([gathered_chunk]), meta)

    reassembled_a, reassembled_b = [], []
    for rank in range(world):
        projection_shapes.clear()
        mix_caps.clear()
        sharded_engram, _ = build_engram(
            tok=tokens,
            rank=rank,
            w_size=world,
            runtime=dma_rt,
            weights=weights_full,
            row_shard=(rank, half, shard_rows),
        )
        assert sharded_engram.row_shard is True
        s0 = rank * shard_rows
        expected_indices = list(range(s0, s0 + shard_rows)) + list(range(half + s0, half + s0 + shard_rows))
        assert sharded_engram.row_shard_indices.tolist() == expected_indices
        assert projection_shapes[-1][1] == (2 * shard_rows, 6144)
        assert mix_caps[-1] == 2 * shard_rows

        local_source = torch.cat(
            (full_source[s0 : s0 + shard_rows], full_source[half + s0 : half + s0 + shard_rows]), dim=0
        )
        local_proj = sharded_engram.project_gathered([gathered_chunk])
        assert local_proj.shape == (2 * shard_rows, 25600)
        local_mixed = sharded_engram.mix(local_source, local_proj, meta)
        assert local_mixed.shape == (2 * shard_rows, 4, 5120)
        reassembled_a.append(local_mixed[:shard_rows])
        reassembled_b.append(local_mixed[shard_rows:])

    reassembled = torch.cat((*reassembled_a, *reassembled_b), dim=0)
    assert torch.equal(reassembled, expected_mixed)

    # Ineligible Engram configurations leave row_shard disabled.
    small_engram, _ = build_engram(
        tok=256, rank=0, w_size=world, runtime=dma_rt, weights=weights_full, row_shard=(0, 128, 32)
    )
    assert small_engram.use_all_gather is False and small_engram.row_shard is None

    no_full_weights = {"projection": "proj_sharded_w", "weight": torch.ones(5120, dtype=torch.bfloat16)}
    sharded_proj_engram, _ = build_engram(
        tok=tokens, rank=0, w_size=world, runtime=dma_rt, weights=no_full_weights, row_shard=(0, half, shard_rows)
    )
    assert sharded_proj_engram.use_all_gather is False and sharded_proj_engram.row_shard is None

    for bad_row_shard in ((4, half, shard_rows), (-1, half, shard_rows), (0, 256, shard_rows), (0, half, 0)):
        with pytest.raises(ValueError, match="Engram row shard must partition both microbatch halves"):
            build_engram(
                tok=tokens, rank=0, w_size=world, runtime=dma_rt, weights=weights_full, row_shard=bad_row_shard
            )


@pytest.mark.parametrize("pipelined_attn_hc", [False, True])
def test_prepared_layer_attn_mxfp8_gather_unpack_and_wiring(pipelined_attn_hc):
    tokens, world, hidden, top_k = 1024, 4, 256, 6
    half = tokens // 2
    shard_tokens = half // world
    scale_cols_u8 = hidden // 32
    vals_bf16_cols = hidden // 2
    scale_bf16_cols = scale_cols_u8 // 2

    class PassCollective:
        def __init__(self, fn):
            self.fn = fn
            self.seen_shapes = []

        def start(self, source, *, dependencies=(), anchors=()):
            self.seen_shapes.append(tuple(source.shape))
            out = self.fn(source)
            return SimpleNamespace(source=source, output=out, dependencies=dependencies)

        def finish(self, pending, dependency):
            return pending.output

    layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
    layer.row_shard_dma = True
    layer.pipelined_attn_hc = pipelined_attn_hc
    layer.pipelined_attn = "full"
    layer.defer_mlp_b = False
    layer.half_tokens = half
    layer.shard_tokens = shard_tokens
    layer.shard_rows_a = torch.arange(0, shard_tokens, dtype=torch.int64)
    layer.shard_rows_b = torch.arange(half, half + shard_tokens, dtype=torch.int64)
    layer.shard_offset_a = torch.tensor([0], dtype=torch.int32)
    layer.shard_offset_b = torch.tensor([half], dtype=torch.int32)
    layer.engram = None
    layer.has_image_mask = False
    layer.attn_quantizer_plan = object()
    layer.attn_local_shapes = None
    layer.attn_vals_bf16_cols = vals_bf16_cols
    layer.ffn_quantizer_plan = None
    layer.ffn_local_shapes = None
    layer.ffn_meta_scale_cols = 0

    # Construct distinct per-(row, col) FP8 payloads and UE8M0 scales for both microbatch halves.
    vals_a = ((torch.arange(half * hidden, dtype=torch.int64) % 113) + 1).to(torch.uint8).view(torch.float8_e4m3fn).reshape(half, hidden)
    srows_a = ((torch.arange(half * scale_cols_u8, dtype=torch.int64) % 241) + 5).to(torch.uint8).reshape(half, scale_cols_u8)
    packed_a = torch.cat((vals_a.view(torch.bfloat16), srows_a.view(torch.bfloat16)), dim=1)

    vals_b = ((torch.arange(half * hidden, dtype=torch.int64) % 97) + 3).to(torch.uint8).view(torch.float8_e4m3fn).reshape(half, hidden)
    srows_b = ((torch.arange(half * scale_cols_u8, dtype=torch.int64) % 229) + 11).to(torch.uint8).reshape(half, scale_cols_u8)
    packed_b = torch.cat((vals_b.view(torch.bfloat16), srows_b.view(torch.bfloat16)), dim=1)

    # Verify _unpack_attn_gathered reproduces exact FP8 values, scale_rows, and MMA tile layout.
    unpacked_vals, bases = layer._unpack_attn_gathered(packed_a)
    assert bases is not None
    b_vals, b_srows, b_smma = bases
    assert torch.equal(unpacked_vals.view(torch.uint8), vals_a.view(torch.uint8))
    assert torch.equal(b_vals.view(torch.uint8), vals_a.view(torch.uint8))
    assert torch.equal(b_srows, srows_a.view(1, half, scale_cols_u8))
    assert b_smma.shape == (1, half // 128, hidden // 128, 32, 4, 4)
    for m_tile in range(half // 128):
        for k_tile in range(hidden // 128):
            for r_outer in range(4):
                for c_inner in range(4):
                    rows_idx = m_tile * 128 + r_outer * 32 + torch.arange(32)
                    col_idx = k_tile * 4 + c_inner
                    assert torch.equal(b_smma[0, m_tile, k_tile, :, r_outer, c_inner], srows_a[rows_idx, col_idx])

    # Sensitivity check: mutating one packed scale byte changes the exact mapped scale_mma slot.
    mutated = packed_a.clone()
    mutated_srows = mutated[:, vals_bf16_cols:].contiguous().view(torch.uint8)
    mutated_srows[165, 5] ^= 0x01
    mutated[:, vals_bf16_cols:] = mutated_srows.view(torch.bfloat16)
    _, (_, _, mutated_smma) = layer._unpack_attn_gathered(mutated)
    assert not torch.equal(mutated_smma, b_smma)
    diff_mask = mutated_smma != b_smma
    assert int(diff_mask.sum().item()) == 1
    assert bool(diff_mask[0, 1, 1, 5, 1, 1].item())

    # Wire _run_row_shard_dma and verify both half gathers carry packed width and forward qkv_encoded_bases.
    packed_shards = [packed_a[:shard_tokens], packed_b[:shard_tokens]]
    shard_idx = [0]

    def fake_prepare_attn_shard(normalized):
        out = packed_shards[shard_idx[0]]
        shard_idx[0] += 1
        return out

    layer._prepare_attn_shard = fake_prepare_attn_shard
    layer.attention_hc = lambda *args, **kwargs: (
        torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16),
        torch.zeros((shard_tokens, 4), dtype=torch.float32),
        torch.zeros((shard_tokens, 4, 4), dtype=torch.float32),
        torch.zeros((shard_tokens, hidden), dtype=torch.bfloat16),
    )
    layer.cr_attn_gather_0 = PassCollective(lambda sh: packed_a)
    layer.cr_attn_gather_1 = PassCollective(lambda sh: packed_b)
    seen_run_half = []

    def fake_run_half(source_half, metadata, selection, *, indices, window_cache, half_idx, qkv_encoded_bases=None):
        seen_run_half.append((half_idx, source_half, qkv_encoded_bases))
        return torch.zeros((half, hidden), dtype=torch.bfloat16)

    layer.attention = SimpleNamespace(
        mode="prefill",
        init_window_cache=lambda metadata, dev: "wc",
        run_half=fake_run_half,
        commit=lambda lengths, records, metadata: None,
    )
    layer.cr_att_0 = PassCollective(lambda full: torch.zeros((shard_tokens, hidden), dtype=torch.bfloat16))
    layer.cr_att_1 = PassCollective(lambda full: torch.zeros((shard_tokens, hidden), dtype=torch.bfloat16))
    layer.ffn_hc = lambda att, res, post, comb, *, pre_mix, pre_out: (res, post, comb, att)
    layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 384), dtype=torch.float32)
    layer.router = lambda logits, **kw: RouterScratch(
        torch.zeros((logits.shape[0], top_k), dtype=torch.float32),
        torch.zeros((logits.shape[0], top_k), dtype=torch.int32),
        torch.ones((logits.shape[0], top_k), dtype=torch.float32),
    )
    layer.cr_ffn_vals_0 = PassCollective(lambda sh: sh.repeat(world, 1))
    layer.cr_ffn_meta_0 = PassCollective(lambda sh: sh.repeat(world, 1))
    layer.cr_ffn_vals_1 = PassCollective(lambda sh: sh.repeat(world, 1))
    layer.cr_ffn_meta_1 = PassCollective(lambda sh: sh.repeat(world, 1))
    layer.experts = lambda vals, ids, weights, **kw: vals
    layer.shared = lambda vals, **kw: vals
    layer.cr_mlp_0 = PassCollective(lambda full: full[:shard_tokens].clone())
    layer.cr_mlp_1 = PassCollective(lambda full: full[:shard_tokens].clone())
    layer.post = lambda mlp_sh, res, post, comb: res

    metadata = Metadata.allocate(tokens, 1, 10, "cpu")
    metadata.live_counts[0] = tokens
    metadata.lengths[0] = tokens
    pm_a = torch.zeros((shard_tokens, 4), dtype=torch.float32)
    pm_b = torch.zeros((shard_tokens, 4), dtype=torch.float32)
    if pipelined_attn_hc:
        zeros_res = torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16)
        zeros_post = torch.zeros((shard_tokens, 4), dtype=torch.float32)
        zeros_comb = torch.zeros((shard_tokens, 4, 4), dtype=torch.float32)
        mlp_a = torch.zeros((shard_tokens, hidden), dtype=torch.bfloat16)
        p_mlp_b = SimpleNamespace(output=torch.zeros((shard_tokens, hidden), dtype=torch.bfloat16))
        incoming = (mlp_a, zeros_res, zeros_post, zeros_comb, p_mlp_b, zeros_res, zeros_post, zeros_comb)
    else:
        incoming = (
            torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16),
            torch.zeros((shard_tokens, 4, hidden), dtype=torch.bfloat16),
        )

    layer._run_row_shard_dma(incoming, (pm_a, pm_b), metadata, "indices", ("sel", None, None))
    assert layer.cr_attn_gather_0.seen_shapes == [(shard_tokens, vals_bf16_cols + scale_bf16_cols)]
    assert layer.cr_attn_gather_1.seen_shapes == [(shard_tokens, vals_bf16_cols + scale_bf16_cols)]
    assert len(seen_run_half) == 2
    assert seen_run_half[0][0] == 0 and seen_run_half[1][0] == 1
    assert torch.equal(seen_run_half[0][1].view(torch.uint8), vals_a.view(torch.uint8))
    assert torch.equal(seen_run_half[1][1].view(torch.uint8), vals_b.view(torch.uint8))
    assert torch.equal(seen_run_half[0][2][1], srows_a.view(1, half, scale_cols_u8))
    assert torch.equal(seen_run_half[1][2][1], srows_b.view(1, half, scale_cols_u8))


def test_prepared_attention_preencoded_qkv_contract():
    # Reject preencoded qkv_a outside full pipelined attention.
    for bad_mode in (None, "mla_wo"):
        with pytest.raises(ValueError, match="preencoded qkv_a requires full pipelined attention"):
            ds_attention.PreparedAttention(
                0, {}, None, None, None, None, None, mode="prefill", world=4,
                session=None, name="attn", workspace=None, pipelined_mode=bad_mode,
                qkv_encoded=object(),
            )

    # Preencoded qkv_a (quantizer_plan is None) must not allocate uninitialized encoded_bases in run_half.
    seen_bases = []

    class FakeQkvProjection:
        def __init__(self, *, quantizer_plan):
            self.quantizer_plan = quantizer_plan
            self.encoded_layout = (((8, 16), torch.float8_e4m3fn),)

        def __call__(self, source, *, encoded_bases=None):
            seen_bases.append(encoded_bases)
            if self.quantizer_plan is None and encoded_bases is None:
                raise ValueError("functional preencoded projection requires encoded_bases")
            raise StopIteration("reached qkv call")

    attn = ds_attention.PreparedAttention.__new__(ds_attention.PreparedAttention)
    attn.half_tokens = 8

    attn.projections = {"qkv_a": FakeQkvProjection(quantizer_plan=None)}
    with pytest.raises(ValueError, match="functional preencoded projection requires encoded_bases"):
        attn.run_half(torch.zeros((8, 16), dtype=torch.bfloat16), None, None,
                      indices=None, window_cache=None, half_idx=0, qkv_encoded_bases=None)
    assert seen_bases == [None]

    supplied = (torch.zeros((8, 16), dtype=torch.float8_e4m3fn),)
    seen_bases.clear()
    with pytest.raises(StopIteration, match="reached qkv call"):
        attn.run_half(torch.zeros((8, 16), dtype=torch.bfloat16), None, None,
                      indices=None, window_cache=None, half_idx=0, qkv_encoded_bases=supplied)
    assert seen_bases == [supplied]

    # Projection-owned quantizer still allocates fresh encoded_bases when caller passes None.
    seen_bases.clear()
    attn.projections = {"qkv_a": FakeQkvProjection(quantizer_plan=object())}
    with pytest.raises(StopIteration, match="reached qkv call"):
        attn.run_half(torch.zeros((8, 16), dtype=torch.bfloat16), None, None,
                      indices=None, window_cache=None, half_idx=0)
    assert len(seen_bases) == 1 and seen_bases[0] is not None and seen_bases[0][0].shape == (8, 16)


@pytest.mark.skipif(
    not _RUN_CUDA_TESTS or not torch.cuda.is_available(),
    reason="requires CUDA GPU and FLARE_RUN_CUDA_TESTS=1",
)
def test_mxfp8_attn_shard_quantize_gather_matches_full_quantize_bit_exact_cuda():
    from b12x.quantization import mxfp8

    device = torch.device("cuda")
    half, world, hidden = 4096, 4, 5120
    st = half // world

    gen = torch.Generator(device=device).manual_seed(42)
    full_x = torch.randn((half, hidden), dtype=torch.bfloat16, device=device, generator=gen)
    # Exercise zero rows and sub-min_amax rows (below 1e-4) alongside normal activations.
    full_x[0].zero_()
    full_x[128:256].mul_(1e-5)
    full_x[1024:1152].mul_(50.0)

    # Reference: post-gather MXFP8 quantization with min_amax=1e-4 (matching PreparedAttention qkv_a).
    full_shapes = mxfp8.dense_rows_storage_shapes(half, hidden)
    ref_vals = torch.empty(full_shapes[0], dtype=torch.float8_e4m3fn, device=device)
    ref_srows = torch.empty(full_shapes[1], dtype=torch.uint8, device=device)
    ref_smma = torch.empty(full_shapes[2], dtype=torch.uint8, device=device)
    ref_encoded = mxfp8.dense_rows_from_bases(ref_vals, ref_srows, ref_smma)
    full_plan = mxfp8.plan(mxfp8.query_from_call(
        full_x, ref_encoded.values, ref_encoded.scale_rows, ref_encoded.scale_mma, min_amax=1e-4))
    mxfp8.quantize_dense_rows(full_x, ref_vals, ref_srows, ref_smma, plan=full_plan)

    # Treatment: per-shard quantization + pack -> gather -> unpack via PreparedLayer helpers.
    local_shapes = mxfp8.dense_rows_storage_shapes(st, hidden)
    local_vals_ex = torch.empty(local_shapes[0], dtype=torch.float8_e4m3fn, device=device)
    local_srows_ex = torch.empty(local_shapes[1], dtype=torch.uint8, device=device)
    local_smma_ex = torch.empty(local_shapes[2], dtype=torch.uint8, device=device)
    local_encoded = mxfp8.dense_rows_from_bases(local_vals_ex, local_srows_ex, local_smma_ex)
    shard_plan = mxfp8.plan(mxfp8.query_from_call(
        full_x[:st], local_encoded.values, local_encoded.scale_rows, local_encoded.scale_mma, min_amax=1e-4))

    layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
    layer.attn_quantizer_plan = shard_plan
    layer.attn_local_shapes = local_shapes
    layer.attn_vals_bf16_cols = hidden // 2

    packed_shards = [layer._prepare_attn_shard(full_x[r * st : (r + 1) * st]) for r in range(world)]
    assert all(p.shape == (st, hidden // 2 + hidden // 64) and p.dtype == torch.bfloat16 for p in packed_shards)
    packed_full = torch.cat(packed_shards, dim=0)
    got_vals, bases = layer._unpack_attn_gathered(packed_full)
    assert bases is not None
    b_vals, got_srows, got_smma = bases

    assert torch.equal(got_vals.view(torch.uint8), ref_vals.view(torch.uint8))
    assert torch.equal(b_vals.view(torch.uint8), ref_vals.view(torch.uint8))
    assert torch.equal(got_srows, ref_srows)
    assert torch.equal(got_smma, ref_smma)
    got_encoded = mxfp8.dense_rows_from_bases(*bases)
    assert torch.equal(got_encoded.scale_mma.view(torch.uint8), ref_encoded.scale_mma.view(torch.uint8))

    # Sensitivity check: mismatched min_amax=0.0 must differ on the sub-1e-4 rows.
    wrong_plan = mxfp8.plan(mxfp8.query_from_call(
        full_x[:st], local_encoded.values, local_encoded.scale_rows, local_encoded.scale_mma, min_amax=0.0))
    layer.attn_quantizer_plan = wrong_plan
    wrong_full = torch.cat([layer._prepare_attn_shard(full_x[r * st : (r + 1) * st]) for r in range(world)], dim=0)
    _, (_, wrong_srows, _) = layer._unpack_attn_gathered(wrong_full)
    assert not torch.equal(wrong_srows, ref_srows)


class _FakeRoceRuntime:
    def __init__(self, world_size: int = 4, *, pipe_bytes: int = 80 << 20, with_surfaces: bool = True):
        self.world_size = world_size
        self.pipe_bytes = pipe_bytes
        self.max_size = 1 << 20
        if with_surfaces:
            self.should_reduce_scatter = lambda tensor: (
                tensor.numel() * tensor.element_size() <= self.pipe_bytes and tensor.shape[0] % self.world_size == 0
            )
            self.should_gather_shards = lambda tensor: (
                tensor.numel() * tensor.element_size() * self.world_size <= self.pipe_bytes
            )

    def should_allreduce(self, tensor):
        return True


def _build_roce_decoder_for_eligibility(
    monkeypatch,
    *,
    tokens: int = 1024,
    rank: int = 0,
    world_size: int = 4,
    mode: str = "prefill",
    row_shard_prefill: bool = True,
    row_shard_attention: bool = True,
    overlap: bool = True,
    scoring=None,
    runtime="default",
    encoder_only: bool = True,
    with_replicated_attn: bool = True,
    with_engram_full: bool = True,
):
    from hyperflare_recipes.components import collectives as recipe_collectives

    if runtime == "default":
        runtime = _FakeRoceRuntime(world_size=world_size)

    monkeypatch.setattr(recipe_collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(
        recipe_collectives,
        "row_shard_surfaces",
        lambda rt: isinstance(rt, _FakeRoceRuntime)
        and hasattr(rt, "should_reduce_scatter")
        and hasattr(rt, "should_gather_shards"),
    )
    monkeypatch.setattr(decoder, "row_shard_surfaces", recipe_collectives.row_shard_surfaces)

    built_layers = []
    built_boundaries = []
    layer_inputs = []

    class FakeTableRequests:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, metadata):
            return "history"

        def commit(self, lengths, raw_history, metadata):
            pass

    class FakeEmbedding:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def __call__(self, *, token_ids, num_rows):
            idx = torch.arange(token_ids.numel(), dtype=torch.float32)
            out = torch.zeros((token_ids.numel(), 5120), dtype=torch.bfloat16)
            out[:, 0] = (idx // 256).to(torch.bfloat16)
            out[:, 1] = (idx % 256).to(torch.bfloat16)
            return out

    class FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata, **kwargs):
            return "indices"

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = False
            self.pipelined_ffn = kwargs["pipelined_ffn"]
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.row_shard_roce = kwargs["row_shard_roce"]
            self.row_shard_attn = kwargs["row_shard_attn"]
            self.replicated_attention = kwargs.get("replicated_attention")
            self.shard_rows = kwargs["shard_rows"]
            self.boundary = kwargs["boundary"]
            self.engram = None
            self.attention = SimpleNamespace(selectors=[object()], plans=lambda: ())
            self.post = None if kwargs["defer_post"] else object()
            self.cr_mlp_1 = SimpleNamespace(
                reduce=SimpleNamespace(plan=SimpleNamespace(name=f"mlp1_rs_{index}"))
            )
            self.attention_hc = SimpleNamespace(plan=None)
            built_layers.append(self)

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            if self.index == 0:
                layer_inputs.append((incoming, pre_mix, selection))
            return incoming, pre_mix, f"rec{self.index}", selection

    class FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.index = index
            self.packing = packing
            self.row_shard_dma = kwargs.get("row_shard_dma", False)
            self.row_shard_roce = kwargs.get("row_shard_roce", False)
            built_boundaries.append(self)

        def __call__(self, incoming, pre_mix, metadata, indices, indexer=None):
            if self.packing is None:
                return None, None, None
            suffix = self.packing.begin(metadata)
            zeros_4d = torch.zeros((128, 4, 5120), dtype=torch.bfloat16)
            state = (
                zeros_4d,
                torch.zeros((128, 4), dtype=torch.float32),
                torch.zeros((128, 4, 4), dtype=torch.float32),
                torch.zeros((128, 5120), dtype=torch.bfloat16),
            )
            return suffix, state, torch.zeros((128, 4), dtype=torch.float32)

    monkeypatch.setattr(decoder, "PreparedTableRequests", FakeTableRequests)
    monkeypatch.setattr(decoder, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(decoder, "Rotary", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder, "AttentionIndices", FakeIndices)
    monkeypatch.setattr(decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(decoder, "register_finalizer", lambda *args, **kwargs: None)
    monkeypatch.setattr(decoder.PreparedDecoder, "_prepare_head", lambda *args, **kwargs: setattr(args[0], "head", lambda h, **kw: torch.zeros((1, 16))))

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    def make_attn(i):
        return {"compressor": object()} if i in (2, 8, 14, 20) else {}

    def make_engram(i):
        if i not in (1, 14):
            return None
        return {"projection_full": object(), "projection": object()} if with_engram_full else {"projection": object()}

    layers = tuple(FakeLayerWeights(engram=make_engram(i), attention=make_attn(i)) for i in range(40))
    replicated_attention = (
        {i: {"q_b_full": object(), "output_full": object(), "sink_full": object()} for i in range(20)}
        if with_replicated_attn else None
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(SimpleNamespace(layer=2), SimpleNamespace(layer=8), SimpleNamespace(layer=14), SimpleNamespace(layer=20)),
            text={"compress_ratios": [0, 0, *([2] * 18), *([1] * 20)], "rms_norm_eps": 1e-6},
            draft=SimpleNamespace(target_layers=(37, 38, 39)),
        ),
        draft=None,
        layers=layers,
        replicated_attention=replicated_attention,
        shard=TensorParallelShard(rank, world_size),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
        attention=SimpleNamespace(
            output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
            window_values=torch.zeros((tokens, 512), dtype=torch.bfloat16),
        ),
        attention_output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(normalized=torch.zeros((tokens, 5120), dtype=torch.bfloat16)),
        hidden=torch.zeros((1, 5120), dtype=torch.bfloat16),
        local_logits=torch.zeros((1, 16), dtype=torch.float32),
        logits=torch.zeros((1, 16), dtype=torch.float32),
    )
    rows = 1 if mode == "prefill" else tokens
    metadata = Metadata.allocate(tokens, rows, max(2, tokens // 128 + 2), "cpu")
    metadata.lengths.fill_(tokens)
    metadata.live_counts.copy_(torch.tensor([tokens, rows], dtype=torch.int32))
    arena = ScratchArena("cpu", overlap=overlap)
    scoring_obj = None if scoring is None else SimpleNamespace(prepare=lambda *a, **kw: (lambda x: None))

    dec = decoder.PreparedDecoder(
        weights,
        None,
        scratch,
        metadata,
        None,
        mode=mode,
        runtime=runtime,
        vocabulary_runtime=None,
        coordinator=None,
        session=None,
        name=f"test_roce_{tokens}",
        workspace=arena,
        scoring=scoring_obj,
        encoder_only=encoder_only,
        row_shard_prefill=row_shard_prefill,
        row_shard_attention=row_shard_attention,
    )
    return dec, metadata, built_layers, built_boundaries, layer_inputs


def test_roce_parameters_and_plan_accept_sm121_tp4_row_shard_flags(monkeypatch):
    from dataclasses import replace

    sm121_gpus = _sm120_gpus(4, capability=(12, 1))
    params = replace(ds_recipe.RECIPE.parameters, row_shard_prefill=True, row_shard_attention=True)
    plan = Plan(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        gpus=sm121_gpus,
        parameters=params,
        cache_target=8192,
        cache_states=256,
        pages=1024,
        weights_bytes=1,
        graph_bytes=1,
    )
    assert plan.parameters.row_shard_prefill is True
    assert plan.parameters.row_shard_attention is True

    captured = {}

    def fake_prepare_group(snapshot, config, prepare_rank, **kwargs):
        captured["config"] = config
        return "prepared"

    import ignition.preparation.rank_group as rank_group

    monkeypatch.setattr(rank_group, "prepare_group", fake_prepare_group)
    ranks = SimpleNamespace(hosts=("spark1", "spark2", "spark3", "spark4"))
    result = ds_recipe.prepare(
        "/tmp/snapshot",
        plan,
        compile_forwards=True,
        kernel_cache=None,
        progress=None,
        ranks=ranks,
    )
    assert result == "prepared"
    assert captured["config"].row_shard_prefill is True
    assert captured["config"].row_shard_attention is True
    assert captured["config"].hosts == ("spark1", "spark2", "spark3", "spark4")


@pytest.mark.parametrize("tokens", [512, 1024, 4096])
def test_prepared_decoder_roce_row_shard_eligibility_and_embedding_partition(monkeypatch, tokens):
    shard_tokens = tokens // 4
    for rank in range(4):
        dec, metadata, built_layers, built_boundaries, layer_inputs = _build_roce_decoder_for_eligibility(
            monkeypatch, tokens=tokens, rank=rank, encoder_only=True,
            overlap=False, row_shard_attention=True, with_replicated_attn=True,
        )
        assert dec.row_shard_dma is False
        assert dec.row_shard_roce is True
        assert dec.row_shard_roce_attn is True
        assert dec.shard_tokens == shard_tokens
        s0 = rank * shard_tokens
        assert dec.shard_rows.tolist() == list(range(s0, s0 + shard_tokens))
        assert dec.shard_offset.tolist() == [s0]
        assert len(built_layers) == 20
        assert all(
            layer.row_shard_roce and layer.row_shard_attn and not layer.row_shard_dma
            and layer.replicated_attention is not None
            for layer in built_layers
        )
        assert len(built_boundaries) == 1 and built_boundaries[0].row_shard_roce is True

        dec(metadata)
        (res_sh,), pre_mix_sh, selection = layer_inputs[0]
        assert res_sh.shape == (shard_tokens, 4, 5120)
        decoded = (res_sh[:, 0, 0].float() * 256.0 + res_sh[:, 0, 1].float()).to(torch.int64).tolist()
        assert decoded == list(range(s0, s0 + shard_tokens))
        assert torch.all(pre_mix_sh[:, 0] == 1.0) and torch.all(pre_mix_sh[:, 1:] == 0.0)
        assert selection[0].shape == (shard_tokens, 512)

    # Terminal prefill row-shards encoder layers 0..19 + boundary only, leaving decoder suffix 20..39 full-row.
    term_dec, _, term_layers, term_boundaries, _ = _build_roce_decoder_for_eligibility(
        monkeypatch, tokens=tokens, rank=2, encoder_only=False,
        overlap=False, row_shard_attention=True, with_replicated_attn=True,
    )
    assert term_dec.row_shard_roce is True and term_dec.row_shard_roce_attn is True
    assert all(
        layer.row_shard_roce and layer.row_shard_attn and layer.replicated_attention is not None
        for layer in term_layers[:20]
    )
    assert all(
        not layer.row_shard_roce and not layer.row_shard_attn and layer.replicated_attention is None
        for layer in term_layers[20:]
    )
    assert len(term_boundaries) == 1 and term_boundaries[0].row_shard_roce is True

    # With row_shard_attention=False or missing replicated weights, row_shard_roce falls back to full-row attention.
    for attn_kw in (
        {"row_shard_attention": False, "with_replicated_attn": True},
        {"row_shard_attention": True, "with_replicated_attn": False},
    ):
        no_attn_dec, metadata, no_attn_layers, _, no_attn_inputs = _build_roce_decoder_for_eligibility(
            monkeypatch, tokens=tokens, rank=1, encoder_only=True, overlap=False, **attn_kw,
        )
        assert no_attn_dec.row_shard_roce is True and no_attn_dec.row_shard_roce_attn is False
        assert all(
            layer.row_shard_roce and not layer.row_shard_attn and layer.replicated_attention is None
            for layer in no_attn_layers
        )
        no_attn_dec(metadata)
        assert no_attn_inputs[0][2][0].shape == (tokens, 512)


@pytest.mark.parametrize(
    "override",
    [
        {"row_shard_prefill": False},
        {"tokens": 256},
        {"tokens": 768},  # 768 // 4 == 192, not 128-aligned
        {"scoring": True},
        {"mode": "decode", "tokens": 32, "encoder_only": False},
        {"world_size": 1, "rank": 0},
        {"runtime": None},
        {"runtime": "no_surfaces"},
        {"runtime": "tiny_pipe"},
        {"with_engram_full": False},
    ],
)
def test_prepared_decoder_roce_rejects_ineligible_configurations(monkeypatch, override):
    kwargs = dict(tokens=1024, rank=0, world_size=4, mode="prefill", row_shard_prefill=True, overlap=True)
    kwargs.update(override)
    if kwargs.get("runtime") == "no_surfaces":
        kwargs["runtime"] = _FakeRoceRuntime(world_size=4, with_surfaces=False)
    elif kwargs.get("runtime") == "tiny_pipe":
        kwargs["runtime"] = _FakeRoceRuntime(world_size=4, pipe_bytes=1024)
    if kwargs.get("scoring"):
        kwargs["encoder_only"] = False

    dec, _, built_layers, built_boundaries, _ = _build_roce_decoder_for_eligibility(monkeypatch, **kwargs)
    assert dec.row_shard_roce is False
    assert dec.row_shard_roce_attn is False
    assert dec.shard_tokens == 0
    assert dec.shard_rows is None and dec.shard_offset is None
    assert all(not layer.row_shard_roce for layer in built_layers)
    assert all(not boundary.row_shard_roce for boundary in built_boundaries)


@pytest.mark.parametrize("row_shard_attn", [True, False])
def test_prepared_layer_roce_row_shard_serial_zero_dependencies_and_clamping(row_shard_attn):
    tokens, world, hidden, top_k = 512, 4, 256, 6
    shard_tokens = tokens // world

    class StrictRoceCollective:
        def __init__(self, fn):
            self.fn = fn
            self.calls = 0

        def __call__(self, source, *, dependencies=()):
            assert not dependencies, "RoCE collectives must never receive graph-ordering dependencies"
            self.calls += 1
            return self.fn(source)

    router_calls = []

    def make_rank_layer(rank: int):
        layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
        s0 = rank * shard_tokens
        layer.row_shard_dma = False
        layer.row_shard_roce = True
        layer.row_shard_attn = row_shard_attn
        layer.shard_tokens = shard_tokens
        layer.shard_rows = torch.arange(s0, s0 + shard_tokens, dtype=torch.int64)
        layer.shard_offset = torch.tensor([s0], dtype=torch.int32)
        layer.engram = None
        layer.has_image_mask = True
        layer.ffn_quantizer_plan = None
        layer.ffn_local_shapes = None
        layer.ffn_meta_scale_cols = 0

        layer.attention_hc = lambda src, *, pre_mix, pre_out: (
            src,
            torch.zeros((shard_tokens, 4), dtype=torch.float32),
            torch.zeros((shard_tokens, 4, 4), dtype=torch.float32),
            src[:, 0, :],
        )
        if row_shard_attn:
            layer.attn_gather = None
            layer.attention_reduce = None
            layer.attention = lambda norm_sh, metadata, selection, **kw: (norm_sh, "rec", selection)
        else:
            layer.attn_gather = StrictRoceCollective(lambda sh: sh.repeat(world, 1))
            layer.attention_reduce = StrictRoceCollective(lambda full: full[s0 : s0 + shard_tokens].clone())
            layer.attention = lambda norm_full, metadata, selection, **kw: (norm_full, "rec", selection)
        layer.ffn_hc = lambda att, res, post, comb, *, pre_mix, pre_out: (res, post, comb, att)
        layer.router_projection = lambda norm: torch.zeros((norm.shape[0], 384), dtype=torch.float32)

        def fake_router(logits, *, image_mask=None, num_valid_tokens=None):
            valid = int(num_valid_tokens.item())
            router_calls.append((rank, valid, image_mask.clone()))
            ids = torch.full((logits.shape[0], top_k), rank + 10, dtype=torch.int32)
            weights = torch.full((logits.shape[0], top_k), 0.12345679 + rank * 0.01, dtype=torch.float32)
            if valid < logits.shape[0]:
                ids[valid:].fill_(-1)
                weights[valid:].zero_()
            return RouterScratch(torch.zeros_like(weights), ids, weights)

        layer.router = fake_router
        layer.ffn_vals_gather = StrictRoceCollective(lambda sh: sh.repeat(world, 1))
        layer.ffn_meta_gather = StrictRoceCollective(lambda sh: sh.repeat(world, 1))
        layer.experts = lambda vals, ids, weights, **kw: vals
        layer.shared = lambda vals, **kw: vals
        layer.mlp_reduce = StrictRoceCollective(lambda full: full[s0 : s0 + shard_tokens].clone())
        layer.post = lambda mlp_sh, res, post, comb: res
        return layer

    metadata = Metadata.allocate(tokens, 1, 10, "cpu")
    image_positions = {0, 127, 128, 255, 300, 511}
    metadata.token_ids.copy_(
        torch.tensor([130000 if idx in image_positions else (idx % 1000) for idx in range(tokens)], dtype=torch.int64)
    )
    rank_layers = [make_rank_layer(rank) for rank in range(world)]
    for live in (0, 1, 127, 128, 129, 300, 511, 512):
        metadata.live_counts[0] = live
        metadata.lengths[0] = live
        router_calls.clear()
        for rank, layer in enumerate(rank_layers):
            inc = torch.ones((shard_tokens, 4, hidden), dtype=torch.bfloat16)
            pm = torch.zeros((shard_tokens, 4), dtype=torch.float32)
            (out_sh,), _, _, _ = layer._run_row_shard_roce(
                (inc,), pm, metadata, "indices",
                (torch.full((shard_tokens if row_shard_attn else tokens, 512), -1, dtype=torch.int32), None, None),
            )
            assert out_sh.shape == (shard_tokens, 4, hidden)

        for rank in range(world):
            call_rank, valid, mask = router_calls[rank]
            expected_valid = max(0, min(shard_tokens, live - rank * shard_tokens))
            assert call_rank == rank and valid == expected_valid
            s0 = rank * shard_tokens
            expected_mask = torch.tensor([idx in image_positions for idx in range(s0, s0 + shard_tokens)])
            assert torch.equal(mask, expected_mask)


@pytest.mark.parametrize("compact_lookup", [False, True])
@pytest.mark.parametrize("pipe_bytes", [80 << 20, 16 << 20])
def test_prepared_engram_roce_row_shard_single_and_multi_chunk(monkeypatch, pipe_bytes, compact_lookup):
    from hyperflare_recipes.components import collectives as recipe_collectives

    monkeypatch.setattr(recipe_collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(
        recipe_collectives,
        "row_shard_surfaces",
        lambda rt: isinstance(rt, _FakeRoceRuntime)
        and hasattr(rt, "should_reduce_scatter")
        and hasattr(rt, "should_gather_shards"),
    )
    monkeypatch.setattr(ds_engram, "row_shard_surfaces", recipe_collectives.row_shard_surfaces)

    lookup_outputs = []

    class FakeLookup:
        def __init__(self, inputs, output, *args, **kwargs):
            lookup_outputs.append(output)

        def functional(self, **kwargs):
            return self

        def __call__(self, source, count):
            return torch.zeros((1024, 6144 // 4 if compact_lookup else 6144), dtype=torch.bfloat16)

    gather_calls = []

    class FakeGatherShards:
        def __init__(self, source, output, **kwargs):
            self.source_shape = tuple(source.shape)
            self.output_shape = tuple(output.shape)
            gather_calls.append((self.source_shape, self.output_shape))

        def functional(self, **kwargs):
            return self

    class FakeChunkedAllReduce:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    projection_shapes = []

    class FakeQuantizedProjection:
        def __init__(self, source, weight, output, **kwargs):
            projection_shapes.append((kwargs["name"], tuple(source.shape), tuple(output.shape)))

        def functional(self, **kwargs):
            return self

        def __call__(self, x):
            row_tag = x[:, :1].float()
            return row_tag.expand(x.shape[0], 25600).to(torch.bfloat16).contiguous()

    mix_caps = []

    def fake_mix_plan(caps, *, invocation):
        mix_caps.append(caps.max_tokens)
        return SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs))

    def fake_run_engram_mix(source_2d, projected, norm_weight, *, eps, plan, out, token_mask):
        delta = torch.where(token_mask[:, None], projected[:, : source_2d.shape[1]], torch.zeros_like(source_2d))
        out.copy_(source_2d + delta)

    monkeypatch.setattr(ds_engram, "PreparedEngramLookup", FakeLookup)
    monkeypatch.setattr(ds_engram, "PreparedGatherShards", FakeGatherShards)
    monkeypatch.setattr(ds_engram, "PreparedChunkedAllReduce", FakeChunkedAllReduce)
    monkeypatch.setattr(ds_engram, "QuantizedProjection", FakeQuantizedProjection)
    monkeypatch.setattr(ds_engram.hyperconnection, "plan", fake_mix_plan)
    monkeypatch.setattr(ds_engram.hyperconnection, "run_engram_mix", fake_run_engram_mix)
    monkeypatch.setattr(ds_engram, "declare", lambda session, reqs: None)

    tokens, world = 1024, 4
    shard_rows = tokens // world
    local_cols = 6144 // world
    staged_heads = 24 // world if compact_lookup else 24
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    weights_full = {
        "projection_full": "proj_full_w",
        "projection": "proj_sharded_w",
        "weight": torch.ones(5120, dtype=torch.bfloat16),
    }
    roce_rt = _FakeRoceRuntime(world_size=world, pipe_bytes=pipe_bytes)

    meta = Metadata.allocate(tokens, 1, 10, "cpu")
    meta.positions.copy_(torch.tensor([idx if idx < 700 else -1 for idx in range(tokens)], dtype=torch.int64))
    meta.token_ids.copy_(
        torch.tensor([130000 if idx in (5, 140, 520, 680) else (idx % 1000) for idx in range(tokens)], dtype=torch.int64)
    )
    full_source = (
        (torch.arange(tokens, dtype=torch.float32)[:, None, None] * 2.0)
        .expand(tokens, 4, 5120)
        .to(torch.bfloat16)
        .contiguous()
    )
    # Reference full-row mix: row_tag = row index, masked by (positions >= 0) & (token_ids < 129280).
    mask = (meta.positions >= 0) & (meta.token_ids < 129280)
    expected_delta = torch.arange(tokens, dtype=torch.float32)[:, None, None].expand(tokens, 4, 5120).to(torch.bfloat16)
    expected_mixed = full_source + torch.where(mask[:, None, None], expected_delta, torch.zeros_like(expected_delta))

    # Even with compact_lookup=True, RoCE gather requires scratch.gathered (needs_gathered=True).
    if compact_lookup:
        bad_tables = SimpleNamespace(
            columns=torch.arange(0, local_cols, dtype=torch.int64),
            shard=TensorParallelShard(0, world),
            inputs={1: SimpleNamespace(hashes=torch.zeros((tokens, staged_heads), dtype=torch.int64))},
            token_map=(0, 1),
            geometry=object(),
            readiness_runtime=None,
        )
        no_gather_scratch = ds_engram.EngramScratch.allocate(tokens, "cpu", world=world, needs_gathered=False)
        src = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
        out = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="Engram scratch must match the contiguous lookup and projection geometry"):
            ds_engram.PreparedEngram(
                1, weights_full, bad_tables, src, out, meta, pool,
                scratch=no_gather_scratch, session=None, name="roce_l1_bad_scratch", workspace=None,
                runtime=roce_rt, row_shard=(0, shard_rows),
            )

    reassembled = []
    for rank in range(world):
        lookup_outputs.clear()
        gather_calls.clear()
        projection_shapes.clear()
        mix_caps.clear()
        tables = SimpleNamespace(
            columns=torch.arange(0, local_cols, dtype=torch.int64),
            shard=TensorParallelShard(rank, world),
            inputs={1: SimpleNamespace(hashes=torch.zeros((tokens, staged_heads), dtype=torch.int64))},
            token_map=(0, 1),
            geometry=object(),
            readiness_runtime=None,
        )
        scratch = ds_engram.EngramScratch.allocate(tokens, "cpu", world=world)
        src = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
        out = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
        sharded_engram = ds_engram.PreparedEngram(
            1, weights_full, tables, src, out, meta, pool,
            scratch=scratch, session=None, name=f"roce_l1_r{rank}", workspace=None,
            runtime=roce_rt, row_shard=(rank, shard_rows),
        )
        assert sharded_engram.compact_lookup is compact_lookup
        assert lookup_outputs[-1] is (scratch.local if compact_lookup else scratch.gathered)
        assert sharded_engram.use_all_gather is True
        assert sharded_engram.row_shard is True
        expected_chunks = 1 if pipe_bytes >= tokens * world * local_cols * 2 else 2
        assert len(sharded_engram.gather_parts) == expected_chunks
        assert len(gather_calls) == expected_chunks
        assert projection_shapes[-1][1] == (shard_rows, 6144)
        assert mix_caps[-1] == shard_rows
        s0 = rank * shard_rows
        assert sharded_engram.row_shard_indices.tolist() == list(range(s0, s0 + shard_rows))

        # Construct 2D gathered chunks [world * step, local_cols] matching PreparedGatherShards output.
        chunks = []
        for begin, end in sharded_engram.gather_bounds:
            row_vals = (
                torch.arange(begin, end, dtype=torch.float32)[None, :, None]
                .expand(world, end - begin, local_cols)
                .to(torch.bfloat16)
                .contiguous()
                .view(world * (end - begin), local_cols)
            )
            chunks.append(row_vals)
        local_proj = sharded_engram.project_gathered(chunks)
        assert local_proj.shape == (shard_rows, 25600)
        local_mixed = sharded_engram.mix(full_source[s0 : s0 + shard_rows], local_proj, meta)
        reassembled.append(local_mixed)

    assert torch.equal(torch.cat(reassembled, dim=0), expected_mixed)


def test_engram_full_projection_partial_covers_packed_prefill_rows():
    scratch = decoder.Scratch.allocate(
        4096, 8, 4, "meta", engram_chunk_rows=0,
        engram_full_projection=True, engram_non_gather_rows=1024,
    )
    packed = scratch.rows(1024, 8)
    assert packed.engram.partial.shape == (1024, 25600)
    assert packed.engram.projected.shape == (1024, 25600)
    small = scratch.rows(256, 1)
    assert small.engram.partial.shape == (256, 25600)


@pytest.mark.parametrize("compact_lookup", [False, True])
def test_prepared_engram_packed_prefill_full_projection_uses_non_gather_partial(monkeypatch, compact_lookup):
    class FakeLookup:
        def __init__(self, inputs, output, *args, **kwargs):
            self.output = output

        def functional(self, **kwargs):
            return self

        def __call__(self, source, count):
            return torch.zeros((1024, 6144 // 4 if compact_lookup else 6144), dtype=torch.bfloat16)

    class FakeChunkedAllReduce:
        def __init__(self, source, output, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    projection_shapes = []

    class FakeQuantizedProjection:
        def __init__(self, source, weight, output, **kwargs):
            projection_shapes.append((kwargs["name"], tuple(source.shape), tuple(output.shape)))

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(ds_engram, "PreparedEngramLookup", FakeLookup)
    monkeypatch.setattr(ds_engram, "PreparedChunkedAllReduce", FakeChunkedAllReduce)
    monkeypatch.setattr(ds_engram, "QuantizedProjection", FakeQuantizedProjection)
    monkeypatch.setattr(
        ds_engram.hyperconnection, "plan",
        lambda caps, *, invocation: SimpleNamespace(request=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    monkeypatch.setattr(ds_engram, "declare", lambda session, reqs: None)

    tokens, world = 1024, 4
    local_cols = 6144 // world
    staged_heads = 24 // world if compact_lookup else 24
    tables = SimpleNamespace(
        columns=torch.arange(0, local_cols, dtype=torch.int64),
        shard=TensorParallelShard(0, world),
        inputs={1: SimpleNamespace(hashes=torch.zeros((tokens, staged_heads), dtype=torch.int64))},
        token_map=(0, 1),
        geometry=object(),
        readiness_runtime=None,
        no_readiness_barrier=True,
    )
    meta = Metadata.allocate(tokens, 1, 10, "cpu")
    meta.positions.fill_(0)
    meta.token_ids.zero_()
    pool = SimpleNamespace(config=SimpleNamespace(text={"rms_norm_eps": 1e-6}))
    weights_full = {
        "projection_full": "proj_full_w",
        "projection": "proj_sharded_w",
        "weight": torch.ones(5120, dtype=torch.bfloat16),
    }
    source = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
    output = torch.zeros_like(source)
    runtime = _FakeRoceRuntime(world_size=world)
    scratch = ds_engram.EngramScratch.allocate(
        tokens, "cpu", world=world, full_projection=True, non_gather_rows=tokens,
    )
    bad_scratch = replace(scratch, partial=scratch.partial[:512])
    with pytest.raises(ValueError, match="Engram scratch must match the contiguous lookup and projection geometry"):
        ds_engram.PreparedEngram(
            1, weights_full, tables, source, output, meta, pool,
            scratch=bad_scratch, session=None, name="packed", workspace=None,
            runtime=runtime, row_shard=None,
        )
    engram = ds_engram.PreparedEngram(
        1, weights_full, tables, source, output, meta, pool,
        scratch=scratch, session=None, name="packed", workspace=None,
        runtime=runtime, row_shard=None,
    )
    assert engram.use_all_gather is False
    assert engram.use_projection_gather is False
    assert engram.row_shard is None
    assert projection_shapes[-1] == ("packed.projection", (tokens, local_cols), (tokens, 25600))


def test_prepared_decoder_boundary_roce_encoder_only_and_terminal():
    tokens, world = 512, 4
    s = tokens // world

    class StrictRoceGather:
        def __init__(self, fn):
            self.fn = fn
            self.calls = 0

        def __call__(self, source, *, dependencies=()):
            assert not dependencies, "RoCE boundary gathers must not pass dependencies"
            self.calls += 1
            return self.fn(source)

    # 1. Encoder-only boundary: calls global_kv directly on s rows with zero norm_gather.
    enc_boundary = decoder.PreparedDecoderBoundary.__new__(decoder.PreparedDecoderBoundary)
    enc_boundary.packing = None
    enc_boundary.row_shard_dma = False
    enc_boundary.row_shard_roce = True
    enc_boundary.shard_tokens = s
    enc_boundary.indexer = "idx0"
    seen_kv = []
    enc_boundary.mhc = lambda src, *, pre_mix, pre_out: (
        src,
        torch.ones((s, 4), dtype=torch.float32),
        torch.ones((s, 4, 4), dtype=torch.float32),
        src[:, 0, :],
    )

    class FakeGlobalKV:
        ratio = 1

        def __call__(self, norm, idx, md, geom, angles=None):
            seen_kv.append((tuple(norm.shape), idx))

    enc_boundary.global_kv = FakeGlobalKV()
    indices = SimpleNamespace(compressed=lambda r: "geom", angles={(True, 1): "ang"})
    md = Metadata.allocate(tokens, 1, 8, "cpu")
    md.lengths.fill_(tokens)
    md.positions.copy_(torch.arange(tokens, dtype=torch.int64))
    res_in = torch.ones((s, 4, 5120), dtype=torch.bfloat16)
    pm_in = torch.ones((s, 4), dtype=torch.float32)
    assert enc_boundary((res_in,), pm_in, md, indices) == (None, None, None)
    assert seen_kv == [((s, 5120), "idx0")]

    # 2. Terminal prefill boundary: gathers norm, residual, state with zero dependencies and packs suffix.
    term_boundary = decoder.PreparedDecoderBoundary.__new__(decoder.PreparedDecoderBoundary)
    term_boundary.packing = decoder.PreparedDecoderSuffix(md)
    term_boundary.row_shard_dma = False
    term_boundary.row_shard_roce = True
    term_boundary.shard_tokens = s
    term_boundary.indexer = "idx0"
    def fake_term_mhc(src, *, pre_mix, pre_out):
        pre_out.fill_(0.5)
        return (
            src,
            torch.full((s, 4), 1.5, dtype=torch.float32),
            torch.full((s, 4, 4), 2.5, dtype=torch.float32),
            src[:, 0, :],
        )

    term_boundary.mhc = fake_term_mhc
    term_boundary.norm_gather = StrictRoceGather(lambda sh: sh.repeat(world, 1))
    term_boundary.res_gather = StrictRoceGather(lambda sh: sh.repeat(world, 1, 1))
    term_boundary.state_gather = StrictRoceGather(lambda sh: sh.repeat(world, 1))
    seen_kv.clear()
    term_boundary.global_kv = FakeGlobalKV()
    suffix, state, attn_mix = term_boundary((res_in,), pm_in, md, indices)
    assert suffix is not None
    assert seen_kv == [((tokens, 5120), "idx0")]
    assert term_boundary.norm_gather.calls == 1
    assert term_boundary.res_gather.calls == 1
    assert term_boundary.state_gather.calls == 1
    r_out, p_out, c_out, n_out = state
    assert r_out.shape == (128, 4, 5120)
    assert p_out.shape == (128, 4) and torch.all(p_out == 1.5)
    assert c_out.shape == (128, 4, 4) and torch.all(c_out == 2.5)
    assert n_out.shape == (128, 5120)
    assert attn_mix.shape == (128, 4) and torch.all(attn_mix == 0.5)


def test_row_shard_roce_overlap_ordering_for_attention_compressor_and_ffn_engram(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41.attention import PreparedAttention, PreparedCompressor

    # 1. PreparedAttention._run overlaps cr_window_gather with _project_q_b_with_rope before window_writer.
    attn_events = []
    attn = object.__new__(PreparedAttention)
    attn.mode = "prefill"
    attn.owns_window_metadata = False
    attn.ratio = 0
    attn.dfly_indexed = False
    attn.window_page_size = 132
    attn.window = torch.zeros((1, 128 * 528), dtype=torch.uint8)
    attn.shard_rows = None
    attn.use_compressed_rope = False
    attn.fused_qkv_norm_rope = False
    attn.norm_quant = None
    attn.concurrent_query = None
    attn.projections = {"qkv_a": lambda src: torch.ones((src.shape[0], 1280 + 512), dtype=torch.bfloat16)}
    attn.query_norm = lambda x: x
    attn.window_norm = lambda x: x
    attn.angles = SimpleNamespace(apply=lambda wv, ang: attn_events.append("angles"))
    attn._project_q_b_with_rope = lambda ql, ang, encoded_bases=None: attn_events.append("q_b") or ql

    class FakeWinGather:
        def start(self, wv, *, anchors=()):
            attn_events.append("win_start")
            return ("pending_win", wv)

        def finish(self, pending, dep):
            attn_events.append("win_finish")
            return pending[1].repeat(2, 1)

    attn.cr_window_gather = FakeWinGather()
    attn.window_gather = None
    attn.window_writer = lambda wv, slots, **kw: attn_events.append("win_write")
    attn.attention = lambda q, wi, wl, **kw: attn_events.append("mla") or q
    attn.output_projection = lambda a, **kw: a
    attn.token_offsets = torch.zeros(2, dtype=torch.int64)
    attn.commit = lambda *args: None

    md = Metadata.allocate(4, 1, 2, "cpu")
    indices = SimpleNamespace(
        window_indices=torch.zeros((2, 4), dtype=torch.int32),
        window_lengths=torch.zeros(2, dtype=torch.int32),
        window_slots=torch.zeros(4, dtype=torch.int64),
        angles={(False, 0): torch.zeros((2, 64), dtype=torch.float32)},
    )
    attn(torch.ones((2, 5120), dtype=torch.bfloat16), md, (None, None, None),
         indices=indices, window_cache=torch.zeros((1, attn.window_page_size * 528), dtype=torch.uint8))
    assert attn_events == ["angles", "win_start", "q_b", "win_finish", "win_write", "mla"]

    # 2. PreparedCompressor.__call__ overlaps cr_gates_gather with project_values strictly before values_gather.
    comp_events = []
    comp = object.__new__(PreparedCompressor)
    comp.ratio = 2
    comp.total = 4
    comp.values_gather = lambda v: comp_events.append("values_gather") or v.repeat(2, 1)
    comp.state_ids = torch.arange(1, dtype=torch.int64)
    comp.pool = SimpleNamespace(region=lambda name: torch.zeros((1, 512), dtype=torch.float32 if "position" not in name else torch.int64))
    comp.layer = 2
    comp.weight = torch.ones(512, dtype=torch.bfloat16)
    comp.deferred = True
    comp.plan = SimpleNamespace(handle=0)
    comp.project_gates = lambda src: comp_events.append("proj_gates") or torch.ones((2, 512), dtype=torch.float32)
    comp.project_values = lambda src: comp_events.append("proj_values") or torch.ones((2, 512), dtype=torch.float32)

    class FakeGatesGather:
        def start(self, g, *, anchors=()):
            comp_events.append("gates_start")
            return ("pending_gates", g)

        def finish(self, pending, dep):
            comp_events.append("gates_finish")
            return pending[1].repeat(2, 1)

    comp.cr_gates_gather = FakeGatesGather()
    comp.gates_gather = object()
    import b12x.attention.mla_compress as mla_compress

    monkeypatch.setattr(mla_compress, "run_ratio2", lambda *args: comp_events.append("compress_ratio2"))
    comp(torch.ones((2, 5120), dtype=torch.bfloat16), md, torch.arange(4, dtype=torch.int64))
    assert comp_events == ["proj_gates", "gates_start", "proj_values", "gates_finish", "values_gather", "compress_ratio2"]

    # 3. PreparedLayer._run_row_shard_roce overlaps cr_ffn_vals and ffn_engram_overlaps,
    #    calling lookup_local before start, joining before mlp_reduce, and passing dependencies to mlp_reduce.
    roce_events = []
    layer = decoder.PreparedLayer.__new__(decoder.PreparedLayer)
    layer.row_shard_dma = False
    layer.row_shard_roce = True
    layer.row_shard_attn = True
    layer.shard_tokens = 128
    layer.shard_rows = torch.arange(128, dtype=torch.int64)
    layer.shard_offset = torch.tensor([0], dtype=torch.int32)
    layer.engram = None
    layer.has_image_mask = False
    layer.ffn_quantizer_plan = None
    layer.ffn_local_shapes = None
    layer.ffn_meta_scale_cols = 0
    layer.ffn_packed_gather = False
    layer.attention_hc = lambda src, *, pre_mix, pre_out: (src, torch.zeros(128, 4), torch.zeros(128, 4, 4), src[:, 0, :])
    layer.attention = lambda norm_sh, md, sel, **kw: (norm_sh, None, sel)
    layer.ffn_hc = lambda att, res, post, comb, *, pre_mix, pre_out: (res, post, comb, att)
    layer.router_projection = lambda norm: roce_events.append("router_proj") or torch.zeros((128, 16))
    layer.router = lambda logits, **kw: roce_events.append("router") or SimpleNamespace(
        ids=torch.zeros((128, 2), dtype=torch.int32), weights=torch.ones((128, 2), dtype=torch.float32))

    class FakeCrFfnVals:
        def start(self, vals, clone=True, anchors=()):
            roce_events.append("ffn_vals_start")
            return SimpleNamespace(output=vals)

        def finish(self, pending, dep):
            roce_events.append("ffn_vals_finish")
            return pending.output.repeat(4, 1)

    layer.cr_ffn_vals = FakeCrFfnVals()
    layer.ffn_vals_gather = None
    layer.ffn_meta_gather = lambda meta_sh: roce_events.append("ffn_meta_gather") or meta_sh.repeat(4, 1)
    layer._run_ffn_gathered = lambda vals, meta: roce_events.append("ffn_compute") or (vals, None)

    def fake_mlp_reduce(partial, *, dependencies=()):
        assert len(dependencies) == 1
        roce_events.append("mlp_reduce_dep")
        return partial[:128]

    layer.mlp_reduce = fake_mlp_reduce
    layer.post = lambda mlp_sh, res, post, comb: res

    eng_state = {"partial": None, "chunks": []}

    class FakeEngram:
        def lookup_local(self, src, md):
            roce_events.append("engram_lookup")
            return torch.ones((512, 16), dtype=torch.bfloat16)

        def slice_exchange_chunk(self, partial, b, e):
            return partial[b:e]

    class FakeCrEngram:
        def __init__(self, tag):
            self.tag = tag

        def start(self, src, dependencies=(), anchors=()):
            roce_events.append(f"eng_start_{self.tag}")
            return SimpleNamespace(output=src.repeat(4, 1))

        def finish(self, pending, dep):
            roce_events.append(f"eng_finish_{self.tag}")
            return pending.output

    prep_eng = FakeEngram()
    overlaps = (
        (prep_eng, FakeCrEngram(0), (0, 256), eng_state, True),
        (None, FakeCrEngram(1), (256, 512), eng_state, True),
    )
    inc = torch.ones((128, 4, 8), dtype=torch.bfloat16)
    pm = torch.zeros((128, 4), dtype=torch.float32)
    roce_md = Metadata.allocate(512, 1, 2, "cpu")
    roce_md.live_counts[0] = 512
    layer._run_row_shard_roce((inc,), pm, roce_md, "idx", (None, None, None), ffn_engram_overlaps=overlaps)
    assert roce_events == [
        "ffn_vals_start", "router_proj", "router", "ffn_vals_finish", "ffn_meta_gather",
        "engram_lookup", "eng_start_0", "eng_start_1",
        "ffn_compute", "eng_finish_0", "eng_finish_1", "mlp_reduce_dep",
    ]
    assert len(eng_state["chunks"]) == 2


def test_prefill_dma_tokens_tight_row_shard_and_fallbacks():
    from ignition.components.capacity import prefill_capacities

    def make_cfg(
        *,
        chunk: int = 16384,
        world: int = 4,
        row_shard: bool = True,
        overlap: bool = True,
        prompt_logprobs: bool = False,
    ):
        return SimpleNamespace(
            prefill_chunk_size=chunk,
            prefill_capacities=prefill_capacities(chunk),
            devices=tuple(range(world)),
            row_shard_prefill=row_shard,
            stream_overlap=overlap,
            prompt_logprobs=prompt_logprobs,
        )

    # Row-sharded 16K and 8K size DMA to half-chunk instead of 1.2x full chunk.
    assert _prefill_dma_tokens(make_cfg(chunk=16384)) == 8192
    assert _prefill_dma_tokens(make_cfg(chunk=8192)) == 4096
    # 1024-token chunk still keeps >= 640 so non-row-sharded prefill512 Engram fits.
    assert _prefill_dma_tokens(make_cfg(chunk=1024)) == 640
    # Non-(2*world*128)-aligned capacity falls back to 1.2x full size for that capacity.
    assert _prefill_dma_tokens(make_cfg(chunk=1536)) == 1856
    # Non-row-sharded, no-overlap, and prompt-logprobs configs retain full 1.2x sizing.
    assert _prefill_dma_tokens(make_cfg(chunk=16384, row_shard=False)) == 19712
    assert _prefill_dma_tokens(make_cfg(chunk=16384, overlap=False)) == 19712
    assert _prefill_dma_tokens(make_cfg(chunk=16384, prompt_logprobs=True)) == 19712
    assert _prefill_dma_tokens(make_cfg(chunk=8192, row_shard=False)) == 9856


def test_tp3_non_dma_aligned_prefill_capacities_route_to_pcie_collective(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import recipe as ds_recipe
    from ignition.components.capacity import prefill_capacities

    monkeypatch.setattr(ds_recipe.DeepSeek41Parameters, "_pcie_dcp_supports_tp3", staticmethod(lambda: True))

    # At TP=3 (5120 % 3 != 0), DmaAllReduce requires rows % 3 == 0 (and half-chunk
    # rows % 3 == 0 when stream_overlap pipelines >= 1024), so 512/1024 fall back to
    # the PCIe all-reduce channel while 1536/3072/4608/6144 stay on DmaAllReduce.
    for cap in (256, 512, 1024):
        assert _prefill_uses_dma(cap, 3, stream_overlap=True) is False
    for cap in (1536, 3072, 4608, 6144):
        assert _prefill_uses_dma(cap, 3, stream_overlap=True) is True
    # TP=2 and TP=4 satisfy 5120 % (world * 8) == 0 for every >= 512 capacity.
    for world in (2, 4):
        for cap in (512, 1024, 1536, 2048, 3072, 4096, 6144):
            assert _prefill_uses_dma(cap, world, stream_overlap=True) is True

    base = PreparationConfig()
    cfg_6144 = PreparationConfig(
        devices=(0, 1, 2),
        parameters=replace(base.parameters, prefill_chunk=6144, row_shard_prefill=True),
    )
    assert cfg_6144.pcie_all_reduce_tokens >= 1024
    assert _prefill_dma_tokens(cfg_6144) == 3072

    cfg_5120 = PreparationConfig(
        devices=(0, 1, 2),
        parameters=replace(base.parameters, prefill_chunk=5120, row_shard_prefill=True),
    )
    assert cfg_5120.pcie_all_reduce_tokens >= 5120
    assert _prefill_dma_tokens(cfg_5120) == 1536
    assert prefill_capacities(6144) == (256, 512, 1024, 1536, 3072, 4608, 6144)


def test_engram_all_to_all_chunk_math_at_tight_dma_tokens():
    """Verify layer-0->1 Engram defer stays active at half-chunk DMA sizing (8K & 16K)."""
    world = 4
    local_eng_cols = 6144 // world
    for encoder_tokens, dma_tokens in ((8192, 4096), (16384, 8192)):
        max_bytes = dma_tokens * 5120 * 2
        shard_capacity = max_bytes // world
        max_eng_rows = shard_capacity // (local_eng_cols * 2)
        max_a2a_rows = min(max_eng_rows, max_bytes // (world * local_eng_cols * 2))
        total_a2a_rows = encoder_tokens // world
        needed_a2a = max(2, (total_a2a_rows + max_a2a_rows - 1) // max_a2a_rows)
        # With AllToAll sizing, layer 0->1 fits in 2 chunks (<= 2 * target_count).
        assert needed_a2a == 2
        # Old full-AllGather sizing would have falsely rejected defer (needed > 2).
        needed_ag = max(2, (encoder_tokens + max_eng_rows - 1) // max_eng_rows)
        assert needed_ag > 2


def test_prepared_decoder_hoists_roce_shard_attention_inputs_and_image_mask(monkeypatch):
    from hyperflare_recipes.components import collectives as recipe_collectives
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention, decoder as ds_decoder

    tokens, world = 512, 4
    shard_tokens = tokens // world
    monkeypatch.setattr(recipe_collectives, "_roce", lambda rt: isinstance(rt, _FakeRoceRuntime))
    monkeypatch.setattr(
        recipe_collectives,
        "row_shard_surfaces",
        lambda rt: isinstance(rt, _FakeRoceRuntime)
        and hasattr(rt, "should_reduce_scatter")
        and hasattr(rt, "should_gather_shards"),
    )
    monkeypatch.setattr(ds_decoder, "row_shard_surfaces", recipe_collectives.row_shard_surfaces)

    recorded_calls = []

    class FakeIndices:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self):
            return self

        def __call__(self, metadata, **kwargs):
            r1 = ds_attention.CompressionGeometry(
                slots=torch.arange(tokens, dtype=torch.int64),
                lengths=torch.arange(1, tokens + 1, dtype=torch.int32),
                index_lengths=torch.arange(1, tokens + 1, dtype=torch.int32).clamp(max=512),
                active_width=torch.tensor([tokens], dtype=torch.int32),
                position=torch.arange(tokens, dtype=torch.int64),
            )
            r2 = ds_attention.CompressionGeometry(
                slots=torch.arange(tokens, dtype=torch.int64) // 2,
                lengths=(torch.arange(1, tokens + 1, dtype=torch.int32) // 2),
                index_lengths=(torch.arange(1, tokens + 1, dtype=torch.int32) // 2).clamp(max=512),
                active_width=torch.tensor([tokens // 2], dtype=torch.int32),
                position=torch.arange(tokens, dtype=torch.int64),
            )
            return ds_attention.AttentionGeometry(
                window_slots=torch.arange(tokens, dtype=torch.int64),
                window_indices=torch.arange(tokens * 4, dtype=torch.int32).view(tokens, 4),
                window_lengths=torch.arange(tokens, dtype=torch.int32),
                window_page_size=128 + tokens,
                position=torch.arange(tokens, dtype=torch.int64),
                ratios={1: r1, 2: r2},
                angles={
                    (False, 0): torch.arange(tokens * 64, dtype=torch.float32).view(tokens, 64),
                    (True, 0): (torch.arange(tokens * 64, dtype=torch.float32).view(tokens, 64) + 1000.0),
                    (True, 2): (torch.arange(tokens * 64, dtype=torch.float32).view(tokens, 64) + 2000.0),
                },
            )

    class FakeLayer:
        def __init__(self, index, *args, **kwargs):
            self.index = index
            self.has_image_mask = True
            self.row_shard_dma = kwargs["row_shard_dma"]
            self.row_shard_roce = kwargs["row_shard_roce"]
            self.row_shard_attn = kwargs["row_shard_attn"]
            self.boundary = kwargs["boundary"]
            self.attention = SimpleNamespace(
                selectors=[object()],
                plans=lambda: (),
                use_request_page_table=(index == 2),
            )
            self.post = None if kwargs["defer_post"] else object()

        def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
            recorded_calls.append((self.index, kwargs.get("shard_inputs"), kwargs.get("image_mask")))
            return incoming, pre_mix, f"rec{self.index}", selection

    class FakeBoundary:
        def __init__(self, index, layer, source, target, packing, pool, rotary, **kwargs):
            self.packing = packing

        def __call__(self, incoming, pre_mix, metadata, indices, indexer=None):
            suffix = self.packing.begin(metadata)
            zeros_4d = torch.zeros((128, 4, 5120), dtype=torch.bfloat16)
            state = (
                zeros_4d,
                torch.zeros((128, 4), dtype=torch.float32),
                torch.zeros((128, 4, 4), dtype=torch.float32),
                torch.zeros((128, 5120), dtype=torch.bfloat16),
            )
            return suffix, state, torch.zeros((128, 4), dtype=torch.float32)

    class FakeTableRequests:
        def __init__(self, *a, **kw):
            pass

        def __call__(self, md):
            return "h"

        def commit(self, *a):
            pass

    class FakeEmbedding:
        def __init__(self, *a, **kw):
            pass

        def functional(self, **k):
            return self

        def __call__(self, **kw):
            return torch.zeros((tokens, 5120), dtype=torch.bfloat16)

    monkeypatch.setattr(ds_decoder, "PreparedTableRequests", FakeTableRequests)
    monkeypatch.setattr(ds_decoder, "PreparedEmbedding", FakeEmbedding)
    monkeypatch.setattr(ds_decoder, "Rotary", lambda *a, **kw: None)
    monkeypatch.setattr(ds_decoder, "AttentionIndices", FakeIndices)
    monkeypatch.setattr(ds_decoder, "PreparedLayer", FakeLayer)
    monkeypatch.setattr(ds_decoder, "PreparedDecoderBoundary", FakeBoundary)
    monkeypatch.setattr(ds_decoder, "register_finalizer", lambda *a, **kw: None)

    def fake_prepare_head(self, **kw):
        self.compact_head = False
        self.compact_logits = False
        self.head = lambda h, **k: torch.zeros((1, 16))

    monkeypatch.setattr(ds_decoder.PreparedDecoder, "_prepare_head", fake_prepare_head)

    @dataclass(frozen=True)
    class FakeLayerWeights:
        engram: object
        attention: dict

    layers = tuple(FakeLayerWeights(engram=None, attention={"compressor": object()} if i == 2 else {}) for i in range(22))
    weights = SimpleNamespace(
        config=SimpleNamespace(
            decoder_start=20,
            sources=(SimpleNamespace(layer=2),),
            text={"compress_ratios": [0, 0, *([2] * 18), 1, 1], "rms_norm_eps": 1e-6},
            draft=SimpleNamespace(target_layers=(21,)),
        ),
        draft=None,
        layers=layers,
        replicated_attention={i: {"q_b_full": object(), "output_full": object(), "sink_full": object()} for i in range(20)},
        shard=TensorParallelShard(2, world),
        embedding=torch.zeros((16, 5120), dtype=torch.bfloat16),
        norm=torch.ones(5120, dtype=torch.bfloat16),
        head=torch.zeros((16, 5120), dtype=torch.bfloat16),
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16),
        attention=SimpleNamespace(
            output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
            window_values=torch.zeros((tokens, 512), dtype=torch.bfloat16),
        ),
        attention_output=torch.zeros((tokens, 5120), dtype=torch.bfloat16),
        attention_hc=SimpleNamespace(normalized=torch.zeros((tokens, 5120), dtype=torch.bfloat16)),
        hidden=torch.zeros((128, 5120), dtype=torch.bfloat16),
        local_logits=torch.zeros((128, 16), dtype=torch.float32),
        logits=torch.zeros((128, 16), dtype=torch.float32),
    )
    metadata = Metadata.allocate(tokens, 1, 8, "cpu")
    metadata.lengths.fill_(tokens)
    metadata.live_counts.copy_(torch.tensor([tokens, 1], dtype=torch.int32))
    metadata.token_ids[2 * shard_tokens + 7] = 130000
    metadata.requests.copy_(torch.arange(tokens, dtype=torch.int64))
    metadata = replace(metadata, token_page_table=torch.arange(tokens * 8, dtype=torch.int32).view(tokens, 8))

    dec = ds_decoder.PreparedDecoder(
        weights, None, scratch, metadata, None, mode="prefill",
        runtime=_FakeRoceRuntime(world_size=world), vocabulary_runtime=None, coordinator=None,
        session=None, name="roce_hoist", workspace=ScratchArena("cpu", overlap=True),
        encoder_only=False, row_shard_prefill=True, row_shard_attention=True,
    )
    assert dec.row_shard_roce_attn is True

    real_index_select = torch.index_select
    index_select_calls = [0]

    def counting_index_select(*args, **kwargs):
        index_select_calls[0] += 1
        return real_index_select(*args, **kwargs)

    monkeypatch.setattr(torch, "index_select", counting_index_select)
    dec(metadata)
    monkeypatch.setattr(torch, "index_select", real_index_select)

    # 1 embedding + 2 window + 2 angles (only key[1]==0) + 2 ratio1 + 2 ratio2 + 1 page_table + 1 requests + 1 image_mask = 12 total (independent of 20 encoder layers!)
    assert index_select_calls[0] == 12
    enc_calls = [(idx, sh, im) for idx, sh, im in recorded_calls if idx < 20]
    dec_calls = [(idx, sh, im) for idx, sh, im in recorded_calls if idx >= 20]
    assert len(enc_calls) == 20 and len(dec_calls) == 2
    first_sh = enc_calls[0][1]
    first_im = enc_calls[0][2]
    assert first_sh is not None
    assert (True, 2) not in first_sh.angles
    assert set(first_sh.angles) == {(False, 0), (True, 0)}
    assert set(first_sh.index_lengths) == {1, 2}
    assert set(first_sh.compressed_lengths) == {1, 2}
    assert first_im.shape == (shard_tokens,) and bool(first_im[7]) and first_im.sum().item() == 1
    assert all(sh is first_sh and im is first_im for _, sh, im in enc_calls)
    assert all(sh is None and im.shape == (128,) for _, sh, im in dec_calls)


@pytest.mark.parametrize("ratio", [0, 1, 2])
@pytest.mark.parametrize("use_req_table", [False, True])
def test_prepared_attention_roce_consumes_hoisted_shard_inputs_with_zero_index_select(
    monkeypatch, ratio, use_req_table
):
    from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention

    if ratio == 0 and use_req_table:
        return

    tokens, world = 64, 4
    shard_tokens = tokens // world
    rank = 1
    s0 = rank * shard_tokens
    shard_rows = torch.arange(s0, s0 + shard_tokens, dtype=torch.int64)

    attn = object.__new__(ds_attention.PreparedAttention)
    attn.layer = 2
    attn.mode = "prefill"
    attn.ratio = ratio
    attn.dfly_indexed = False
    attn.use_compressed_rope = bool(ratio)
    attn.eps = 1e-6
    attn.owns_window_metadata = False
    attn.shard_rows = shard_rows
    attn.window_page_size = 128 + tokens
    attn.window = torch.zeros((2, attn.window_page_size * 528), dtype=torch.uint8)
    attn.projections = {
        "qkv_a": lambda src: torch.cat((src[:, :1280], src[:, :512]), dim=1),
    }
    attn.fused_qkv_norm_rope = False
    attn.norm_quant = None
    attn.norm_quant_fused_kv_rope = False
    attn.query_norm = lambda x: x
    attn.window_norm = lambda x: x
    attn.angles = SimpleNamespace(apply=lambda vals, ang: vals.add_(ang[:, :1].to(vals.dtype)))
    attn.concurrent_query = None
    attn._project_q_b_with_rope = lambda ql, ang, encoded_bases=None: (ql[:, :64] + ang[:, :64]).view(shard_tokens, 1, 64)
    attn.window_gather = lambda wv: wv.repeat(world, 1)
    attn.window_writer = lambda *a, **kw: None

    class FakeGlobalKV:
        def __init__(self, ratio):
            self.ratio = ratio

        def __call__(self, src, sel, m, g, angles=None):
            return "kv_rec"

    attn.global_kv = FakeGlobalKV(ratio) if ratio else None
    attn.selectors = [SimpleNamespace(cache="cache", uses_multiquery=use_req_table)] if ratio else []
    attn.use_request_page_table = use_req_table
    attn.indexer_query_rows = shard_tokens
    attn.candidate_source = 10
    attn._project_index_q_with_rope = lambda ql, ang, rows: (ql[:, :128] + ang[:, :64].repeat(1, 2)).view(rows, 1, 128)
    attn.index_weight = lambda src: torch.ones((src.shape[0], 32), dtype=torch.float32)
    attn.token_offsets = torch.arange(shard_tokens, dtype=torch.int64)
    attn.output_projection = lambda attended, *, positions, cos_sin_cache: attended.squeeze(1) + cos_sin_cache[:, :64].to(attended.dtype)
    attn.commit = lambda *a, **kw: None

    monkeypatch.setattr(ds_attention, "gather_rows", lambda *a, **kw: None)

    seen_selector = []

    class FakeSelector:
        cache = "cache"
        uses_multiquery = use_req_table

        def __call__(self, iq, iw, pt, lengths, active_width, **kw):
            seen_selector.append((pt.clone(), lengths.clone(), None if kw.get("request_ids") is None else kw["request_ids"].clone()))
            return torch.full((iq.shape[0], 512), 1, dtype=torch.int32)

    attn.selectors = [FakeSelector()] if ratio else []

    seen_attention = []

    def fake_attention(q, win_idx, win_len, *, indexed_indices, indexed_lengths, page_table, window):
        seen_attention.append((
            win_idx.clone(),
            win_len.clone(),
            None if indexed_lengths is None else indexed_lengths.clone(),
            None if page_table is None else page_table.clone(),
        ))
        return q

    attn.attention = fake_attention

    md = Metadata.allocate(tokens, 2, 8, "cpu")
    md.state_rows.copy_(torch.tensor([0, 1], dtype=torch.int64))
    md.requests.copy_(torch.arange(tokens, dtype=torch.int64) % 2)
    md.token_page_table.copy_(torch.arange(tokens * 8, dtype=torch.int32).view(tokens, 8))
    geom = ds_attention.CompressionGeometry(
        slots=torch.arange(tokens, dtype=torch.int64),
        lengths=torch.arange(1, tokens + 1, dtype=torch.int32),
        index_lengths=(torch.arange(1, tokens + 1, dtype=torch.int32) * 2),
        active_width=torch.tensor([tokens], dtype=torch.int32),
        position=torch.arange(tokens, dtype=torch.int64),
    )
    indices = ds_attention.AttentionGeometry(
        window_slots=torch.arange(tokens, dtype=torch.int64),
        window_indices=torch.arange(tokens * 4, dtype=torch.int32).view(tokens, 4),
        window_lengths=torch.arange(tokens, dtype=torch.int32),
        window_page_size=attn.window_page_size,
        position=torch.arange(tokens, dtype=torch.int64),
        ratios={ratio: geom} if ratio else {},
        angles={
            (False, 0): torch.arange(tokens * 64, dtype=torch.float32).view(tokens, 64),
            (True, 0): torch.arange(tokens * 64, dtype=torch.float32).view(tokens, 64) + 50.0,
            **({(True, ratio): torch.zeros((tokens, 64), dtype=torch.float32)} if ratio else {}),
        },
    )
    src = torch.ones((shard_tokens, 5120), dtype=torch.bfloat16)
    sel_in = (torch.full((shard_tokens, 512), -1, dtype=torch.int32), None, None)

    out_ref, _, _ = attn(src, md, sel_in, indices=indices, window_cache=torch.zeros((2, attn.window_page_size * 528), dtype=torch.uint8))
    ref_sel = list(seen_selector)
    ref_att = list(seen_attention)
    seen_selector.clear()
    seen_attention.clear()

    sh_in = ds_attention.ShardAttentionInputs(
        window_indices=indices.window_indices.index_select(0, shard_rows),
        window_lengths=indices.window_lengths.index_select(0, shard_rows),
        angles={k: v.index_select(0, shard_rows) for k, v in indices.angles.items() if k[1] == 0},
        index_lengths={ratio: geom.index_lengths.index_select(0, shard_rows)} if ratio else {},
        compressed_lengths={ratio: geom.lengths.index_select(0, shard_rows)} if ratio else {},
        page_table=md.token_page_table.index_select(0, shard_rows) if ratio else None,
        requests=md.requests.index_select(0, shard_rows) if use_req_table else None,
    )

    real_index_select = torch.index_select
    real_tensor_index_select = torch.Tensor.index_select
    count = [0]

    def count_fn(*a, **kw):
        count[0] += 1
        return real_index_select(*a, **kw)

    def count_method(self_t, *a, **kw):
        count[0] += 1
        return real_tensor_index_select(self_t, *a, **kw)

    monkeypatch.setattr(torch, "index_select", count_fn)
    monkeypatch.setattr(torch.Tensor, "index_select", count_method)
    out_hoist, _, _ = attn(
        src, md, sel_in, indices=indices,
        window_cache=torch.zeros((2, attn.window_page_size * 528), dtype=torch.uint8),
        shard_inputs=sh_in,
    )
    monkeypatch.setattr(torch, "index_select", real_index_select)
    monkeypatch.setattr(torch.Tensor, "index_select", real_tensor_index_select)

    assert count[0] == 0
    assert torch.equal(out_hoist, out_ref)
    for (p1, l1, r1), (p2, l2, r2) in zip(seen_selector, ref_sel, strict=True):
        assert torch.equal(p1, p2) and torch.equal(l1, l2)
        assert (r1 is None) == (r2 is None)
        if r1 is not None:
            assert torch.equal(r1, r2)
    for a1, a2 in zip(seen_attention, ref_att, strict=True):
        for t1, t2 in zip(a1, a2, strict=True):
            assert (t1 is None) == (t2 is None)
            if t1 is not None:
                assert torch.equal(t1, t2)


def test_roce_parameters_and_plan_accept_sm121_tp3_row_shard_and_vocab_parallel_flags(monkeypatch):
    from dataclasses import replace
    from hyperflare_recipes.recipes.deepseek41 import config as ds_config

    sm121_gpus = _sm120_gpus(3, capability=(12, 1))
    params = replace(
        ds_recipe.RECIPE.parameters,
        row_shard_prefill=True,
        row_shard_attention=True,
        vocabulary_parallel_sampling=True,
    )
    plan = Plan(
        recipe=ds_recipe.RECIPE,
        checkpoint=ds_recipe.RECIPE.checkpoints[0],
        gpus=sm121_gpus,
        parameters=params,
        cache_target=8192,
        cache_states=256,
        pages=1024,
        weights_bytes=1,
        graph_bytes=1,
    )
    assert plan.parameters.row_shard_prefill is True
    assert plan.parameters.row_shard_attention is True
    assert plan.parameters.vocabulary_parallel_sampling is True
    assert ds_config.replicated_attention_bytes(3) > 0

    captured = {}

    def fake_prepare_group(snapshot, config, prepare_rank, **kwargs):
        captured["config"] = config
        return "prepared"

    import ignition.preparation.rank_group as rank_group

    monkeypatch.setattr(rank_group, "prepare_group", fake_prepare_group)
    ranks = SimpleNamespace(hosts=("spark1", "spark2", "spark3"))
    result = ds_recipe.prepare(
        "/tmp/snapshot",
        plan,
        compile_forwards=True,
        kernel_cache=None,
        progress=None,
        ranks=ranks,
    )
    assert result == "prepared"
    assert captured["config"].row_shard_prefill is True
    assert captured["config"].row_shard_attention is True
    assert captured["config"].vocabulary_parallel_sampling is True
    assert captured["config"].hosts == ("spark1", "spark2", "spark3")

    # Single-host PCIe TP3 requires TP3 support in b12x DcpAllToAll; without it, reject explicitly.
    from b12x.comm.pcie import pcie_dcp_a2a

    monkeypatch.setattr(pcie_dcp_a2a, "SUPPORTED_WORLD_SIZES", (2, 4, 6))
    for kw in (
        {"vocabulary_parallel_sampling": True},
        {"row_shard_prefill": True},
        {"row_shard_prefill": True, "vocabulary_parallel_sampling": True},
    ):
        with pytest.raises(ValueError, match="require cross-host RoCE ranks"):
            PreparationConfig(
                devices=(0, 1, 2),
                hosts=None,
                parameters=replace(ds_recipe.RECIPE.parameters, **kw),
            )
        with pytest.raises(ValueError, match="require cross-host RoCE ranks"):
            PreparationConfig(
                devices=(0, 1, 2),
                hosts=("same-host", "same-host", "same-host"),
                parameters=replace(ds_recipe.RECIPE.parameters, **kw),
            )

    monkeypatch.setattr(pcie_dcp_a2a, "SUPPORTED_WORLD_SIZES", (2, 3, 4, 6))
    for kw in (
        {"vocabulary_parallel_sampling": True},
        {"row_shard_prefill": True},
        {"row_shard_prefill": True, "row_shard_attention": True},
    ):
        cfg = PreparationConfig(
            devices=(0, 1, 2),
            hosts=None,
            parameters=replace(ds_recipe.RECIPE.parameters, **kw),
        )
        assert len(cfg.devices) == 3


@pytest.mark.parametrize("tokens", [1536, 3072, 6144])
def test_prepared_decoder_roce_row_shard_tp3_eligibility_and_embedding_partition(monkeypatch, tokens):
    # Serial RoCE path (overlap=False, or SM121 GPU chunks <= 8192): full-chunk TP3 row-sharding.
    shard_tokens = tokens // 3
    for rank in range(3):
        dec, metadata, built_layers, built_boundaries, layer_inputs = _build_roce_decoder_for_eligibility(
            monkeypatch, tokens=tokens, rank=rank, world_size=3, encoder_only=True,
            overlap=False, row_shard_attention=True, with_replicated_attn=True,
        )
        assert dec.row_shard_dma is False
        assert dec.row_shard_roce is True
        assert dec.row_shard_roce_attn is True
        assert dec.shard_tokens == shard_tokens
        s0 = rank * shard_tokens
        assert dec.shard_rows.tolist() == list(range(s0, s0 + shard_tokens))
        assert dec.shard_offset.tolist() == [s0]
        assert len(built_layers) == 20
        assert all(
            layer.row_shard_roce and layer.row_shard_attn and not layer.row_shard_dma
            and layer.replicated_attention is not None
            for layer in built_layers
        )
        assert len(built_boundaries) == 1 and built_boundaries[0].row_shard_roce is True

        dec(metadata)
        (res_sh,), pre_mix_sh, selection = layer_inputs[0]
        assert res_sh.shape == (shard_tokens, 4, 5120)
        decoded = (res_sh[:, 0, 0].float() * 256.0 + res_sh[:, 0, 1].float()).to(torch.int64).tolist()
        assert decoded == list(range(s0, s0 + shard_tokens))
        assert torch.all(pre_mix_sh[:, 0] == 1.0) and torch.all(pre_mix_sh[:, 1:] == 0.0)
        assert selection[0].shape == (shard_tokens, 512)

    # Terminal prefill row-shards encoder layers 0..19 + boundary only, leaving decoder suffix 20..39 full-row.
    term_dec, _, term_layers, term_boundaries, _ = _build_roce_decoder_for_eligibility(
        monkeypatch, tokens=tokens, rank=2, world_size=3, encoder_only=False,
        overlap=False, row_shard_attention=True, with_replicated_attn=True,
    )
    assert term_dec.row_shard_roce is True and term_dec.row_shard_roce_attn is True
    assert term_dec.shard_tokens == shard_tokens
    assert all(
        layer.row_shard_roce and layer.row_shard_attn and layer.replicated_attention is not None
        for layer in term_layers[:20]
    )
    assert all(
        not layer.row_shard_roce and not layer.row_shard_attn and layer.replicated_attention is None
        for layer in term_layers[20:]
    )
    assert len(term_boundaries) == 1 and term_boundaries[0].row_shard_roce is True

    # Overlapped RoCE path (overlap=True on eligible chunks): _is_roce_overlap_runtime routes
    # 1536/3072/6144 to half-chunk row_shard_dma across encoder layers and boundary.
    half_tokens = tokens // 2
    half_shard_tokens = half_tokens // 3
    for rank in range(3):
        ov_dec, ov_meta, ov_layers, ov_boundaries, ov_inputs = _build_roce_decoder_for_eligibility(
            monkeypatch, tokens=tokens, rank=rank, world_size=3, encoder_only=True,
            overlap=True, row_shard_attention=True, with_replicated_attn=True,
        )
        assert ov_dec.row_shard_dma is True
        assert ov_dec.row_shard_roce is False
        assert ov_dec.row_shard_attention is True
        assert ov_dec.row_shard_roce_attn is False
        assert ov_dec.half_tokens == half_tokens
        assert ov_dec.shard_tokens == half_shard_tokens
        s0 = rank * half_shard_tokens
        assert ov_dec.shard_rows_a.tolist() == list(range(s0, s0 + half_shard_tokens))
        assert ov_dec.shard_rows_b.tolist() == list(range(half_tokens + s0, half_tokens + s0 + half_shard_tokens))
        assert ov_dec.shard_offset_a.tolist() == [s0]
        assert ov_dec.shard_offset_b.tolist() == [half_tokens + s0]
        assert len(ov_layers) == 20
        assert all(
            layer.row_shard_dma and layer.pipelined_ffn and not layer.row_shard_attn
            and not layer.row_shard_roce and layer.replicated_attention is not None
            for layer in ov_layers
        )
        assert len(ov_boundaries) == 1
        assert ov_boundaries[0].row_shard_dma is True and ov_boundaries[0].row_shard_roce is False

        ov_dec(ov_meta)
        (res_a, res_b), (pm_a, pm_b), _ = ov_inputs[0]
        assert res_a.shape == (half_shard_tokens, 4, 5120)
        assert res_b.shape == (half_shard_tokens, 4, 5120)
        dec_a = (res_a[:, 0, 0].float() * 256.0 + res_a[:, 0, 1].float()).to(torch.int64).tolist()
        dec_b = (res_b[:, 0, 0].float() * 256.0 + res_b[:, 0, 1].float()).to(torch.int64).tolist()
        assert dec_a == list(range(s0, s0 + half_shard_tokens))
        assert dec_b == list(range(half_tokens + s0, half_tokens + s0 + half_shard_tokens))
        assert torch.all(pm_a[:, 0] == 1.0) and torch.all(pm_a[:, 1:] == 0.0)
        assert torch.all(pm_b[:, 0] == 1.0) and torch.all(pm_b[:, 1:] == 0.0)

    ov_term_dec, _, ov_term_layers, ov_term_boundaries, _ = _build_roce_decoder_for_eligibility(
        monkeypatch, tokens=tokens, rank=2, world_size=3, encoder_only=False,
        overlap=True, row_shard_attention=True, with_replicated_attn=True,
    )
    assert ov_term_dec.row_shard_dma is True and ov_term_dec.row_shard_roce is False
    assert ov_term_dec.row_shard_attention is True
    assert all(
        layer.row_shard_dma and layer.pipelined_ffn and not layer.row_shard_attn
        and not layer.row_shard_roce and layer.replicated_attention is not None
        for layer in ov_term_layers[:20]
    )
    assert all(
        not layer.row_shard_dma and not layer.row_shard_roce
        and not layer.row_shard_attn and layer.replicated_attention is None
        for layer in ov_term_layers[20:]
    )
    assert len(ov_term_boundaries) == 1
    assert ov_term_boundaries[0].row_shard_dma is True and ov_term_boundaries[0].row_shard_roce is False


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_prepared_decoder_roce_row_shard_tp3_falls_back_on_indivisible_chunks(monkeypatch, tokens, overlap):
    dec, _, built_layers, built_boundaries, _ = _build_roce_decoder_for_eligibility(
        monkeypatch, tokens=tokens, rank=0, world_size=3, encoder_only=True,
        overlap=overlap, row_shard_attention=True, with_replicated_attn=True,
    )
    assert dec.row_shard_dma is False
    assert dec.row_shard_roce is False
    assert dec.row_shard_attention is False
    assert dec.row_shard_roce_attn is False
    assert dec.shard_tokens == 0
    assert dec.shard_rows is None and dec.shard_offset is None
    assert dec.shard_rows_a is None and dec.shard_rows_b is None
    assert all(not layer.row_shard_dma and not layer.row_shard_roce for layer in built_layers)
    assert all(not boundary.row_shard_dma and not boundary.row_shard_roce for boundary in built_boundaries)


def test_prepared_decoder_boundary_roce_tp3_encoder_only_and_terminal():
    tokens, world = 1536, 3
    s = tokens // world

    class StrictRoceGather:
        def __init__(self, fn):
            self.fn = fn
            self.calls = 0

        def __call__(self, source, *, dependencies=()):
            assert not dependencies, "RoCE boundary gathers must not pass dependencies"
            self.calls += 1
            return self.fn(source)

    enc_boundary = decoder.PreparedDecoderBoundary.__new__(decoder.PreparedDecoderBoundary)
    enc_boundary.packing = None
    enc_boundary.row_shard_dma = False
    enc_boundary.row_shard_roce = True
    enc_boundary.shard_tokens = s
    enc_boundary.indexer = "idx0"
    seen_kv = []
    enc_boundary.mhc = lambda src, *, pre_mix, pre_out: (
        src,
        torch.ones((s, 4), dtype=torch.float32),
        torch.ones((s, 4, 4), dtype=torch.float32),
        src[:, 0, :],
    )

    class FakeGlobalKV:
        ratio = 1

        def __call__(self, norm, idx, md, geom, angles=None):
            seen_kv.append((tuple(norm.shape), idx))

    enc_boundary.global_kv = FakeGlobalKV()
    indices = SimpleNamespace(compressed=lambda r: "geom", angles={(True, 1): "ang"})
    md = Metadata.allocate(tokens, 1, 8, "cpu")
    md.lengths.fill_(tokens)
    md.positions.copy_(torch.arange(tokens, dtype=torch.int64))
    res_in = torch.ones((s, 4, 5120), dtype=torch.bfloat16)
    pm_in = torch.ones((s, 4), dtype=torch.float32)
    assert enc_boundary((res_in,), pm_in, md, indices) == (None, None, None)
    assert seen_kv == [((s, 5120), "idx0")]

    term_boundary = decoder.PreparedDecoderBoundary.__new__(decoder.PreparedDecoderBoundary)
    term_boundary.packing = decoder.PreparedDecoderSuffix(md)
    term_boundary.row_shard_dma = False
    term_boundary.row_shard_roce = True
    term_boundary.shard_tokens = s
    term_boundary.indexer = "idx0"
    term_boundary.mhc = lambda src, *, pre_mix, pre_out: (
        pre_out.fill_(0.5),
        (
            src,
            torch.full((s, 4), 1.5, dtype=torch.float32),
            torch.full((s, 4, 4), 2.5, dtype=torch.float32),
            src[:, 0, :],
        ),
    )[1]
    term_boundary.norm_gather = StrictRoceGather(lambda sh: sh.repeat(world, 1))
    term_boundary.res_gather = StrictRoceGather(lambda sh: sh.repeat(world, 1, 1))
    term_boundary.state_gather = StrictRoceGather(lambda sh: sh.repeat(world, 1))
    seen_kv.clear()
    term_boundary.global_kv = FakeGlobalKV()
    suffix, state, attn_mix = term_boundary((res_in,), pm_in, md, indices)
    assert suffix is not None
    assert seen_kv == [((tokens, 5120), "idx0")]
    assert term_boundary.norm_gather.calls == 1
    assert term_boundary.res_gather.calls == 1
    assert term_boundary.state_gather.calls == 1
    r_out, p_out, c_out, n_out = state
    assert r_out.shape == (128, 4, 5120) and n_out.shape == (128, 5120)
    assert torch.all(p_out == 1.5) and torch.all(c_out == 2.5) and torch.all(attn_mix == 0.5)


def test_tp3_main_projection_and_vocabulary_padded_partition():
    from hyperflare_recipes.recipes.deepseek41.weights import main_projection_partition

    shards = [TensorParallelShard(rank, 3) for rank in range(3)]
    for shard in shards:
        # 5120 is not divisible by 3 * 64 = 192, so mtp.0.main_proj stays replicated cleanly.
        assert main_projection_partition(5120, shard, block_size=32) is None

    parts = [shard.padded_partition(129280, alignment=64) for shard in shards]
    widths = [end - start for start, end in parts]
    assert widths == [43136, 43136, 43136]
    assert all(w % 64 == 0 for w in widths)
    assert parts[0][0] == 0 and parts[1][0] == parts[0][1] and parts[2][0] == parts[1][1]
    assert parts[-1][1] == 129408 and parts[-1][1] - 129280 == 128

    # Confirm TP3 vocabulary-shard bounds satisfy PreparedVocabularySoftmax / Logprobs contract.
    world, local_vocab, vocab = 3, 43136, 129280
    for rank, (start, end) in enumerate(parts):
        assert start == rank * local_vocab and end == (rank + 1) * local_vocab
        assert start < vocab and world * local_vocab >= vocab
        valid_rows = min(local_vocab, vocab - start)
        assert valid_rows == (43136 if rank < 2 else 43008)
