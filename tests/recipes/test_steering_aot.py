# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse a compiled DeepSeek steering stage across layers with different strengths."""

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyperflare_recipes.components.steering import project_subspace_steering
from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar,
    steer_attention,
    steer_shared_expert,
)
from hyperflare_recipes.recipes.glm53.steering import (
    LayerSteering as GlmLayerSteering,
    steer_attention as steer_glm_attention,
)
from ignition.preparation.aot import aot_forward


class _SteeringStage:
    def __init__(self, steering):
        self.layer = SimpleNamespace(steering=steering)

    def __call__(self, x, scale):
        return (
            steer_attention(x, self.layer.steering, scale),
            steer_shared_expert(x, self.layer.steering, scale),
        )


def _write_sidecar(tmp_path, *, hidden=2, alphas=(3.26, 1.75)):
    path = tmp_path / "steering.safetensors"
    tensors = {}
    for index, alpha in enumerate(alphas):
        prefix = f"layers.{index}"
        tensors[f"{prefix}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
        direction = torch.zeros(hidden, dtype=torch.bfloat16)
        direction[0] = 1.0
        gain = torch.ones(hidden, dtype=torch.bfloat16)
        gain[0] = 2.0
        tensors[f"{prefix}.direction"] = direction
        tensors[f"{prefix}.attn_row_gain"] = gain
    save_file(tensors, path)
    return path


def test_steering_rebuild_views_are_replicated(tmp_path):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights, annotate_deepseek41_weights
    from ignition.preparation.rebuild_manifest import Replicated, declare_weights, declared_views, lookup_partition

    sidecar = SteeringSidecar.load(_write_sidecar(tmp_path), torch.device("cpu"), hidden_size=2)
    weights = ModelWeights(
        config=SimpleNamespace(text=dict(vocab_size=128, o_groups=2, moe_intermediate_size=64)),
        shard=TensorParallelShard(0, 2), embedding=torch.ones(128, 2), norm=torch.ones(2), head=torch.ones(64, 2),
        layers=(), draft=None, allocated_bytes=0, steering=sidecar,
    )
    annotate_deepseek41_weights(weights, lcm_shards=2)
    declaration = declare_weights(weights, components=("steering",))
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}
    expected = {
        f"weights.steering.layers[{i}].{field}": getattr(layer, field)
        for i, layer in sidecar.layers.items()
        for field in ("alpha_tensor", "direction", "attention_gain_delta")
    }
    assert views.keys() == expected.keys()
    for name, tensor in expected.items():
        assert views[name] is tensor
        assert lookup_partition(tensor) == Replicated()


def test_weight_reuse_distinguishes_sidecar_contents_at_same_path(tmp_path):
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters
    from ignition.parameters import ParameterContext, ParameterScope

    def target_weights(path):
        params = DeepSeek41Parameters(steering_sidecar=str(path) if path else None)
        return {k: v for k, scope, v in params.manifest_parameters(ParameterContext())
                if scope is ParameterScope.TARGET_WEIGHT}

    unsteered = target_weights(None)
    first = target_weights(_write_sidecar(tmp_path))
    second = target_weights(_write_sidecar(tmp_path, alphas=(1.75, 3.26)))
    assert first != unsteered
    assert second != first


def test_manifest_parameters_rejects_missing_directory_and_unreadable_sidecar(tmp_path, monkeypatch):
    from pathlib import Path
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters

    for bad in ("", str(tmp_path / "missing.safetensors"), str(tmp_path)):
        params = DeepSeek41Parameters(steering_sidecar=bad)
        with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
            params.manifest_parameters(ParameterContext())

    sidecar = _write_sidecar(tmp_path)
    real_open = Path.open

    def fail_open(self, *args, **kwargs):
        if self == sidecar:
            raise PermissionError("permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_open)
    params = DeepSeek41Parameters(steering_sidecar=str(sidecar))
    with pytest.raises(UsageError, match="failed to read --steering-sidecar file"):
        params.manifest_parameters(ParameterContext())


@torch.no_grad()
def test_compiled_stage_rebinds_layer_alpha(tmp_path):
    layers = SteeringSidecar.load(_write_sidecar(tmp_path), torch.device("cpu"), hidden_size=2).layers
    first, second = (_SteeringStage(layers[i]) for i in (0, 1))
    x = torch.tensor([[2.0, -1.0], [4.0, 1.0], [3.0, 2.0]])
    scale = torch.tensor([[1.0], [0.5], [0.0]])
    args = (x, scale)
    compiled = aot_forward(first, example_args=args, options={"compile_threads": 1, "max_autotune": False})

    for stage, alpha in ((first, 3.26), (second, 1.75), (first, 3.26)):
        assert compiled.guard_check(stage, args)
        attention, shared = compiled(stage, args)
        # The unit direction projects only column zero. Only attention applies gain.
        expected = x.clone()
        expected[:, 0] -= (scale[:, 0] * alpha) * x[:, 0]
        torch.testing.assert_close(shared, expected, rtol=0, atol=0)
        expected[:, 0] *= 1.0 + scale[:, 0]
        torch.testing.assert_close(attention, expected, rtol=0, atol=0)

    wrong_shape = replace(layers[1], alpha_tensor=layers[1].alpha_tensor.squeeze(0))
    assert not compiled.guard_check(_SteeringStage(wrong_shape), args)


class _CudaSteeringStage(_SteeringStage):
    def __call__(self, x, scale):
        attention, shared = super().__call__(x, scale)
        scalar = project_subspace_steering(x, self.layer.steering.direction, 1.75, scale)
        return attention, shared, scalar


class _GlmSteeringStage:
    def __init__(self, steering):
        self.steering = steering

    def __call__(self, output, token_scale):
        return steer_glm_attention(output, self.steering, token_scale)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_compiled_steering_cuda_graph_rebinds_layer_alpha(tmp_path):
    device = torch.device("cuda")
    hidden = 5120
    path = _write_sidecar(tmp_path, hidden=hidden)
    layers = SteeringSidecar.load(path, device, hidden_size=hidden).layers
    first, second = (_CudaSteeringStage(layers[i]) for i in (0, 1))
    stages = (first, second, first)
    x = torch.full((3, hidden), 2.0, device=device, dtype=torch.bfloat16)
    x[2, :2] = torch.tensor([0x8000, 0x7FC1], device=device, dtype=torch.uint16).view(torch.bfloat16)
    scale = torch.zeros((3, 1), device=device, dtype=torch.float32)
    args = (x, scale)
    compiled = aot_forward(first, example_args=args, options={"compile_threads": 1, "max_autotune": False})
    for stage in stages:
        assert compiled.guard_check(stage, args)
        compiled(stage, args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [compiled(stage, args) for stage in stages]

    # Replay the same bindings with live rows and then disable steering on every row.
    expected = x.clone()
    for scales in ((1.0, 0.5, -0.0), (0.0, 0.0, 0.0)):
        scale.copy_(torch.tensor(scales, device=device, dtype=torch.float32).unsqueeze(1))
        graph.replay()
        s = scale[:2, 0]
        for (attention, shared, scalar), alpha in zip(outputs, (3.26, 1.75, 3.26), strict=True):
            projected = 2.0 * (1.0 - s * alpha)
            expected[:2, 0] = projected
            assert torch.equal(shared.view(torch.uint16), expected.view(torch.uint16))
            expected[:2, 0] = projected * (1.0 + s)
            assert torch.equal(attention.view(torch.uint16), expected.view(torch.uint16))
            expected[:2, 0] = 2.0 * (1.0 - s * 1.75)
            assert torch.equal(scalar.view(torch.uint16), expected.view(torch.uint16))


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_compiled_glm53_oblique_steering_cuda_graph_rebinds_vector_strength(monkeypatch):
    device = torch.device("cuda")
    hidden = 4096
    generator = torch.Generator(device=device).manual_seed(941)

    def make_layer(strength):
        basis = torch.linalg.qr(
            torch.randn(hidden, 3, generator=generator, device=device, dtype=torch.float32), mode="reduced"
        ).Q.t().contiguous()
        read_basis = torch.randn(3, hidden, generator=generator, device=device, dtype=torch.float32)
        return GlmLayerSteering(torch.tensor(strength, device=device, dtype=torch.float32), basis, read_basis)

    layers = (
        make_layer((0.5, 1.0, 1.5)),
        make_layer((1.25, 0.75, 0.25)),
    )
    stages = tuple(_GlmSteeringStage(layer) for layer in layers)
    output = torch.randn(4, hidden, generator=generator, device=device, dtype=torch.bfloat16)
    output[0, :2] = torch.tensor([0x8000, 0x7FC1], device=device, dtype=torch.uint16).view(torch.bfloat16)
    original = output.clone()
    token_scale = torch.zeros(4, 1, device=device, dtype=torch.float32)
    args = (output, token_scale)

    def forbid_torch_fallback(*args, **kwargs):
        raise AssertionError("compiled GLM steering must use wrap_triton")

    monkeypatch.setattr("hyperflare_recipes.components.steering._project_subspace_steering_torch", forbid_torch_fallback)
    compiled = aot_forward(stages[0], example_args=args, options={"compile_threads": 1, "max_autotune": False})
    for stage in (*stages, stages[0]):
        assert compiled.guard_check(stage, args)
        compiled(stage, args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [compiled(stage, args) for stage in stages]

    scenarios = (
        ((0.0, 0.5, 1.0, 0.0), ((1.5, 0.5, 0.25), (0.25, 1.0, 1.5))),
        ((0.0, 1.0, 0.5, -0.0), ((0.75, 1.25, 0.5), (1.5, 0.25, 1.0))),
    )
    for scales, strengths in scenarios:
        token_scale.copy_(torch.tensor(scales, device=device, dtype=torch.float32).unsqueeze(1))
        for layer, values in zip(layers, strengths, strict=True):
            layer.strength.copy_(torch.tensor(values, device=device, dtype=torch.float32))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output.view(torch.uint16), original.view(torch.uint16))
        for actual, layer in zip(outputs, layers, strict=True):
            coefficients = original.float() @ layer.read_basis.t()
            expected = (original.float() - (coefficients * token_scale * layer.strength) @ layer.basis).to(output.dtype)
            expected = torch.where(token_scale != 0.0, expected, original)
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2, equal_nan=True)
            assert torch.equal(actual[0].view(torch.uint16), original[0].view(torch.uint16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rank", [1, 2])
def test_single_profile_explicit_mutation_and_default_copy(dtype, rank):
    basis = torch.eye(5)[:rank]
    x = torch.arange(30, dtype=dtype).view(6, 5)[::2]
    x[0, 0] = -0.0
    x[0].view(torch.int16)[2] = 0x7FC1
    original = x.clone()
    scales = torch.tensor([[-0.0], [0.5], [1.0]])
    gain = torch.tensor([0.0, 0.5, 0.0, 0.0, -0.5])
    expected = original[1:].to(torch.float32, copy=True)
    expected[:, :rank] *= 1.0 - scales[1:] * 0.75
    expected *= 1.0 + scales[1:] * gain
    if rank == 1:
        basis = basis[0]
    copied = project_subspace_steering(x, basis, 0.75, scales, gain_delta=gain)
    assert copied.data_ptr() != x.data_ptr()
    assert torch.equal(original.view(torch.int16), x.view(torch.int16))
    out = project_subspace_steering(x, basis, 0.75, scales, gain_delta=gain, inplace=True)
    assert out is x and torch.equal(out.view(torch.int16), copied.view(torch.int16))
    assert torch.equal(out[0].view(torch.int16), original[0].view(torch.int16))
    torch.testing.assert_close(out[1:], expected.to(dtype), rtol=0, atol=0)
    version = out._version
    project_subspace_steering(out, basis, 1.0, torch.zeros_like(scales), gain_delta=gain)
    assert out._version == version
    assert project_subspace_steering(out, basis, 0.0, scales, inplace=False) is out


@pytest.mark.parametrize("dtype,rank,strength,with_gain,inplace", [
    (torch.float32, 3, 0.75, True, True),
    (torch.bfloat16, 3, 0.75, False, True),
    (torch.bfloat16, 3, 0.75, True, False),
    (torch.float16, 2, 0.75, True, False),
    (torch.float32, 1, 0.0, True, False),
])
def test_fixed_shape_steering_preserves_disabled_bits(monkeypatch, dtype, rank, strength, with_gain, inplace):
    class CudaView(torch.Tensor):
        is_cuda = True

    def forbid_nonzero(*args, **kwargs):
        pytest.fail("steering must not compact rows during capture")

    basis = torch.eye(4)[:rank]
    scales = torch.tensor([[0.0], [0.5], [-0.0], [1.0]])
    gain = torch.tensor([0.25, -0.5, 0.5, 0.0]) if with_gain else None
    x = torch.arange(32, dtype=dtype).view(8, 4)[::2]
    x[0].fill_(-0.0)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    x[2].view(bits)[0] = {torch.float32: 0x7FC12345, torch.bfloat16: 0x7FC1, torch.float16: 0x7E41}[dtype]
    original = x.clone()
    expected = project_subspace_steering(x, basis, strength, scales, gain_delta=gain, inplace=False)
    x = x.as_subclass(CudaView)
    monkeypatch.setattr(torch, "nonzero", forbid_nonzero)
    result = project_subspace_steering(x, basis, strength, scales, gain_delta=gain, inplace=inplace)
    assert (result is x) == inplace
    assert torch.equal(result[1::2].view(bits), expected[1::2].view(bits))
    assert torch.equal(result[::2].view(bits), original[::2].view(bits))
    if not inplace:
        assert torch.equal(x.view(bits), original.view(bits))


@pytest.mark.parametrize("rank", [1, 2, 3, 5])
@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("strength_kind", ["float", "scalar", "vector"])
@pytest.mark.parametrize("gain", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_read_and_write_projection(rank, asymmetric, strength_kind, gain, inplace):
    gen = torch.Generator().manual_seed(375)
    basis = torch.linalg.qr(torch.randn(7, rank, generator=gen)).Q.T.contiguous()
    output = torch.randn(10, 7, generator=gen)[::2]
    output[0].fill_(-0.0)
    output[3].view(torch.int32)[0] = 0x7FC12345
    original = output.clone()
    read = torch.randn(5, 11, generator=gen) if asymmetric else original
    directions = 3 * torch.randn(rank, 11, generator=gen) if asymmetric else basis
    scale = torch.tensor([[-0.0], [0.25], [-0.5], [0.0], [1.0]])
    strength = {"float": 0.75, "scalar": torch.tensor([0.75]),
                "vector": torch.arange(1, 2 * rank + 1).float()[::2] / 4}[strength_kind]
    delta = torch.linspace(-0.2, 0.3, 7) if gain else None
    expected = original.clone()
    for i in (1, 2, 4):
        for r in range(rank):
            factor = strength[r] if strength_kind == "vector" else strength
            expected[i] -= (scale[i] * factor * torch.dot(read[i], directions[r])) * basis[r]
        if gain:
            expected[i] *= 1.0 + scale[i] * delta
    result = project_subspace_steering(
        output, basis[0] if rank == 1 else basis, strength, scale, gain_delta=delta,
        read_input=read if asymmetric else None,
        read_basis=(directions[0] if rank == 1 else directions) if asymmetric else None, inplace=inplace,
    )
    assert (result is output) == inplace
    torch.testing.assert_close(result[[1, 2, 4]], expected[[1, 2, 4]], atol=1e-5, rtol=1e-5)
    assert torch.equal(result[[0, 3]].view(torch.int32), original[[0, 3]].view(torch.int32))
    if not inplace:
        assert torch.equal(output.view(torch.int32), original.view(torch.int32))


@pytest.mark.parametrize("dtype,bits,payload", [
    (torch.float32, torch.int32, 0x7FC03456), (torch.bfloat16, torch.int16, 0x7FC1),
    (torch.float16, torch.int16, 0x7E22),
])
@pytest.mark.parametrize("inplace", [True, False])
def test_asymmetric_fixed_shape_fallback(monkeypatch, dtype, bits, payload, inplace):
    class CudaView(torch.Tensor):
        is_cuda = True

    x = torch.ones(3, 5, dtype=dtype).as_subclass(CudaView)
    x[0].fill_(-0.0)
    x[1].view(bits)[1] = payload
    original = x.clone()
    monkeypatch.setattr(torch, "nonzero", lambda *a, **kw: pytest.fail("dynamic row count"))
    result = project_subspace_steering(
        x, torch.eye(5)[:3], torch.tensor([0.25, 0.5, 1.0]), torch.tensor([[0.0], [-0.0], [0.5]]),
        read_input=torch.ones(3, 2, dtype=dtype), read_basis=torch.full((3, 2), 2.0),
        gain_delta=torch.ones(5), inplace=inplace,
    )
    assert torch.equal(result[:2].view(bits), original[:2].view(bits))
    assert torch.equal(result[2], torch.tensor([0.75, 0, -1.5, 1.5, 1.5], dtype=dtype))
    if not inplace:
        assert torch.equal(x.view(bits), original.view(bits))


def test_asymmetric_fake_and_fullgraph_preserve_dynamic_scales():
    def project(x, h, b, u, strength, scales):
        return project_subspace_steering(x, b, strength, scales, read_input=h, read_basis=u, inplace=True)

    with FakeTensorMode():
        x = torch.empty(4, 7)
        for strength in (torch.empty(1), torch.empty(3)):
            assert project(x, torch.empty(4, 5), torch.empty(3, 7), torch.empty(3, 5), strength, torch.empty(4, 1)) is x
    compiled = torch.compile(project, backend="eager", fullgraph=True)
    scales = torch.tensor([[0.0], [1.0]])
    strength = torch.tensor([0.25, 0.5, 1.0])
    for _ in range(2):
        x = torch.ones(2, 4)
        expected = x.clone()
        expected[:, :3] -= scales * strength * 6
        assert compiled(x, torch.ones(2, 6), torch.eye(4)[:3], torch.ones(3, 6), strength, scales) is x
        torch.testing.assert_close(x, expected)
        scales.copy_(1 - scales)
        strength.mul_(2)
    shared = torch.arange(18).float()
    before = shared.clone()
    with pytest.raises(ValueError, match="overlap"):
        compiled(shared[:8].view(2, 4), shared[:12].view(2, 6), torch.eye(4)[:3], torch.ones(3, 6), strength, scales)
    assert torch.equal(shared, before)


def test_inplace_steering_rejects_aliased_operands():
    basis = torch.eye(4)[:2].clone()
    scales = torch.ones(2, 1, dtype=torch.float32)
    gain = torch.zeros(4, dtype=torch.float32)
    strength = torch.ones(2, dtype=torch.float32)
    with pytest.raises(ValueError, match="overlap"):
        project_subspace_steering(basis, basis, 1.0, scales, inplace=True)
    with pytest.raises(ValueError, match="overlap"):
        project_subspace_steering(gain.view(1, 4), basis, 1.0, scales[:1], gain_delta=gain, inplace=True)
    with pytest.raises(ValueError, match="overlap"):
        project_subspace_steering(strength.view(1, 2), torch.eye(2), strength, scales[:1], inplace=True)


def test_vector_strength_applies_independent_direction_scales() -> None:
    x = torch.tensor([[2.0, 4.0, 8.0], [1.0, 3.0, 9.0]], dtype=torch.float32)
    basis = torch.eye(3, dtype=torch.float32)
    strength = torch.tensor([0.25, 0.5, 1.5], dtype=torch.float32)
    scales = torch.tensor([[0.5], [1.0]], dtype=torch.float32)
    original = x.clone()
    result = project_subspace_steering(x, basis, strength, scales)
    expected = original - ((original @ basis.T) * (scales * strength)) @ basis
    assert result is not x
    assert torch.equal(x, original)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


@pytest.mark.parametrize("gain", [None, torch.tensor([0.5, -0.25])])
def test_tensor_strength_preserves_bf16_bits(gain):
    x = torch.tensor([[0x8000, 0x7FC1], [0x7FA5, 0], [0x4000, 0xBF80]], dtype=torch.uint16).view(torch.bfloat16)
    scales = torch.tensor([[0.0], [-0.0], [0.5]])
    basis = torch.tensor([1.0, 0.0])
    scalar = project_subspace_steering(x, basis, 3.26, scales, gain_delta=gain, inplace=False)
    bound = project_subspace_steering(x, basis, torch.tensor([3.26]), scales, gain_delta=gain, inplace=False)
    assert torch.equal(bound[:2].view(torch.uint16), x[:2].view(torch.uint16))
    assert torch.equal(bound.view(torch.uint16), scalar.view(torch.uint16))
    in_place = x.clone()
    result = project_subspace_steering(in_place, basis, torch.tensor([3.26]), scales, gain_delta=gain, inplace=True)
    assert result is in_place
    assert torch.equal(result.view(torch.uint16), bound.view(torch.uint16))
    assert project_subspace_steering(x, basis, 0.0, scales, inplace=True) is x


@pytest.mark.parametrize("strength", [torch.tensor(1.0), torch.ones(2), torch.ones(1, dtype=torch.float64)])
def test_tensor_strength_requires_one_fp32_value(strength):
    with pytest.raises(ValueError, match=r"FP32\[1\]"):
        project_subspace_steering(torch.ones(1, 2), torch.ones(2), strength, torch.ones(1, 1))


def test_tensor_strength_must_share_output_device():
    with pytest.raises(ValueError, match="same device"):
        project_subspace_steering(torch.ones(1, 2), torch.ones(2), torch.ones(1, device="meta"), torch.ones(1, 1))


def _write_glp_v3_test_gguf(tmp_path, *, hidden=5120, layer_scales="1:1.0,2:1.5,3:0.75"):
    import hashlib
    import struct

    def _s(text: str) -> bytes:
        b = text.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _kv_str(k: str, v: str) -> bytes:
        return _s(k) + struct.pack("<I", 8) + _s(v)

    def _kv_u32(k: str, v: int) -> bytes:
        return _s(k) + struct.pack("<II", 4, v)

    def _kv_f32(k: str, v: float) -> bytes:
        return _s(k) + struct.pack("<If", 6, v)

    dirs = {}
    blobs = {}
    for layer_id in (1, 2, 3):
        vec = torch.zeros(hidden, dtype=torch.float32)
        vec[layer_id - 1] = 1.0
        dirs[layer_id] = vec
        blobs[layer_id] = vec.numpy().tobytes()
    h = hashlib.sha256()
    for lid in sorted(blobs):
        h.update(blobs[lid])

    kvs = [
        _kv_str("general.architecture", "controlvector"),
        _kv_u32("general.alignment", 32),
        _kv_str("controlvector.model_hint", "deepseek_v41"),
        _kv_str("glp.mode", "project"),
        _kv_u32("glp.spec_version", 3),
        _kv_str("glp.hook_point", "hc_fold_pre_engram"),
        _kv_f32("glp.alpha_default", 1.0),
        _kv_u32("glp.rank", 1),
        _kv_str("glp.layer_ids_zero_based", "1,2,3"),
        _kv_str("glp.layer_scales", layer_scales),
        _kv_str("glp.content_sha256", h.hexdigest()),
    ]
    header = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(blobs), len(kvs))
    for item in kvs:
        header += item
    data = bytearray()
    for lid in sorted(blobs):
        pad = (-len(data)) % 32
        if pad:
            data += b"\x00" * pad
        rel = len(data)
        header += _s(f"direction.{lid}") + struct.pack("<IQ", 1, hidden) + struct.pack("<IQ", 0, rel)
        data += blobs[lid]
    hpad = (-len(header)) % 32
    if hpad:
        header += b"\x00" * hpad
    path = tmp_path / "glp_v3.gguf"
    path.write_bytes(bytes(header) + bytes(data))
    return path


class _GlpSteeringStage:
    def __init__(self, steering):
        self.layer = SimpleNamespace(steering=steering)

    def __call__(self, attn_in, folded_in, scale):
        from hyperflare_recipes.recipes.deepseek41.steering import steer_hc_fold

        return (
            steer_attention(attn_in, self.layer.steering, scale),
            steer_hc_fold(folded_in, self.layer.steering, scale),
        )


def test_glp_v3_rebuild_views_are_replicated(tmp_path):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.deepseek41.weights import ModelWeights, annotate_deepseek41_weights
    from ignition.preparation.rebuild_manifest import Replicated, declare_weights, declared_views, lookup_partition

    sidecar = SteeringSidecar.load(_write_glp_v3_test_gguf(tmp_path, hidden=4), torch.device("cpu"), hidden_size=4)
    weights = ModelWeights(
        config=SimpleNamespace(text=dict(vocab_size=128, o_groups=2, moe_intermediate_size=64)),
        shard=TensorParallelShard(0, 2), embedding=torch.ones(128, 4), norm=torch.ones(4), head=torch.ones(64, 4),
        layers=(), draft=None, allocated_bytes=0, steering=sidecar,
    )
    annotate_deepseek41_weights(weights, lcm_shards=2)
    declaration = declare_weights(weights, components=("steering",))
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}
    expected = {}
    for i, layer in sidecar.layers.items():
        for field in ("alpha_tensor", "direction", "fold_alpha_tensor", "fold_direction"):
            tensor = getattr(layer, field)
            if tensor is not None:
                expected[f"weights.steering.layers[{i}].{field}"] = tensor
    assert views.keys() == expected.keys()
    for name, tensor in expected.items():
        assert views[name] is tensor
        assert lookup_partition(tensor) == Replicated()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires FLARE_RUN_CUDA_TESTS=1")
@torch.no_grad()
def test_compiled_glp_v3_cuda_graph_rebinds_attn_and_fold(tmp_path):
    device = torch.device("cuda")
    hidden = 5120
    path = _write_glp_v3_test_gguf(tmp_path, hidden=hidden)
    layers = SteeringSidecar.load(path, device, hidden_size=hidden, layer_count=40).layers
    # Layers 1 and 2 both have (has_attention=True, has_fold=True) with distinct directions and alphas.
    first, second = (_GlpSteeringStage(layers[1]), _GlpSteeringStage(layers[2]))
    stages = (first, second, first)

    attn_in = torch.full((3, hidden), 2.0, device=device, dtype=torch.bfloat16)
    attn_in[2, :2] = torch.tensor([0x8000, 0x7FC1], device=device, dtype=torch.uint16).view(torch.bfloat16)
    folded_in = torch.full((3, 4, hidden), 4.0, device=device, dtype=torch.bfloat16)
    folded_in[:, 1, :] = 6.0  # mean across copies [4, 6, 4, 4] = 4.5
    folded_in[2, 0, :2] = torch.tensor([0x8000, 0x7FC1], device=device, dtype=torch.uint16).view(torch.bfloat16)
    scale = torch.zeros((3, 1), device=device, dtype=torch.float32)
    args = (attn_in, folded_in, scale)

    compiled = aot_forward(first, example_args=args, options={"compile_threads": 1, "max_autotune": False})
    for stage in stages:
        assert compiled.guard_check(stage, args)
        compiled(stage, args)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [compiled(stage, args) for stage in stages]

    # Expected per stage:
    # layer 1: attn uses d2 (col 1, alpha 1.5), fold uses d1 (col 0, alpha 1.0)
    # layer 2: attn uses d3 (col 2, alpha 0.75), fold uses d2 (col 1, alpha 1.5)
    stage_specs = ((1, 1.5, 0, 1.0), (2, 0.75, 1, 1.5), (1, 1.5, 0, 1.0))
    for scales in ((1.0, 2.0, -0.0), (0.0, 0.0, 0.0)):
        scale.copy_(torch.tensor(scales, device=device, dtype=torch.float32).unsqueeze(1))
        graph.replay()
        s = scale[:2, 0]
        for (att_out, fold_out), (att_col, att_alpha, fold_col, fold_alpha) in zip(outputs, stage_specs, strict=True):
            exp_att = attn_in.clone()
            exp_att[:2, att_col] = (2.0 * (1.0 - s * att_alpha)).to(torch.bfloat16)
            assert torch.equal(att_out.view(torch.uint16), exp_att.view(torch.uint16))

            exp_fold = folded_in.clone()
            delta = (4.5 * s * fold_alpha).unsqueeze(1)  # mean across 4 copies is 4.5
            exp_fold[:2, :, fold_col] = (folded_in[:2, :, fold_col].float() - delta).to(torch.bfloat16)
            assert torch.equal(fold_out.view(torch.uint16), exp_fold.view(torch.uint16))
