# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and CUDA tests for Mistral 5 GLP v3 learned-read projection."""

from __future__ import annotations

import os
from pathlib import Path
import struct

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.steering import (
    GLP_HOOK_POINT,
    GLP_V3_FORMAT,
    GLPReadSidecar,
    read_glp_gguf,
)
from hyperflare_recipes.recipes.mistral5 import decoder as mistral5_decoder
from hyperflare_recipes.recipes.mistral5.bootstrap import (
    PreparationConfig,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5.config import FusedBlockSpec
from hyperflare_recipes.recipes.mistral5.decoder import (
    Mistral5Metadata,
    PreparedMistral5Decoder,
)
from hyperflare_recipes.recipes.mistral5.recipe import RECIPE, Mistral5Parameters
from hyperflare_recipes.recipes.mistral5.weights import (
    NEMOCHONK_GLP_BASE_MODEL,
    NEMOCHONK_GLP_BASE_REVISION,
    Mistral5Weights,
)
from hyperflare_recipes.recipes.mistral5.wide_residual import (
    PreparedWideWriteDualRead,
    read_rms_norm,
    readout_norm,
    write_and_dual_read_norm,
    write_stream,
)
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from ignition.preparation.scratch import ScratchArena

_CUDA_GLP_SKIP = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA GPU",
)


def _unit_vec(hidden: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    vector = torch.randn((hidden,), generator=generator, dtype=torch.float32)
    return vector / vector.norm()


def _orthonormal(rank: int, hidden: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randn((hidden, rank), generator=generator, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q.T.contiguous()


def _write_glp_gguf(
    path: Path,
    directions: dict[int, torch.Tensor],
    *,
    meta_overrides: dict[str, object] | None = None,
    extra_tensors: dict[str, tuple[int, tuple[int, ...], bytes]] | None = None,
    gguf_version: int = 3,
    alignment: int = 32,
    direction_dtype: int = 0,
) -> Path:
    """Build a GGUF v3 GLP control-vector fixture for loader and projection tests."""
    import hashlib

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

    stacks: dict[int, torch.Tensor] = {}
    hidden = None
    for layer, tensor in sorted(directions.items()):
        value = tensor.detach().cpu().to(torch.float32)
        if value.ndim == 1:
            value = value.unsqueeze(0)
        if value.ndim != 2:
            raise ValueError("test directions must be 1-D or [rank, hidden]")
        if hidden is None:
            hidden = int(value.shape[1])
        assert int(layer) >= 0
        stacks[int(layer)] = value.contiguous()
    ranks = {value.shape[0] for value in stacks.values()}
    rank = next(iter(ranks)) if len(ranks) == 1 else 0

    tensor_entries: list[tuple[str, int, tuple[int, ...], bytes]] = []
    for layer in sorted(stacks):
        for direction_idx in range(stacks[layer].shape[0]):
            name = f"direction.{layer}" if direction_idx == 0 else f"direction.{layer}.{direction_idx}"
            dims = (int(stacks[layer].shape[1]),)
            if direction_dtype == 0:
                blob = stacks[layer][direction_idx].numpy().tobytes()
            else:
                blob = b"\x00" * (dims[0] * 2)
            tensor_entries.append((name, direction_dtype, dims, blob))
    if extra_tensors:
        for name, (ggml_dtype, dims, blob) in extra_tensors.items():
            tensor_entries.append((name, ggml_dtype, dims, blob))

    def _direction_key(entry: tuple[str, int, tuple[int, ...], bytes]) -> tuple[int, int]:
        name = entry[0]
        if not name.startswith("direction."):
            return (1 << 30, 0)
        parts = name.split(".")
        return (int(parts[1]), int(parts[2]) if len(parts) > 2 else 0)

    hasher = hashlib.sha256()
    for name, _dtype, _dims, blob in sorted(
        (entry for entry in tensor_entries if entry[0].startswith("direction.")),
        key=_direction_key,
    ):
        hasher.update(blob)

    meta: dict[str, object] = {
        "general.architecture": "controlvector",
        "general.alignment": alignment,
        "glp.mode": "project",
        "glp.spec_version": 3,
        "glp.hook_point": GLP_HOOK_POINT,
        "glp.derived_at": GLP_HOOK_POINT,
        "glp.alpha_default": 1.0,
        "glp.rank": rank,
        "glp.orthonormal": True,
        "glp.base_model": NEMOCHONK_GLP_BASE_MODEL,
        "glp.base_revision": NEMOCHONK_GLP_BASE_REVISION,
        "glp.layer_ids_zero_based": ",".join(str(layer) for layer in sorted(stacks)),
        "glp.content_sha256": hasher.hexdigest(),
    }
    if rank > 1:
        meta["glp.dir_scales"] = ",".join("1" for _ in range(rank))
    if meta_overrides:
        for key, value in meta_overrides.items():
            if value is None:
                meta.pop(key, None)
            else:
                meta[key] = value

    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", gguf_version, len(tensor_entries), len(meta))
    for key, value in meta.items():
        header += _pack_kv(key, value)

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


def _valid_gguf(tmp_path: Path, hidden: int = 16, layers: tuple[int, ...] = (10, 11)) -> Path:
    directions = {layer: _orthonormal(3, hidden, seed=100 + layer) for layer in layers}
    return _write_glp_gguf(tmp_path / "glp-v3.gguf", directions)


def _parameter_context(params: Mistral5Parameters) -> ParameterContext:
    return ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        world_size=1,
        root=params,
    )


def _glp_reference(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float,
    direction: torch.Tensor,
    strength: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype).float().view(1, streams.shape[1], 1)
    mix = (streams.float() * factors).sum(dim=1)
    active = scale[:, 0] != 0.0
    result = mix.to(norm_weight.dtype)
    if active.any():
        working = mix.index_select(0, active.nonzero(as_tuple=False).flatten())
        row_scale = scale[active, :1]
        for row_idx in range(int(direction.shape[0])):
            unit = direction[row_idx].float()
            coefficient = (working * unit).sum(dim=-1, keepdim=True)
            alpha = row_scale * strength[row_idx].float()
            working = working - (alpha * coefficient) * unit
        x = working.to(norm_weight.dtype).float()
        inv = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        steered = (x * inv * norm_weight.float()).to(norm_weight.dtype)
        result[active] = steered
    return result


# ---------------------------------------------------------------------------
# 1. GLP v3 GGUF reader, fail-closed gates, and alpha scaling
# ---------------------------------------------------------------------------


def test_glp_read_gguf_and_sidecar_load_alpha_scaling(tmp_path: Path) -> None:
    hidden = 16
    layers = (10, 11, 12)
    directions = {layer: _orthonormal(3, hidden, seed=200 + layer) for layer in layers}
    path = _write_glp_gguf(
        tmp_path / "scaled.gguf",
        directions,
        meta_overrides={
            "glp.alpha_default": 1.5,
            "glp.dir_scales": "0.5,2.0,1.0",
            "glp.layer_scales": "11:0.25",
        },
    )
    raw = path.read_bytes()
    meta, tensors = read_glp_gguf(raw)
    assert meta["glp.mode"] == "project"
    assert set(tensors) == {
        "direction.10",
        "direction.10.1",
        "direction.10.2",
        "direction.11",
        "direction.11.1",
        "direction.11.2",
        "direction.12",
        "direction.12.1",
        "direction.12.2",
    }

    sidecar = GLPReadSidecar.load(
        path,
        torch.device("cpu"),
        hidden_size=hidden,
        layer_count=40,
        expected_base_model=NEMOCHONK_GLP_BASE_MODEL,
        expected_base_revision=NEMOCHONK_GLP_BASE_REVISION,
    )
    assert sidecar.format == GLP_V3_FORMAT
    assert sidecar.rank == 3
    assert sidecar.alpha_default == pytest.approx(1.5)
    assert sidecar.sha256 == __import__("hashlib").sha256(raw).digest()
    assert set(sidecar.layers) == set(layers)
    expected_strengths = {
        10: [0.75, 3.0, 1.5],
        11: [0.1875, 0.75, 0.375],
        12: [0.75, 3.0, 1.5],
    }
    for layer in layers:
        branch = sidecar.layers[layer]
        assert branch.basis.shape == (3, hidden)
        assert branch.basis.dtype == torch.float32
        assert torch.allclose(branch.basis, directions[layer], atol=1e-6)
        assert torch.equal(branch.strength, torch.tensor(expected_strengths[layer], dtype=torch.float32))
        gram = branch.basis @ branch.basis.T
        assert torch.allclose(gram, torch.eye(3), atol=1e-5)
        assert branch.direction is branch.basis
        assert branch.alpha is branch.strength


def test_glp_read_sidecar_rejects_fail_closed_gates(tmp_path: Path) -> None:
    hidden = 16
    directions = {10: _orthonormal(3, hidden, seed=301), 11: _orthonormal(3, hidden, seed=302)}
    base_directions = {layer: value for layer, value in directions.items()}
    bad_magic = tmp_path / "bad-magic.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 64)
    with pytest.raises(ValueError, match="bad magic"):
        GLPReadSidecar.load(bad_magic, torch.device("cpu"), hidden_size=hidden, layer_count=40)
    truncated = tmp_path / "truncated.gguf"
    truncated.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1))
    with pytest.raises(ValueError, match="truncated"):
        GLPReadSidecar.load(truncated, torch.device("cpu"), hidden_size=hidden, layer_count=40)

    reject_cases: list[tuple[str, dict[int, torch.Tensor], dict[str, object]]] = [
        ("gguf-v2.gguf", base_directions, {"gguf_version": 2}),
        ("missing-mode.gguf", base_directions, {"meta_overrides": {"glp.mode": None}}),
        ("add-mode.gguf", base_directions, {"meta_overrides": {"glp.mode": "add"}}),
        ("unknown-mode.gguf", base_directions, {"meta_overrides": {"glp.mode": "mix"}}),
        ("spec-v2.gguf", base_directions, {"meta_overrides": {"glp.spec_version": 2}}),
        ("spec-v4.gguf", base_directions, {"meta_overrides": {"glp.spec_version": 4}}),
        ("missing-hook.gguf", base_directions, {"meta_overrides": {"glp.hook_point": None}}),
        ("fold-hook.gguf", base_directions, {"meta_overrides": {"glp.hook_point": "hc_fold_pre_engram"}}),
        ("derived-mismatch.gguf", base_directions, {"meta_overrides": {"glp.derived_at": "hc_fold_pre_engram"}}),
        ("missing-base.gguf", base_directions, {"meta_overrides": {"glp.base_model": None}}),
        ("wrong-base.gguf", base_directions, {"meta_overrides": {"glp.base_model": "someone/else"}}),
        ("missing-rev.gguf", base_directions, {"meta_overrides": {"glp.base_revision": None}}),
        ("wrong-rev.gguf", base_directions, {"meta_overrides": {"glp.base_revision": "0" * 40}}),
        ("rank-zero.gguf", base_directions, {"meta_overrides": {"glp.rank": 0}}),
        ("rank-four.gguf", base_directions, {"meta_overrides": {"glp.rank": 4}}),
        ("rank-mismatch.gguf", base_directions, {"meta_overrides": {"glp.rank": 2}}),
        (
            "orthonormal-missing.gguf",
            base_directions,
            {"meta_overrides": {"glp.orthonormal": None}},
        ),
        ("orthonormal-false.gguf", base_directions, {"meta_overrides": {"glp.orthonormal": False}}),
        ("clamp-relu.gguf", base_directions, {"meta_overrides": {"glp.clamp": "relu"}}),
        ("clamp-unknown.gguf", base_directions, {"meta_overrides": {"glp.clamp": "sigmoid"}}),
        (
            "stream-convention.gguf",
            base_directions,
            {"meta_overrides": {"glp.stream_convention": "per_stream"}},
        ),
        ("layer-biases.gguf", base_directions, {"meta_overrides": {"glp.layer_biases": "10:0.1"}}),
        ("probe-sha.gguf", base_directions, {"meta_overrides": {"glp.probe_sha256": "0" * 64}}),
        ("clamp-tau.gguf", base_directions, {"meta_overrides": {"glp.clamp_tau": 0.1}}),
        ("layer-taus.gguf", base_directions, {"meta_overrides": {"glp.layer_taus": "10:0.1"}}),
        ("missing-sha.gguf", base_directions, {"meta_overrides": {"glp.content_sha256": None}}),
        ("bad-sha.gguf", base_directions, {"meta_overrides": {"glp.content_sha256": "0" * 64}}),
        ("zero-alpha.gguf", base_directions, {"meta_overrides": {"glp.alpha_default": 0.0}}),
        ("negative-alpha.gguf", base_directions, {"meta_overrides": {"glp.alpha_default": -1.0}}),
        ("short-dir-scales.gguf", base_directions, {"meta_overrides": {"glp.dir_scales": "1,1"}}),
        ("negative-dir-scale.gguf", base_directions, {"meta_overrides": {"glp.dir_scales": "1,-1,1"}}),
        ("nan-dir-scale.gguf", base_directions, {"meta_overrides": {"glp.dir_scales": "1,nan,1"}}),
        ("bad-layer-scale.gguf", base_directions, {"meta_overrides": {"glp.layer_scales": "99:1.0"}}),
        ("negative-layer-scale.gguf", base_directions, {"meta_overrides": {"glp.layer_scales": "10:-1.0"}}),
        (
            "bad-layer-ids.gguf",
            base_directions,
            {"meta_overrides": {"glp.layer_ids_zero_based": "10,12"}},
        ),
        ("empty-layer-ids.gguf", base_directions, {"meta_overrides": {"glp.layer_ids_zero_based": " "}}),
        ("nonunit.gguf", {10: directions[10] * 0.9, 11: directions[11]}, {}),
        ("nan-direction.gguf", {10: torch.full((3, hidden), float("nan")), 11: directions[11]}, {}),
        (
            "nonorthogonal.gguf",
            {10: torch.stack([directions[10][0], directions[10][0], directions[10][2]]), 11: directions[11]},
            {},
        ),
        ("wrong-width.gguf", base_directions, {"hidden_size": hidden + 4}),
        ("out-of-range.gguf", {40: _orthonormal(3, hidden, seed=303)}, {}),
        (
            "probe-tensor.gguf",
            base_directions,
            {
                "extra_tensors": {
                    "probe.10": (0, (hidden,), _unit_vec(hidden, 9).numpy().tobytes())
                }
            },
        ),
        (
            "dot-zero.gguf",
            base_directions,
            {
                "extra_tensors": {
                    "direction.10.0": (0, (hidden,), _unit_vec(hidden, 8).numpy().tobytes())
                }
            },
        ),
        (
            "partial-subspace.gguf",
            {10: _orthonormal(2, hidden, seed=304), 11: directions[11]},
            {
                "meta_overrides": {"glp.rank": 3},
                "extra_tensors": {
                    "direction.10.3": (0, (hidden,), _unit_vec(hidden, 7).numpy().tobytes())
                },
            },
        ),
        ("non-f32.gguf", base_directions, {"direction_dtype": 1}),
    ]
    for name, case_directions, options in reject_cases:
        writer_options = dict(options)
        hidden_size = int(writer_options.pop("hidden_size", hidden))
        case_path = _write_glp_gguf(tmp_path / name, case_directions, **writer_options)
        with pytest.raises(ValueError):
            GLPReadSidecar.load(
                case_path,
                torch.device("cpu"),
                hidden_size=hidden_size,
                layer_count=40,
                expected_base_model=NEMOCHONK_GLP_BASE_MODEL,
                expected_base_revision=NEMOCHONK_GLP_BASE_REVISION,
            )


# ---------------------------------------------------------------------------
# 2. Mistral5Parameters flag, manifest, identities, and weight declaration
# ---------------------------------------------------------------------------


def test_mistral5_glp_parameters_manifest_validation_and_mutual_exclusion(tmp_path: Path) -> None:
    hidden = 16
    gguf_path = _valid_gguf(tmp_path, hidden)
    digest = __import__("hashlib").sha256(gguf_path.read_bytes()).hexdigest()

    default_params = Mistral5Parameters()
    default_params.validate(_parameter_context(default_params))
    assert all(key != "mistral5.glp_steering_sha256" for key, _, _ in default_params.manifest_parameters(_parameter_context(default_params)))

    for bad in ("", "   ", 123):
        with pytest.raises(ValueError, match="glp_steering"):
            Mistral5Parameters(glp_steering=bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="mutually exclusive"):
        Mistral5Parameters(steering_sidecar=str(gguf_path), glp_steering=str(gguf_path))

    missing = tmp_path / "missing.gguf"
    missing_params = Mistral5Parameters(glp_steering=str(missing))
    with pytest.raises(UsageError, match="--glp-steering file does not exist"):
        missing_params.validate(_parameter_context(missing_params))

    params = Mistral5Parameters(glp_steering=str(gguf_path))
    ctx = _parameter_context(params)
    params.validate(ctx)
    manifest = params.manifest_parameters(ctx)
    assert ("mistral5.glp_steering_sha256", ParameterScope.TARGET_WEIGHT, digest) in manifest
    args = params.reproduction_args(ctx)
    assert "--glp-steering" in args and str(gguf_path) in args
    spec = Mistral5Parameters.__dataclass_fields__["glp_steering"].metadata["ignition_param_spec"]
    assert spec.flag == "--glp-steering"
    assert spec.status_label is not None
    assert spec.status_label(str(gguf_path)) == "GLP steering (glp-v3.gguf)"
    assert spec.status_label(None) is None

    gguf_path.unlink()
    with pytest.raises(UsageError, match="failed to read --glp-steering file"):
        params.manifest_parameters(ctx)

    with pytest.raises(ValueError, match="mutually exclusive"):
        Mistral5Weights.load(
            object(),  # type: ignore[arg-type]
            torch.device("cpu"),
            steering_sidecar=str(tmp_path / "a"),
            glp_steering=str(tmp_path / "b"),
        )


def test_preparation_identities_glp_hash_preserves_tuning_identity() -> None:
    params_dict: dict[str, object] = {"dim": 3072, "n_layers": 72}
    headers = ["shard0", "shard1"]
    cfg = PreparationConfig(parameters=Mistral5Parameters(vision=VisionParameters()))
    t_default, ns_default, id_default = _preparation_identities(params_dict, headers, cfg, 2)
    sha_a = "a" * 64
    sha_b = "b" * 64
    t_a, ns_a, id_a = _preparation_identities(params_dict, headers, cfg, 2, glp_steering_sha256=sha_a)
    t_b, ns_b, id_b = _preparation_identities(params_dict, headers, cfg, 2, glp_steering_sha256=sha_b)
    assert ns_default == {}
    assert ns_a == {"glp_steering_sha256": sha_a}
    assert ns_b == {"glp_steering_sha256": sha_b}
    assert t_default == t_a == t_b
    assert len({id_default, id_a, id_b}) == 3


def test_declare_weights_and_declared_views_with_glp_sidecar(tmp_path: Path) -> None:
    hidden = 16
    path = _valid_gguf(tmp_path, hidden)
    sidecar = GLPReadSidecar.load(
        path,
        torch.device("cpu"),
        hidden_size=hidden,
        layer_count=40,
        expected_base_model=NEMOCHONK_GLP_BASE_MODEL,
        expected_base_revision=NEMOCHONK_GLP_BASE_REVISION,
    )
    weights = Mistral5Weights(
        config=type("Config", (), {"dim": hidden})(),  # type: ignore[arg-type]
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((8, hidden), dtype=torch.bfloat16),
        readout_logit=torch.zeros((3,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
        lm_head=torch.zeros((8, hidden), dtype=torch.bfloat16),
        blocks=(),
        mtp=None,
        allocated_bytes=0,
        glp_steering=sidecar,
    )
    declared = declare_weights(
        {"weights": weights},
        components={
            "weights.embedding": "embedding",
            "weights.readout_logit": "readout",
            "weights.norm": "norm",
            "weights.lm_head": "lm_head",
            "weights.glp_steering": "glp_steering",
        },
        layers=("blocks",),
    )
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declared)}
    assert {name for name in views if name.startswith("weights.glp_steering.")} == {
        "weights.glp_steering.layers[10].basis",
        "weights.glp_steering.layers[10].strength",
        "weights.glp_steering.layers[11].basis",
        "weights.glp_steering.layers[11].strength",
    }
    assert torch.equal(views["weights.glp_steering.layers[10].basis"], sidecar.layers[10].basis)
    assert torch.equal(views["weights.glp_steering.layers[11].strength"], sidecar.layers[11].strength)


# ---------------------------------------------------------------------------
# 3. CPU wide-residual read projection math, zero no-op, and validation
# ---------------------------------------------------------------------------


def test_glp_cpu_read_projection_parity_and_zero_passthrough(tmp_path: Path) -> None:
    hidden = 64
    tokens = 4
    path = _write_glp_gguf(
        tmp_path / "glp-cpu.gguf",
        {0: _orthonormal(3, hidden, seed=401)},
    )
    sidecar = GLPReadSidecar.load(
        path,
        torch.device("cpu"),
        hidden_size=hidden,
        layer_count=40,
        expected_base_model=NEMOCHONK_GLP_BASE_MODEL,
        expected_base_revision=NEMOCHONK_GLP_BASE_REVISION,
    )
    layer = sidecar.layers[0]
    generator = torch.Generator().manual_seed(402)
    streams = torch.randn((tokens, 3, hidden), generator=generator, dtype=torch.bfloat16)
    update = torch.randn((tokens, hidden), generator=generator, dtype=torch.bfloat16)
    extra_update = torch.randn((tokens, hidden), generator=generator, dtype=torch.bfloat16)
    write_logit = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32)
    retention_logit = torch.tensor([0.4, 0.0, -0.3], dtype=torch.float32)
    read_logit_1 = torch.tensor([0.2, 0.5, -0.1], dtype=torch.float32)
    read_logit_2 = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32)
    norm_weight_1 = torch.ones((hidden,), dtype=torch.bfloat16)
    norm_weight_2 = torch.ones((hidden,), dtype=torch.bfloat16) * 1.25
    scale = torch.tensor([[0.0], [1.0], [0.5], [0.0]], dtype=torch.float32)

    baseline = write_and_dual_read_norm(
        streams,
        update,
        write_logit,
        retention_logit,
        read_logit_1,
        norm_weight_1,
        max_forget=0.1,
        extra_update=extra_update,
        eps_1=1e-5,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=1e-5,
    )
    zero = write_and_dual_read_norm(
        streams,
        update,
        write_logit,
        retention_logit,
        read_logit_1,
        norm_weight_1,
        max_forget=0.1,
        extra_update=extra_update,
        eps_1=1e-5,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=1e-5,
        glp_direction=layer.basis,
        glp_strength=layer.strength,
        glp_scale=torch.zeros_like(scale),
    )
    assert torch.equal(zero[0].view(torch.uint16), baseline[0].view(torch.uint16))
    assert torch.equal(zero[1][0].view(torch.uint16), baseline[1][0].view(torch.uint16))
    assert torch.equal(zero[2][0].view(torch.uint16), baseline[2][0].view(torch.uint16))

    steered = write_and_dual_read_norm(
        streams,
        update,
        write_logit,
        retention_logit,
        read_logit_1,
        norm_weight_1,
        max_forget=0.1,
        extra_update=extra_update,
        eps_1=1e-5,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=1e-5,
        glp_direction=layer.basis,
        glp_strength=layer.strength,
        glp_scale=scale,
    )
    expected_new_streams = write_stream(
        streams,
        update,
        write_logit,
        retention_logit,
        max_forget=0.1,
        extra_update=extra_update,
    )
    assert torch.equal(steered[0].view(torch.uint16), expected_new_streams.view(torch.uint16))
    for idx, (read_logit, norm_weight, eps) in enumerate((
        (read_logit_1, norm_weight_1, 1e-5),
        (read_logit_2, norm_weight_2, 1e-5),
    )):
        got = steered[1][0] if idx == 0 else steered[2][0]
        reference = _glp_reference(
            expected_new_streams,
            read_logit,
            norm_weight,
            eps=eps,
            direction=layer.basis,
            strength=layer.strength,
            scale=scale,
        )
        assert got is not None
        zero_rows = scale[:, 0] == 0.0
        active_rows = ~zero_rows
        assert torch.equal(got[zero_rows].view(torch.uint16), baseline[1 + idx][0][zero_rows].view(torch.uint16))
        assert not torch.equal(got[active_rows].view(torch.uint16), baseline[1 + idx][0][active_rows].view(torch.uint16))
        assert torch.allclose(got[active_rows].float(), reference[active_rows].float(), atol=2e-2, rtol=2e-2)

    # Standalone read_rms_norm/readout_norm expose the same pre-RMSNorm hook.
    read_alone = read_rms_norm(
        expected_new_streams,
        read_logit_1,
        norm_weight_1,
        glp_direction=layer.basis,
        glp_strength=layer.strength,
        glp_scale=scale,
    )
    readout_alone = readout_norm(
        expected_new_streams,
        read_logit_1,
        norm_weight_1,
        glp_direction=layer.basis,
        glp_strength=layer.strength,
        glp_scale=scale,
    )
    assert torch.equal(read_alone.view(torch.uint16), readout_alone.view(torch.uint16))


def test_glp_read_projection_validates_operand_shapes() -> None:
    hidden = 16
    tokens = 2
    streams = torch.zeros((tokens, 3, hidden), dtype=torch.bfloat16)
    read_logit = torch.zeros((3,), dtype=torch.float32)
    norm_weight = torch.ones((hidden,), dtype=torch.bfloat16)
    direction = _orthonormal(3, hidden, seed=501)
    strength = torch.ones((3,), dtype=torch.float32)
    scale = torch.ones((tokens, 1), dtype=torch.float32)
    for kwargs, match in (
        (dict(glp_direction=direction), "together"),
        (dict(glp_direction=direction, glp_strength=strength), "together"),
        (
            dict(glp_direction=direction[:4] if direction.shape[0] > 4 else torch.zeros((4, hidden)), glp_strength=torch.ones((4,)), glp_scale=scale),
            "1 <= R <= 3",
        ),
        (
            dict(glp_direction=direction, glp_strength=torch.ones((2,)), glp_scale=scale),
            "FP32\\[3\\]",
        ),
        (
            dict(glp_direction=direction, glp_strength=strength, glp_scale=scale.to(torch.bfloat16)),
            "glp_scale",
        ),
        (
            dict(glp_direction=direction, glp_strength=strength, glp_scale=torch.ones((tokens + 1, 1))),
            "glp_scale",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            write_and_dual_read_norm(
                streams,
                None,
                None,
                None,
                read_logit,
                norm_weight,
                **kwargs,
            )

    with pytest.raises(ValueError, match="glp_direction"):
        PreparedWideWriteDualRead(
            streams,
            read_logit,
            norm_weight,
            glp_direction=direction.to(torch.bfloat16),
            glp_strength=strength,
            glp_scale=scale,
        )


# ---------------------------------------------------------------------------
# 4. Decoder site selection (reference adapter alignment) and fail-fast checks
# ---------------------------------------------------------------------------


def _make_stub_block_spec(block_idx: int, mixer_type: str, ffn_type: str) -> FusedBlockSpec:
    return FusedBlockSpec(
        block_idx=block_idx,
        mixer_sublayer_idx=block_idx * 2,
        ffn_sublayer_idx=None if ffn_type == "none" else block_idx * 2 + 1,
        ffn_weight_layer_idx=(
            None
            if ffn_type == "none"
            else (block_idx * 2 if ffn_type == "moe" else block_idx * 2 + 1)
        ),
        mixer_type=mixer_type,  # type: ignore[arg-type]
        ffn_type=ffn_type,  # type: ignore[arg-type]
        use_sparse=(mixer_type == "sparse_mqa"),
        has_indexer=(mixer_type == "sparse_mqa"),
        has_shortcut_moe=(ffn_type == "moe"),
    )


def test_prepared_decoder_glp_only_steers_block_final_reads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    hidden, tokens = 16, 4
    device = torch.device("cpu")
    path = _write_glp_gguf(tmp_path / "decoder-glp.gguf", {0: _orthonormal(3, hidden, seed=601)})
    sidecar = GLPReadSidecar.load(
        path,
        device,
        hidden_size=hidden,
        layer_count=2,
        expected_base_model=NEMOCHONK_GLP_BASE_MODEL,
        expected_base_revision=NEMOCHONK_GLP_BASE_REVISION,
    )

    specs = (
        _make_stub_block_spec(0, "gdp", "dense_ffn"),
        _make_stub_block_spec(1, "gdp", "none"),
    )
    stub_blocks = tuple(
        type(
            "BlockStub",
            (),
            {
                "spec": spec,
                "attention_connection": type(
                    "Connection",
                    (),
                    {
                        "read_logit": torch.zeros((3,)),
                        "write_logit": torch.zeros((3,)),
                        "retention_logit": torch.zeros((3,)),
                    },
                )(),
                "attention_norm": torch.ones((hidden,)),
                "mixer": type(
                    "Mixer",
                    (),
                    {
                        "wqkv_gate": torch.zeros((hidden, hidden)),
                        "wo": torch.zeros((hidden, hidden)),
                        "qkv_proj": torch.zeros((hidden, hidden)),
                    },
                )(),
                "ffn_connection": (
                    None
                    if not spec.has_ffn
                    else type(
                        "Connection",
                        (),
                        {
                            "read_logit": torch.zeros((3,)),
                            "write_logit": torch.zeros((3,)),
                            "retention_logit": torch.zeros((3,)),
                        },
                    )()
                ),
                "ffn_norm": None if not spec.has_ffn else torch.ones((hidden,)),
                "ffn": (
                    None
                    if not spec.has_ffn
                    else type("FFN", (), {"w1": torch.zeros((1,)), "w2": torch.zeros((1,))})()
                ),
            },
        )()
        for spec in specs
    )
    cfg = type(
        "Config",
        (),
        {
            "dim": hidden,
            "norm_eps": 1e-5,
            "wide_residual": type("Wide", (), {"num_residuals": 3, "max_forget": 0.1})(),
            "gdp": type("GDP", (), {})(),
            "dsa": type("DSA", (), {})(),
            "squared_relu_tanh_clamp_scale": 16.0,
            "blocks": specs,
        },
    )()
    weights = Mistral5Weights(
        config=cfg,  # type: ignore[arg-type]
        shard=TensorParallelShard(0, 1),
        embedding=torch.zeros((8, hidden), dtype=torch.bfloat16),
        readout_logit=torch.zeros((3,), dtype=torch.float32),
        norm=torch.ones((hidden,), dtype=torch.bfloat16),
        lm_head=torch.zeros((8, hidden), dtype=torch.bfloat16),
        blocks=stub_blocks,  # type: ignore[arg-type]
        mtp=None,
        allocated_bytes=0,
        glp_steering=sidecar,
    )

    class _TransitionRecorder:
        def __init__(self, *args, **kwargs) -> None:
            self.kwargs = kwargs
            self.glp = kwargs.get("glp_direction") is not None

    monkeypatch.setattr(mistral5_decoder, "decoder_weights_support_fused_w2_mxfp8", lambda *_a, **_kw: False)
    monkeypatch.setattr(mistral5_decoder, "_should_emit_fused_mxfp8", lambda *_a, **_kw: False)
    monkeypatch.setattr(mistral5_decoder, "PreparedEmbedding", lambda *a, **kw: type("Embedding", (), {})())
    monkeypatch.setattr(mistral5_decoder, "prepare_triton", lambda *a, **kw: type("Triton", (), {"compiled": None})())
    monkeypatch.setattr(mistral5_decoder, "PreparedWideWriteDualRead", _TransitionRecorder)
    monkeypatch.setattr(mistral5_decoder, "PreparedGDP", lambda *a, **kw: type("GDP", (), {})())
    monkeypatch.setattr(mistral5_decoder, "PreparedSparseMQA", lambda *a, **kw: type("MQA", (), {})())
    monkeypatch.setattr(mistral5_decoder, "PreparedUngatedMLP", lambda *a, **kw: type("MLP", (), {})())

    arena = ScratchArena(device)
    pool = type(
        "Pool",
        (),
        {
            "include_donor_indices": False,
            "gdp": lambda self, _idx: type("GDP", (), {})(),
            "sparse_mqa": lambda self, _idx: type("MQA", (), {})(),
            "gdp_recurrent_address_tables": lambda self, **_kw: (
                torch.zeros((2,), dtype=torch.int64),
                torch.zeros((2,), dtype=torch.int64),
            ),
        },
    )()
    meta = Mistral5Metadata.allocate(tokens, 1, len(specs), device, steering=True)
    zero_hidden = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    scratch = type(
        "Scratch",
        (),
        {
            "embed_out": zero_hidden,
            "streams": torch.zeros((tokens, 3, hidden), dtype=torch.bfloat16),
            "mixer_in": zero_hidden,
            "mixer_mx": None,
            "shortcut_in": zero_hidden,
            "ffn_in": zero_hidden,
            "ffn_mx": None,
            "final_hidden": zero_hidden,
            "selected_hidden": zero_hidden,
            "gdp": type("GDP", (), {"reduced_output": zero_hidden})(),
            "sparse_mqa": type("MQA", (), {"reduced_output": zero_hidden})(),
            "dense_ffn": type(
                "Dense",
                (),
                {
                    "projected": zero_hidden,
                    "intermediate": zero_hidden,
                    "output": zero_hidden,
                    "w2_mx": None,
                },
            )(),
            "reduced_dense_ffn": zero_hidden,
            "moe": type("MoE", (), {})(),
            "local_logits": None,
            "logits": None,
        },
    )()
    decoder = PreparedMistral5Decoder(
        weights,
        pool,  # type: ignore[arg-type]
        meta,
        mode="decode",
        session=type("Session", (), {})(),  # type: ignore[arg-type]
        workspace=arena,
        scratch=scratch,  # type: ignore[arg-type]
        stream_overlap=False,
        compute_logits=False,
    )
    assert decoder.entry_read.glp is False
    assert decoder.blocks[0].mixer_write_ffn_read is not None
    assert decoder.blocks[0].mixer_write_ffn_read.glp is False
    assert decoder.blocks[0].end_write_next_read.glp is True
    assert decoder.blocks[1].mixer_write_ffn_read is None
    assert decoder.blocks[1].end_write_next_read.glp is False
    assert decoder.blocks[0].end_write_next_read.kwargs["glp_direction"] is sidecar.layers[0].basis
    assert decoder.blocks[0].end_write_next_read.kwargs["glp_strength"] is sidecar.layers[0].strength
    assert decoder.blocks[0].end_write_next_read.kwargs["glp_scale"] is meta.steering_scale


# ---------------------------------------------------------------------------
# 5. CUDA parity and CUDAGraph capture with live per-request scales
# ---------------------------------------------------------------------------


@_CUDA_GLP_SKIP
def test_glp_cuda_parity_and_zero_passthrough(tmp_path: Path) -> None:
    device = torch.device("cuda")
    hidden, tokens = 128, 4
    path = _write_glp_gguf(
        tmp_path / "glp-cuda.gguf",
        {0: _orthonormal(3, hidden, seed=701)},
    )
    sidecar = GLPReadSidecar.load(
        path,
        device,
        hidden_size=hidden,
        layer_count=40,
        expected_base_model=NEMOCHONK_GLP_BASE_MODEL,
        expected_base_revision=NEMOCHONK_GLP_BASE_REVISION,
    )
    layer = sidecar.layers[0]
    generator = torch.Generator(device=device).manual_seed(702)
    streams = torch.randn((tokens, 3, hidden), generator=generator, dtype=torch.bfloat16, device=device)
    update = torch.randn((tokens, hidden), generator=generator, dtype=torch.bfloat16, device=device)
    extra_update = torch.randn((tokens, hidden), generator=generator, dtype=torch.bfloat16, device=device)
    write_logit = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32, device=device)
    retention_logit = torch.tensor([0.4, 0.0, -0.3], dtype=torch.float32, device=device)
    read_logit_1 = torch.tensor([0.2, 0.5, -0.1], dtype=torch.float32, device=device)
    read_logit_2 = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    norm_weight_1 = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    norm_weight_2 = torch.ones((hidden,), dtype=torch.bfloat16, device=device) * 1.25
    scale = torch.tensor([[0.0], [1.0], [0.5], [0.0]], dtype=torch.float32, device=device)

    baseline = write_and_dual_read_norm(
        streams,
        update,
        write_logit,
        retention_logit,
        read_logit_1,
        norm_weight_1,
        max_forget=0.1,
        extra_update=extra_update,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
    )
    zeros = write_and_dual_read_norm(
        streams,
        update,
        write_logit,
        retention_logit,
        read_logit_1,
        norm_weight_1,
        max_forget=0.1,
        extra_update=extra_update,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        glp_direction=layer.basis,
        glp_strength=layer.strength,
        glp_scale=torch.zeros_like(scale),
    )
    assert torch.equal(zeros[0].view(torch.uint16), baseline[0].view(torch.uint16))
    for got, base in ((zeros[1][0], baseline[1][0]), (zeros[2][0], baseline[2][0])):
        assert torch.equal(got.view(torch.uint16), base.view(torch.uint16))

    steered = write_and_dual_read_norm(
        streams,
        update,
        write_logit,
        retention_logit,
        read_logit_1,
        norm_weight_1,
        max_forget=0.1,
        extra_update=extra_update,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        glp_direction=layer.basis,
        glp_strength=layer.strength,
        glp_scale=scale,
    )
    expected_new_streams = write_stream(
        streams,
        update,
        write_logit,
        retention_logit,
        max_forget=0.1,
        extra_update=extra_update,
    )
    assert torch.equal(steered[0].view(torch.uint16), expected_new_streams.view(torch.uint16))
    for idx, (read_logit, norm_weight) in enumerate(((read_logit_1, norm_weight_1), (read_logit_2, norm_weight_2))):
        got = steered[1][0] if idx == 0 else steered[2][0]
        reference = _glp_reference(
            expected_new_streams,
            read_logit,
            norm_weight,
            eps=1e-5,
            direction=layer.basis,
            strength=layer.strength,
            scale=scale,
        )
        zero_rows = scale[:, 0] == 0.0
        active_rows = ~zero_rows
        base = baseline[1 + idx][0]
        assert torch.equal(got[zero_rows].view(torch.uint16), base[zero_rows].view(torch.uint16))
        assert not torch.equal(got[active_rows].view(torch.uint16), base[active_rows].view(torch.uint16))
        assert torch.allclose(got[active_rows].float(), reference[active_rows].float(), atol=2e-2, rtol=2e-2)


@_CUDA_GLP_SKIP
def test_glp_cuda_graph_capture_live_scale_and_zero_passthrough(tmp_path: Path) -> None:
    device = torch.device("cuda")
    hidden, tokens = 64, 8
    path = _write_glp_gguf(tmp_path / "glp-graph.gguf", {0: _orthonormal(3, hidden, seed=801)})
    sidecar = GLPReadSidecar.load(
        path,
        device,
        hidden_size=hidden,
        layer_count=40,
        expected_base_model=NEMOCHONK_GLP_BASE_MODEL,
        expected_base_revision=NEMOCHONK_GLP_BASE_REVISION,
    )
    layer = sidecar.layers[0]
    generator = torch.Generator(device=device).manual_seed(802)
    streams = torch.randn((tokens, 3, hidden), generator=generator, dtype=torch.bfloat16, device=device)
    update = torch.randn((tokens, hidden), generator=generator, dtype=torch.bfloat16, device=device)
    write_logit = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float32, device=device)
    retention_logit = torch.tensor([0.4, 0.0, -0.3], dtype=torch.float32, device=device)
    read_logit_1 = torch.tensor([0.2, 0.5, -0.1], dtype=torch.float32, device=device)
    read_logit_2 = torch.tensor([-0.4, 0.1, 0.6], dtype=torch.float32, device=device)
    norm_weight_1 = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    norm_weight_2 = torch.ones((hidden,), dtype=torch.bfloat16, device=device) * 1.25
    scale = torch.zeros((tokens, 1), dtype=torch.float32, device=device)
    out_streams = torch.empty_like(streams)
    out_1 = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_2 = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    prepared = PreparedWideWriteDualRead(
        streams,
        read_logit_1,
        norm_weight_1,
        update=update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        max_forget=0.1,
        eps_1=1e-5,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=1e-5,
        glp_direction=layer.basis,
        glp_strength=layer.strength,
        glp_scale=scale,
    )
    plain = PreparedWideWriteDualRead(
        streams,
        read_logit_1,
        norm_weight_1,
        update=update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        max_forget=0.1,
        eps_1=1e-5,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=1e-5,
    )
    plain_out = (
        torch.empty_like(streams),
        (torch.empty_like(out_1), None),
        (torch.empty_like(out_2), None),
    )
    plain(
        streams,
        update=update,
        out_streams=plain_out[0],
        out_1=plain_out[1][0],
        out_2=plain_out[2][0],
    )
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepared(
            streams,
            update=update,
            out_streams=out_streams,
            out_1=out_1,
            out_2=out_2,
        )
    torch.cuda.synchronize()

    schedules = (
        torch.zeros((tokens, 1), dtype=torch.float32, device=device),
        torch.tensor([[0.0], [1.0], [0.5], [0.0], [0.25], [0.0], [0.0], [0.0]], dtype=torch.float32, device=device),
        torch.ones((tokens, 1), dtype=torch.float32, device=device),
    )
    for schedule in schedules:
        scale.copy_(schedule)
        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == alloc_before
        zero_rows = schedule[:, 0] == 0.0
        active_rows = ~zero_rows
        assert torch.equal(out_streams.view(torch.uint16), plain_out[0].view(torch.uint16))
        for got, base in ((out_1, plain_out[1][0]), (out_2, plain_out[2][0])):
            assert torch.equal(got[zero_rows].view(torch.uint16), base[zero_rows].view(torch.uint16))
            if active_rows.any():
                assert not torch.equal(got[active_rows].view(torch.uint16), base[active_rows].view(torch.uint16))
