# SPDX-License-Identifier: Apache-2.0

"""CPU validation, contract, and residual-projection tests for Muse-Glimmer GLP v3 steering."""

from __future__ import annotations

import array
import hashlib
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest
import torch

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.paged_batch import BatchInputs
from hyperflare_recipes.recipes.muse_glimmer import contract as muse_contract
from hyperflare_recipes.recipes.muse_glimmer.decoder import PreparedDecoder
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE, MuseGlimmerParameters
from hyperflare_recipes.recipes.muse_glimmer.steering import (
    GLP_BASE_MODEL,
    GLP_BASE_REVISION,
    GLP_HIDDEN_SIZE,
    GLP_LAYERS,
    GLP_MODEL_HINT,
    GLP_SCALE_MAXIMUM,
    SteeringSidecar,
    steer_residual,
)

HIDDEN = GLP_HIDDEN_SIZE
LAYERS = GLP_LAYERS
TEXT_KINDS = (
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
)


def _s(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _kv(key: str, kind: str, value) -> bytes:
    if kind == "str":
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if kind == "u32":
        return _s(key) + struct.pack("<II", 4, int(value))
    if kind == "f32":
        return _s(key) + struct.pack("<If", 6, float(value))
    if kind == "bool":
        return _s(key) + struct.pack("<I?", 7, bool(value))
    raise AssertionError(kind)


def _direction_bytes(index: int, hidden: int, *, value: float = 1.0, nan: bool = False) -> bytes:
    values = array.array("f", [0.0]) * hidden
    if nan:
        values[index] = float("nan")
    else:
        values[index % hidden] = value
    return values.tobytes()


def _write_glp(
    path: Path,
    *,
    layers=LAYERS,
    hidden: int = HIDDEN,
    meta: dict | None = None,
    remove: set[str] | None = None,
    extra_tensors: dict[str, tuple[tuple[int, ...], bytes]] | None = None,
    tensor_dtype: int = 0,
    direction_value: float = 1.0,
    nan_layer: int | None = None,
) -> Path:
    directions = {
        layer: _direction_bytes(layer, hidden, value=direction_value, nan=nan_layer == layer)
        for layer in layers
    }
    content = hashlib.sha256()
    for layer in sorted(directions):
        content.update(directions[layer])
    values = {
        "general.architecture": ("str", "controlvector"),
        "controlvector.model_hint": ("str", GLP_MODEL_HINT),
        "glp.mode": ("str", "project"),
        "glp.spec_version": ("u32", 3),
        "glp.hook_point": ("str", "residual_stream_post_layer"),
        "glp.derived_at": ("str", "residual_stream_post_layer"),
        "glp.rank": ("u32", 1),
        "glp.alpha_default": ("f32", 0.9),
        "glp.base_model": ("str", GLP_BASE_MODEL),
        "glp.base_revision": ("str", GLP_BASE_REVISION),
        "glp.layer_ids_zero_based": ("str", ",".join(str(layer) for layer in layers)),
        "glp.orthonormal": ("bool", True),
        "glp.structure": ("str", "per-layer"),
        "glp.content_sha256": ("str", content.hexdigest()),
        "general.base_model.0.version": ("str", GLP_BASE_REVISION),
    }
    values.update(meta or {})
    for key in remove or ():
        values.pop(key, None)
    tensors: dict[str, tuple[tuple[int, ...], bytes]] = {
        f"direction.{layer}": ((hidden,), payload) for layer, payload in directions.items()
    }
    if extra_tensors:
        tensors.update(extra_tensors)

    kvs = b"".join(_kv(key, kind, value) for key, (kind, value) in values.items())
    infos = bytearray()
    payloads = bytearray()
    for name, (dims, payload) in tensors.items():
        offset = len(payloads)
        infos += _s(name) + struct.pack("<I", len(dims))
        infos += struct.pack(f"<{len(dims)}Q", *dims)
        infos += struct.pack("<IQ", tensor_dtype, offset)
        payloads += payload
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(values)) + kvs + bytes(infos)
    alignment = 32
    pad = (-len(header)) % alignment
    path.write_bytes(header + b"\0" * pad + bytes(payloads))
    return path


@pytest.fixture(scope="module")
def valid_glp_bytes(tmp_path_factory) -> bytes:
    root = tmp_path_factory.mktemp("muse-glp")
    return _write_glp(root / "valid.gguf").read_bytes()


def _valid_sidecar(tmp_path: Path, valid_glp_bytes: bytes) -> SteeringSidecar:
    path = tmp_path / "glp.gguf"
    path.write_bytes(valid_glp_bytes)
    return SteeringSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)


def test_muse_glp_v3_sidecar_loads_full_layer_set(tmp_path: Path, valid_glp_bytes: bytes) -> None:
    path = tmp_path / "glp.gguf"
    path.write_bytes(valid_glp_bytes)
    sidecar = SteeringSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)
    assert set(sidecar.layers) == set(LAYERS)
    assert sidecar.sha256 == hashlib.sha256(valid_glp_bytes).digest()
    assert sidecar.scale_maximum == GLP_SCALE_MAXIMUM == 1.0
    assert sidecar.alpha_default == pytest.approx(0.9, abs=1e-6)
    assert sidecar.format == "glp-v3-residual-stream-post-layer"
    for layer, entry in sidecar.layers.items():
        assert entry.direction.dtype == torch.float32
        assert entry.direction.shape == (HIDDEN,)
        assert entry.direction[layer] == 1.0
        assert float(entry.direction.norm()) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize(
    "name,options,match",
    [
        ("additive", {"meta": {"glp.mode": ("str", "add")}}, "additive|project"),
        ("spec_version", {"meta": {"glp.spec_version": ("u32", 4)}}, "spec_version"),
        ("hook", {"meta": {"glp.hook_point": ("str", "residual_stream_pre_layer")}}, "hook_point"),
        ("rank", {"meta": {"glp.rank": ("u32", 2)}}, "rank 1"),
        ("clamp", {"meta": {"glp.clamp": ("str", "tanh")}}, "glp.clamp"),
        ("stream_convention", {"meta": {"glp.stream_convention": ("str", "mean")}}, "stream_convention"),
        ("v4_key", {"meta": {"glp.layer_taus": ("str", "1:0.5")}}, "unsupported GLP metadata key"),
        ("model_hint", {"meta": {"controlvector.model_hint": ("str", "other-model")}}, "model_hint"),
        ("base_model", {"meta": {"glp.base_model": ("str", "meta-models/Other")}}, "base_model"),
        ("base_revision", {"meta": {"glp.base_revision": ("str", "0" * 40)}}, "base_revision"),
        ("general_revision", {"meta": {"general.base_model.0.version": ("str", "0" * 40)}}, "general.base_model"),
        ("alpha_high", {"meta": {"glp.alpha_default": ("f32", 1.5)}}, "alpha_default"),
        ("alpha_negative", {"meta": {"glp.alpha_default": ("f32", -0.1)}}, "alpha_default"),
        ("content_missing", {"remove": {"glp.content_sha256"}}, "content_sha256"),
        ("content_mismatch", {"meta": {"glp.content_sha256": ("str", "0" * 64)}}, "content_sha256 mismatch"),
        ("layer_ids_wrong", {"meta": {"glp.layer_ids_zero_based": ("str", "4,5")}}, "layer_ids_zero_based"),
        ("orthonormal_false", {"meta": {"glp.orthonormal": ("bool", False)}}, "orthonormal"),
    ],
)
def test_muse_glp_rejects_invalid_metadata(tmp_path: Path, name: str, options: dict, match: str) -> None:
    path = _write_glp(tmp_path / f"{name}.gguf", **options)
    with pytest.raises(ValueError, match=match):
        SteeringSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)


def test_muse_glp_rejects_invalid_tensor_geometry_and_values(tmp_path: Path) -> None:
    partial = _write_glp(tmp_path / "partial.gguf", layers=LAYERS[:-1])
    with pytest.raises(ValueError, match="incomplete direction set"):
        SteeringSidecar.load(partial, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)

    width = _write_glp(tmp_path / "width.gguf", hidden=HIDDEN - 1)
    with pytest.raises(ValueError, match="shape"):
        SteeringSidecar.load(width, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)

    dtype = _write_glp(tmp_path / "dtype.gguf", tensor_dtype=1)
    with pytest.raises(ValueError, match="F32"):
        SteeringSidecar.load(dtype, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)

    norm = _write_glp(tmp_path / "norm.gguf", direction_value=1.5)
    with pytest.raises(ValueError, match="unit-norm"):
        SteeringSidecar.load(norm, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)

    nan = _write_glp(tmp_path / "nan.gguf", nan_layer=LAYERS[0])
    with pytest.raises(ValueError, match="finite"):
        SteeringSidecar.load(nan, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)

    probe = _write_glp(
        tmp_path / "probe.gguf",
        extra_tensors={"probe.0": ((HIDDEN,), _direction_bytes(0, HIDDEN))},
    )
    with pytest.raises(ValueError, match="probe|unexpected"):
        SteeringSidecar.load(probe, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)

    outside = _write_glp(tmp_path / "outside.gguf", layers=tuple(range(3, 51)))
    with pytest.raises(ValueError, match="outside|missing|incomplete"):
        SteeringSidecar.load(outside, torch.device("cpu"), hidden_size=HIDDEN, layer_count=52)

    with pytest.raises(ValueError, match="hidden_size"):
        SteeringSidecar.load(partial, torch.device("cpu"), hidden_size=HIDDEN - 1, layer_count=52)
    valid = _write_glp(tmp_path / "valid.gguf")
    with pytest.raises(ValueError, match="layer_count"):
        SteeringSidecar.load(valid, torch.device("cpu"), hidden_size=HIDDEN, layer_count=51)
    with pytest.raises(ValueError, match="not a file"):
        SteeringSidecar.load(tmp_path / "missing.gguf", torch.device("cpu"), hidden_size=HIDDEN)


def test_steer_residual_projection_formula_and_zero_scale_bit_passthrough(tmp_path: Path, valid_glp_bytes: bytes) -> None:
    sidecar = _valid_sidecar(tmp_path, valid_glp_bytes)
    layer = sidecar.layers[7]
    direction = layer.direction
    assert direction[7] == 1.0
    generator = torch.Generator().manual_seed(7)
    hidden = torch.randn((3, HIDDEN), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    bits = hidden.view(torch.int16)
    bits[0, 0] = -32768
    bits[0, 1] = 0x7FC1
    original = hidden.clone()
    scales = torch.tensor([[0.0], [0.45], [1.0]], dtype=torch.float32)
    actual = steer_residual(hidden, layer, scales)
    assert actual is hidden
    assert torch.equal(actual[0].view(torch.int16), original[0].view(torch.int16))
    expected = original[1:].float()
    expected[:, 7] -= expected[:, 7] * scales[1:, 0]
    assert torch.equal(actual[1:].view(torch.int16), expected.to(torch.bfloat16).view(torch.int16))
    with pytest.raises(ValueError, match="per-token steering scale"):
        steer_residual(hidden, layer, None)


class _FakeLayer(torch.nn.Module):
    def __init__(self, increment: torch.Tensor) -> None:
        super().__init__()
        self.self_attn = SimpleNamespace()
        self.increment = increment

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + self.increment


class _FakeCapture:
    def __init__(self) -> None:
        self.calls: list[tuple[int, torch.Tensor]] = []

    def begin(self, metadata):
        return (self.calls,)

    def __call__(self, capture, hidden, column):
        capture[0].append((column, hidden.clone()))
        return capture


def _fake_muse_decoder(sidecar: SteeringSidecar, initial: torch.Tensor, increments: torch.Tensor, target_layers=(1, 13, 25, 37, 49)):
    decoder = object.__new__(PreparedDecoder)
    decoder.steering = sidecar
    decoder.weights = SimpleNamespace(steering=sidecar)
    decoder.embedding = lambda token_ids, num_rows: initial
    decoder.embedding_norm = lambda value: value
    decoder.vision = None
    decoder.mode = "decode"
    decoder.context_capture = _FakeCapture() if target_layers else None
    decoder.target_layers = target_layers
    decoder.layers = [_FakeLayer(increments[index]) for index in range(len(LAYERS) + 4)]
    decoder.norm = lambda value: value
    decoder.scoring = None
    decoder.head = lambda value: value
    decoder.output_multiplier = 1.0
    decoder.softcap = 1.0
    decoder.local_logits = None
    return decoder


def test_decoder_steers_layers_4_to_51_before_dflash_capture(tmp_path: Path, valid_glp_bytes: bytes) -> None:
    sidecar = _valid_sidecar(tmp_path, valid_glp_bytes)
    generator = torch.Generator().manual_seed(17)
    initial = torch.randn((2, HIDDEN), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    increments = torch.randn((56, HIDDEN), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    scales = torch.tensor([[0.0], [0.9]], dtype=torch.float32)
    metadata = SimpleNamespace(
        token_ids=torch.zeros((2,), dtype=torch.int64),
        live_counts=torch.tensor([2], dtype=torch.int32),
        sample_indices=torch.tensor([0, 1], dtype=torch.int64),
        steering_scale=scales,
    )
    decoder = _fake_muse_decoder(sidecar, initial, increments)
    sampled, logits, captured, records = decoder(metadata)
    assert records is None

    expected = initial.clone()
    expected_capture: dict[int, torch.Tensor] = {}
    target_layers = decoder.target_layers
    for index in range(len(LAYERS) + 4):
        expected = expected + increments[index]
        if index in LAYERS:
            values = expected.float()
            column = values[:, index]
            values[:, index] = column - column * scales[:, 0]
            expected = values.to(torch.bfloat16)
        if index in target_layers:
            expected_capture[index] = expected.clone()
    assert [column for column, _ in captured] == [position * HIDDEN for position in range(len(target_layers))]
    for position, layer in enumerate(target_layers):
        actual = [tensor for column, tensor in captured if column == position * HIDDEN][0]
        torch.testing.assert_close(actual, expected_capture[layer], rtol=0, atol=0)
    torch.testing.assert_close(sampled, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits, torch.tanh(expected), rtol=0, atol=0)


def test_decoder_requires_steering_scale_metadata(tmp_path: Path, valid_glp_bytes: bytes) -> None:
    sidecar = _valid_sidecar(tmp_path, valid_glp_bytes)
    generator = torch.Generator().manual_seed(19)
    initial = torch.zeros((2, HIDDEN), dtype=torch.bfloat16)
    increments = torch.zeros((56, HIDDEN), dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        token_ids=torch.zeros((2,), dtype=torch.int64),
        live_counts=torch.tensor([2], dtype=torch.int32),
        sample_indices=torch.tensor([0, 1], dtype=torch.int64),
        steering_scale=None,
    )
    decoder = _fake_muse_decoder(sidecar, initial, increments)
    with pytest.raises(ValueError, match="per-token steering scale metadata"):
        decoder(metadata)
    metadata.steering_scale = torch.zeros((2, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="FP32 \\[tokens, 1\\]"):
        decoder(metadata)


def _muse_signatures(steering: bool):
    device = torch.device("cpu")
    inputs = BatchInputs.allocate(64, 8, device, capacity=4, steering=steering)
    buffers = dict(inputs.buffers())
    buffers["state_pool"] = torch.zeros((8, 64), dtype=torch.uint8)
    buffers["request_pending_token"] = torch.zeros((4, 8), dtype=torch.uint8)
    buffers["vision_patches"] = torch.zeros((256, 64), dtype=torch.float32)
    forward_fields = (*inputs.buffers(), "sampling_grammar_mask")
    row_fields = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    resume_fields = (
        *row_fields,
        *(("steering_scales",) if steering else ()),
        "sampling_grammar_mask",
    )
    signatures: dict[str, SimpleNamespace] = {}
    for kind in TEXT_KINDS:
        fields = resume_fields if kind == "resume" else forward_fields
        signatures[f"muse_{kind}"] = SimpleNamespace(
            name=f"muse_{kind}",
            kind=kind,
            batch_size=4,
            token_count=64,
            token_capacity=6,
            speculation_enabled=kind != "resume",
            inputs=fields,
            outputs=(),
        )
    for kind in ("init", "restore", "snapshot"):
        fields = row_fields if kind == "snapshot" else tuple(c.text_inputs(kind))
        signatures[f"muse_{kind}"] = SimpleNamespace(
            name=f"muse_{kind}",
            kind=kind,
            batch_size=4,
            token_count=1,
            token_capacity=1,
            speculation_enabled=False,
            inputs=(*fields, "page_tables"),
            outputs=(),
        )
    signatures["muse_vision"] = SimpleNamespace(
        name="muse_vision",
        kind="vision",
        batch_size=1,
        token_count=256,
        token_capacity=1,
        speculation_enabled=False,
        inputs=("vision_patches",),
        outputs=(),
    )
    return signatures, buffers


def test_muse_contract_binds_steering_scale_and_excludes_maintenance() -> None:
    pool = SimpleNamespace(
        pages={},
        layout=SimpleNamespace(row_bytes=64, region=lambda _name: SimpleNamespace(offset=0, nbytes=4)),
    )
    off_sigs, off_buffers = _muse_signatures(steering=False)
    off_contract = muse_contract.prepare(off_sigs, off_buffers, pool, vocabulary=128, steering=False)
    assert "core_parameters" not in off_contract
    for graph in off_contract["graphs"]:
        assert all(binding["buffer"] != "steering_scales" for binding in graph["inputs"])

    on_sigs, on_buffers = _muse_signatures(steering=True)
    on_contract = muse_contract.prepare(
        on_sigs, on_buffers, pool, vocabulary=128, steering=True, steering_scale_maximum=1.0
    )
    assert on_contract["core_parameters"] == [
        {"name": "steering_scale", "default_value": 0.0, "range": {"min": 0.0, "max": 1.0}}
    ]
    by_kind = {on_sigs[graph["graph"]].kind: graph for graph in on_contract["graphs"]}
    for kind in TEXT_KINDS:
        matches = [binding for binding in by_kind[kind]["inputs"] if binding["buffer"] == "steering_scales"]
        assert len(matches) == 1
        assert matches[0]["source"] == p.CORE_PARAMETER
        assert matches[0]["parameter"] == "steering_scale"
        assert matches[0]["indexing"] == p.SUBMISSION_ROW
    for kind in ("init", "restore", "snapshot", "vision"):
        assert all(binding["buffer"] != "steering_scales" for binding in by_kind[kind]["inputs"])


def test_muse_recipe_defaults_and_sidecar_fingerprint(tmp_path: Path) -> None:
    params = RECIPE.parameters
    assert RECIPE.context == 1_048_576
    assert RECIPE.declared_context(RECIPE.checkpoints[0]) == 1_048_576
    assert params.max_concurrency == 4
    assert params.max_concurrency_limit == 4
    assert params.prefill_chunk == 8192
    assert params.vision.effective_image_concurrency(4) == 4
    spec = params.speculation
    assert spec is not None
    assert (spec.draft_tokens, spec.max_draft_tokens, spec.adaptive) == (15, 15, False)
    assert (spec.token_capacity, spec.graph_budget, spec.method) == (16, 8, "dflash2")
    context = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=params,
        defaults=params,
    )
    assert params.reproduction_args(context) == [
        "--max-concurrency",
        "4",
        "--prefill-chunk-size",
        "8192",
        "--speculative-method",
        "dflash2",
        "--mtp-draft-tokens",
        "15",
        "--no-mtp-adaptive-verification",
        "--speculative-token-capacity",
        "16",
        "--speculative-graph-budget",
        "8",
        "--image-concurrency",
        "4",
        "--autotune-effort",
        "default",
    ]

    path = _write_glp(tmp_path / "fingerprint.gguf")
    with_sidecar = MuseGlimmerParameters(steering_sidecar=str(path))
    entries = {
        key: (scope, value)
        for key, scope, value in with_sidecar.manifest_parameters(ParameterContext())
    }
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert entries["muse_glimmer.steering_sidecar_sha256"] == (ParameterScope.TARGET_WEIGHT, digest)
    assert "steering_sidecar_sha256" not in {
        key for key, _, _ in MuseGlimmerParameters().manifest_parameters(ParameterContext())
    }
    with pytest.raises(ValueError, match="non-empty path"):
        MuseGlimmerParameters(steering_sidecar=" ")
    missing = MuseGlimmerParameters(steering_sidecar=str(tmp_path / "missing.gguf"))
    with pytest.raises(UsageError, match="--steering-sidecar file does not exist"):
        missing.manifest_parameters(ParameterContext())

    changed_path = _write_glp(
        tmp_path / "changed.gguf", meta={"general.description": ("str", "different metadata bytes")}
    )
    assert changed_path.read_bytes() != path.read_bytes()
    entries_changed = {
        key: value
        for key, scope, value in MuseGlimmerParameters(steering_sidecar=str(changed_path)).manifest_parameters(
            ParameterContext()
        )
        if scope == ParameterScope.TARGET_WEIGHT
    }
    assert entries_changed["muse_glimmer.steering_sidecar_sha256"] == hashlib.sha256(
        changed_path.read_bytes()
    ).hexdigest()
    assert entries_changed["muse_glimmer.steering_sidecar_sha256"] != digest


def test_muse_steering_weight_views_are_replicated(tmp_path: Path, valid_glp_bytes: bytes) -> None:
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.weights import ModelWeights
    from ignition.preparation.rebuild_manifest import Replicated, declare_weights, declared_views, lookup_partition

    sidecar = _valid_sidecar(tmp_path, valid_glp_bytes)
    weights = ModelWeights(
        config=SimpleNamespace(text={}, hidden=HIDDEN, layers=52),
        shard=TensorParallelShard(0, 1),
        embedding=torch.ones(1),
        norm=torch.ones(1),
        head=torch.ones(1),
        layers=(),
        allocated_bytes=0,
        steering=sidecar,
    )
    declaration = declare_weights(weights, components=("steering",))
    views = {name: tensor for name, _, tensor, _, _ in declared_views(declaration)}
    expected = {
        f"weights.steering.layers[{layer}].direction": sidecar.layers[layer].direction
        for layer in LAYERS
    }
    assert views.keys() == expected.keys()
    for name, tensor in expected.items():
        assert views[name] is tensor
        assert lookup_partition(tensor) == Replicated()
