# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared GLP v3 post-layer residual steering directions for Muse-Glimmer.

The GLP v3 control vector carries one unit FP32 direction per decoder layer
4 through 51.  Requests address the projection through the core parameter
``core_parameters.steering_scale`` in [0, 1]; the vector's arithmetic is
``h' = h - alpha * (h . d_layer) * d_layer`` in FP32 after each decoder
layer's post-layer residual write.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import logging
import math
from pathlib import Path
import re
import struct
from types import MappingProxyType

import torch

from hyperflare_recipes.components.steering import project_subspace_steering
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import Replicated, annotate_partition, weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

logger = logging.getLogger(__name__)

GLP_MODE = "project"
GLP_SPEC_VERSION = 3
GLP_HOOK_POINT = "residual_stream_post_layer"
GLP_BASE_MODEL = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
GLP_BASE_REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
GLP_MODEL_HINT = "muse-glimmer-1.5-30b-nvfp4"
GLP_HIDDEN_SIZE = 6656
GLP_LAYER_COUNT = 52
GLP_FIRST_LAYER = 4
GLP_LAST_LAYER = 51
GLP_LAYERS = tuple(range(GLP_FIRST_LAYER, GLP_LAST_LAYER + 1))
GLP_SCALE_MAXIMUM = 1.0
GLP_ALPHA_DEFAULT = 0.9
GLP_UNIT_NORM_TOLERANCE = 1e-3

_GLP_DIR_RE = re.compile(r"^direction\.([0-9]+)\Z")
_FORBIDDEN_KEYS = (
    "glp.clamp_tau",
    "glp.layer_biases",
    "glp.layer_scales",
    "glp.layer_taus",
    "glp.dir_scales",
    "glp.probe_sha256",
)

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_DTYPE_F32 = 0
_GGUF_SCALARS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _unpack_checked(fmt: str, data: bytes, offset: int, size: int, label: str) -> tuple[tuple, int]:
    if offset + size > len(data):
        raise ValueError(f"{label}: truncated GGUF container")
    return struct.unpack_from(fmt, data, offset), offset + size


def _read_gguf_string(data: bytes, offset: int, label: str) -> tuple[str, int]:
    (length,), offset = _unpack_checked("<Q", data, offset, 8, label)
    if offset + length > len(data):
        raise ValueError(f"{label}: truncated GGUF string")
    try:
        text = data[offset : offset + length].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label}: invalid UTF-8 string in GGUF metadata") from exc
    return text, offset + length


def _read_gguf_value(data: bytes, offset: int, vtype: int, label: str) -> tuple[object, int]:
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_string(data, offset, label)
    if vtype == _GGUF_TYPE_ARRAY:
        (etype, count), offset = _unpack_checked("<IQ", data, offset, 12, label)
        if etype in _GGUF_SCALARS:
            fmt, width = _GGUF_SCALARS[etype]
            total = count * width
            if offset + total > len(data):
                raise ValueError(f"{label}: truncated GGUF scalar array")
            values = struct.unpack_from(f"<{count}{fmt[1]}", data, offset)
            return values, offset + total
        items = []
        for _ in range(count):
            item, offset = _read_gguf_value(data, offset, etype, label)
            items.append(item)
        return tuple(items), offset
    scalar = _GGUF_SCALARS.get(vtype)
    if scalar is None:
        raise ValueError(f"{label}: unsupported GGUF metadata type {vtype}")
    fmt, width = scalar
    (value,), offset = _unpack_checked(fmt, data, offset, width, label)
    return value, offset


def read_glp_gguf(
    raw_bytes: bytes, *, label: str = "Muse-Glimmer GLP"
) -> tuple[dict[str, object], dict[str, tuple[tuple[int, ...], bytes]]]:
    """Parse a GGUF v3 control-vector container into metadata and raw F32 tensor payloads."""
    if len(raw_bytes) < 24 or raw_bytes[:4] != _GGUF_MAGIC:
        raise ValueError(f"{label}: bad magic, not a GGUF file")
    (version, n_tensors, n_kv), offset = _unpack_checked("<IQQ", raw_bytes, 4, 20, label)
    if version != _GGUF_VERSION:
        raise ValueError(f"{label}: GGUF version {version}, expected {_GGUF_VERSION}")

    meta: dict[str, object] = {}
    for _ in range(n_kv):
        key, offset = _read_gguf_string(raw_bytes, offset, label)
        (vtype,), offset = _unpack_checked("<I", raw_bytes, offset, 4, label)
        value, offset = _read_gguf_value(raw_bytes, offset, vtype, label)
        meta[key] = value

    infos: list[tuple[str, tuple[int, ...], int, int]] = []
    seen_names: set[str] = set()
    for _ in range(n_tensors):
        name, offset = _read_gguf_string(raw_bytes, offset, label)
        if name in seen_names:
            raise ValueError(f"{label}: duplicate GGUF tensor name {name!r}")
        seen_names.add(name)
        (ndim,), offset = _unpack_checked("<I", raw_bytes, offset, 4, label)
        if ndim > 8:
            raise ValueError(f"{label}: tensor {name!r} has invalid rank {ndim}")
        dims, offset = _unpack_checked(f"<{ndim}Q", raw_bytes, offset, 8 * ndim, label)
        (dtype, tensor_offset), offset = _unpack_checked("<IQ", raw_bytes, offset, 12, label)
        infos.append((name, tuple(int(d) for d in dims), int(dtype), int(tensor_offset)))

    raw_align = meta.get("general.alignment", 32)
    if (
        isinstance(raw_align, bool)
        or not isinstance(raw_align, int)
        or raw_align < 1
        or (raw_align & (raw_align - 1))
    ):
        raise ValueError(f"{label}: invalid general.alignment {raw_align!r}")
    data_start = ((offset + raw_align - 1) // raw_align) * raw_align

    tensors: dict[str, tuple[tuple[int, ...], bytes]] = {}
    for name, dims, dtype, tensor_offset in infos:
        if dtype != _GGUF_DTYPE_F32:
            raise ValueError(f"{label}: tensor {name!r} must be F32 (ggml dtype 0), got {dtype}")
        numel = 1
        for dim in dims:
            if dim < 1:
                raise ValueError(f"{label}: tensor {name!r} has non-positive dimension")
            numel *= dim
        byte_len = numel * 4
        start = data_start + tensor_offset
        end = start + byte_len
        if start < data_start or end > len(raw_bytes):
            raise ValueError(f"{label}: tensor {name!r} payload exceeds GGUF file bounds")
        tensors[name] = (dims, raw_bytes[start:end])
    return meta, tensors


def _parse_int(meta: Mapping[str, object], key: str, *, required: bool, default: int | None, label: str) -> int:
    value = meta.get(key)
    if value is None or value == "":
        if required:
            raise ValueError(f"{label}: missing required {key}")
        assert default is not None
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}: {key} must be an integer, got boolean")
    try:
        numeric = float(str(value))
    except ValueError as exc:
        raise ValueError(f"{label}: {key}={value!r} is not an integer") from exc
    if not math.isfinite(numeric) or numeric != int(numeric):
        raise ValueError(f"{label}: {key}={value!r} is not an integer")
    return int(numeric)


def _parse_float(meta: Mapping[str, object], key: str, *, required: bool, default: float | None, label: str) -> float:
    value = meta.get(key)
    if value is None or value == "":
        if required:
            raise ValueError(f"{label}: missing required {key}")
        assert default is not None
        return default
    if isinstance(value, bool):
        raise ValueError(f"{label}: {key} must be a finite float, got boolean")
    try:
        numeric = float(str(value))
    except ValueError as exc:
        raise ValueError(f"{label}: {key}={value!r} is not a float") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{label}: {key}={value!r} must be finite")
    return numeric


def _parse_layers(raw: object, label: str) -> tuple[int, ...]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label}: glp.layer_ids_zero_based must be a non-empty comma list of integers")
    try:
        parsed = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(f"{label}: invalid glp.layer_ids_zero_based={raw!r}") from exc
    if len(parsed) != len(set(parsed)) or parsed != GLP_LAYERS:
        raise ValueError(
            f"{label}: glp.layer_ids_zero_based must name exactly layers {GLP_FIRST_LAYER}-{GLP_LAST_LAYER}"
        )
    return parsed


@weight_container(("direction",))
@dataclass(frozen=True)
class LayerSteering:
    """One unit FP32 residual-stream direction for a Muse-Glimmer decoder layer."""

    direction: torch.Tensor


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecar:
    """Validated GLP v3 post-layer steering directions loaded onto the preparation device."""

    layers: Mapping[int, LayerSteering]
    sha256: bytes
    scale_maximum: float = GLP_SCALE_MAXIMUM
    alpha_default: float = GLP_ALPHA_DEFAULT
    format: str = "glp-v3-residual-stream-post-layer"

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        """Validate a GLP v3 ``residual_stream_post_layer`` GGUF before allocating device tensors."""
        if hidden_size != GLP_HIDDEN_SIZE:
            raise ValueError(
                f"Muse-Glimmer GLP requires hidden_size {GLP_HIDDEN_SIZE}, got {hidden_size}"
            )
        if layer_count is not None and layer_count != GLP_LAYER_COUNT:
            raise ValueError(
                f"Muse-Glimmer GLP requires layer_count {GLP_LAYER_COUNT}, got {layer_count}"
            )
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"steering sidecar is not a file: {resolved}")
        label = f"Muse-Glimmer GLP ({resolved.name})"
        raw_bytes = resolved.read_bytes()
        digest = hashlib.sha256(raw_bytes).digest()
        meta, raw_tensors = read_glp_gguf(raw_bytes, label=label)

        architecture = meta.get("general.architecture")
        if architecture is not None and architecture != "controlvector":
            raise ValueError(f"{label}: general.architecture={architecture!r}, expected 'controlvector'")
        mode = meta.get("glp.mode")
        if mode != GLP_MODE:
            raise ValueError(
                f"{label}: glp.mode={mode!r}; Muse-Glimmer GLP requires projective steering (glp.mode='project'), "
                "not additive steering"
            )
        spec_version = _parse_int(meta, "glp.spec_version", required=True, default=None, label=label)
        if spec_version != GLP_SPEC_VERSION:
            raise ValueError(
                f"{label}: glp.spec_version={spec_version}; this loader implements GLP spec_version {GLP_SPEC_VERSION} only"
            )
        hook_point = meta.get("glp.hook_point")
        if hook_point != GLP_HOOK_POINT:
            raise ValueError(
                f"{label}: glp.hook_point={hook_point!r}; Muse-Glimmer GLP requires {GLP_HOOK_POINT!r}"
            )
        derived_at = meta.get("glp.derived_at")
        if derived_at and derived_at != hook_point:
            logger.warning("%s: transferred GLP vector (glp.derived_at=%r, glp.hook_point=%r)", label, derived_at, hook_point)
        if meta.get("glp.clamp") not in (None, "", "none"):
            raise ValueError(f"{label}: glp.clamp={meta.get('glp.clamp')!r} is not supported by this GLP v3 loader")
        if meta.get("glp.stream_convention") not in (None, "", "none"):
            raise ValueError(
                f"{label}: glp.stream_convention={meta.get('glp.stream_convention')!r} is not supported for "
                f"{GLP_HOOK_POINT}"
            )
        for forbidden in _FORBIDDEN_KEYS:
            if forbidden in meta:
                raise ValueError(f"{label}: unsupported GLP metadata key {forbidden!r}")
        rank = _parse_int(meta, "glp.rank", required=False, default=1, label=label)
        if rank != 1:
            raise ValueError(f"{label}: glp.rank={rank}; Muse-Glimmer GLP supports rank 1 only")
        if meta.get("glp.orthonormal") not in (None, True, "true", "True", 1):
            raise ValueError(f"{label}: glp.orthonormal must be true for rank-1 unit directions")
        structure = meta.get("glp.structure")
        if structure is not None and structure != "per-layer":
            raise ValueError(f"{label}: glp.structure={structure!r} must be 'per-layer'")

        hint = str(meta.get("controlvector.model_hint") or "")
        if hint and hint != GLP_MODEL_HINT:
            raise ValueError(
                f"{label}: controlvector.model_hint={hint!r} targets another model, expected {GLP_MODEL_HINT!r}"
            )
        base_model = meta.get("glp.base_model")
        if base_model != GLP_BASE_MODEL:
            raise ValueError(
                f"{label}: glp.base_model={base_model!r}; expected {GLP_BASE_MODEL!r}"
            )
        base_revision = meta.get("glp.base_revision")
        if base_revision != GLP_BASE_REVISION:
            raise ValueError(
                f"{label}: glp.base_revision={base_revision!r}; expected {GLP_BASE_REVISION!r}"
            )
        general_revision = meta.get("general.base_model.0.version")
        if general_revision not in (None, "", GLP_BASE_REVISION):
            raise ValueError(
                f"{label}: general.base_model.0.version={general_revision!r}; expected {GLP_BASE_REVISION!r}"
            )

        alpha_default = _parse_float(
            meta, "glp.alpha_default", required=True, default=None, label=label
        )
        if not 0.0 <= alpha_default <= 1.0:
            raise ValueError(
                f"{label}: glp.alpha_default={alpha_default} must be in [0, 1] for Muse-Glimmer GLP"
            )

        raw_dirs: dict[int, tuple[torch.Tensor, bytes]] = {}
        for name, (dims, payload) in raw_tensors.items():
            if name.startswith("probe."):
                raise ValueError(f"{label}: unsupported oblique GLP tensor {name!r}")
            match = _GLP_DIR_RE.fullmatch(name)
            if match is None:
                raise ValueError(f"{label}: unexpected or rank>1 GLP tensor key {name!r}")
            layer_idx = int(match.group(1))
            if layer_idx < GLP_FIRST_LAYER or layer_idx > GLP_LAST_LAYER:
                raise ValueError(
                    f"{label}: {name} lies outside the Muse-Glimmer GLP layer range "
                    f"{GLP_FIRST_LAYER}-{GLP_LAST_LAYER}"
                )
            if dims != (hidden_size,):
                raise ValueError(f"{label}: {name} has shape {dims}, expected ({hidden_size},)")
            vec = torch.frombuffer(bytearray(payload), dtype=torch.float32).clone()
            if not bool(torch.isfinite(vec).all()):
                raise ValueError(f"{label}: {name} must be finite")
            norm = float(vec.norm().item())
            if abs(norm - 1.0) >= GLP_UNIT_NORM_TOLERANCE:
                raise ValueError(
                    f"{label}: {name} must be unit-norm (got norm={norm:.6g}); refusing to renormalize"
                )
            raw_dirs[layer_idx] = (vec, payload)

        missing = sorted(set(GLP_LAYERS) - set(raw_dirs))
        if missing:
            raise ValueError(
                f"{label}: incomplete direction set; missing direction.{missing[0]}"
                + (f" and {len(missing) - 1} more" if len(missing) > 1 else "")
            )
        declared = meta.get("glp.layer_ids_zero_based")
        if declared is not None:
            _parse_layers(declared, label)

        content_sha = meta.get("glp.content_sha256")
        if not isinstance(content_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", content_sha.strip()):
            raise ValueError(f"{label}: glp.content_sha256 must be a non-empty 64-hex digest")
        hasher = hashlib.sha256()
        for layer_idx in GLP_LAYERS:
            hasher.update(raw_dirs[layer_idx][1])
        if hasher.hexdigest() != content_sha.strip().lower():
            raise ValueError(
                f"{label}: glp.content_sha256 mismatch (expected {content_sha.strip().lower()}, got {hasher.hexdigest()})"
            )

        layers = {}
        replicated = Replicated()
        for layer_idx in GLP_LAYERS:
            direction = persistent_empty((hidden_size,), torch.float32, device)
            direction.copy_(raw_dirs[layer_idx][0], non_blocking=False)
            record_numeric_tensor(direction)
            annotate_partition(direction, replicated)
            layers[layer_idx] = LayerSteering(direction=direction)
        return cls(
            MappingProxyType(layers),
            digest,
            scale_maximum=GLP_SCALE_MAXIMUM,
            alpha_default=alpha_default,
        )


def steer_residual(
    hidden: torch.Tensor,
    steering: LayerSteering | None,
    token_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Project one request-scaled GLP direction out of the post-layer residual stream in FP32."""
    if steering is None:
        return hidden
    if token_scale is None:
        raise ValueError("steering-enabled Muse-Glimmer decoder requires per-token steering scale metadata")
    return project_subspace_steering(
        hidden,
        steering.direction,
        1.0,
        token_scale,
        inplace=True,
    )
