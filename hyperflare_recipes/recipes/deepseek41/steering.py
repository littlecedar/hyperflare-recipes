# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared rank-1 directional steering constants for DeepSeek V4.1 decoder layers."""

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

from hyperflare_recipes.components.steering import (
    load_sidecar_layers,
    project_hc_mean_steering,
    project_subspace_steering,
)
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

logger = logging.getLogger(__name__)

_KEY_RE = re.compile(r"^layers\.([0-9]+)\.(alpha|attn_row_gain|direction)$")
_GLP_DIR_RE = re.compile(r"^direction\.([0-9]+)$")

SAFETENSORS_FORMAT = "safetensors-v1"
GLP_V3_FORMAT = "glp-v3-hc-fold"
GLP_HOOK_POINT = "hc_fold_pre_engram"
GLP_SPEC_VERSION = 3
GLP_WRITER_ROW_OFFSET = 1
GLP_SCALE_MAXIMUM = 4.0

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
_GLP_V4_FORBIDDEN_KEYS = (
    "glp.layer_biases",
    "glp.probe_sha256",
    "glp.clamp_tau",
    "glp.layer_taus",
)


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


def read_glp_gguf(raw_bytes: bytes, *, label: str = "GLP") -> tuple[dict[str, object], dict[str, tuple[tuple[int, ...], bytes]]]:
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
    if isinstance(raw_align, bool) or not isinstance(raw_align, int) or raw_align < 1 or (raw_align & (raw_align - 1)):
        raise ValueError(f"{label}: invalid general.alignment {raw_align!r}")
    data_start = ((offset + raw_align - 1) // raw_align) * raw_align

    tensors: dict[str, tuple[tuple[int, ...], bytes]] = {}
    for name, dims, dtype, tensor_offset in infos:
        if dtype != _GGUF_DTYPE_F32:
            raise ValueError(f"{label}: tensor {name!r} must be F32 (ggml dtype 0), got {dtype}")
        numel = 1
        for dim in dims:
            numel *= dim
        byte_len = numel * 4
        start = data_start + tensor_offset
        end = start + byte_len
        if start < data_start or end > len(raw_bytes):
            raise ValueError(f"{label}: tensor {name!r} payload exceeds GGUF file bounds")
        tensors[name] = (dims, raw_bytes[start:end])
    return meta, tensors


def _parse_glp_int(meta: Mapping[str, object], key: str, *, required: bool, default: int | None = None, label: str) -> int:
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


def _parse_glp_float(meta: Mapping[str, object], key: str, *, default: float, label: str) -> float:
    value = meta.get(key)
    if value is None or value == "":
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


def _parse_glp_layer_scales(raw: object, valid_layers: set[int], label: str) -> dict[int, float]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label}: glp.layer_scales must be a non-empty comma-separated L:v list")
    scales: dict[int, float] = {}
    for entry in raw.split(","):
        item = entry.strip()
        if not item or ":" not in item:
            raise ValueError(f"{label}: malformed glp.layer_scales entry {entry!r}")
        layer_str, scale_str = item.split(":", 1)
        try:
            layer_idx = int(layer_str.strip())
            scale_val = float(scale_str.strip())
        except ValueError as exc:
            raise ValueError(f"{label}: malformed glp.layer_scales entry {entry!r}") from exc
        if layer_idx in scales:
            raise ValueError(f"{label}: duplicate layer {layer_idx} in glp.layer_scales")
        if layer_idx not in valid_layers:
            raise ValueError(f"{label}: glp.layer_scales references absent layer {layer_idx}")
        if not math.isfinite(scale_val) or scale_val < 0.0:
            raise ValueError(f"{label}: glp.layer_scales[{layer_idx}]={scale_val!r} must be finite and nonnegative")
        scales[layer_idx] = scale_val
    return scales


@weight_container((
    "alpha_tensor",
    "direction",
    "attention_gain_delta",
    "fold_alpha_tensor",
    "fold_direction",
))
@dataclass(frozen=True)
class LayerSteering:
    alpha_tensor: torch.Tensor | None = None
    direction: torch.Tensor | None = None
    attention_gain_delta: torch.Tensor | None = None
    steer_shared: bool = True
    fold_alpha_tensor: torch.Tensor | None = None
    fold_direction: torch.Tensor | None = None

    @property
    def has_attention(self) -> bool:
        return self.direction is not None

    @property
    def has_shared(self) -> bool:
        return self.steer_shared and self.direction is not None

    @property
    def has_fold(self) -> bool:
        return self.fold_direction is not None


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes
    scale_maximum: float = 1.0
    format: str = SAFETENSORS_FORMAT

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"steering sidecar is not a file: {resolved}")
        with resolved.open("rb") as handle:
            magic = handle.read(4)
        if magic == _GGUF_MAGIC or resolved.suffix.lower() in (".gguf", ".glp"):
            return cls._load_glp_v3(
                resolved,
                device,
                hidden_size=hidden_size,
                layer_count=layer_count,
            )
        return cls._load_safetensors(
            resolved,
            device,
            hidden_size=hidden_size,
            layer_count=layer_count,
        )

    @classmethod
    def _load_safetensors(
        cls,
        path: Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        def _validate_layer(layer: int, tensors: dict[str, torch.Tensor]) -> LayerSteering:
            prefix = f"layers.{layer}"
            alpha_tensor = tensors[f"{prefix}.alpha"]
            direction = tensors[f"{prefix}.direction"]
            gain = tensors[f"{prefix}.attn_row_gain"]
            if alpha_tensor.dtype != torch.float32 or alpha_tensor.shape != torch.Size([]):
                raise ValueError(f"{prefix}.alpha must be a scalar FP32 tensor")
            if direction.dtype != torch.bfloat16 or direction.shape != (hidden_size,):
                raise ValueError(f"{prefix}.direction must be BF16[{hidden_size}]")
            if gain.dtype != torch.bfloat16 or gain.shape != (hidden_size,):
                raise ValueError(f"{prefix}.attn_row_gain must be BF16[{hidden_size}]")
            alpha = float(alpha_tensor.item())
            direction_fp32 = direction.float()
            gain_fp32 = gain.float()
            norm = float(direction_fp32.norm().item())
            if (
                not math.isfinite(alpha)
                or alpha <= 0.0
                or not bool(torch.isfinite(direction_fp32).all())
                or not bool(torch.isfinite(gain_fp32).all())
                or abs(norm - 1.0) >= 1e-3
            ):
                raise ValueError(
                    f"{prefix} contains non-finite, non-positive-alpha, or non-unit-norm steering values"
                )
            # A tensor binding lets a compiled layer accept different strengths without a value guard.
            alpha_dev = persistent_copy(torch.full((1,), alpha, dtype=torch.float32, device=device))
            dir_dev = persistent_copy(direction_fp32.to(device=device, non_blocking=False).contiguous())
            gain_dev = persistent_copy((gain_fp32 - 1.0).to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(alpha_dev)
            record_numeric_tensor(dir_dev)
            record_numeric_tensor(gain_dev)
            return LayerSteering(
                alpha_tensor=alpha_dev,
                direction=dir_dev,
                attention_gain_delta=gain_dev,
                steer_shared=True,
            )

        layers, digest = load_sidecar_layers(
            path,
            _KEY_RE,
            ("alpha", "attn_row_gain", "direction"),
            _validate_layer,
            label="DeepSeek V4.1",
            layer_count=layer_count,
        )
        return cls(layers, digest, scale_maximum=1.0, format=SAFETENSORS_FORMAT)

    @classmethod
    def _load_glp_v3(
        cls,
        path: Path,
        device: torch.device,
        *,
        hidden_size: int,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        """Load and validate a GLP v3 ``hc_fold_pre_engram`` GGUF control vector.

        Enforces all GLP v3 reader-conformance gates before allocating persistent device tensors:
        ``glp.mode == "project"``, ``glp.spec_version == 3``, ``glp.hook_point == "hc_fold_pre_engram"``,
        rank-1 F32 unit directions with ``N >= 1``, exact ``glp.layer_ids_zero_based`` and
        ``glp.content_sha256`` verification, and refusal of unimplemented v4 keys or probe tensors.

        Maps ``direction.<N>`` to layer ``N``'s post-FFN fold (pre-Engram) and layer ``N - 1``'s
        companion attention ``o_proj`` writer (``GLP_WRITER_ROW_OFFSET = 1``).
        """
        label = f"DeepSeek V4.1 GLP ({path.name})"
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).digest()
        meta, raw_tensors = read_glp_gguf(raw_bytes, label=label)

        mode = meta.get("glp.mode")
        if mode != "project":
            raise ValueError(
                f"{label}: glp.mode={mode!r}; DeepSeek V4.1 requires projective steering (glp.mode='project')"
            )

        spec_version = _parse_glp_int(meta, "glp.spec_version", required=True, label=label)
        if spec_version != GLP_SPEC_VERSION:
            raise ValueError(
                f"{label}: glp.spec_version={spec_version}; this loader implements GLP spec_version {GLP_SPEC_VERSION} only"
            )

        hook_point = meta.get("glp.hook_point")
        if hook_point != GLP_HOOK_POINT:
            raise ValueError(
                f"{label}: glp.hook_point={hook_point!r}; DeepSeek V4.1 GLP requires {GLP_HOOK_POINT!r}"
            )

        clamp = meta.get("glp.clamp")
        if clamp not in (None, "", "none"):
            raise ValueError(f"{label}: glp.clamp={clamp!r} is not supported by this GLP v3 loader")
        stream_conv = meta.get("glp.stream_convention")
        if stream_conv not in (None, "", "mean"):
            raise ValueError(
                f"{label}: glp.stream_convention={stream_conv!r} is not supported; hc_fold_pre_engram requires 'mean'"
            )
        for forbidden in _GLP_V4_FORBIDDEN_KEYS:
            if forbidden in meta:
                raise ValueError(f"{label}: unsupported GLP v4 metadata key {forbidden!r}")

        rank = _parse_glp_int(meta, "glp.rank", required=False, default=1, label=label)
        if rank != 1:
            raise ValueError(f"{label}: glp.rank={rank}; DeepSeek V4.1 GLP supports rank 1 only")

        hint = str(meta.get("controlvector.model_hint") or "")
        if hint and hint != "deepseek_v41" and hint.startswith("deepseek_v4"):
            raise ValueError(
                f"{label}: controlvector.model_hint={hint!r} targets another DeepSeek V4 family, expected 'deepseek_v41'"
            )

        derived_at = meta.get("glp.derived_at")
        if derived_at and derived_at != hook_point:
            logger.warning("%s: transferred GLP vector (glp.derived_at=%r, glp.hook_point=%r)", label, derived_at, hook_point)

        raw_dirs: dict[int, tuple[torch.Tensor, bytes]] = {}
        for name, (dims, payload) in raw_tensors.items():
            if name.startswith("probe."):
                raise ValueError(f"{label}: unsupported oblique GLP v4 tensor {name!r}")
            match = _GLP_DIR_RE.fullmatch(name)
            if match is None:
                raise ValueError(f"{label}: unexpected or rank>1 GLP tensor key {name!r}")
            layer_idx = int(match.group(1))
            if layer_idx < 1:
                raise ValueError(f"{label}: direction.0 is invalid for {GLP_HOOK_POINT}")
            if dims != (hidden_size,):
                raise ValueError(f"{label}: {name} has shape {dims}, expected ({hidden_size},)")
            vec = torch.frombuffer(bytearray(payload), dtype=torch.float32).clone()
            norm = float(vec.norm().item())
            if not bool(torch.isfinite(vec).all()) or abs(norm - 1.0) >= 1e-3:
                raise ValueError(
                    f"{label}: {name} must be finite and unit-norm (got norm={norm:.6g}); refusing to renormalize"
                )
            raw_dirs[layer_idx] = (vec, payload)

        if not raw_dirs:
            raise ValueError(f"{label}: contains no direction.<N> tensors")
        if layer_count is not None and max(raw_dirs) >= layer_count:
            raise ValueError(
                f"{label}: direction.{max(raw_dirs)} lies outside the {layer_count}-layer DeepSeek V4.1 decoder"
            )

        declared = meta.get("glp.layer_ids_zero_based")
        if declared is not None:
            if not isinstance(declared, str) or not declared.strip():
                raise ValueError(f"{label}: glp.layer_ids_zero_based must be a non-empty comma list of integers")
            try:
                parsed_ids = [int(item.strip()) for item in declared.split(",") if item.strip()]
            except ValueError as exc:
                raise ValueError(f"{label}: invalid glp.layer_ids_zero_based={declared!r}") from exc
            if len(parsed_ids) != len(set(parsed_ids)) or sorted(parsed_ids) != sorted(raw_dirs):
                raise ValueError(
                    f"{label}: glp.layer_ids_zero_based ({sorted(parsed_ids)}) disagrees with direction tensors ({sorted(raw_dirs)})"
                )

        content_sha = meta.get("glp.content_sha256")
        if content_sha is not None:
            if not isinstance(content_sha, str) or not content_sha.strip():
                raise ValueError(f"{label}: glp.content_sha256 must be a non-empty hex string")
            hasher = hashlib.sha256()
            for layer_idx in sorted(raw_dirs):
                hasher.update(raw_dirs[layer_idx][1])
            if hasher.hexdigest() != content_sha.strip().lower():
                raise ValueError(
                    f"{label}: glp.content_sha256 mismatch (expected {content_sha.strip().lower()}, got {hasher.hexdigest()})"
                )

        alpha_default = _parse_glp_float(meta, "glp.alpha_default", default=1.0, label=label)
        if alpha_default <= 0.0:
            raise ValueError(f"{label}: glp.alpha_default={alpha_default} must be positive")
        if "glp.dir_scales" in meta:
            raw_dir_scales = meta["glp.dir_scales"]
            if not isinstance(raw_dir_scales, str) or not raw_dir_scales.strip():
                raise ValueError(f"{label}: glp.dir_scales must be a non-empty comma-separated float list")
            parts = [item.strip() for item in raw_dir_scales.split(",") if item.strip()]
            if len(parts) != 1:
                raise ValueError(f"{label}: rank-1 GLP file requires 1 glp.dir_scales entry, got {len(parts)}")
            try:
                dir_scale = float(parts[0])
            except ValueError as exc:
                raise ValueError(f"{label}: invalid glp.dir_scales={raw_dir_scales!r}") from exc
            if not math.isfinite(dir_scale) or dir_scale <= 0.0:
                raise ValueError(f"{label}: glp.dir_scales={dir_scale!r} must be finite and positive")
            alpha_default *= dir_scale

        layer_scales = (
            _parse_glp_layer_scales(meta["glp.layer_scales"], set(raw_dirs), label)
            if "glp.layer_scales" in meta
            else {}
        )
        effective: dict[int, tuple[float, torch.Tensor]] = {}
        for layer_idx, (vec, _) in sorted(raw_dirs.items()):
            eff_alpha = alpha_default * layer_scales.get(layer_idx, 1.0)
            if eff_alpha > 0.0:
                effective[layer_idx] = (eff_alpha, vec)
        if not effective:
            raise ValueError(f"{label}: at least one layer must have positive effective alpha")

        def _store(alpha_val: float, vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            alpha_dev = persistent_copy(torch.full((1,), alpha_val, dtype=torch.float32, device=device))
            dir_dev = persistent_copy(vec.to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(alpha_dev)
            record_numeric_tensor(dir_dev)
            return alpha_dev, dir_dev

        active_layers = sorted(set(effective) | {layer_idx - GLP_WRITER_ROW_OFFSET for layer_idx in effective})
        layers: dict[int, LayerSteering] = {}
        for layer_idx in active_layers:
            attn_entry = effective.get(layer_idx + GLP_WRITER_ROW_OFFSET)
            fold_entry = effective.get(layer_idx)
            attn_alpha = attn_dir = None
            if attn_entry is not None:
                attn_alpha, attn_dir = _store(*attn_entry)
            fold_alpha = fold_dir = None
            if fold_entry is not None:
                fold_alpha, fold_dir = _store(*fold_entry)
            layers[layer_idx] = LayerSteering(
                alpha_tensor=attn_alpha,
                direction=attn_dir,
                attention_gain_delta=None,
                steer_shared=False,
                fold_alpha_tensor=fold_alpha,
                fold_direction=fold_dir,
            )
        return cls(
            MappingProxyType(layers),
            digest,
            scale_maximum=GLP_SCALE_MAXIMUM,
            format=GLP_V3_FORMAT,
        )


def steer_attention(
    output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply scaled directional removal and optional row-gain rescaling to attention outputs or zero-bias TP partials."""
    if not steering.has_attention:
        return output
    assert steering.direction is not None and steering.alpha_tensor is not None
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha_tensor,
        token_scale,
        gain_delta=steering.attention_gain_delta,
    )


def steer_shared_expert(
    output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply scaled directional removal to one rank's shared-expert partial before all-reduce."""
    if not steering.has_shared:
        return output
    assert steering.direction is not None and steering.alpha_tensor is not None
    return project_subspace_steering(
        output,
        steering.direction,
        steering.alpha_tensor,
        token_scale,
    )


def steer_hc_fold(
    folded: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply GLP v3 ``hc_fold_pre_engram`` mean-broadcast projection to folded 4-copy streams."""
    if not steering.has_fold:
        return folded
    assert steering.fold_direction is not None and steering.fold_alpha_tensor is not None
    return project_hc_mean_steering(
        folded,
        steering.fold_direction,
        steering.fold_alpha_tensor,
        token_scale,
    )
