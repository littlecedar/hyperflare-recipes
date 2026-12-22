# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared submission-row steering bindings and schema-v2 subspace projection helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import TypeVar

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from safetensors.torch import load as load_safetensors
import torch
import triton
import triton.language as tl

T = TypeVar("T")

STEERING_PARAMETER = "steering_scale"
STEERING_BUFFER = "steering_scales"
MAX_SUBSPACE_RANK = 3

TEXT_FORWARD_GRAPH_KINDS: frozenset[str] = frozenset((
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
))


def bind_steering_contract(
    inputs: dict[str, dict[str, dict]],
    *,
    enabled: bool,
    maximum: float = 1.0,
) -> tuple[dict, ...]:
    """Attach the existing scale-only contract to text-forward graph input maps."""
    if not enabled:
        return ()
    if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("steering scale maximum must be a finite positive number")
    steering_binding = c.binding(
        STEERING_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=STEERING_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[STEERING_BUFFER] = steering_binding
    return (c.core_parameter(STEERING_PARAMETER, 0.0, minimum=0.0, maximum=float(maximum)),)


def gather_token_steering_scale(
    steering_scales: torch.Tensor,
    request_rows: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather one submission-row FP32 steering scale per packed token row (0.0 on inactive rows)."""
    if steering_scales.ndim != 1 or steering_scales.dtype != torch.float32:
        raise ValueError("steering_scales must be a 1D FP32 submission-row tensor")
    if request_rows.ndim != 1:
        raise ValueError("request_rows must be a 1D token-row tensor")
    if steering_scales.numel() == 0:
        return torch.zeros((request_rows.numel(), 1), dtype=torch.float32, device=request_rows.device)
    in_bounds = (request_rows >= 0) & (request_rows < steering_scales.numel())
    active = in_bounds if valid_mask is None else (in_bounds & valid_mask)
    safe_rows = request_rows.long().clamp(0, max(0, steering_scales.numel() - 1))
    token_scales = torch.where(active, steering_scales[safe_rows], 0.0)
    return token_scales.unsqueeze(1)


_STANDARD_FORMATS = ("flare-runtime-steering-v1", "flare-runtime-steering-v2")


def validate_sidecar_metadata(
    raw_metadata: Mapping[str, str] | None, *, allow_legacy_format: bool = False
) -> dict[str, str]:
    """Validate optional safetensors header metadata fields for steering sidecars."""
    metadata = dict(raw_metadata or {})
    if "read_site" in metadata and metadata["read_site"] not in ("pre_o_proj", "post_o_proj"):
        raise ValueError("steering read_site must be pre_o_proj or post_o_proj")
    version = metadata.get("schema_version")
    if version is not None and version not in ("1", "2"):
        raise ValueError("steering schema_version must be '1' or '2'")
    fmt = metadata.get("format")
    legacy_fmt_ok = (
        allow_legacy_format
        and version is None
        and "read_site" not in metadata
        and fmt is not None
        and not fmt.startswith("flare-runtime-steering-")
    )
    if fmt is not None and fmt not in _STANDARD_FORMATS and not legacy_fmt_ok:
        raise ValueError("steering format must be flare-runtime-steering-v1 or flare-runtime-steering-v2")
    if fmt == "flare-runtime-steering-v2" and version is not None and version != "2":
        raise ValueError("flare-runtime-steering-v2 requires schema_version '2'")
    if fmt == "flare-runtime-steering-v1" and version is not None and version != "1":
        raise ValueError("flare-runtime-steering-v1 requires schema_version '1'")
    return metadata


def load_sidecar_metadata(raw_bytes: bytes, *, allow_legacy_format: bool = False) -> dict[str, str]:
    """Read the header of the same safetensors image used for weights and identity."""
    header_size = int.from_bytes(raw_bytes[:8], "little")
    raw_meta = json.loads(raw_bytes[8:8 + header_size]).get("__metadata__")
    return validate_sidecar_metadata(raw_meta, allow_legacy_format=allow_legacy_format)


def load_sidecar_layers(
    path: str | Path,
    key_re: re.Pattern[str],
    required_names: tuple[str, ...],
    validate_layer: Callable[[int, dict[str, torch.Tensor]], T],
    *,
    label: str,
    layer_count: int | None = None,
    optional_names: tuple[str, ...] = (),
    metadata: dict[str, str] | None = None,
    validate_metadata: Callable[[dict[str, str]], None] | None = None,
    allow_legacy_format: bool = False,
) -> tuple[Mapping[int, T], bytes]:
    """Load, hash, structurally validate, and parse per-layer steering sidecar tensors."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"steering sidecar is not a file: {resolved}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).digest()
    tensors = load_safetensors(raw_bytes)
    parsed_meta = (
        load_sidecar_metadata(raw_bytes, allow_legacy_format=allow_legacy_format)
        if (metadata is not None or validate_metadata is not None)
        else None
    )
    if metadata is not None and parsed_meta is not None:
        metadata.update(parsed_meta)
    if validate_metadata is not None and parsed_meta is not None:
        validate_metadata(metadata if metadata is not None else parsed_meta)
    layer_indices: set[int] = set()
    for key in tensors:
        match = key_re.match(key)
        if match is None:
            raise ValueError(f"unexpected {label} steering sidecar tensor key: {key!r}")
        layer_indices.add(int(match.group(1)))
    if not layer_indices:
        raise ValueError(f"{label} steering sidecar contains no layer entries")
    if layer_count is not None and max(layer_indices) >= layer_count:
        raise ValueError(f"steering sidecar names a layer outside the {label} decoder")
    expected = {
        f"layers.{layer}.{name}"
        for layer in layer_indices
        for name in required_names
    }
    if optional_names:
        allowed = expected | {f"layers.{layer}.{name}" for layer in layer_indices for name in optional_names}
        unexpected = tensors.keys() - allowed
        if unexpected:
            raise ValueError(f"unexpected {label} steering sidecar tensor key: {min(unexpected)!r}")
    if not expected.issubset(tensors) or (not optional_names and len(tensors) != len(expected)):
        missing = sorted(expected - set(tensors))
        raise ValueError(f"{label} steering sidecar is missing required tensors: {missing}")
    layers = {layer: validate_layer(layer, tensors) for layer in sorted(layer_indices)}
    return MappingProxyType(layers), digest


def _finite_matrix(tensor, shape, name):
    if tensor.shape != shape or tensor.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{name} must be FP32 or BF16 with shape {shape}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor.float()


@weight_container(("basis", "read_basis", "strength"))
@dataclass(frozen=True)
class LayerSteeringV2:
    """Replicated write directions and optional read directions for one layer."""

    basis: torch.Tensor
    strength: float | torch.Tensor
    read_basis: torch.Tensor | None = None

    def persist(self, device: torch.device) -> LayerSteeringV2:
        """Copy validated directions directly into the persistent FP32 weight arena."""
        def store(value):
            if not isinstance(value, torch.Tensor):
                return value
            tensor = persistent_empty(value.shape, torch.float32, device).copy_(value)
            record_numeric_tensor(tensor)
            return tensor

        return LayerSteeringV2(store(self.basis), store(self.strength), store(self.read_basis))


def validate_steering_branch(
    tensors: Mapping[str, torch.Tensor],
    prefix: str,
    *,
    hidden_size: int,
    read_width: int,
    metadata: Mapping[str, str],
    v1_legacy: bool | None = None,
    read_site: str = "post_o_proj",
) -> tuple[LayerSteeringV2, bool]:
    """Validate one CPU branch and report whether any direction can affect the output."""
    basis = tensors.get(prefix + "basis")
    strength = tensors.get(prefix + "strength")
    if basis is None or strength is None:
        raise ValueError(f"steering requires both {prefix}basis and {prefix}strength")
    if basis.ndim != 2 or not 1 <= basis.shape[0] <= MAX_SUBSPACE_RANK:
        raise ValueError(f"{prefix}basis requires [R,H] with 1 <= rank <= {MAX_SUBSPACE_RANK}")
    rank = basis.shape[0]
    basis = _finite_matrix(basis, (rank, hidden_size), prefix + "basis")
    norms = basis.norm(dim=1)
    nonzero = (basis != 0).any(dim=1)
    if (nonzero & ((norms - 1).abs() >= 2e-3)).any():
        raise ValueError(f"{prefix}basis rows must be zero or unit-norm")
    gram = basis @ basis.t()
    if (gram.fill_diagonal_(0).abs() >= 2e-3).any():
        raise ValueError(f"{prefix}basis rows must be orthogonal")

    if (strength.dtype != torch.float32 or strength.shape not in ((), (rank,))
            or not torch.isfinite(strength).all() or (strength < 0).any()):
        raise ValueError(f"{prefix}strength must be a finite nonnegative FP32 scalar or [R]; "
                         "negative-strength directions are invalid")
    read = tensors.get(prefix + "read_basis")
    v2 = metadata.get("schema_version") == "2" or metadata.get("format") == "flare-runtime-steering-v2"
    cap_strength = (strength.ndim or v1_legacy is False) if v1_legacy is not None else (v2 or strength.ndim or read is not None)
    if cap_strength and (strength > 2.0).any():
        raise ValueError(f"{prefix}strength must be at most 2.0 for vectors and schema v2")
    if not nonzero.any() and (strength > 0).any():
        raise ValueError(f"{prefix}basis has positive-strength directions with an all-zero basis")
    effective = nonzero & (strength > 0)
    if read_site == "pre_o_proj" or read is not None:
        if read is None or read.ndim != 2 or read.shape[1] != read_width:
            raise ValueError(f"{prefix}read_basis requires [R,{read_width}] for {read_site}")
        read = _finite_matrix(read, (rank, read_width), prefix + "read_basis")
        effective &= (read != 0).any(dim=1)
    return LayerSteeringV2(basis, strength if strength.ndim else float(strength), read), bool(effective.any())


def _is_v1_sidecar(metadata, tensors, rank):
    """Only an entire scalar-only sidecar of the legacy rank can omit the v2 strength bound."""
    version = metadata.get("schema_version")
    fmt = metadata.get("format")
    if version == "2" or fmt == "flare-runtime-steering-v2":
        return False
    legacy = all(
        (name.endswith(".strength") and tensor.ndim == 0)
        or (name.endswith(".basis") and tensor.ndim == 2 and tensor.shape[0] == rank)
        for name, tensor in tensors.items()
    )
    if not legacy and (version == "1" or fmt == "flare-runtime-steering-v1"):
        raise ValueError(f"schema v1 requires rank {rank}, scalar strength and no read_basis")
    if not legacy and fmt is not None and fmt not in _STANDARD_FORMATS:
        raise ValueError("steering format must be flare-runtime-steering-v1 or flare-runtime-steering-v2")
    return legacy


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecarV2:
    layers: Mapping[int, LayerSteeringV2]
    sha256: bytes
    read_site: str = "post_o_proj"

    @classmethod
    def load(cls, path: str | Path, device: torch.device, *, hidden_size: int,
             layer_count: int | None = None, label: str = "v2", v1_rank: int | None = None,
             pre_o_proj_widths: tuple[int, ...] | None = None) -> SteeringSidecarV2:
        """Validate full-width CPU weights before allocating their persistent device copies."""
        metadata = {}
        effective = False
        legacy = False if v1_rank is None else None

        if pre_o_proj_widths is not None:
            if layer_count is not None and len(pre_o_proj_widths) != layer_count:
                raise ValueError("pre_o_proj widths must cover every decoder layer")
            layer_count = len(pre_o_proj_widths)

        def check_read_site(metadata):
            if metadata.setdefault("read_site", "post_o_proj") == "pre_o_proj":
                if metadata.get("schema_version") != "2":
                    raise ValueError("pre_o_proj steering requires schema v2")
                if pre_o_proj_widths is None:
                    raise ValueError("pre_o_proj steering requires checkpoint projection widths")

        def parse(layer, tensors):
            nonlocal effective, legacy
            if v1_rank is not None and legacy is None:
                legacy = _is_v1_sidecar(metadata, tensors, v1_rank)
            site = metadata["read_site"]
            read_width = pre_o_proj_widths[layer] if site == "pre_o_proj" else hidden_size
            branch, active = validate_steering_branch(
                tensors, f"layers.{layer}.", hidden_size=hidden_size, read_width=read_width, metadata=metadata,
                v1_legacy=legacy, read_site=site,
            )
            effective |= active
            return branch

        layers, digest = load_sidecar_layers(
            path, re.compile(r"layers\.([0-9]+)\.([a-z_]+)\Z"), ("basis", "strength"), parse, label=label,
            layer_count=layer_count, optional_names=("read_basis",), metadata=metadata,
            validate_metadata=check_read_site, allow_legacy_format=(v1_rank is not None),
        )
        if not effective:
            raise ValueError(f"{label} steering sidecar requires at least one positive-strength layer "
                             "with nonzero read and write directions")
        return cls(MappingProxyType({i: branch.persist(device) for i, branch in layers.items()}), digest, metadata["read_site"])


@triton.jit
def _project_subspace_steering_kernel(
    InPtr,
    ReadPtr,
    OutPtr,
    AddendPtr,
    BasisPtr,
    ReadBasisPtr,
    GainPtr,
    ScalePtr,
    StrengthPtr,
    strength,
    in_row_stride,
    read_row_stride,
    out_row_stride,
    addend_row_stride,
    basis_row_stride,
    read_basis_row_stride,
    scale_row_stride,
    strength_stride,
    HIDDEN: tl.constexpr,
    READ_WIDTH: tl.constexpr,
    RANK: tl.constexpr,
    HAS_STRENGTH: tl.constexpr,
    STRENGTH_IS_TENSOR: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    HAS_ADDEND: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.load(ScalePtr + row * scale_row_stride).to(tl.float32)
    out_base = OutPtr + row * out_row_stride
    if InPtr is None:
        in_base = out_base
    else:
        in_base = InPtr + row * in_row_stride
    if HAS_ADDEND:
        if AddendPtr is None:
            add_base = in_base
        else:
            add_base = AddendPtr + row * addend_row_stride
    if STRENGTH_IS_TENSOR and not HAS_GAIN:
        if strength_stride == 0 and tl.load(StrengthPtr) == 0.0:
            s = 0.0
    if s == 0.0:
        if HAS_ADDEND:
            for start in range(0, HIDDEN, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                x = tl.load(in_base + cols, mask, other=0.0).to(tl.float32)
                a = tl.load(add_base + cols, mask, other=0.0).to(tl.float32)
                tl.store(out_base + cols, (x + a).to(OutPtr.dtype.element_ty), mask)
        elif InPtr is not None:
            # Preserve disabled-row bits without converting NaN payloads or signed zeros.
            bits: tl.constexpr = tl.uint32 if OutPtr.dtype.element_ty == tl.float32 else tl.uint16
            src = in_base.to(tl.pointer_type(bits))
            dst = out_base.to(tl.pointer_type(bits))
            for start in range(0, HIDDEN, BLOCK_D):
                cols = start + tl.arange(0, BLOCK_D)
                mask = cols < HIDDEN
                tl.store(dst + cols, tl.load(src + cols, mask, other=0), mask)
        return

    if HAS_STRENGTH:
        c0 = tl.full((), 0.0, tl.float32)
        c1 = tl.full((), 0.0, tl.float32)
        c2 = tl.full((), 0.0, tl.float32)
        if ReadPtr is None:
            read_base = in_base
        else:
            read_base = ReadPtr + row * read_row_stride
        for start in range(0, READ_WIDTH, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < READ_WIDTH
            x = tl.load(read_base + cols, mask, other=0.0).to(tl.float32)
            c0 += tl.sum(x * tl.load(ReadBasisPtr + cols, mask, other=0.0).to(tl.float32), 0)
            if RANK >= 2:
                b1 = tl.load(ReadBasisPtr + read_basis_row_stride + cols, mask, other=0.0).to(tl.float32)
                c1 += tl.sum(x * b1, 0)
            if RANK == 3:
                b2 = tl.load(ReadBasisPtr + 2 * read_basis_row_stride + cols, mask, other=0.0).to(tl.float32)
                c2 += tl.sum(x * b2, 0)
        if STRENGTH_IS_TENSOR:
            c0 *= s * tl.load(StrengthPtr).to(tl.float32)
            if RANK >= 2:
                c1 *= s * tl.load(StrengthPtr + strength_stride).to(tl.float32)
            if RANK == 3:
                c2 *= s * tl.load(StrengthPtr + 2 * strength_stride).to(tl.float32)
        else:
            alpha = s * tl.cast(strength, tl.float32)
            c0 *= alpha
            c1 *= alpha
            c2 *= alpha

    for start in range(0, HIDDEN, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        x = tl.load(in_base + cols, mask, other=0.0).to(tl.float32)
        if HAS_STRENGTH:
            x -= c0 * tl.load(BasisPtr + cols, mask, other=0.0).to(tl.float32)
            if RANK >= 2:
                x -= c1 * tl.load(BasisPtr + basis_row_stride + cols, mask, other=0.0).to(tl.float32)
            if RANK == 3:
                x -= c2 * tl.load(BasisPtr + 2 * basis_row_stride + cols, mask, other=0.0).to(tl.float32)
        if HAS_GAIN:
            x *= 1.0 + s * tl.load(GainPtr + cols, mask, other=0.0).to(tl.float32)
        if HAS_ADDEND:
            x = x.to(OutPtr.dtype.element_ty).to(tl.float32) + tl.load(add_base + cols, mask, other=0.0).to(tl.float32)
        tl.store(out_base + cols, x.to(OutPtr.dtype.element_ty), mask)


def _fixed_rows(output: torch.Tensor) -> bool:
    return output.is_cuda or torch.compiler.is_compiling() or isinstance(output, torch._subclasses.FakeTensor)


@torch.compiler.allow_in_graph
def check_projection_storage(output: torch.Tensor, inputs: tuple[torch.Tensor, ...], message: str) -> None:
    # Dynamo cannot represent the Python bool returned by _overlaps. Check the bound
    # storage during tracing, before the mutating operation, without reading tensor data.
    if any(torch._C._overlaps(output, source) for source in inputs):
        raise ValueError(message)


def _check_read_input(output, read_input, width, inplace):
    if (read_input.shape != (output.shape[0], width) or width < 1 or read_input.device != output.device
            or read_input.dtype not in (torch.bfloat16, torch.float16, torch.float32)):
        raise ValueError("read_input must be BF16, FP16 or FP32 on the output device, "
                         "with the output row count and read_basis width")
    if inplace and read_input is not output:
        check_projection_storage(output, (read_input,), "in-place steering read_input must not overlap output")


def _check_strength(strength, rank, device):
    if strength.device != device:
        raise ValueError("subspace steering operands must reside on the same device as output")
    if strength.dtype != torch.float32 or strength.ndim != 1 or strength.shape[0] not in (1, rank):
        raise ValueError("strength must be an FP32[1] or FP32[R] tensor on the output device")


def _project_subspace_steering_torch(
    output: torch.Tensor,
    basis_2d: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
    read_input: torch.Tensor | None = None,
    read_basis: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
    inplace: bool = True,
) -> torch.Tensor:
    if isinstance(strength, torch.Tensor) and strength.numel() == 1 and gain_delta is None:
        token_scale = torch.where(strength == 0.0, 0.0, token_scale)
    fixed = _fixed_rows(output)
    if fixed:
        # Capture requires a fixed row count. Keep the original FP32 input intact until selection.
        scale = token_scale
        projected = output.float()
    else:
        saved_addend = addend.clone() if (inplace and addend is output) else addend
        out = output if inplace else output.clone(memory_format=torch.contiguous_format)
        rows = torch.nonzero(token_scale[:, 0], as_tuple=True)[0]
        if not rows.numel():
            if saved_addend is None:
                return out
            return out.add_(saved_addend) if inplace else out + saved_addend
        scale = token_scale.index_select(0, rows)
        projected = output.index_select(0, rows).float()
    if isinstance(strength, torch.Tensor) or strength != 0.0:
        basis = basis_2d.float()
        src = projected
        if read_input is not None and read_input is not output:
            src = (read_input if fixed else read_input.index_select(0, rows)).float()
        read = basis if read_basis is None else read_basis.float()
        coeffs = src @ read.t()
        projected = projected - (coeffs * (scale * strength)) @ basis
    if gain_delta is not None:
        projected = projected * (1.0 + scale * gain_delta.float())
    steered = projected.to(output.dtype)
    if fixed:
        if addend is None:
            return torch.where(scale != 0.0, steered, output, out=output if inplace else None)
        if inplace and addend is not output:
            return torch.where(scale != 0.0, steered, output, out=output).add_(addend)
        result = torch.where(scale != 0.0, steered, output).add_(addend)
        return output.copy_(result) if inplace else result
    out = out.index_copy_(0, rows, steered)
    if saved_addend is None:
        return out
    return out.add_(saved_addend) if inplace else out + saved_addend


def project_subspace_steering(
    output: torch.Tensor,
    basis: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
    read_input: torch.Tensor | None = None,
    read_basis: torch.Tensor | None = None,
    addend: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Remove scaled projections from disposable activation rows, then apply optional gain and addend.

    A layer strength can be bound as FP32[1] or FP32[R] to share a compiled forward
    across layers without specializing on its value. Use ``inplace=False`` if another
    consumer needs the original activations. Zero-scale rows retain their original bits,
    including signed zeros and NaN payloads, when ``addend`` is ``None``; when ``addend``
    is supplied, every row returns ``addend + steer(output)`` in ``output.dtype``. A
    separate ``read_input`` may be BF16, FP16 or FP32 regardless of the output dtype.
    Read projections accumulate in FP32.
    """
    if (read_input is None) != (read_basis is None):
        raise ValueError("read_input and read_basis must be supplied together")
    basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
    if (output.ndim != 2 or basis_2d.ndim != 2 or not basis_2d.shape[0] or basis_2d.shape[1] != output.shape[1]
            or token_scale.shape != (output.shape[0], 1) or token_scale.dtype != torch.float32
            or (gain_delta is not None and gain_delta.shape != (output.shape[1],))):
        raise ValueError("expected output [M,H], basis [R,H], FP32 scale [M,1] and optional gain [H]")
    if addend is not None and (
        addend.shape != output.shape or addend.dtype != output.dtype or addend.device != output.device
    ):
        raise ValueError("addend must match output shape, dtype, and device")
    if inplace and len(output) > 1 and output.stride(0) < output.shape[1] * output.stride(1):
        raise ValueError("in-place steering requires non-overlapping output rows")
    if basis_2d.device != output.device or token_scale.device != output.device or (
        gain_delta is not None and gain_delta.device != output.device
    ):
        raise ValueError("subspace steering operands must reside on the same device as output")
    rank = basis_2d.shape[0]
    if read_basis is not None:
        if basis.ndim == 1 and read_basis.ndim == 1:
            read_basis = read_basis.unsqueeze(0)
        if (read_basis.ndim != 2 or read_basis.shape[0] != rank or not read_basis.is_floating_point()
                or read_basis.device != output.device):
            raise ValueError("read_basis must be floating point [R,D] on the output device")
        _check_read_input(output, read_input, read_basis.shape[1], inplace)
    tensor_strength = isinstance(strength, torch.Tensor)
    if tensor_strength:
        _check_strength(strength, rank, output.device)
    else:
        strength = float(strength)
        if strength == 0.0 and gain_delta is None and addend is None:
            return output
    if inplace:
        protected = [basis_2d, token_scale]
        if read_basis is not None:
            protected.append(read_basis)
        if tensor_strength:
            protected.append(strength)
        if gain_delta is not None:
            protected.append(gain_delta)
        if addend is not None and addend is not output:
            protected.append(addend)
        check_projection_storage(output, tuple(protected),
                                 "in-place steering output must not overlap steering operands")
    if not tensor_strength and strength == 0.0 and gain_delta is None:
        return output.add_(addend) if inplace else addend + output

    fused_read = read_input is None or (
        read_input.stride(1) == 1 and read_basis.dtype == torch.float32 and read_basis.stride(1) == 1
    )
    if (output.device.type == "cuda" and output.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and output.stride(1) == 1 and basis_2d.dtype == torch.float32 and basis_2d.stride(1) == 1
            and rank in (1, 2, 3) and fused_read
            and (addend is None or addend.stride(1) == 1)
            and (gain_delta is None or (gain_delta.dtype == torch.float32 and gain_delta.is_contiguous()))):
        tokens, hidden = output.shape
        out = output if inplace else torch.empty_like(output, memory_format=torch.contiguous_format)
        if tokens == 0 or hidden == 0:
            return out
        fused_read_basis = basis_2d if read_basis is None else read_basis
        read_width = fused_read_basis.shape[1]
        block_d = min(1024, triton.next_power_of_2(max(hidden, read_width)))
        num_warps = 8 if block_d >= 1024 else 4
        gain_ptr = basis_2d if gain_delta is None else gain_delta
        strength_ptr = strength if tensor_strength else basis_2d
        read = None if read_input is output else read_input
        add_ptr = None if (addend is None or addend is output) else addend
        torch.library.wrap_triton(_project_subspace_steering_kernel)[(tokens,)](
            None if inplace else output, read, out, add_ptr, basis_2d, fused_read_basis, gain_ptr, token_scale,
            strength_ptr, 0.0 if tensor_strength else strength,
            output.stride(0), 0 if read is None else read.stride(0), out.stride(0),
            0 if add_ptr is None else add_ptr.stride(0),
            basis_2d.stride(0), fused_read_basis.stride(0), token_scale.stride(0),
            strength.stride(0) if tensor_strength and strength.numel() > 1 else 0,
            HIDDEN=hidden, READ_WIDTH=read_width, RANK=rank,
            HAS_STRENGTH=tensor_strength or strength != 0.0,
            STRENGTH_IS_TENSOR=tensor_strength, HAS_GAIN=gain_delta is not None,
            HAS_ADDEND=addend is not None,
            BLOCK_D=block_d, num_warps=num_warps,
        )
        return out
    return _project_subspace_steering_torch(
        output, basis_2d, strength, token_scale, gain_delta=gain_delta,
        read_input=read_input, read_basis=read_basis, addend=addend, inplace=inplace,
    )
