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
    """Attach the per-request steering scale parameter to text-forward graph input maps."""
    if not enabled:
        return ()
    max_scale = float(maximum)
    if not math.isfinite(max_scale) or max_scale <= 0.0:
        raise ValueError("steering scale maximum must be a finite positive float")
    steering_binding = c.binding(
        STEERING_BUFFER,
        p.CORE_PARAMETER,
        p.SUBMISSION_ROW,
        parameter=STEERING_PARAMETER,
    )
    for kind, kind_inputs in inputs.items():
        if kind in TEXT_FORWARD_GRAPH_KINDS:
            kind_inputs[STEERING_BUFFER] = steering_binding
    return (c.core_parameter(STEERING_PARAMETER, 0.0, minimum=0.0, maximum=max_scale),)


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


def validate_sidecar_metadata(raw_metadata: Mapping[str, str] | None) -> dict[str, str]:
    """Validate optional safetensors header metadata fields for steering sidecars."""
    metadata = dict(raw_metadata or {})
    if "read_site" in metadata and metadata["read_site"] not in ("pre_o_proj", "post_o_proj"):
        raise ValueError("steering read_site must be pre_o_proj or post_o_proj")
    version = metadata.get("schema_version")
    if version is not None and version not in ("1", "2"):
        raise ValueError("steering schema_version must be '1' or '2'")
    fmt = metadata.get("format")
    if fmt is not None and fmt not in ("flare-runtime-steering-v1", "flare-runtime-steering-v2"):
        raise ValueError("steering format must be flare-runtime-steering-v1 or flare-runtime-steering-v2")
    if fmt == "flare-runtime-steering-v2" and version is not None and version != "2":
        raise ValueError("flare-runtime-steering-v2 requires schema_version '2'")
    if fmt == "flare-runtime-steering-v1" and version is not None and version != "1":
        raise ValueError("flare-runtime-steering-v1 requires schema_version '1'")
    return metadata


def load_sidecar_metadata(raw_bytes: bytes) -> dict[str, str]:
    """Read the header of the same safetensors image used for weights and identity."""
    header_size = int.from_bytes(raw_bytes[:8], "little")
    return validate_sidecar_metadata(json.loads(raw_bytes[8:8 + header_size]).get("__metadata__"))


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
) -> tuple[Mapping[int, T], bytes]:
    """Load, hash, structurally validate, and parse per-layer steering sidecar tensors."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f"steering sidecar is not a file: {resolved}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).digest()
    tensors = load_safetensors(raw_bytes)
    if metadata is not None:
        metadata.update(load_sidecar_metadata(raw_bytes))
    if validate_metadata is not None:
        validate_metadata(metadata if metadata is not None else load_sidecar_metadata(raw_bytes))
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


def _validate_values(condition: torch.Tensor, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_matrix(tensor, shape, name):
    if tensor.shape != shape or tensor.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"{name} must be FP32 or BF16 with shape {shape}")
    _validate_values(torch.isfinite(tensor).all(), f"{name} must be finite")


@weight_container(("basis", "read_basis", "strength"))
@dataclass(frozen=True)
class LayerSteeringV2:
    """Replicated write directions and optional reduced-output read directions for one layer."""

    basis: torch.Tensor
    strength: float | torch.Tensor
    read_basis: torch.Tensor | None = None


@weight_container(("layers",))
@dataclass(frozen=True)
class SteeringSidecarV2:
    layers: Mapping[int, LayerSteeringV2]
    sha256: bytes

    @classmethod
    def load(cls, path: str | Path, device: torch.device, *, hidden_size: int,
             layer_count: int | None = None, label: str = "v2") -> SteeringSidecarV2:
        """Validate full-width CPU weights before allocating their persistent device copies."""
        metadata = {}
        effective = False

        def check_read_site(metadata):
            if metadata.get("read_site") == "pre_o_proj":
                raise ValueError("pre_o_proj steering is designed, not implemented; use post_o_proj")

        def store(value):
            tensor = persistent_empty(value.shape, torch.float32, device).copy_(value, non_blocking=False)
            record_numeric_tensor(tensor)
            return tensor

        def parse(layer, tensors):
            nonlocal effective
            prefix = f"layers.{layer}."
            basis = tensors[prefix + "basis"]
            if basis.ndim != 2 or not 1 <= basis.shape[0] <= MAX_SUBSPACE_RANK:
                raise ValueError(f"{prefix}basis requires [R,H] with 1 <= rank <= {MAX_SUBSPACE_RANK}")
            rank = basis.shape[0]
            _finite_matrix(basis, (rank, hidden_size), prefix + "basis")
            basis = basis.float()
            norms = basis.norm(dim=1)
            nonzero = norms != 0
            if (nonzero & ((norms - 1).abs() >= 2e-3)).any():
                raise ValueError(f"{prefix}basis rows must be zero or unit-norm")
            gram = basis @ basis.t()
            if (gram.fill_diagonal_(0).abs() >= 2e-3).any():
                raise ValueError(f"{prefix}basis rows must be orthogonal")

            strength = tensors[prefix + "strength"]
            if (strength.dtype != torch.float32 or strength.shape not in ((), (rank,))
                    or not torch.isfinite(strength).all() or (strength < 0).any()):
                raise ValueError(f"{prefix}strength must be a finite nonnegative FP32 scalar or [R]; "
                                 "negative-strength directions are invalid")
            if strength.ndim and (strength > 2.0).any():
                raise ValueError(f"{prefix}strength vector entries must be at most 2.0")
            if not nonzero.any() and (strength > 0).any():
                raise ValueError(f"layer {layer} has positive-strength directions with an all-zero basis")
            effective |= bool((nonzero & (strength > 0)).any())

            read = tensors.get(prefix + "read_basis")
            if read is not None:
                if read.ndim != 2 or read.shape[1] != hidden_size:
                    raise ValueError(f"{prefix}read_basis requires [R,{hidden_size}] for post_o_proj")
                _finite_matrix(read, (rank, hidden_size), prefix + "read_basis")
            return LayerSteeringV2(
                basis=store(basis), strength=store(strength) if strength.ndim else float(strength),
                read_basis=None if read is None else store(read),
            )

        layers, digest = load_sidecar_layers(
            path, re.compile(r"layers\.([0-9]+)\.([a-z_]+)\Z"), ("basis", "strength"), parse, label=label,
            layer_count=layer_count, optional_names=("read_basis",), metadata=metadata,
            validate_metadata=check_read_site,
        )
        if not effective:
            raise ValueError(f"{label} steering sidecar requires at least one positive-strength layer with a unit basis")
        return cls(layers, digest)


@triton.jit
def _project_subspace_steering_kernel(
    InPtr,
    OutPtr,
    BasisPtr,
    ReadBasisPtr,
    GainPtr,
    ScalePtr,
    StrengthPtr,
    strength,
    in_row_stride,
    out_row_stride,
    basis_row_stride,
    read_basis_row_stride,
    scale_row_stride,
    strength_stride,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    HAS_STRENGTH: tl.constexpr,
    STRENGTH_IS_TENSOR: tl.constexpr,
    HAS_GAIN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.load(ScalePtr + row * scale_row_stride).to(tl.float32)
    out_base = OutPtr + row * out_row_stride
    if InPtr is None:
        in_base = out_base
    else:
        in_base = InPtr + row * in_row_stride
    if s == 0.0:
        if InPtr is not None:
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
        for start in range(0, HIDDEN, BLOCK_D):
            cols = start + tl.arange(0, BLOCK_D)
            mask = cols < HIDDEN
            x = tl.load(in_base + cols, mask, other=0.0).to(tl.float32)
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
        tl.store(out_base + cols, x, mask)


def _fixed_rows(output: torch.Tensor) -> bool:
    return output.is_cuda or torch.compiler.is_compiling() or isinstance(output, torch._subclasses.FakeTensor)


@torch.compiler.allow_in_graph
def check_projection_storage(output: torch.Tensor, inputs: tuple[torch.Tensor, ...], message: str) -> None:
    # Dynamo cannot represent the Python bool returned by _overlaps. Check the bound
    # storage during tracing, before the mutating operation, without reading tensor data.
    if any(torch._C._overlaps(output, source) for source in inputs):
        raise ValueError(message)


def _check_read_input(output, read_input, width, inplace):
    if (read_input is None or read_input.shape != (output.shape[0], width) or width < 1
            or read_input.device != output.device or not read_input.is_floating_point()):
        raise ValueError("read_input must be floating point [M,D] matching read_basis on the output device")
    if inplace and read_input is not output:
        check_projection_storage(output, (read_input,),
                                 "in-place steering requires read_input not to overlap output unless they are identical")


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
    inplace: bool = True,
) -> torch.Tensor:
    fixed = _fixed_rows(output)
    if fixed:
        # Capture requires a fixed row count. Keep the original FP32 input intact until selection.
        scale = token_scale
        projected = output.float()
    else:
        out = output if inplace else output.clone(memory_format=torch.contiguous_format)
        rows = torch.nonzero(token_scale[:, 0], as_tuple=True)[0]
        if not rows.numel():
            return out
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
        return torch.where(scale != 0.0, steered, output, out=output if inplace else None)
    return out.index_copy_(0, rows, steered)


def project_subspace_steering(
    output: torch.Tensor,
    basis: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    gain_delta: torch.Tensor | None = None,
    read_input: torch.Tensor | None = None,
    read_basis: torch.Tensor | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Remove scaled projections from disposable activation rows, then apply optional gain.

    A layer strength can be bound as FP32[1] or FP32[R] to share a compiled forward
    across layers without specializing on its value. Use ``inplace=False`` if another
    consumer needs the original activations. Zero-scale rows retain their original bits,
    including signed zeros and NaN payloads.
    """
    if (read_input is None) != (read_basis is None):
        raise ValueError("read_input and read_basis must be supplied together")
    basis_2d = basis.unsqueeze(0) if basis.ndim == 1 else basis
    if (output.ndim != 2 or basis_2d.ndim != 2 or not basis_2d.shape[0] or basis_2d.shape[1] != output.shape[1]
            or token_scale.shape != (output.shape[0], 1) or token_scale.dtype != torch.float32
            or (gain_delta is not None and gain_delta.shape != (output.shape[1],))):
        raise ValueError("expected output [M,H], basis [R,H], FP32 scale [M,1] and optional gain [H]")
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
        if strength == 0.0 and gain_delta is None:
            return output
    if inplace:
        protected = [basis_2d, token_scale]
        if read_basis is not None:
            protected.append(read_basis)
        if tensor_strength:
            protected.append(strength)
        if gain_delta is not None:
            protected.append(gain_delta)
        check_projection_storage(output, tuple(protected),
                                 "in-place steering output must not overlap steering operands")

    fused_read = read_input is None or (
        read_input is output and read_basis.dtype == torch.float32 and read_basis.stride(1) == 1
    )
    if (output.device.type == "cuda" and output.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and output.stride(1) == 1 and basis_2d.dtype == torch.float32 and basis_2d.stride(1) == 1
            and rank in (1, 2, 3) and fused_read
            and (gain_delta is None or (gain_delta.dtype == torch.float32 and gain_delta.is_contiguous()))):
        tokens, hidden = output.shape
        out = output if inplace else torch.empty_like(output, memory_format=torch.contiguous_format)
        if tokens == 0 or hidden == 0:
            return out
        block_d = min(1024, triton.next_power_of_2(hidden))
        num_warps = 8 if block_d >= 1024 else 4
        gain_ptr = basis_2d if gain_delta is None else gain_delta
        strength_ptr = strength if tensor_strength else basis_2d
        fused_read_basis = basis_2d if read_basis is None else read_basis
        torch.library.wrap_triton(_project_subspace_steering_kernel)[(tokens,)](
            None if inplace else output, out, basis_2d, fused_read_basis, gain_ptr, token_scale,
            strength_ptr, 0.0 if tensor_strength else strength,
            output.stride(0), out.stride(0), basis_2d.stride(0), fused_read_basis.stride(0),
            token_scale.stride(0), strength.stride(0) if tensor_strength and strength.numel() > 1 else 0,
            HIDDEN=hidden, RANK=rank, HAS_STRENGTH=tensor_strength or strength != 0.0,
            STRENGTH_IS_TENSOR=tensor_strength, HAS_GAIN=gain_delta is not None,
            BLOCK_D=block_d, num_warps=num_warps,
        )
        return out
    return _project_subspace_steering_torch(
        output, basis_2d, strength, token_scale, gain_delta=gain_delta,
        read_input=read_input, read_basis=read_basis, inplace=inplace,
    )


@triton.jit
def _project_hc_mean_steering_kernel(
    InPtr,
    OutPtr,
    DirPtr,
    ScalePtr,
    StrengthPtr,
    strength,
    in_row_stride,
    in_copy_stride,
    out_row_stride,
    out_copy_stride,
    scale_row_stride,
    COPIES: tl.constexpr,
    HIDDEN: tl.constexpr,
    STRENGTH_IS_TENSOR: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.load(ScalePtr + row * scale_row_stride).to(tl.float32)
    out_row = OutPtr + row * out_row_stride
    in_c_stride = in_copy_stride.to(tl.int64)
    out_c_stride = out_copy_stride.to(tl.int64)
    if InPtr is None:
        in_row = out_row
    else:
        in_row = InPtr + row * in_row_stride
    if s == 0.0:
        if InPtr is not None:
            # Preserve disabled-row bits without converting NaN payloads or signed zeros.
            bits: tl.constexpr = tl.uint32 if OutPtr.dtype.element_ty == tl.float32 else tl.uint16
            for copy in tl.static_range(COPIES):
                src = (in_row + copy * in_c_stride).to(tl.pointer_type(bits))
                dst = (out_row + copy * out_c_stride).to(tl.pointer_type(bits))
                for start in range(0, HIDDEN, BLOCK_D):
                    cols = start + tl.arange(0, BLOCK_D)
                    mask = cols < HIDDEN
                    tl.store(dst + cols, tl.load(src + cols, mask, other=0), mask)
        return

    inv_copies: tl.constexpr = 1.0 / COPIES
    coeff = tl.full((), 0.0, tl.float32)
    for start in range(0, HIDDEN, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        mean = tl.load(in_row + cols, mask, other=0.0).to(tl.float32)
        for copy in tl.static_range(1, COPIES):
            mean += tl.load(in_row + copy * in_c_stride + cols, mask, other=0.0).to(tl.float32)
        mean *= inv_copies
        d = tl.load(DirPtr + cols, mask, other=0.0).to(tl.float32)
        coeff += tl.sum(mean * d, 0)
    if STRENGTH_IS_TENSOR:
        coeff *= s * tl.load(StrengthPtr).to(tl.float32)
    else:
        coeff *= s * tl.cast(strength, tl.float32)

    for start in range(0, HIDDEN, BLOCK_D):
        cols = start + tl.arange(0, BLOCK_D)
        mask = cols < HIDDEN
        delta = coeff * tl.load(DirPtr + cols, mask, other=0.0).to(tl.float32)
        for copy in tl.static_range(COPIES):
            x = tl.load(in_row + copy * in_c_stride + cols, mask, other=0.0).to(tl.float32)
            tl.store(out_row + copy * out_c_stride + cols, x - delta, mask)


def _project_hc_mean_steering_torch(
    folded: torch.Tensor,
    direction: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    copies = folded.shape[1]
    fixed = _fixed_rows(folded)
    if fixed:
        scale = token_scale
        projected = folded.float()
    else:
        out = folded if inplace else folded.clone(memory_format=torch.contiguous_format)
        rows = torch.nonzero(token_scale[:, 0], as_tuple=True)[0]
        if not rows.numel():
            return out
        scale = token_scale.index_select(0, rows)
        projected = folded.index_select(0, rows).float()
    if isinstance(strength, torch.Tensor) or strength != 0.0:
        d = direction.float()
        mean = projected[:, 0, :]
        for copy in range(1, copies):
            mean = mean + projected[:, copy, :]
        mean = mean * (1.0 / copies)
        coeff = (mean @ d).unsqueeze(1) * (scale * strength)
        projected = projected - (coeff * d.unsqueeze(0)).unsqueeze(1)
    steered = projected.to(folded.dtype)
    if fixed:
        return torch.where(scale.unsqueeze(-1) != 0.0, steered, folded, out=folded if inplace else None)
    return out.index_copy_(0, rows, steered)


def project_hc_mean_steering(
    folded: torch.Tensor,
    direction: torch.Tensor,
    strength: float | torch.Tensor,
    token_scale: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Project out the scaled direction component of the copy mean from all hyper-connection copies.

    Given ``folded`` with shape ``[T, C, H]`` (power-of-two ``C``), computes the copy mean
    ``h = mean_c(folded)`` in FP32 and subtracts ``(token_scale * strength) * (h . d) * d``
    from every copy, shifting the copy mean by the exact rank-1 term while preserving
    inter-copy differences. Zero-scale rows retain their original bits, including signed
    zeros and NaN payloads.
    """
    if (
        folded.ndim != 3
        or direction.ndim != 1
        or direction.shape[0] != folded.shape[2]
        or token_scale.shape != (folded.shape[0], 1)
        or token_scale.dtype != torch.float32
    ):
        raise ValueError("expected folded [T,C,H], direction [H], and FP32 token_scale [T,1]")
    tokens, copies, hidden = folded.shape
    if copies < 1 or (copies & (copies - 1)) != 0:
        raise ValueError(f"hyper-connection copy count must be a power of two, got {copies}")
    if direction.device != folded.device or token_scale.device != folded.device:
        raise ValueError("hyper-connection steering operands must reside on the same device as folded")
    tensor_strength = isinstance(strength, torch.Tensor)
    if tensor_strength:
        _check_strength(strength, 1, folded.device)
    else:
        strength = float(strength)
        if strength == 0.0:
            return folded
    if inplace:
        if (
            (copies > 1 and folded.stride(1) < hidden * folded.stride(2))
            or (tokens > 1 and folded.stride(0) < copies * folded.stride(1))
        ):
            raise ValueError("in-place hyper-connection steering requires non-overlapping rows and copies")
        protected = [direction, token_scale]
        if tensor_strength:
            protected.append(strength)
        check_projection_storage(
            folded,
            tuple(protected),
            "in-place hyper-connection steering output must not overlap steering operands",
        )

    if (
        folded.device.type == "cuda"
        and folded.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and folded.stride(2) == 1
        and direction.dtype == torch.float32
        and direction.is_contiguous()
        and copies <= 16
    ):
        out = folded if inplace else torch.empty_like(folded, memory_format=torch.contiguous_format)
        if tokens == 0 or hidden == 0:
            return out
        block_d = min(1024, triton.next_power_of_2(hidden))
        num_warps = 8 if block_d >= 1024 else 4
        strength_ptr = strength if tensor_strength else direction
        torch.library.wrap_triton(_project_hc_mean_steering_kernel)[(tokens,)](
            None if inplace else folded,
            out,
            direction,
            token_scale,
            strength_ptr,
            0.0 if tensor_strength else strength,
            out.stride(0) if inplace else folded.stride(0),
            out.stride(1) if inplace else folded.stride(1),
            out.stride(0),
            out.stride(1),
            token_scale.stride(0),
            COPIES=copies,
            HIDDEN=hidden,
            STRENGTH_IS_TENSOR=tensor_strength,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return out
    return _project_hc_mean_steering_torch(
        folded, direction, strength, token_scale, inplace=inplace,
    )
