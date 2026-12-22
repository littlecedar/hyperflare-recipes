# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused Triton wide-residual stream kernels for Mistral 5.

Implements Mistral 5's 3-stream static-logit wide residual architecture
(``num_residuals=3``, ``wide_embedding=False``, ``max_forget=0.1``) with
single-pass stream updates, dual pre-mixer/shortcut reads with RMSNorm, and
optional fused MXFP8 activation emission in b12x's canonical dense MMA scale
layout.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ignition.preparation.triton import launch_triton, prepare_triton


@dataclass(frozen=True)
class MXFP8Activation:
    """MXFP8 activation planes matching ``b12x.quantization.mxfp8.dense_rows_from_bases``."""

    values: torch.Tensor
    scale_rows: torch.Tensor
    scale_mma: torch.Tensor

    @property
    def bases(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.values, self.scale_rows, self.scale_mma)

    def as_mxfp8_rows(self):
        from b12x.quantization import mxfp8

        return mxfp8.dense_rows_from_bases(self.values, self.scale_rows, self.scale_mma)

    def rows(self, tokens: int) -> MXFP8Activation:
        if type(tokens) is not int or not 0 < tokens <= self.values.shape[0]:
            raise ValueError("MXFP8Activation rows exceed allocated capacity")
        from b12x.quantization import mxfp8

        hidden = int(self.values.shape[1])
        v_shape, r_shape, m_shape = mxfp8.dense_rows_storage_shapes(tokens, hidden)
        v_n = 1
        for d in v_shape:
            v_n *= d
        r_n = 1
        for d in r_shape:
            r_n *= d
        m_n = 1
        for d in m_shape:
            m_n *= d
        return MXFP8Activation(
            values=self.values.view(-1)[:v_n].view(v_shape),
            scale_rows=self.scale_rows.view(-1)[:r_n].view(r_shape),
            scale_mma=self.scale_mma.view(-1)[:m_n].view(m_shape),
        )


def allocate_mxfp8_activation(
    tokens: int,
    hidden: int,
    device: torch.device | str,
    *,
    allocator=None,
    scale_mma_allocator=None,
) -> MXFP8Activation:
    """Allocate contiguous MXFP8 activation buffers compatible with ``QuantizedProjection``.

    Zero-initializes ``scale_mma`` when ``tokens`` is not 128-aligned so padded M-tail
    rows cannot contain reclaimed UE8M0 NaN (0xFF) bytes.
    """
    from b12x.quantization import mxfp8

    n_tokens = int(tokens)
    values_shape, row_shape, mma_shape = mxfp8.dense_rows_storage_shapes(n_tokens, int(hidden))
    make = (lambda shape, dtype: torch.empty(shape, dtype=dtype, device=device)) if allocator is None else allocator
    make_scale_mma = make if scale_mma_allocator is None else scale_mma_allocator
    scale_mma = make_scale_mma(mma_shape, torch.uint8)
    if n_tokens % 128 != 0 and scale_mma.device.type != "meta":
        scale_mma.zero_()
    return MXFP8Activation(
        values=make(values_shape, torch.float8_e4m3fn),
        scale_rows=make(row_shape, torch.uint8),
        scale_mma=scale_mma,
    )


def should_emit_fused_mxfp8(
    tokens: int,
    *,
    activation_mode: str,
    session=None,
    device: torch.device | str | None = None,
) -> bool:
    """Return whether dense MXFP8 producers should fuse MXFP8 activation quantization.

    In ``auto`` mode on SM120/SM121, ``b12x`` selects single-launch BF16-activation
    A16 kernels below ``SWIGLU_QUANT_MIN_AUTO_ROWS`` (29) without quantizing activations.
    Gating fused MXFP8 emission to ``tokens >= SWIGLU_QUANT_MIN_AUTO_ROWS`` (or explicit
    quantized activations via ``activation_mode="quantized"`` or
    ``session.native_dense_activations``) preserves the A16 path at small batch sizes
    and avoids padded 128-row scale stores.
    """
    from hyperflare_recipes.components import sm103_projection
    from hyperflare_recipes.components.dense_epilogues import SWIGLU_QUANT_MIN_AUTO_ROWS

    if activation_mode == "a16":
        return False
    if device is not None and sm103_projection.is_sm103(device):
        return False
    if activation_mode == "quantized":
        return True
    if activation_mode == "auto":
        if bool(getattr(session, "native_dense_activations", False)):
            return True
        return int(tokens) >= SWIGLU_QUANT_MIN_AUTO_ROWS
    raise ValueError(f"Unsupported activation_mode: {activation_mode!r}")


@triton.jit
def _expand_embedding_kernel(
    x_ptr,
    out_ptr,
    x_row_stride,
    out_row_stride,
    out_stream_stride,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    base = out_ptr + row * out_row_stride
    for s in tl.static_range(NUM_STREAMS):
        tl.store(base + s * out_stream_stride + cols, x, mask=mask)


@triton.jit
def _write_stream_kernel(
    streams_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    out_ptr,
    streams_row_stride,
    streams_stream_stride,
    update_row_stride,
    extra_update_row_stride,
    out_row_stride,
    out_stream_stride,
    max_forget,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    update = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    if EXTRA_UPDATE:
        update += tl.load(
            extra_update_ptr + row * extra_update_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    in_base = streams_ptr + row * streams_row_stride
    out_base = out_ptr + row * out_row_stride
    for s in tl.static_range(NUM_STREAMS):
        r = tl.load(in_base + s * streams_stream_stride + cols, mask=mask, other=0.0)
        w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
        ret_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
        write = tl.sigmoid(w_logit) * 2.0
        retention = tl.fma(tl.sigmoid(-ret_logit), -max_forget, 1.0)
        updated = tl.fma(update, write, r.to(tl.float32) * retention).to(r.dtype)
        tl.store(out_base + s * out_stream_stride + cols, updated, mask=mask)


@triton.jit
def _store_padded_mxfp8_row(
    scale_mma_ptr,
    row,
    K_TILES: tl.constexpr,
    SF_GROUPS: tl.constexpr,
):
    groups = tl.arange(0, SF_GROUPS)
    group_mask = groups < (K_TILES * 4)
    sf_offs = (
        (row // 128) * (K_TILES * 512)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (groups % 4)
    )
    pad_u8 = tl.full((SF_GROUPS,), 127, dtype=tl.uint8)
    tl.store(scale_mma_ptr + sf_offs, pad_u8, mask=group_mask)


@triton.jit
def _rms_norm_and_store(
    mix,
    weight_ptr,
    out_ptr,
    q_ptr,
    scale_rows_ptr,
    scale_mma_ptr,
    row,
    cols,
    mask,
    out_row_stride,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_TILES: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    # Round stream mixture to weight dtype before RMSNorm to match norm(read(streams)).
    x = mix.to(w.dtype).to(tl.float32)
    variance = libdevice.div_rn(tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32))
    out = (x * libdevice.rsqrt(variance + eps) * w.to(tl.float32)).to(w.dtype)
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)
    if QUANTIZE:
        num_groups: tl.constexpr = BLOCK_SIZE // 32
        groups = tl.arange(0, num_groups)
        offs = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
        y = tl.reshape(out.to(tl.float32), (num_groups, 32))
        amax = tl.max(tl.abs(y), axis=1)
        scaled_max = libdevice.div_rn(amax, 448.0)
        bits = scaled_max.to(tl.int32, bitcast=True)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.where(amax == 0.0, 127, tl.minimum(exponent + round_up.to(tl.int32), 254))
        inv_bits = tl.where(e8m0 == 254, 0x00400000, (254 - e8m0) << 23)
        inv_scale = tl.where(amax == 0.0, 0.0, inv_bits.to(tl.float32, bitcast=True))
        q = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * HIDDEN_SIZE + offs,
            q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=offs < HIDDEN_SIZE,
        )
        sf_k: tl.constexpr = HIDDEN_SIZE // 32
        e8m0_u8 = tl.where(groups < sf_k, e8m0, 127).to(tl.uint8)
        tl.store(scale_rows_ptr + row * sf_k + groups, e8m0_u8, mask=groups < sf_k)
        sf_offs = (
            (row // 128) * (K_TILES * 512)
            + (groups // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + (groups % 4)
        )
        tl.store(scale_mma_ptr + sf_offs, e8m0_u8, mask=groups < (K_TILES * 4))


@triton.jit
def _glp_project_read(
    mix,
    direction_ptr,
    strength_ptr,
    scale,
    cols,
    mask,
    HIDDEN_SIZE: tl.constexpr,
    GLP_RANK: tl.constexpr,
):
    """Project one learned wide-residual read in FP32 before RMSNorm."""
    working = mix
    for row_idx in tl.static_range(GLP_RANK):
        unit = tl.load(
            direction_ptr + row_idx * HIDDEN_SIZE + cols, mask=mask, other=0.0
        ).to(tl.float32)
        alpha = scale * tl.load(strength_ptr + row_idx).to(tl.float32)
        coefficient = tl.sum(working * unit, 0)
        working = working - (alpha * coefficient) * unit
    return working


@triton.jit(do_not_specialize=["num_tokens"])
def _wide_write_read_rms_norm_kernel(
    streams_ptr,
    read_logit1_ptr,
    weight1_ptr,
    out1_ptr,
    q1_ptr,
    scale_rows1_ptr,
    scale_mma1_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    q2_ptr,
    scale_rows2_ptr,
    scale_mma2_ptr,
    update_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    new_streams_ptr,
    num_tokens,
    streams_row_stride,
    streams_stream_stride,
    new_streams_row_stride,
    new_streams_stream_stride,
    out1_row_stride,
    out2_row_stride,
    update_row_stride,
    extra_update_row_stride,
    eps1,
    eps2,
    max_forget,
    glp_direction_ptr,
    glp_strength_ptr,
    glp_scale_ptr,
    glp_scale_row_stride,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    K_TILES: tl.constexpr,
    STORE_NORMED1: tl.constexpr,
    QUANTIZE1: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    QUANTIZE2: tl.constexpr,
    WRITE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    HAS_GLP: tl.constexpr,
    GLP_RANK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        if QUANTIZE1:
            _store_padded_mxfp8_row(scale_mma1_ptr, row, K_TILES, BLOCK_SIZE // 32)
        if QUANTIZE2:
            _store_padded_mxfp8_row(scale_mma2_ptr, row, K_TILES, BLOCK_SIZE // 32)
        return

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    in_base = streams_ptr + row * streams_row_stride
    out_base = new_streams_ptr + row * new_streams_row_stride

    if WRITE:
        update = tl.load(update_ptr + row * update_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
        if EXTRA_UPDATE:
            update += tl.load(
                extra_update_ptr + row * extra_update_row_stride + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)

    mix1 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(in_base + s * streams_stream_stride + cols, mask=mask, other=0.0)
        if WRITE:
            w_logit = tl.load(write_logit_ptr + s).to(tl.float32)
            ret_logit = tl.load(retention_logit_ptr + s).to(tl.float32)
            write = tl.sigmoid(w_logit) * 2.0
            retention = tl.fma(tl.sigmoid(-ret_logit), -max_forget, 1.0)
            x = tl.fma(update, write, x.to(tl.float32) * retention).to(x.dtype)
            tl.store(out_base + s * new_streams_stream_stride + cols, x, mask=mask)
        logit1 = tl.load(read_logit1_ptr + s).to(tl.float32)
        factor1 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit1))
        mix1 = tl.fma(factor1.to(x.dtype).to(tl.float32), x.to(tl.float32), mix1)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = libdevice.div_rn(tl.full([], 1.0, tl.float32), 1.0 + libdevice.exp(-logit2))
            mix2 = tl.fma(factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2)

    if HAS_GLP:
        glp_scale = tl.load(glp_scale_ptr + row * glp_scale_row_stride).to(tl.float32)
        if glp_scale != 0.0:
            mix1 = _glp_project_read(
                mix1,
                glp_direction_ptr,
                glp_strength_ptr,
                glp_scale,
                cols,
                mask,
                HIDDEN_SIZE,
                GLP_RANK,
            )
            if READ2:
                mix2 = _glp_project_read(
                    mix2,
                    glp_direction_ptr,
                    glp_strength_ptr,
                    glp_scale,
                    cols,
                    mask,
                    HIDDEN_SIZE,
                    GLP_RANK,
                )

    _rms_norm_and_store(
        mix1,
        weight1_ptr,
        out1_ptr,
        q1_ptr,
        scale_rows1_ptr,
        scale_mma1_ptr,
        row,
        cols,
        mask,
        out1_row_stride,
        eps1,
        HIDDEN_SIZE,
        BLOCK_SIZE,
        K_TILES,
        STORE_NORMED1,
        QUANTIZE1,
    )
    if READ2:
        _rms_norm_and_store(
            mix2,
            weight2_ptr,
            out2_ptr,
            q2_ptr,
            scale_rows2_ptr,
            scale_mma2_ptr,
            row,
            cols,
            mask,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
            BLOCK_SIZE,
            K_TILES,
            STORE_NORMED2,
            QUANTIZE2,
        )


def _validate_streams(streams: torch.Tensor) -> tuple[int, int, int, int, int]:
    """Validate ``[T, S, H]`` residual streams and return ``(T, S, H, row_stride, stream_stride)``."""
    if streams.ndim != 3:
        raise ValueError(f"Wide residual streams must have shape [T, S, H], got {tuple(streams.shape)}")
    if streams.stride(2) != 1:
        raise ValueError(f"Wide residual streams must be contiguous in hidden dim, got stride {streams.stride()}")
    tokens, num_streams, hidden = (int(d) for d in streams.shape)
    return tokens, num_streams, hidden, int(streams.stride(0)), int(streams.stride(1))


def _num_warps_for_block(block_size: int, tokens: int = 1) -> int:
    if block_size >= 4096 and tokens >= 1024:
        return 32
    return min(max(block_size // 256, 4), 16)


_GLP_MAX_RANK = 3


def _validate_glp_read(
    direction: torch.Tensor | None,
    strength: torch.Tensor | None,
    scale: torch.Tensor | None,
    *,
    tokens: int,
    hidden: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Validate an optional pre-RMSNorm GLP read projection and return its contiguous operands."""
    if direction is None and strength is None and scale is None:
        return None
    if direction is None or strength is None or scale is None:
        raise ValueError("GLP read steering requires glp_direction, glp_strength, and glp_scale together")
    if (
        direction.ndim != 2
        or not 1 <= direction.shape[0] <= _GLP_MAX_RANK
        or direction.shape[1] != hidden
        or direction.dtype != torch.float32
        or direction.device != device
        or not direction.is_contiguous()
    ):
        raise ValueError(
            f"glp_direction must be contiguous FP32 [R,{hidden}] with 1 <= R <= {_GLP_MAX_RANK} "
            "on the stream device"
        )
    rank = int(direction.shape[0])
    if (
        strength.dtype != torch.float32
        or strength.shape != (rank,)
        or strength.device != device
        or not strength.is_contiguous()
    ):
        raise ValueError(f"glp_strength must be contiguous FP32[{rank}] on the stream device")
    if (
        scale.dtype != torch.float32
        or scale.ndim != 2
        or scale.shape != (tokens, 1)
        or scale.device != device
        or not scale.is_contiguous()
    ):
        raise ValueError(f"glp_scale must be contiguous FP32 {(tokens, 1)} on the stream device")
    return direction, strength, scale


def expand_embedding(
    x: torch.Tensor,
    num_streams: int = 3,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Broadcast token embeddings ``[T, H]`` into ``[T, num_streams, H]`` residual streams."""
    if x.ndim != 2 or x.stride(1) != 1:
        raise ValueError(f"expand_embedding requires [T, H] row-contiguous input, got {tuple(x.shape)} stride={x.stride()}")
    tokens, hidden = int(x.shape[0]), int(x.shape[1])
    if out is None:
        out = torch.empty((tokens, num_streams, hidden), dtype=x.dtype, device=x.device)
    else:
        if out.shape != (tokens, num_streams, hidden) or out.dtype != x.dtype or out.device != x.device or out.stride(2) != 1:
            raise ValueError("expand_embedding output must match [T, num_streams, H], dtype, device, and unit last stride")
    if tokens == 0:
        return out
    if not x.is_cuda:
        out.copy_(x.unsqueeze(1).expand(tokens, num_streams, hidden))
        return out
    block_size = triton.next_power_of_2(hidden)
    grid = (tokens, 1, 1)
    options = dict(
        HIDDEN_SIZE=hidden,
        NUM_STREAMS=num_streams,
        BLOCK_SIZE=block_size,
        num_warps=_num_warps_for_block(block_size, tokens),
    )
    args = (x, out, x.stride(0), out.stride(0), out.stride(1))
    if torch.compiler.is_compiling():
        launch_triton(_expand_embedding_kernel, None, args, grid, **options)
    else:
        _expand_embedding_kernel[grid](*args, **options)
    return out


def write_stream(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update wide residual streams: ``R_s <- (1 - max_forget * sigmoid(-rho_s)) * R_s + 2 * sigmoid(w_s) * u``."""
    tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
    if update.shape != (tokens, hidden) or update.stride(1) != 1:
        raise ValueError(f"update must have shape {(tokens, hidden)} with stride(-1)==1, got {tuple(update.shape)}")
    if extra_update is not None and (extra_update.shape != (tokens, hidden) or extra_update.stride(1) != 1):
        raise ValueError(f"extra_update must have shape {(tokens, hidden)} with stride(-1)==1")
    if write_logit.shape != (num_streams,) or retention_logit.shape != (num_streams,):
        raise ValueError(f"write_logit and retention_logit must have shape {(num_streams,)}")
    if out is None:
        out = torch.empty((tokens, num_streams, hidden), dtype=streams.dtype, device=streams.device)
    else:
        if out.shape != streams.shape or out.dtype != streams.dtype or out.device != streams.device or out.stride(2) != 1:
            raise ValueError("write_stream output must match streams geometry, dtype, device, and unit last stride")
    if tokens == 0:
        return out
    if not streams.is_cuda:
        u = update.float()
        if extra_update is not None:
            u = u + extra_update.float()
        write = (2.0 * torch.sigmoid(write_logit.float())).view(1, num_streams, 1)
        retention = (1.0 - float(max_forget) * torch.sigmoid(-retention_logit.float())).view(1, num_streams, 1)
        out.copy_((streams.float() * retention + u.unsqueeze(1) * write).to(streams.dtype))
        return out

    block_size = triton.next_power_of_2(hidden)
    grid = (tokens, 1, 1)
    options = dict(
        HIDDEN_SIZE=hidden,
        NUM_STREAMS=num_streams,
        BLOCK_SIZE=block_size,
        EXTRA_UPDATE=extra_update is not None,
        num_warps=_num_warps_for_block(block_size, tokens),
        enable_fp_fusion=False,
    )
    args = (
        streams,
        update,
        update if extra_update is None else extra_update,
        write_logit.contiguous(),
        retention_logit.contiguous(),
        out,
        row_stride,
        stream_stride,
        update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        out.stride(0),
        out.stride(1),
        float(max_forget),
    )
    if torch.compiler.is_compiling():
        launch_triton(_write_stream_kernel, None, args, grid, **options)
    else:
        _write_stream_kernel[grid](*args, **options)
    return out


def _launch_fused_wide(
    streams: torch.Tensor,
    read_logit_1: torch.Tensor,
    norm_weight_1: torch.Tensor,
    *,
    eps_1: float = 1e-5,
    store_normed_1: bool = True,
    emit_mxfp8_1: bool = False,
    out_1: torch.Tensor | None = None,
    mxfp8_out_1: MXFP8Activation | None = None,
    read_logit_2: torch.Tensor | None = None,
    norm_weight_2: torch.Tensor | None = None,
    eps_2: float = 1e-5,
    store_normed_2: bool = True,
    emit_mxfp8_2: bool = False,
    out_2: torch.Tensor | None = None,
    mxfp8_out_2: MXFP8Activation | None = None,
    update: torch.Tensor | None = None,
    extra_update: torch.Tensor | None = None,
    write_logit: torch.Tensor | None = None,
    retention_logit: torch.Tensor | None = None,
    max_forget: float = 0.1,
    out_streams: torch.Tensor | None = None,
    glp_direction: torch.Tensor | None = None,
    glp_strength: torch.Tensor | None = None,
    glp_scale: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    MXFP8Activation | None,
    torch.Tensor | None,
    MXFP8Activation | None,
]:
    tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
    glp = _validate_glp_read(
        glp_direction,
        glp_strength,
        glp_scale,
        tokens=tokens,
        hidden=hidden,
        device=streams.device,
    )
    write = update is not None
    read2 = read_logit_2 is not None
    if read2 and norm_weight_2 is None:
        raise ValueError("read_logit_2 requires norm_weight_2")
    if write and (write_logit is None or retention_logit is None):
        raise ValueError("write requires write_logit and retention_logit")
    if norm_weight_1.shape != (hidden,) or not norm_weight_1.is_contiguous():
        raise ValueError(f"norm_weight_1 must be contiguous with shape {(hidden,)}")
    if read_logit_1.shape != (num_streams,):
        raise ValueError(f"read_logit_1 must have shape {(num_streams,)}")
    if read2:
        assert norm_weight_2 is not None
        if norm_weight_2.shape != (hidden,) or not norm_weight_2.is_contiguous():
            raise ValueError(f"norm_weight_2 must be contiguous with shape {(hidden,)}")
        if read_logit_2.shape != (num_streams,):
            raise ValueError(f"read_logit_2 must have shape {(num_streams,)}")
    if (emit_mxfp8_1 or (read2 and emit_mxfp8_2)) and hidden % 32 != 0:
        raise ValueError(f"MXFP8 emission requires hidden divisible by 32, got {hidden}")
    if (emit_mxfp8_1 or (read2 and emit_mxfp8_2)) and norm_weight_1.dtype != torch.bfloat16:
        raise ValueError("MXFP8 emission requires BF16 norm weights")

    new_streams = streams
    if write:
        assert update is not None
        if update.shape != (tokens, hidden) or update.stride(1) != 1:
            raise ValueError(f"update must have shape {(tokens, hidden)} with stride(-1)==1")
        if extra_update is not None and (extra_update.shape != (tokens, hidden) or extra_update.stride(1) != 1):
            raise ValueError(f"extra_update must have shape {(tokens, hidden)} with stride(-1)==1")
        new_streams = (
            torch.empty((tokens, num_streams, hidden), dtype=streams.dtype, device=streams.device)
            if out_streams is None
            else out_streams
        )

    res_out_1: torch.Tensor | None = None
    if store_normed_1:
        res_out_1 = (
            torch.empty((tokens, hidden), dtype=norm_weight_1.dtype, device=streams.device)
            if out_1 is None
            else out_1
        )
    res_mx_1: MXFP8Activation | None = None
    if emit_mxfp8_1:
        res_mx_1 = allocate_mxfp8_activation(tokens, hidden, streams.device) if mxfp8_out_1 is None else mxfp8_out_1

    res_out_2: torch.Tensor | None = None
    res_mx_2: MXFP8Activation | None = None
    if read2:
        assert norm_weight_2 is not None
        if store_normed_2:
            res_out_2 = (
                torch.empty((tokens, hidden), dtype=norm_weight_2.dtype, device=streams.device)
                if out_2 is None
                else out_2
            )
        if emit_mxfp8_2:
            res_mx_2 = allocate_mxfp8_activation(tokens, hidden, streams.device) if mxfp8_out_2 is None else mxfp8_out_2

    if tokens == 0:
        return new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2

    if not streams.is_cuda:
        if write:
            assert update is not None and write_logit is not None and retention_logit is not None
            new_streams = write_stream(
                streams, update, write_logit, retention_logit,
                max_forget=max_forget, extra_update=extra_update, out=new_streams,
            )
        if emit_mxfp8_1 or (read2 and emit_mxfp8_2):
            raise RuntimeError("Fused MXFP8 activation emission requires a CUDA device")

        def _cpu_read_norm(r_logit: torch.Tensor, w: torch.Tensor, eps: float, dst: torch.Tensor) -> None:
            factors = torch.sigmoid(r_logit.float()).to(new_streams.dtype).view(1, num_streams, 1)
            mix = (new_streams * factors).sum(dim=1)
            if glp is not None:
                direction, strength, scale = glp
                scale_rows = scale[:tokens, 0]
                active = torch.nonzero(scale_rows != 0.0, as_tuple=False).flatten()
                if active.numel():
                    fp32_factors = torch.sigmoid(r_logit.float()).to(new_streams.dtype).float().view(
                        1, num_streams, 1
                    )
                    working = (new_streams.index_select(0, active).float() * fp32_factors).sum(dim=1)
                    active_scale = scale_rows.index_select(0, active).unsqueeze(1)
                    for row_idx in range(int(direction.shape[0])):
                        unit = direction[row_idx].float()
                        coefficient = (working * unit).sum(dim=-1, keepdim=True)
                        alpha = active_scale * strength[row_idx].float()
                        working = working - (alpha * coefficient) * unit
                    steered = working.to(mix.dtype)
                    mix = mix.clone()
                    mix.index_copy_(0, active, steered)
            mix = mix.to(w.dtype).float()
            inv = torch.rsqrt(mix.square().mean(dim=-1, keepdim=True) + eps)
            dst.copy_((mix * inv * w.float()).to(w.dtype))

        if res_out_1 is not None:
            _cpu_read_norm(read_logit_1, norm_weight_1, eps_1, res_out_1)
        if read2 and res_out_2 is not None:
            assert read_logit_2 is not None and norm_weight_2 is not None
            _cpu_read_norm(read_logit_2, norm_weight_2, eps_2, res_out_2)
        return new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2

    quantize2 = bool(read2 and emit_mxfp8_2)
    num_rows = ((tokens + 127) // 128) * 128 if (emit_mxfp8_1 or quantize2) else tokens
    block_size = triton.next_power_of_2(hidden)
    k_tiles = (hidden + 127) // 128

    dummy = streams
    rl1 = read_logit_1.contiguous()
    rl2 = rl1 if read_logit_2 is None else read_logit_2.contiguous()
    w2 = norm_weight_1 if norm_weight_2 is None else norm_weight_2
    wl = rl1 if write_logit is None else write_logit.contiguous()
    retl = rl1 if retention_logit is None else retention_logit.contiguous()

    args = (
        streams,
        rl1,
        norm_weight_1,
        dummy if res_out_1 is None else res_out_1,
        dummy if res_mx_1 is None else res_mx_1.values,
        dummy if res_mx_1 is None else res_mx_1.scale_rows,
        dummy if res_mx_1 is None else res_mx_1.scale_mma,
        rl2,
        w2,
        dummy if res_out_2 is None else res_out_2,
        dummy if res_mx_2 is None else res_mx_2.values,
        dummy if res_mx_2 is None else res_mx_2.scale_rows,
        dummy if res_mx_2 is None else res_mx_2.scale_mma,
        dummy if update is None else update,
        dummy if extra_update is None else extra_update,
        wl,
        retl,
        new_streams,
        tokens,
        row_stride,
        stream_stride,
        new_streams.stride(0),
        new_streams.stride(1),
        0 if res_out_1 is None else res_out_1.stride(0),
        0 if res_out_2 is None else res_out_2.stride(0),
        0 if update is None else update.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        float(eps_1),
        float(eps_2),
        float(max_forget) if write else 0.0,
        streams if glp is None else glp[0],
        streams if glp is None else glp[1],
        streams if glp is None else glp[2],
        0 if glp is None else int(glp[2].stride(0)),
    )
    options = dict(
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden,
        BLOCK_SIZE=block_size,
        K_TILES=k_tiles,
        STORE_NORMED1=store_normed_1,
        QUANTIZE1=emit_mxfp8_1,
        READ2=read2,
        STORE_NORMED2=bool(read2 and store_normed_2),
        QUANTIZE2=quantize2,
        WRITE=write,
        EXTRA_UPDATE=extra_update is not None,
        HAS_GLP=glp is not None,
        GLP_RANK=1 if glp is None else int(glp[0].shape[0]),
        num_warps=_num_warps_for_block(block_size, tokens),
        enable_fp_fusion=False,
    )
    grid = (num_rows, 1, 1)
    if torch.compiler.is_compiling():
        launch_triton(_wide_write_read_rms_norm_kernel, None, args, grid, **options)
    else:
        _wide_write_read_rms_norm_kernel[grid](*args, **options)
    return new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2


def read_rms_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    emit_mxfp8: bool = False,
    store_normed: bool = True,
    out: torch.Tensor | None = None,
    mxfp8_out: MXFP8Activation | None = None,
    glp_direction: torch.Tensor | None = None,
    glp_strength: torch.Tensor | None = None,
    glp_scale: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor | None, MXFP8Activation]:
    """Read ``sum_s sigmoid(r_s) * R_s`` and apply RMSNorm, with optional fused MXFP8 output.

    Returns the BF16 normalized tensor when ``emit_mxfp8=False``, or
    ``(normed_bf16_or_none, mxfp8_activation)`` when ``emit_mxfp8=True``.
    """
    _, out_1, mx_1, _, _ = _launch_fused_wide(
        streams,
        read_logit,
        norm_weight,
        eps_1=eps,
        store_normed_1=store_normed,
        emit_mxfp8_1=emit_mxfp8,
        out_1=out,
        mxfp8_out_1=mxfp8_out,
        glp_direction=glp_direction,
        glp_strength=glp_strength,
        glp_scale=glp_scale,
    )
    if emit_mxfp8:
        assert mx_1 is not None
        return out_1, mx_1
    assert out_1 is not None
    return out_1


def readout_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    glp_direction: torch.Tensor | None = None,
    glp_strength: torch.Tensor | None = None,
    glp_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Final ``wide_residual_readout`` + ``norm.weight`` collapse ``[T, 3, H] -> [T, H]`` BF16."""
    result = read_rms_norm(
        streams,
        read_logit,
        norm_weight,
        eps=eps,
        emit_mxfp8=False,
        store_normed=True,
        out=out,
        glp_direction=glp_direction,
        glp_strength=glp_strength,
        glp_scale=glp_scale,
    )
    assert isinstance(result, torch.Tensor)
    return result


def write_and_dual_read_norm(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    read_logit_1: torch.Tensor,
    norm_weight_1: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
    eps_1: float = 1e-5,
    store_normed_1: bool = True,
    emit_mxfp8_1: bool = False,
    read_logit_2: torch.Tensor | None = None,
    norm_weight_2: torch.Tensor | None = None,
    eps_2: float = 1e-5,
    store_normed_2: bool = True,
    emit_mxfp8_2: bool = False,
    out_streams: torch.Tensor | None = None,
    out_1: torch.Tensor | None = None,
    mxfp8_out_1: MXFP8Activation | None = None,
    out_2: torch.Tensor | None = None,
    mxfp8_out_2: MXFP8Activation | None = None,
    glp_direction: torch.Tensor | None = None,
    glp_strength: torch.Tensor | None = None,
    glp_scale: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor | None, MXFP8Activation | None],
    tuple[torch.Tensor | None, MXFP8Activation | None] | None,
]:
    """Fused stream write plus one or two ``read + RMSNorm (+ MXFP8 quant)`` passes.

    For Shortcut MoE blocks, supplies both the mixer input (read 1) and the
    shortcut routed-MoE input (read 2) in a single pass over the 3-stream
    residual tensor. Passing ``update=None`` performs a pure dual read without
    modifying streams.

    Returns ``(new_streams, (out_1, mx_1), (out_2, mx_2) | None)``.
    """
    new_streams, res_out_1, res_mx_1, res_out_2, res_mx_2 = _launch_fused_wide(
        streams,
        read_logit_1,
        norm_weight_1,
        eps_1=eps_1,
        store_normed_1=store_normed_1,
        emit_mxfp8_1=emit_mxfp8_1,
        out_1=out_1,
        mxfp8_out_1=mxfp8_out_1,
        read_logit_2=read_logit_2,
        norm_weight_2=norm_weight_2,
        eps_2=eps_2,
        store_normed_2=store_normed_2,
        emit_mxfp8_2=emit_mxfp8_2,
        out_2=out_2,
        mxfp8_out_2=mxfp8_out_2,
        update=update,
        extra_update=extra_update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        max_forget=max_forget,
        out_streams=out_streams,
        glp_direction=glp_direction,
        glp_strength=glp_strength,
        glp_scale=glp_scale,
    )
    second = (res_out_2, res_mx_2) if read_logit_2 is not None else None
    return new_streams, (res_out_1, res_mx_1), second


class PreparedWideWriteDualRead:
    """Prepared Triton wrapper for fixed-capacity CUDA graph capture of wide-residual transitions."""

    def __init__(
        self,
        streams: torch.Tensor,
        read_logit_1: torch.Tensor,
        norm_weight_1: torch.Tensor,
        *,
        update: torch.Tensor | None = None,
        extra_update: torch.Tensor | None = None,
        write_logit: torch.Tensor | None = None,
        retention_logit: torch.Tensor | None = None,
        max_forget: float = 0.1,
        eps_1: float = 1e-5,
        store_normed_1: bool = True,
        emit_mxfp8_1: bool = False,
        read_logit_2: torch.Tensor | None = None,
        norm_weight_2: torch.Tensor | None = None,
        eps_2: float = 1e-5,
        store_normed_2: bool = True,
        emit_mxfp8_2: bool = False,
        glp_direction: torch.Tensor | None = None,
        glp_strength: torch.Tensor | None = None,
        glp_scale: torch.Tensor | None = None,
    ) -> None:
        tokens, num_streams, hidden, row_stride, stream_stride = _validate_streams(streams)
        self.tokens = tokens
        self.num_streams = num_streams
        self.hidden = hidden
        self.write = update is not None
        self.extra_update = extra_update is not None
        self.read2 = read_logit_2 is not None
        self.max_forget = float(max_forget)
        self.eps_1 = float(eps_1)
        self.eps_2 = float(eps_2)
        self.store_normed_1 = bool(store_normed_1)
        self.emit_mxfp8_1 = bool(emit_mxfp8_1)
        self.store_normed_2 = bool(self.read2 and store_normed_2)
        self.emit_mxfp8_2 = bool(self.read2 and emit_mxfp8_2)
        self.glp = _validate_glp_read(
            glp_direction,
            glp_strength,
            glp_scale,
            tokens=tokens,
            hidden=hidden,
            device=streams.device,
        )

        self.read_logit_1 = read_logit_1.contiguous()
        self.norm_weight_1 = norm_weight_1.contiguous()
        self.read_logit_2 = self.read_logit_1 if read_logit_2 is None else read_logit_2.contiguous()
        self.norm_weight_2 = self.norm_weight_1 if norm_weight_2 is None else norm_weight_2.contiguous()
        self.write_logit = self.read_logit_1 if write_logit is None else write_logit.contiguous()
        self.retention_logit = self.read_logit_1 if retention_logit is None else retention_logit.contiguous()

        num_rows = ((tokens + 127) // 128) * 128 if (self.emit_mxfp8_1 or self.emit_mxfp8_2) else tokens
        block_size = triton.next_power_of_2(hidden)
        k_tiles = (hidden + 127) // 128
        self.grid = (num_rows, 1, 1)
        self.options = dict(
            NUM_STREAMS=num_streams,
            HIDDEN_SIZE=hidden,
            BLOCK_SIZE=block_size,
            K_TILES=k_tiles,
            STORE_NORMED1=self.store_normed_1,
            QUANTIZE1=self.emit_mxfp8_1,
            READ2=self.read2,
            STORE_NORMED2=self.store_normed_2,
            QUANTIZE2=self.emit_mxfp8_2,
            WRITE=self.write,
            EXTRA_UPDATE=self.extra_update,
            HAS_GLP=self.glp is not None,
            GLP_RANK=1 if self.glp is None else int(self.glp[0].shape[0]),
            num_warps=_num_warps_for_block(block_size, tokens),
            enable_fp_fusion=False,
        )

        # Warm up specialization with declaration-shaped temporary views.
        dev = streams.device
        glp_dir = streams if self.glp is None else self.glp[0]
        glp_strength = streams if self.glp is None else self.glp[1]
        glp_scale = streams if self.glp is None else self.glp[2]
        glp_scale_row_stride = 0 if self.glp is None else int(self.glp[2].stride(0))
        out1 = torch.empty((tokens, hidden), dtype=norm_weight_1.dtype, device=dev) if self.store_normed_1 else streams
        mx1 = allocate_mxfp8_activation(tokens, hidden, dev) if self.emit_mxfp8_1 else None
        out2 = torch.empty((tokens, hidden), dtype=self.norm_weight_2.dtype, device=dev) if self.store_normed_2 else streams
        mx2 = allocate_mxfp8_activation(tokens, hidden, dev) if self.emit_mxfp8_2 else None
        upd = streams if update is None else update
        ext = streams if extra_update is None else extra_update
        new_s = torch.empty_like(streams) if self.write else streams
        warm_args = (
            streams,
            self.read_logit_1,
            self.norm_weight_1,
            out1,
            streams if mx1 is None else mx1.values,
            streams if mx1 is None else mx1.scale_rows,
            streams if mx1 is None else mx1.scale_mma,
            self.read_logit_2,
            self.norm_weight_2,
            out2,
            streams if mx2 is None else mx2.values,
            streams if mx2 is None else mx2.scale_rows,
            streams if mx2 is None else mx2.scale_mma,
            upd,
            ext,
            self.write_logit,
            self.retention_logit,
            new_s,
            tokens,
            row_stride,
            stream_stride,
            new_s.stride(0),
            new_s.stride(1),
            out1.stride(0) if self.store_normed_1 else 0,
            out2.stride(0) if self.store_normed_2 else 0,
            upd.stride(0) if self.write else 0,
            ext.stride(0) if self.extra_update else 0,
            self.eps_1,
            self.eps_2,
            self.max_forget if self.write else 0.0,
            glp_dir,
            glp_strength,
            glp_scale,
            glp_scale_row_stride,
        )
        self.compiled = prepare_triton(_wide_write_read_rms_norm_kernel, warm_args, self.grid, **self.options).compiled

    def __call__(
        self,
        streams: torch.Tensor,
        update: torch.Tensor | None = None,
        *,
        extra_update: torch.Tensor | None = None,
        out_streams: torch.Tensor | None = None,
        out_1: torch.Tensor | None = None,
        mxfp8_out_1: MXFP8Activation | None = None,
        out_2: torch.Tensor | None = None,
        mxfp8_out_2: MXFP8Activation | None = None,
    ):
        if (update is not None) != self.write:
            raise ValueError("PreparedWideWriteDualRead write mode differs from prepared configuration")
        if (extra_update is not None) != self.extra_update:
            raise ValueError("PreparedWideWriteDualRead extra_update mode differs from prepared configuration")
        dev = streams.device
        new_s = (
            (torch.empty_like(streams) if out_streams is None else out_streams)
            if self.write
            else streams
        )
        res_out_1 = (
            (torch.empty((self.tokens, self.hidden), dtype=self.norm_weight_1.dtype, device=dev) if out_1 is None else out_1)
            if self.store_normed_1
            else None
        )
        res_mx_1 = (
            (allocate_mxfp8_activation(self.tokens, self.hidden, dev) if mxfp8_out_1 is None else mxfp8_out_1)
            if self.emit_mxfp8_1
            else None
        )
        res_out_2 = (
            (torch.empty((self.tokens, self.hidden), dtype=self.norm_weight_2.dtype, device=dev) if out_2 is None else out_2)
            if self.store_normed_2
            else None
        )
        res_mx_2 = (
            (allocate_mxfp8_activation(self.tokens, self.hidden, dev) if mxfp8_out_2 is None else mxfp8_out_2)
            if self.emit_mxfp8_2
            else None
        )
        args = (
            streams,
            self.read_logit_1,
            self.norm_weight_1,
            streams if res_out_1 is None else res_out_1,
            streams if res_mx_1 is None else res_mx_1.values,
            streams if res_mx_1 is None else res_mx_1.scale_rows,
            streams if res_mx_1 is None else res_mx_1.scale_mma,
            self.read_logit_2,
            self.norm_weight_2,
            streams if res_out_2 is None else res_out_2,
            streams if res_mx_2 is None else res_mx_2.values,
            streams if res_mx_2 is None else res_mx_2.scale_rows,
            streams if res_mx_2 is None else res_mx_2.scale_mma,
            streams if update is None else update,
            streams if extra_update is None else extra_update,
            self.write_logit,
            self.retention_logit,
            new_s,
            self.tokens,
            streams.stride(0),
            streams.stride(1),
            new_s.stride(0),
            new_s.stride(1),
            0 if res_out_1 is None else res_out_1.stride(0),
            0 if res_out_2 is None else res_out_2.stride(0),
            0 if update is None else update.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            self.eps_1,
            self.eps_2,
            self.max_forget if self.write else 0.0,
            streams if self.glp is None else self.glp[0],
            streams if self.glp is None else self.glp[1],
            streams if self.glp is None else self.glp[2],
            0 if self.glp is None else int(self.glp[2].stride(0)),
        )
        launch_triton(_wide_write_read_rms_norm_kernel, self.compiled, args, self.grid, **self.options)
        second = (res_out_2, res_mx_2) if self.read2 else None
        return new_s, (res_out_1, res_mx_1), second
