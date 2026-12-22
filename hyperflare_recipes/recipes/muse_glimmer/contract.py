# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Text graph bindings, continuation rows, and paged attention histories for Muse-Glimmer."""

from __future__ import annotations

from functools import partial
import math

import torch

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.steering import bind_steering_contract
from .config import PAGE_TOKENS
from .frontend import FRONTEND
from .pool import resolve_kv_dtype


def checkpoint_encoding(
    name: str,
    dtype,
    shape,
    *,
    kv_dtype: torch.dtype | str = torch.float8_e4m3fn,
):
    """Lossless KV codec encoding for one contiguous Muse-Glimmer checkpoint field."""
    resolved = resolve_kv_dtype(kv_dtype)
    base = name.removeprefix("cache.")
    dtype_name = str(dtype)
    dims = tuple(shape)
    if dtype_name == "torch.uint8" and base.endswith((".key", ".value")):
        if resolved == torch.bfloat16:
            num_elements = math.prod(dims)
            if num_elements > 0 and num_elements % 2 == 0:
                return c.CodecEncoding.BFLOAT16
    if (
        dtype_name == "torch.float8_e4m3fn"
        and base.endswith((".key", ".value"))
        and len(dims) >= 2
        and dims[0] > 0
        and dims[0] % 64 == 0
        and math.prod(dims[1:]) == 512
    ):
        return c.CodecEncoding.FP8_PAGE_512
    return c.default_field_encoding(name, dtype, shape)


def prepare(
    signatures,
    buffers,
    pool,
    *,
    vocabulary: int,
    draft_lag: int | None = None,
    kv_dtype: torch.dtype | str | None = None,
    image_slots: int = 0,
    steering: bool = False,
    steering_scale_maximum: float = 1.0,
):
    resolved_kv = resolve_kv_dtype(getattr(pool, "kv_dtype", torch.float8_e4m3fn) if kv_dtype is None else kv_dtype)
    kinds = {s.kind for s in signatures.values()}
    inputs = {kind: c.text_inputs(kind) for kind in kinds if kind != "vision"}
    core_parameters = bind_steering_contract(
        inputs, enabled=steering, maximum=steering_scale_maximum
    )
    if "vision" in kinds:
        inputs["vision"] = c.vision_inputs(
            {field for s in signatures.values() if s.kind == "vision" for field in s.inputs}
        )
    for kind in ("decode", "speculative"):
        if kind in inputs:
            inputs[kind].pop("token_ids", None)
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = (
        None
        if draft_lag is None
        else dict(
            state=c.state_view(
                "state_pool",
                pool.layout.row_bytes,
                offset=consumed.offset,
                nbytes=consumed.nbytes,
            ),
            lag_tokens=draft_lag,
        )
    )
    regions = [
        c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
        for name, tensor in pool.pages.items()
    ]
    vision = None
    frontend = FRONTEND
    if "vision" in kinds:
        from .vision import FEATURES, MAX_IMAGES, PATCH_CAPACITIES, PIXEL_WIDTH

        vision = dict(
            feature_slots=image_slots,
            features_per_request=FEATURES,
            max_images=MAX_IMAGES,
            patches_per_feature=4,
            patch_capacities=list(PATCH_CAPACITIES),
            patch_features=PIXEL_WIDTH,
        )
    else:
        frontend = {
            name: value
            for name, value in FRONTEND.items()
            if name not in ("image_tokens", "image_preparation", "image_layout")
        }
    return c.model_contract(
        vocabulary=vocabulary,
        page_tokens=PAGE_TOKENS,
        page_tables=[dict(buffer="page_tables", page_offset=0)],
        codec_layout=c.codec_layout(
            pool,
            regions,
            buffers,
            field_encoding=partial(checkpoint_encoding, kv_dtype=resolved_kv),
        ),
        regions=[
            dict(
                kind=p.CONTINUATION_STATE,
                storage=continuation,
                tokens_per_record=1,
                window_tokens=0,
            ),
            *regions,
        ],
        graphs=c.graph_contracts(
            signatures,
            inputs,
            continuation=continuation,
            pending=c.state_view("request_pending_token", 8),
            cursor=cursor,
        ),
        vision=vision,
        frontend=frontend,
        core_parameters=core_parameters,
    )
