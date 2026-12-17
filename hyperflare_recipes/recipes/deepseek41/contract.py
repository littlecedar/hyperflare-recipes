# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared graph inputs, continuation storage, and frontend syntax."""

import math

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_recipes.components.steering import bind_steering_contract

VOCABULARY = 129280
INPUT_VOCABULARY = 129284
PATCH_CAPACITIES = (576, 1152, 2304, 4608, 9216)
VISION = dict(features_per_request=4096, max_images=4, patches_per_feature=9, patch_capacities=PATCH_CAPACITIES)
TEXT_VISION = dict(features_per_request=0, max_images=0, patches_per_feature=0, patch_capacities=[])
FRONTEND = c.frontend(tools=p.DSML, tag_separator=" ", assistant_marker="<｜Assistant｜>",
    message_end_markers=["<｜User｜>", "<｜end▁of▁sentence｜>"], rejected_tokens=[129264],
    prefix_boundary=c.prefix_boundary(["system"]))
# Internal input IDs distinguish image types without changing the model vocabulary.
# Every image position receives a learned delimiter or a feature before the backbone.
VISION_FRONTEND = c.frontend(tools=p.DSML, tag_separator=" ", assistant_marker="<｜Assistant｜>",
    message_end_markers=["<｜User｜>", "<｜end▁of▁sentence｜>"],
    prefix_boundary=c.prefix_boundary(["system"]),
    image_tokens=dict(feature_token=129281, span=dict(start_token=129280, end_token=129283,
        max_tokens=1024, interior_tokens=[129282], unscoped_tokens=[])),
    image_preparation=p.DEEPSEEK_ROW_MAJOR_IMAGE_PREPARATION, image_layout=p.DEEPSEEK_ROW_MAJOR_IMAGE_LAYOUT)


def checkpoint_encoding(name, dtype, shape):
    """Lossless KV codec encoding for one contiguous DeepSeek-V4.1 checkpoint field."""
    if str(dtype) == "torch.uint8":
        nbytes = math.prod(shape)
        if name.endswith(".window") and nbytes > 0 and nbytes % c.CodecEncoding.WINDOW_FP4.block_bytes == 0:
            return c.CodecEncoding.WINDOW_FP4
        if name.endswith(".latent_page") and nbytes > 0 and nbytes % c.CodecEncoding.LATENT_FP4.block_bytes == 0:
            return c.CodecEncoding.LATENT_FP4
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, image_slots=4, page_tokens, draft_lag, rows=1, embedding_tables=(),
            regions=(), steering=False, steering_scale_maximum=1.0):
    regions = list(regions)
    for name, tensor in pool.pages.items():
        layer = int(name.split(".")[0].removeprefix("layer"))
        ratio = (pool.geometry.layers[layer].ratio if hasattr(pool, "geometry")
                 else pool.config.text["compress_ratios"][layer])
        regions.append(c.history_region(buffers, "cache." + name, tensor, p.PAGED_LATENT,
            tokens_per_record=ratio))
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()} if kind != "vision"}
    core_parameters = bind_steering_contract(inputs, enabled=steering, maximum=steering_scale_maximum)
    inputs["vision"] = c.vision_inputs({field for s in signatures.values() if s.kind == "vision" for field in s.inputs})
    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = None if draft_lag is None else dict(state=c.state_view("state_pool", pool.layout.row_bytes,
        offset=consumed.offset, nbytes=consumed.nbytes), lag_tokens=draft_lag)
    pending = c.state_view("request_pending_token", 8)
    graphs = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending,
        cursor=cursor, rows=rows, embedding_tables=embedding_tables)
    vision = any(s.kind == "vision" for s in signatures.values())
    return c.model_contract(vocabulary=VOCABULARY, input_vocabulary=INPUT_VOCABULARY if vision else VOCABULARY,
        page_tokens=page_tokens, page_tables=[dict(buffer="page_tables", page_offset=0),
            *([dict(buffer="draft_page_tables", page_offset=1)] if "draft_page_tables" in buffers else [])],
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation, tokens_per_record=1, window_tokens=0), *regions],
        graphs=graphs, vision={**VISION, "feature_slots": image_slots} if vision else TEXT_VISION,
        frontend=VISION_FRONTEND if vision else FRONTEND,
        core_parameters=core_parameters)
