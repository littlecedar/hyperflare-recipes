# SPDX-License-Identifier: Apache-2.0

"""Check Glimmer 1.5 NVFP4 metadata, vision math, frontend, and resource costs."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.muse_glimmer.config import ModelConfig
from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE, _TEXT_BYTES


@pytest.fixture
def checkpoint():
    path = os.environ.get("FLARE_MUSE_GLIMMER_SNAPSHOT")
    if not path:
        pytest.skip("requires the Glimmer 1.5 NVFP4 checkpoint")
    return Path(path)


@pytest.fixture
def assistant():
    path = os.environ.get("FLARE_MUSE_GLIMMER_ASSISTANT")
    if not path:
        pytest.skip("requires the Glimmer 1.5 NVFP4 assistant checkpoint")
    return Path(path)


def test_checkpoint(checkpoint):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout, page_bytes

    model = ModelConfig.load(checkpoint)
    assert model.vision is not None
    shard = TensorParallelShard(0, 1)
    assert sum(model.attention(i).window == 2048 for i in range(model.layers)) == 39
    assert sum(model.attention(i).rotary_dim == 0 for i in range(model.layers)) == 13
    assert page_bytes(model, shard, kv_dtype="fp8") == RECIPE.ranks[1].page_bytes
    assert page_bytes(model, shard, kv_dtype="bf16") == RECIPE.ranks[1].page_bytes * 2
    layout = continuation_layout(model, shard, kv_dtype="fp8", dflash=False)
    assert layout.row_bytes == RECIPE.plain_ranks[1].state_row_bytes
    assert model.vocabulary_partition(shard) == (0, 202048, 202048)


@pytest.mark.parametrize("name,value", [
    ("num_key_value_heads", 0),
    ("head_dim", 64),
    ("hidden_size", 6656.0),
    ("sliding_window", 4096),
])
def test_reject_incompatible_target_geometry(checkpoint, name, value):
    raw = json.loads((checkpoint / "config.json").read_text())
    raw["text_config"][name] = value
    with pytest.raises(ValueError, match=name):
        ModelConfig.from_dict(raw)


@pytest.mark.parametrize("name", [
    "lm_head",
    "model.language_model.embed_tokens",
    "model.language_model.layers.0.self_attn.gate_proj",
    "model.language_model.layers.51.mlp.down_proj",
    "model.vision_tower.layers.0.attn.q_proj",
    "model.vision_tower.layers.0.mlp.fc1",
])
def test_reject_wrong_activation_precision(checkpoint, name):
    raw = json.loads((checkpoint / "config.json").read_text())
    layer = raw["quantization_config"]["quantized_layers"][name]
    layer["quant_algo"] = "W4A16_NVFP4" if layer["quant_algo"] != "W4A16_NVFP4" else "NVFP4"
    with pytest.raises(ValueError, match="requires ModelOpt"):
        ModelConfig.from_dict(raw)


def test_assistant_geometry_and_costs(checkpoint, assistant):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_weights import validate_metadata
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    target = ModelConfig.load(checkpoint)
    config = DraftConfig.load(assistant, target)
    assert config.is_nvfp4
    manifest = inspect_indexed_checkpoint(assistant)
    validate_metadata(manifest, config)
    shard = TensorParallelShard(0, 1)
    full = replace(target, draft=config)
    layout = continuation_layout(full, shard, kv_dtype="fp8")
    assert layout.row_bytes == RECIPE.ranks[1].state_row_bytes
    bf16_layout = continuation_layout(full, shard, kv_dtype="bf16")
    assert bf16_layout.row_bytes == 100 << 20
    context = RECIPE.declared_context(RECIPE.checkpoints[0])
    assert context == 1_048_576
    assert context <= min(target.text["max_position_embeddings"], config.text["max_position_embeddings"])
    params = PreparationConfig(draft_snapshot=assistant, context=context)
    assert params.vision is True
    assert params.kv_cache_dtype == "fp8"
    assert params.completion_token_capacity == 16
    assert all((batch, 1, batch) in params.speculative_round_shapes for batch in (1, 2, 4))
    plain = replace(RECIPE.parameters, speculation=None)
    assert not PreparationConfig(parameters=plain).speculative_round_shapes
    cp = RECIPE.checkpoints[0]
    assert RECIPE.weights_bytes(cp, 1) - RECIPE.weights_bytes(cp, 1, plain) == cp.draft_bytes
    assert RECIPE.weights_bytes(cp, 1, plain) == _TEXT_BYTES + cp.expansion_bytes


def test_local_assistant_requires_weights_not_just_config(tmp_path):
    from hyperflare_recipes.components.draft_snapshot import has_draft_checkpoint_files

    asst = tmp_path / "model" / "assistant"
    asst.mkdir(parents=True)
    (asst / "config.json").write_text("{}")
    assert not has_draft_checkpoint_files(asst, allow_sharded=True)
    (asst / "model.safetensors").touch()
    assert has_draft_checkpoint_files(asst, allow_sharded=True)


@pytest.mark.parametrize("field,value", [
    ("target_layer_ids", [0, 12, 24, 36, 48]),
    ("block_size", 8),
    ("mask_token_id", 201817),
    ("output_multiplier", 2.0),
])
def test_reject_incompatible_assistant(checkpoint, assistant, field, value):
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig

    target = ModelConfig.load(checkpoint)
    raw = json.loads((assistant / "config.json").read_text())
    raw["dflash_config"][field] = value
    with pytest.raises(ValueError, match="DFlash"):
        DraftConfig.from_dict(raw, target)


@pytest.mark.parametrize("rank", [0, 1])
def test_two_host_partitions(checkpoint, assistant, rank):
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import DraftConfig
    from hyperflare_recipes.recipes.muse_glimmer.pool import continuation_layout, page_bytes

    shard = TensorParallelShard(rank, 2)
    target = ModelConfig.load(checkpoint)
    draft = DraftConfig.load(assistant, target)
    draft.validate_shard(shard)
    model = replace(target, draft=draft)
    assert model.attention(3).local(shard) == (16, 1)
    assert draft.attention.local(shard) == (16, 4)
    assert model.vocabulary_partition(shard) == (
        (0, 101056, 101056) if rank == 0 else (101056, 202048, 101056)
    )
    page = page_bytes(model, shard, kv_dtype="fp8")
    assert page == RECIPE.ranks[2].page_bytes == RECIPE.plain_ranks[2].page_bytes
    for enabled, cost in ((True, RECIPE.ranks[2]), (False, RECIPE.plain_ranks[2])):
        assert continuation_layout(model, shard, kv_dtype="fp8", dflash=enabled).row_bytes == cost.state_row_bytes
    config = PreparationConfig(devices=(0, 0), hosts=("first", "second"), draft_snapshot=assistant)
    assert config.completion_token_capacity == 16
    with pytest.raises(ValueError, match="one GPU"):
        replace(config, hosts=None)


@pytest.mark.parametrize("grid_h,grid_w", [(4, 4), (16, 24), (32, 32), (34, 66), (64, 64)])
def test_vision_bilinear_pos_emb_and_window_partition_match_transformers(grid_h, grid_w):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        get_vision_interpolation_indices_and_weights,
        get_vision_window_index,
    )
    from hyperflare_recipes.recipes.muse_glimmer.vision import (
        POSITION_TABLE,
        bilinear_position_embeddings,
        window_capacity,
        window_partition,
    )

    # Order patches in 2x2 merged blocks, matching Helios PatchMerge / Bracketed layout.
    n = grid_h * grid_w
    bh, bw = grid_h // 2, grid_w // 2
    rows = torch.arange(grid_h).view(bh, 2, 1, 1).expand(bh, 2, bw, 2).permute(0, 2, 1, 3).reshape(n)
    cols = torch.arange(grid_w).view(1, 1, bw, 2).expand(bh, 2, bw, 2).permute(0, 2, 1, 3).reshape(n)
    positions = torch.stack((rows, cols), dim=1)
    live = torch.ones(n, dtype=torch.bool)
    table = torch.randn(POSITION_TABLE, 16)

    # Compare bilinear position embedding against transformers on raster-ordered grid.
    grid_thw = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long)
    ref_idx, ref_w = get_vision_interpolation_indices_and_weights(
        grid_thw,
        num_grid_per_side=32,
        mode="bilinear",
        align_corners=False,
        spatial_merge_size=1,
        padding="zeros",
    )
    ref_raster = (table[ref_idx] * ref_w[:, :, None]).sum(dim=1)
    actual_merged = bilinear_position_embeddings(
        table, positions, live, torch.tensor(grid_h), torch.tensor(grid_w)
    )
    raster_index = rows * grid_w + cols
    assert torch.allclose(actual_merged, ref_raster[raster_index], atol=2e-5)

    # Compare window partition against transformers.
    ref_win_idx, ref_cu_win = get_vision_window_index(
        grid_thw, spatial_merge_size=1, window_size=32 * 14, patch_size=14
    )
    max_wins = window_capacity(n, 1)
    perm, inv_perm, cu_win = window_partition(
        positions, live, torch.tensor(grid_h), torch.tensor(grid_w), max_wins
    )
    assert torch.equal(raster_index[perm], ref_win_idx)
    assert torch.equal(perm[inv_perm], torch.arange(n))
    active_wins = len(ref_cu_win) - 1
    assert torch.equal(cu_win[: active_wins + 1], ref_cu_win.to(torch.int32))
    assert bool((cu_win[active_wins + 1 :] == n).all())


def test_patch_embedding_column_permutation_matches_temporal_channel_order():
    from hyperflare_recipes.recipes.muse_glimmer.vision import (
        PIXEL_WIDTH,
        VISION_HIDDEN,
        permute_patch_embedding_weight,
    )

    weight = torch.randn(VISION_HIDDEN, PIXEL_WIDTH, dtype=torch.float64)
    # One RGB patch duplicated temporally: [T=2, C=3, 14, 14] vs Helios [C=3, T=2, 14, 14].
    frame = torch.randn(1, 3, 14, 14, dtype=torch.float64)
    x_tc = frame.unsqueeze(1).expand(1, 2, 3, 14, 14).reshape(1, PIXEL_WIDTH)
    x_ct = frame.unsqueeze(2).expand(1, 3, 2, 14, 14).reshape(1, PIXEL_WIDTH)
    permuted = permute_patch_embedding_weight(weight)
    assert torch.allclose(x_tc @ weight.T, x_ct @ permuted.T, atol=1e-11)


def test_multimodal_frontend_and_language_model_only(checkpoint):
    from hyperflare_recipes.recipes.muse_glimmer.frontend import FRONTEND, prepare_frontend
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig

    # Causal-attention VLMs allow image tokens to cross prefill chunks (span=None).
    assert FRONTEND["image_tokens"] == {"feature_token": 200092, "span": None}

    target = ModelConfig.load(checkpoint)
    mm = prepare_frontend(checkpoint, eos_token_ids=target.text["eos_token_id"], vision=True)
    pm = mm["image"]["patch_merge"]
    assert pm["patch_size"] == 14
    assert pm["min_pixels"] == 784
    assert pm["max_pixels"] == 4096 * 784
    assert pm["image_token"] == "<|patch|>"
    assert pm["start_token"] == "<|image_start|>"
    assert pm["end_token"] == "<|image_end|>"

    text_only = prepare_frontend(checkpoint, eos_token_ids=target.text["eos_token_id"], vision=False)
    assert "image" not in text_only

    lm_only_params = replace(
        RECIPE.parameters,
        vision=replace(RECIPE.parameters.vision, language_model_only=True),
        speculation=None,
    )
    cfg = PreparationConfig(parameters=lm_only_params)
    assert cfg.vision is False and cfg.image_concurrency == 0


def test_vision_memory_accounting_replicated_on_tp2_and_relieved_by_language_model_only(tmp_path):
    from hyperflare_recipes.recipes.muse_glimmer.recipe import _VISION_RANK_BYTES, _IMAGE_SLOT_BYTES
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive
    from ignition.planning import Gpu
    from hyperflare_recipes.recipes import ResolvedModel

    tp1 = RECIPE.ranks[1]
    tp2 = RECIPE.ranks[2]
    assert tp1.vision_bytes == _VISION_RANK_BYTES > 0
    assert tp2.vision_bytes == _VISION_RANK_BYTES
    assert tp1.vision_slot_bytes == _IMAGE_SLOT_BYTES > 0
    assert tp2.vision_slot_bytes == _IMAGE_SLOT_BYTES
    # Vision weights live on replicated RankCosts.vision_bytes, not sharded Checkpoint.device_bytes.
    assert RECIPE.checkpoints[0].device_bytes < 18_500_000_000

    cfg = Configuration(tmp_path / "config.toml", {}, exists=True)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    host1 = Host((Gpu(0, "Blackwell", "GPU-0", 32 << 30, 31 << 30, (12, 0)),), None)
    mm_plan = derive(cfg, model, host1, gpus="0", parameters=replace(RECIPE.parameters, max_concurrency=4))
    lmo_plan = derive(
        cfg,
        model,
        host1,
        gpus="0",
        parameters=replace(
            RECIPE.parameters,
            max_concurrency=4,
            vision=replace(RECIPE.parameters.vision, language_model_only=True),
        ),
    )
    assert lmo_plan.minimum_pages >= mm_plan.minimum_pages
    assert lmo_plan.parameters.vision.effective_image_concurrency(4) == 0
    assert mm_plan.parameters.vision.effective_image_concurrency(4) == 4


def test_two_host_remote_peer_resolves_sharded_embedded_assistant(tmp_path):
    from hyperflare_recipes.components.draft_snapshot import resolve_draft_snapshot
    from hyperflare_recipes.recipes.muse_glimmer.draft_config import REPOSITORY, REVISION

    snapshot = tmp_path / "glimmer-sharded"
    assistant = snapshot / "assistant"
    assistant.mkdir(parents=True)
    (assistant / "config.json").write_text("{}")
    (assistant / "model.safetensors.index.json").write_text(
        '{"weight_map": {"model.layers.0.weight": "model-00001-of-00002.safetensors"}}'
    )
    (assistant / "model-00001-of-00002.safetensors").write_bytes(b"")

    resolved = resolve_draft_snapshot(
        tmp_path / "head-only-path" / "assistant",
        repository=REPOSITORY,
        revision=REVISION,
        rank=1,
        hosts=("host-a", "host-b"),
        local_subdir=snapshot / "assistant",
        expect_local_subdir=True,
        allow_sharded=True,
    )
    assert resolved == assistant
    with pytest.raises(FileNotFoundError):
        resolve_draft_snapshot(
            tmp_path / "head-only-path" / "assistant",
            repository=REPOSITORY,
            revision=REVISION,
            rank=1,
            hosts=("host-a", "host-b"),
            local_subdir=snapshot / "assistant",
            expect_local_subdir=True,
            allow_sharded=False,
        )


def test_inspect_replacement_handles_minimal_and_invalid_config(tmp_path):
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.muse_glimmer.recipe import inspect_replacement

    minimal = tmp_path / "minimal"
    minimal.mkdir()
    (minimal / "config.json").write_text('{"architectures": ["MuseGlimmerForConditionalGeneration"]}')
    assert inspect_replacement(minimal, RECIPE.checkpoints[0]) is None

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text('{"text_config": {"hidden_size": 128}}')
    with pytest.raises(UsageError):
        inspect_replacement(broken, RECIPE.checkpoints[0])
