# Mistral 5 (`mistral5`)

- **Checkpoints and topology:**
  - `nemochonk-nano` / `mistral5` ->
    `mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3` (58.9 GiB stored /
    55.8 GiB sharded text and draft device bytes plus 3.11 GiB TP1 / 1.59 GiB
    TP2 / 0.82 GiB TP4 vision weights per rank (64.5 MiB replicated
    front-end/adapter plus 3.05 GiB / world_size TP-sharded 30-layer tower);
    1.75 GiB draft weights; declared TP1, TP2, or TP4).
  - `nemochonk-flash` / `mistral5-flash` ->
    `mistralai/NemoChonk-Flash-422B-A24B-Preview@418b84aa` (240.5 GiB stored /
    237.4 GiB sharded text and draft device bytes plus 3.16 GiB TP1 / 1.64 GiB
    TP2 / 0.88 GiB TP4 / 0.50 GiB TP8 vision weights per rank (117.0 MiB
    replicated front-end/adapter plus 3.05 GiB / world_size TP-sharded 30-layer
    tower); 6.07 GiB draft weights; declared TP1/TP2 with tiered MoE offload or
    on SM103, TP4, or TP8).
  Both variants share a 1,048,576-token context, 64-token logical pages on TP1
  (`128` on TP2 / `256` on TP4 / `512` on TP8 with DCP), and
  `SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.005)`
  verified from their model cards. Default preparation targets concurrency 8
  (max 16), 4,096-token prefill chunks, 4 image slots, and 3 causal MTP drafts
  (rectangular shapes capped at 64 tokens; opt-in up to 7 recurrent drafts via
  `--mtp-draft-tokens`). Prefill chunk capacities above 256 split into
  non-terminal `prefill` graphs (which preserve last-token hidden states and
  MTP cache absorption while eliding `lm_head` and sampling) and
  `terminal_prefill` graphs, keeping `prefill256` as a single always-sampling
  bucket. Passing `--packed-prefill` adds multi-request text-only
  `terminal_prefill` graphs (`B >= 2`, `W_req` up to 512, packed capacity up to
  4,096 bounded by concurrency and chunk size) sharing `shared_prefill_scratch`
  and one per-token page-table buffer across serialized replays, with compact
  ragged `P`-row paged MTP absorption (`--packed-prefill` is compatible with
  `--mtp-overlay` / `GlobalKVTap` and rejected with `--mtp-local-window`).
- **Backbone architecture and precision:**
  - **Nano:** 72 sublayers (`n_layers=72`, `dim=3072`) fused into 40 blocks
    combining 32 Gated DeltaProduct (GDP, 24 heads, `qk_head_dim=128`,
    `v_head_dim=64`, kernel size 4, 3 Householder steps) mixers and 8 NoPE
    Sparse MQA (16 query heads, 1 KV head, `head_dim=256`) mixers with Dynamic
    Sparse Attention (DSA, 4 indexer heads, `head_dim=128`, `topk=2048`). 28
    blocks carry Shortcut Latent MoE (512 packed MXFP4 routed experts, 10 active
    per token, `expert_hidden_dim=4096`, 768-dim latent projection with RMSNorm,
    1 shared MXFP8 expert, normalized sigmoid routing with score-space
    load-balancing bias) and 4 blocks carry dense MXFP8 squared-ReLU FFNs
    (tanh-clamped at 16.0).
  - **Flash:** 92 sublayers (`n_layers=92`, `dim=5632`) fused into 52 blocks
    combining 40 GDP (40 heads, `decay_lower_bound=-20.0`, `qk_head_dim=128`,
    `v_head_dim=64`, kernel size 4, 3 Householder steps) mixers and 12 NoPE
    Sparse MQA (32 query heads, 1 KV head, `head_dim=256`) mixers with DSA (8
    indexer heads, `head_dim=128`, `topk=2048`). 36 blocks carry Shortcut Latent
    MoE (512 packed MXFP4 routed experts via `converted.PackMxfp4RoutedExperts`,
    10 active per token, `expert_hidden_dim=7168`, 1,536-dim latent projection
    with RMSNorm, 1 shared BF16 expert, normalized sigmoid routing with
    logit-space load-balancing bias) and 4 blocks carry dense BF16 squared-ReLU
    FFNs (`hidden_dim=22528`, tanh-clamped at 16.0). Attention, shared-expert,
    MTP, and vision-adapter linears are BF16 (no `quantization` section).
  A 3-stream static-logit wide residual connects sublayers. Target Sparse MQA KV
  caches use FP8 E4M3 with block-128 scales and planar FP8 DSA index keys.
  Output logits accumulate in FP32 (`unemb_logits_in_fp32=true`). In default
  `auto` activation mode on SM120, dense MXFP8 projections across the backbone
  and MTP drafter use A16 kernels below 29 tokens and quantized MXFP8
  activations at or above 29 tokens (or for all batch sizes when
  `--native-dense-activations` is passed); wide-residual FFN transitions omit
  redundant BF16 normalized writes whenever fused MXFP8 activations are emitted,
  while Sparse MQA transitions retain BF16 inputs for the DSA indexer. Passing
  `--gdp-quantization mxfp8` dynamically quantizes the GDP `wqkv_gate` and `wo`
  projections to packed MXFP8 at load time on topologies with 128-aligned
  per-rank GDP dimensions (TP1/TP2/TP4 on Nano and TP1/TP2/TP4 on Flash;
  rejected at TP8 where per-rank `wo` columns are not 128-aligned), keeping
  `w_decay_beta`,
  `conv1d`, `A_log`, `dt_bias`, and `o_norm` in native BF16/FP32, using the same
  29-token `auto` A16/quantized cutoff and fusing `PreparedGatedRMSNorm` into
  MXFP8 `wo` without storing BF16 gated intermediates when fused MXFP8
  activations are active.
- **Stream overlap and collectives:** By default (`stream_overlap=true`),
  multi-rank (`TP > 1`) Shortcut MoE blocks launch routed experts on a
  dedicated side stream concurrently with the paired mixer and shared-expert TP
  all-reduces, reserving collective SMs (and at least `max(4, sm_count // 4)`
  SMs during decode/verify) and registering each concurrent collective/expert
  pair with the shared MoE workspace. On `TP1`, prefill and tiny-batch
  speculative verify (`batch * width < 16`) serialize routed experts on the
  main stream (avoiding CTA/L2 contention and a prefill-sized MoE workspace),
  while decode and larger verify batches (`batch * width >= 16`) retain
  side-stream overlap with `max(4, sm_count // 4)` SMs reserved for the paired
  mixer. During prefill (`tokens >= 256`), Sparse MQA overlaps KV cache writes
  and query packing on a dedicated `"mistral5-mqa-kv"` side stream with the DSA
  indexer. Pass `--no-stream-overlap` to serialize routed experts on the main
  stream everywhere. On single-host tensor-parallel topologies, prefill
  all-reduces at or above 1,024 tokens and TP-sharded Pixtral vision all-reduces
  (sized to 8,067 hidden-width rows / 47.27 MiB max payload whenever vision is
  enabled, including `prefill_chunk < 1024`) share the copy-engine PCIe DMA ring,
  while decode, speculative verification, validation, and smaller text prefill
  chunks use the right-sized one-shot PCIe all-reduce channel; on multi-host
  RoCE topologies (declared, unqualified), the shared RoCE runtime likewise
  widens `pipe_tokens` to cover vision rows (`bootstrap.py`) when vision is
  enabled.
- **Vision:** Tensor-parallel-sharded 30-layer Pixtral vision encoder (`hidden_size=2048`,
  `intermediate_size=6144`, 16 heads, 14x14 patches, 2D interleaved rotary
  embeddings, 1540x1540 maximum side) followed by a 2x2 patch merger and
  vision-language adapter projecting into text hidden states (`dim=3072` on
  Nano, `dim=5632` on Flash; up to 16,384 merged features per request slot).
  Pass `--language-model-only` to omit vision weights and graphs.
- **Speculation (MTP):** 1-layer Megatron-norm depth-3 Latent MoE drafter
  (shortcut layout `shortcut_moe=true` on Nano; sequential layout
  `shortcut_moe=false` on Flash) with BF16 Sparse MQA KV cache and FP8 DSA index
  cache (1-token shifted draft page table), supporting opt-in recurrent drafting
  up to `max_draft_tokens=7` while keeping `draft_tokens=3` /
  `token_capacity=64` as the default. Speculative verification shapes share one
  offset-zero `DecoderScratch` allocation (`verify_scratch_for`), and
  post-verify GDP state commit/rollback overlaps with MTP absorption on a
  low-priority `"mistral5-spec-state"` side stream. Prepared speculative graphs
  match each batch capacity with a dedicated MTP decode lane and vocabulary
  all-gather, and match each prefill chunk and speculative verification token
  count with a cache-write absorption lane sharing offset-zero slices of the
  prefill cache-write scratch; TP all-reduces and vocabulary all-gathers write
  directly into disjoint destination buffers without post-collective copies. On
  tensor-parallel topologies, speculative MTP draft proposals, target
  verification (with `min_p`/`top_k`/`top_p` filtering and grammar masking),
  and raw logprobs operate directly on rank-local FP32 vocabulary shards via
  compact summary all-gathers instead of gathering full 262,144-wide FP32
  logits. By default MTP reuses the target BF16 `lm_head`; passing
  `--draft-head-quantization nvfp4` or `mxfp8` prepares a separate quantized
  A16 vocabulary projection for MTP draft proposals while keeping exact
  BF16-to-FP32 target verification logits. Continuation rows persist GDP
  recurrent and convolution state, target partial KV pages, and two trailing
  shifted MTP KV and index pages for prefix snapshot and restore. Across
  serialized speculative and mixed rounds, `GDPMultiLayerRecords` and
  `ConvSpeculativeState` share one contiguous backing allocation each rather
  than duplicating buffers per `(batch, width)` bucket. See
  [LocalSpark MTP](#localspark-mtp) for opt-in `--mtp-overlay` (`GlobalKVTap`)
  and `--mtp-local-window` ring-buffer preparation.
- **Mixed prefill and decode (`--mixed-prefill`):** Combines one text prompt
  lane (bounded prompt capacities up to `1024` tokens, preserving the `1024`
  anchor at `chunk=4096` and `512` at `chunk=2048`) with concurrent decode or
  speculative-verify lanes in one packed `PreparedMistral5Decoder` pass of
  `T = prefill + (batch - 1) * width` tokens. Embedding, 3-stream wide
  residual, dense FFNs, Shortcut Latent MoE, Sparse MQA + DSA indexer, and GDP
  dense projections run packed across all `T` tokens while only GDP short
  convolution and recurrence partition into `gdp_prefill` (prompt) and
  `gdp_decode` (decode or speculative verify). Mixed graphs omit vision
  bindings (vision prompts remain on solo prefill), opt out of async grammar
  delivery, share the offset-zero prefill `DecoderScratch` and one packed
  `token_page_table`, and isolate prompt state from speculative verification,
  `ConvSpeculativeState` rollback, and MTP draft rollout. `--mixed-prefill` is
  incompatible with `--enable-offload`, `--mtp-local-window`, and `GlobalKVTap`
  `--mtp-overlay`. `--mixed-prefill` is
  live-verified on single-GPU SM120 TP1 (`nemochonk-nano`) and verified at
  Layer-2 SM120 CUDA on both TP1 and TP2 (`vocabulary_parallel`, DCP `world=2`,
  and `stream_overlap`); TP > 1 live `flare run` serving remains unverified.
- **Decode Context Parallelism (DCP):** On TP2/TP4 (`--no-context-parallel` to
  disable), Sparse MQA and MTP shard KV and DSA index caches across ranks
  (logical `page_tokens = 64 * world_size`). Candidate merging exchanges
  4-byte float32 scores only (2× lower collective volume than 8-byte keys) with
  a device gate skipping cross-rank merge when `max(pos) < topk` (`2048`). For
  multi-slice prefill (`tokens > 256`) on single-host TP with
  `stream_overlap=true`, Sparse MQA double-buffers slices across a high-priority
  `"mistral5-dcp-comm"` side stream to overlap candidate/query all-gather and
  LSE reduce-scatter with local selected attention.
- **Frontend and tokenizer:** `hyperflare_recipes/recipes/mistral5/tokenizer.py`
  converts the checkpoint's Tekken v15 vocabulary (`tekken.json`, 262,144
  tokens) offline into a standard `tokenizers` JSON asset.
  `hyperflare_recipes/recipes/mistral5/frontend.py` bundles
  `assets/chat_template.jinja` with `TEMPLATE_TOKEN_SEGMENTS` encoding,
  `DELIMITED_ARGS_JSON` tool parsing (`[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`),
  `[THINK]`/`[/THINK]` reasoning markers, and `MAX_SIDE_PATCH_MERGE` plus
  `ROW_BROKEN` image layout (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`).
- **Tiered MoE offload:** Passing `--enable-offload` (or `--enable-offload
  --offload-only` on VRAM-constrained SM120/SM121 topologies such as 1x or 2x
  72 GiB Flash TP1/TP2) offloads packed MXFP4 routed experts across the backbone
  and the MTP drafter when MTP is enabled (37 layers / 206.4 GiB on Flash, 29
  layers / 46.2 GiB on Nano; 36 layers / 200.8 GiB on Flash and 28 layers /
  44.6 GiB on Nano with `--no-mtp`) to 4 KiB-aligned external extent slabs
  backed by Helios `AsyncTransfer`. Attention, dense FFNs, shared experts, and
  non-routed MTP weights remain resident in VRAM. On discrete GPUs with at most
  36 GiB VRAM during core export, `--enable-offload` places
  `tok_embeddings.weight` and 2D+ `PixtralVisionWeights` tensors in mapped host
  memory while keeping 1D vision norms resident in VRAM; GPUs above 36 GiB and
  unified-memory GPUs keep embeddings and vision weights resident in VRAM.
  Mistral 5 uses exact pre-mixer demand fetching (`--offload-predictor none` /
  `auto`): Shortcut MoE computes exact `topk_ids` from the pre-mixer wide
  residual on the `"mistral5-shortcut-moe"` side stream and launches H2D demand
  transfers before `routed_expert_down_proj`, overlapping PCIe transfers with
  latent projection, the concurrent mixer, and the shared expert. Copy-engine
  peer DMA prefill all-reduce is disabled whenever `AsyncTransfer` is active,
  routing prefill reductions through the SM `AllReduce` channel.
- **Flags (`Mistral5Parameters`):** `--native-dense-activations`,
  `--packed-prefill`, `--no-stream-overlap`, `--no-context-parallel`,
  `--mixed-prefill`,
  `--draft-head-quantization {nvfp4,mxfp8}`, `--gdp-quantization {mxfp8}`,
  `--mtp-overlay PATH`, `--mtp-local-window W` (see
  [LocalSpark MTP](#localspark-mtp)), `--enable-offload`, `--offload-only`,
  `--offload-extents-dir`, `--offload-max-concurrency`,
  `--steering-sidecar PATH` (see [Runtime steering](#runtime-steering)), plus
  standard vision and speculation flags (`--language-model-only`,
  `--image-concurrency`, `--no-mtp`, `--mtp-draft-tokens`,
  `--speculative-token-capacity`).
- **Qualification:** `nemochonk-nano` is presently qualified on single-host
  SM120 at TP1 and TP2 (text, Pixtral vision, and depth-3 MTP core export and
  live `flare run` serving), and TP1 tiered MoE offload (`--enable-offload
  --offload-only --gdp-quantization mxfp8`) is qualified on single-host SM120.
  `nemochonk-flash` resident TP4 export and live `flare run` serving passed on
  single-host SM120 (4x RTX PRO 6000 Blackwell) with both
  `--autotune-effort off` and `--autotune-effort default` (text, Pixtral vision,
  parallel tool calling, depth-3 MTP, and 7,241-token prefix-cache restore;
  `ulimit -Sn >= 1144` required during TP4 core assembly). `nemochonk-flash`
  tiered MoE offload (`--enable-offload --offload-only --gdp-quantization mxfp8`)
  is qualified on single-host SM120 at TP1 and TP2 (1x and 2x RTX PRO 5000
  72GB Blackwell with Pixtral vision, resident MTP, and 1,052,672-token KV
  cache). `--mixed-prefill` is live-verified on single-GPU SM120 TP1
  (`nemochonk-nano`) and verified at Layer-2 SM120 CUDA on TP1 and TP2
  (`vocabulary_parallel`, DCP `world=2`, and `stream_overlap`); TP > 1 live
  `flare run` `--mixed-prefill` serving, Nano TP4, Nano TP2 offload, Flash TP8,
  cross-node RoCE TP, and
  SM103/SM121 resident and offload execution are declared but unqualified
  (tracked in [`docs/TODO.txt`](../TODO.txt)).

## LocalSpark MTP

`--mtp-overlay PATH` and `--mtp-local-window W` (`LocalSparkParameters`, both
requiring enabled speculation with `--mtp-draft-tokens >= 1`) add two opt-in
speculative-decoding mechanisms without modifying target backbone weights or
default checkpoint preparation.

- **MTP weight overlays and `GlobalKVTap` (`--mtp-overlay PATH`):** Loads a
  safetensors overlay restricted to existing checkpoint `mtp_*` keys plus the
  seven `mtp_layers.0.global_kv_tap.*` tensors (`in_norm.weight`,
  `q_down.weight`, `q_norm.weight`, `q_up.weight`, `attn_sink`,
  `o_down.weight`, `o_up.weight`). Validation rejects non-`mtp_` keys,
  unrecognized `mtp_*` keys, unpaired `.qscale_weight` or `.weight_scale`
  tensors, checkpoint shape or dtype mismatches, and non-floating-point
  `GlobalKVTap` tensors. Overlaid tensors omit base-checkpoint provenance,
  `mistral5.mtp_overlay_sha256` is recorded in the preparation manifest with
  `DRAFT_WEIGHT` scope, and `reproduction_args` stores only the overlay
  basename. When `GlobalKVTap` tensors are present (+7,353,408 replicated bytes
  per rank and +8,192 bytes per continuation row for persisted Block 36
  top-2,048 logical positions), each MTP draft step attends over Block 22
  (`layers.39`) FP8 block-128 donor KV rows at Block 36 (`layers.64`) sparse
  DSA positions with 16 NoPE heads, rank-256 query and output bottlenecks, and
  a learned per-head virtual attention sink before `attention_norm` and
  `shortcut_moe_pre_norm`, adding zero KV cache pages, zero extra DSA indexing,
  and zero extra all-reduce traffic. `GlobalKVTap` requires `nemochonk-nano`'s
  40-block `shortcut_moe=true` donor topology and replicated KV caches
  (`--no-context-parallel` on `TP > 1`; `nemochonk-flash` and DCP-enabled
  `TP > 1` are unsupported and rejected at validation).
- **Local-window ring buffer MTP (`--mtp-local-window W`, `W >= 16`):**
  Replaces paged full-context BF16 MTP KV pages and the draft DSA lightning
  indexer (-2,494,976 replicated weight bytes per rank on Nano or -13,089,280
  bytes on Flash; reducing 64-token page size by 73,984 bytes from 411,904 to
  337,920 bytes on Nano and from 580,864 to 506,880 bytes on Flash, omitting
  `draft_page_tables`) with a per-request `[W, 256]` BF16 ring buffer in
  continuation rows (`-147,968 + 2 * align256(W * 512)` bytes per row) and
  rollback-safe per-batch draft scratch (`MAX_LOCAL_DRAFT_DEPTH=8`). Prefix
  snapshots preserve ring and donor state atomically with `draft_lag=1`.
  Checkpoint MTP weights were trained with full sparse context, so long-context
  acceptance with `--mtp-local-window` benefits from an adapted
  `--mtp-overlay`. Non-`GlobalKVTap` overlays and `--mtp-local-window` alone do
  not require `--no-context-parallel`. `--mtp-local-window` is not supported
  with `--packed-prefill` (use `--mtp-overlay` without `--mtp-local-window` for
  packed prefill with `GlobalKVTap`).
- **Qualification and reproduction:** CPU planning, validation, manifest,
  contract, and snapshot checks plus SM120 Layer-2 CUDA kernel, rollback, and
  `CUDAGraph` scratch-poisoning parity tests live in
  `tests/mistral5/test_localspark.py`. On `nemochonk-nano`, single-host SM120
  TP2 replicated-KV (`--no-context-parallel`) `ignition export` and live
  `flare run` serving are `qualified` with externally supplied `mtp_`-only
  `GlobalKVTap` overlay safetensors artifacts (external to
  `mistralai/NemoChonk-Nano-95B-A7B-Preview@9cd610c3`; the prepared local-window
  SM120 TP2 core is published as
  `brandonmusic/NemoChonk-Nano-95B-LocalSpark-FLARE`) for both full sparse MQA
  (`--mtp-overlay PATH`) and local-window `W=256`
  (`--mtp-overlay PATH --mtp-local-window 256`):

  ```sh
  ignition export nemochonk-nano --gpus 0,1 --no-context-parallel \
    --max-concurrency 16 --prefill-chunk-size 4096 \
    --mtp-draft-tokens 7 --speculative-token-capacity 128 \
    --gdp-quantization mxfp8 --draft-head-quantization mxfp8 \
    --autotune-effort default \
    --mtp-overlay /path/to/mtp_localspark_overlay.safetensors \
    --mtp-local-window 256

  flare run CORE --gpus 0,1 --host 127.0.0.1 --port 18120 \
    --served-model-name NemoChonk-Nano-95B-A7B-Preview \
    --max-concurrency 16 --mtp-draft-tokens 7 --mtp-adaptive-verification \
    --kv-cache-extend off --scheduler-policy balanced --queue-capacity 1024

  lil-bench --url http://127.0.0.1:18120 --profile standard --no-upload --no-p2pmark
  ```

  Public-checkpoint-only `--mtp-local-window` serving without an external
  overlay, single-host SM120 TP1 and TP4 `--mtp-overlay` and
  `--mtp-local-window` qualification on `nemochonk-nano`, DCP-enabled
  `--mtp-local-window` serving, `nemochonk-flash` `--mtp-local-window`,
  cross-node RoCE TP, and SM103/SM121 execution are `implemented` but
  unqualified (tracked in [`docs/TODO.txt`](../TODO.txt)).

## Runtime steering

`--steering-sidecar PATH` loads a safetensors steering sidecar
(`schema_version="2"`, format `flare-runtime-steering-v2`, shared via
`hyperflare_recipes/components/steering.py`) and exposes per-request
`core_parameters.steering_scale` in `[0.0, 1.0]` across text-forward graphs
(`prefill`, `decode`, `speculative`, and `resume`).

- **Tensor layout and fused-block indexing:** `layers.N.*` indexes fused
  backbone blocks `0..len(blocks)-1` (`0..39` on
  `NemoChonk-Nano-95B-A7B-Preview`, `dim=3072`), not the 72 raw checkpoint
  sublayers. For each selected block `N`, supply `layers.N.basis` as an FP32 or
  BF16 orthonormal write matrix of shape `[R, 3072]` (`R` in `1..3`),
  `layers.N.strength` as an FP32 scalar or length-`R` vector with entries in
  `[0.0, 2.0]`, and an optional unnormalized `layers.N.read_basis` of shape
  `[R, 3072]` for reduced-output reads (`read_site="post_o_proj"`).
  Projection-input reads (`read_site="pre_o_proj"`) are rejected during sidecar
  loading.
- **Writer scope and weight identity:** Steering mutates every post-reduction
  dense residual writer in each selected backbone block in place: mixer output
  (`mixer_out`), dense FFN output or Shortcut Latent MoE routed output
  (`end_update`), and Shortcut Latent MoE shared-expert output (`end_extra`).
  Mixer-only blocks are steered once. The MTP drafter and Pixtral vision
  encoder are excluded. Zero-scale tokens (`steering_scale == 0.0`) perform a
  bit-exact zero-copy passthrough. Sidecar tensors are declared as model
  weights and `mistral5.steering_sidecar_sha256` is recorded in target weight
  identity so `--reuse-weights` never mixes unsteered cores or different
  sidecars.
- **Qualification:** Schema-v2 `post_o_proj` steering has CPU contract/routing
  tests in CI, `FLARE_RUN_CUDA_TESTS=1`-gated SM120 Layer-2 CUDA Triton parity
  and eager `CUDAGraph` capture tests, and clean-`main` single-host SM120
  resident TP1 (`64.49 GiB`) and TP2 (`35.28 GiB/GPU`) `ignition export`,
  `--reuse-weights` mismatch/reuse checks, and live `flare run` serving
  verification (bit-exact `0.0` passthrough and range clamping, monotonic
  steering shifts at `0.5`/`1.0`, and 4-way concurrent mixed-batch isolation).
  TP4 and SM103/SM121 steering qualification remain open in
  [`docs/TODO.txt`](../TODO.txt).

### GLP learned-read steering (v3)

`--glp-steering PATH` loads a GLP v3 GGUF control vector and exposes the same
per-request `core_parameters.steering_scale` in `[0.0, 1.0]` across text-forward
graphs; it is mutually exclusive with `--steering-sidecar`. Loading is
fail-closed. The GGUF v3 container must declare `glp.mode="project"`,
`glp.spec_version=3`, `glp.hook_point="residual_stream_post_layer"` (with
`glp.derived_at` absent or equal), the pinned NemoChonk Nano base model and
revision (`mistralai/NemoChonk-Nano-95B-A7B-Preview` at
`734979ee6f2e51b194a223139ce58b00f7a6dde2`), and a rank-1 through rank-3
orthonormal basis (`glp.rank`, `glp.orthonormal=true` for rank > 1). Every
selected layer must provide F32, finite, unit-norm `direction.N[.j]` tensors of
width `dim`; rank-3 rows must be mutually orthogonal. `glp.layer_ids_zero_based`
(when present) must match the tensor layers, and `glp.content_sha256` must
recompute from the direction payloads in `(layer, direction)` order. Clamp,
stream-convention, probe, and layer-bias metadata or probe tensors are rejected.
`layers.N` indexes fused backbone blocks `0..len(blocks)-1` (`0..39` on Nano).
Effective per-direction alpha is
`glp.alpha_default * glp.dir_scales[j] * glp.layer_scales[N]`, multiplied by the
per-request `steering_scale`.

- **Application site:** The projection mirrors msuiche's learned-read adapter
  (`read_project_patch.py`): it runs in FP32 on each learned wide-residual read
  mixture `y = sum_s sigmoid(read_logit_s) * h_s` before RMSNorm, only at the
  block-final fused write/read transitions (the next block's mixer and shortcut
  reads, or the final readout on the last block). The block-input `entry_read`
  and the intra-block mixer-to-FFN read stay unsteered; the MTP drafter and
  Pixtral vision encoder are untouched. Dual-read transitions project both
  reads with the writing block's basis. Rows with `steering_scale == 0.0` skip
  the projection path, preserving the unsteered kernel's bits.
- **Weight identity and qualification:** GLP tensors are declared as model
  weights; the GGUF file SHA-256 is recorded as
  `mistral5.glp_steering_sha256` in target weight identity and
  `glp_steering_sha256` in the compiled forward namespace, so
  `--reuse-weights` never mixes unsteered cores or different vectors. CPU
  contract/loader/projection tests and
  `FLARE_RUN_CUDA_TESTS=1`-gated CUDA parity and `CUDAGraph` capture tests live
  in `tests/mistral5/test_glp_read_steering.py`. SM120/SM121 exported-core
  replay and native `flare run` qualification for GLP steering remain open in
  [`docs/TODO.txt`](../TODO.txt).
