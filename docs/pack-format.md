# Pack format — the consumer contract

On-disk tensor, metadata, stamp, and revision contract that Sushi reads and `bento` ([encoder](encoder.md)) writes.
The encoder core is [engine-trellis-encoder](engine-trellis-encoder.md). Any change here is a format change.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [encoder](encoder.md),
[engine-trellis-experts](engine-trellis-experts.md), [quality-kld](quality-kld.md),
[qwen4-arch](qwen4-arch.md), [dsv41-arch](dsv41-arch.md), [mistral5-arch](mistral5-arch.md).

Key readers: `src/expert_store.zig`, `src/pack_index.zig`, `src/pack_stamp.zig`, `src/trunk_stq.zig`,
`src/trellis/{pack,root,codebook_tables,expert_trellis,layout}.zig`, `src/repack.zig`, `src/repack_stamp.zig`,
`src/model_weights.zig`, and per-architecture loaders (`dsv41`, `qwen4`, `mistral5`, `hy4flash`).

## Routed-expert tensors

Routed experts are stacked per MoE layer `L` and projection `P ∈ {gate_proj, up_proj, down_proj}` with expert `e` on
axis 0:

| Tensor | Dtype | Shape |
|---|---|---|
| `<prefix>.layers.{L}.mlp.switch_mlp.{P}.trellis` | `U16` | `[E, in/16, out/16, n]` |
| `<prefix>.layers.{L}.mlp.switch_mlp.{P}.suh` | `F16` | `[E, in]` |
| `<prefix>.layers.{L}.mlp.switch_mlp.{P}.svh` | `F16` | `[E, out]` |

- **Prefixes (`src/trellis/pack.zig` `TRELLIS_PREFIXES`):** `language_model.model` (`qwen4_exp`/`qwen4_moe`), `model`
  (`deepseek_v41`, `hy_v4_flash`).
- **Rate `K = n / 16`:** `n` is the packed halfwords per 256-weight tile; even `n ∈ [16, 128]` (`K1..K8`) admits.
  Weight `t`'s codeword is the configured window ending at `((t + 1) * n) >> 4`. Per-tensor rates are read from the
  trellis shape; a shard narrower than `expert_quant.k` is over-billed rather than refused, while a wider shard refuses.
- **Grid:** `in` and `out` must be multiples of 128 (`H128` Hadamard block; `16×16` tiles).
- **`suh`/`svh` and global scale:** `suh` scales inputs before `H128` and `svh` scales outputs after `H128` (both
  through f16 rounding). The per-expert global codebook scale is folded into `suh` and never stored separately.
- **MTP bank (Qwen4):** `language_model.mtp.layers.0.mlp.switch_mlp.{P}.{trellis,suh,svh}`, read by the same decoder;
  rides decode widths only (`TrellisMtpRowsExceedDecode` above `DECODE_ROWS_MAX`).

<a id="tile-order"></a>
### Tile order: `trellis` vs `trellis_pm`

`expert_quant.tile_order` names how routed tiles are stored (absent = pack order `[IT][OT][n]`, `"pair_major"` =
`[OT/2][IT][2][n]` via `layout.tileMajor`, keeping an output tile pair's full K run contiguous):

| `expert_quant.tile_order` | Tensor name | Dtype | Shape |
|---|---|---|---|
| absent | `…{P}[.gN].trellis` | `U16` | `[E, IT, OT, n]` |
| `"pair_major"` | `…{P}[.gN].trellis_pm` | `U16` | `[E, OT/2, IT, 2, n]` |

- Covers every routed trellis in the pack (layers and MTP/DSpark heads); `suh`, `svh`, and dense trunk/drafter banks
  stay in pack order.
- A routed `pair_major` shard carries `__metadata__["tile_order"] = "pair_major"` (pack order stamps nothing).
- **Shard layout:** for gate, up, down and group `gN` ascending: `trellis_pm`, `.suh`, `.svh`, then remaining tensors.
  Header is space-padded to 16 KiB and each `trellis_pm` starts on a 16 KiB page (`layout.page = 16384`), filling gaps
  with zero-filled `U8` 1-D `__pad__.<stem>.<i>` tensors (`< 16384` bytes, listed in the index; skipped by the loader
  and excluded from `total_size`). Off-page starts still load (only losing direct page-aligned reads).
- **Architecture admission:** `reads_pair_major` is true for `deepseek_v41`, `mistral5`, and `hy_v4_flash`.
  `reads_pack_order` is false for `mistral5` and `hy_v4_flash` (pack-order packs refuse with
  `TrellisTileOrderUnsupported`; migrate DeepSeek packs with `sushi repack`).
- **Refusals (`pack_index.validateTileOrderCatalog`):** `TrellisTileOrderUnsupported`, `TrellisTileOrderMixed`,
  `TrellisTileOrderMismatch`, `TrellisGroupGeometry`, `TrellisShardStampMismatch`, `TrellisTileOrderNeedsGroups`.

<a id="repack"></a>
#### `sushi repack <pack>`

In-place repacker (`src/repack.zig`) converting pack-order STQ packs of architectures declaring `pub const repack`
(`deepseek_v41`, `hy_v4_flash`) to `pair_major` (dense trunk/drafter shards stay byte-identical; Qwen4 STQ
packs stay pack-order). Writes `<shard>.repack-tmp` in parallel, calls `F_FULLFSYNC`, re-reads with `F_NOCACHE` and
verifies via `tileMajorInverse` + exact non-trellis/pad comparison before atomic rename + directory fsync, then updates
the index and `config.json` last. Resumable on interruption; exits `0` if already `pair_major`.

Refusals before any write: `RepackNotDownloaded`, `RepackArchitectureUnsupported`, `TrellisTileOrderUnsupported`,
`TrellisShardStampMismatch`, `TrellisTileOrderMixed`, `TrellisTileOrderNeedsGroups`, `RepackShardIsLink`, `RepackNoSpace`
(needs largest remaining shard + 1 GiB), `RepackPackLocked` (`.sushi-repack.lock` live PID), `RepackPackInUse`
(another process holds a shard open).

<a id="pack-revision-writer"></a>
#### Stamping a pack revision (`sushi repack <pack> --pack-revision <id>`)

Writer (`src/repack_stamp.zig`) for [Pack revision](#pack-revision):
- Sets top-level `config.json` `"pack_revision": {"id": "<id>", "unstamped": [...]}` (`id`: 1–64 chars from
  `[A-Za-z0-9._-+]`) and adds `__metadata__["pack_revision"] = "<id>"` to every stamped `.safetensors` shard while
  preserving data bytes and 16 KiB page alignment (or 8-byte alignment for unaligned shards).
- `--shards <name-or-glob>` (repeatable, `*`/`?`, refuses `RepackNoShardMatch` if unmatched) narrows stamping (never
  partial repack); `--unstamped <shard>` (repeatable) lists intentionally unstamped/symlinked shards
  (`RepackShardIsLink` if an unlisted symlink is encountered; `RepackUnknownShard` if missing).
- Uses `<shard>.stamp-tmp` + `F_FULLFSYNC` + SHA-256 data verification + atomic rename, `.sushi-repack.lock`, and
  `RepackNoSpace` / `RepackPackInUse` / `RepackStampConflict` checks. Already-stamped shards skip (resumable).
- `--check` (read-only) verifies `config.json` and every non-`unstamped` shard (`RepackStampMissing`,
  `RepackStampConflict`).

<a id="rate-groups"></a>
### Rate groups (`.gN`)

Contiguous expert runs per layer, each with its own `(gate, up, down)` rates read from its trellis shape:
- **Names:** `<prefix>.<gate|up|down>_proj.gN.<trellis|trellis_pm|suh|svh>`, `N` from `0` without gaps,
  `max_groups = 32`. A layer never mixes grouped and ungrouped names.
- **Router alignment:** sum of group sizes `E_g` must equal router rows; router weights (and correction bias where
  present) follow concatenated group order. `expert_quant.k` stays the ceiling rate across all groups.
- **Refusals:** `TrellisGroupNameInvalid`, `TrellisGroupMissing`, `TrellisGroupGeometry`, `TrellisGroupDtype`,
  `TrellisMixedGroupLayout`, `TrellisGeometry`, `TrellisRouterWidthMismatch`, `TrellisTopKExceedsExperts`,
  `TrellisTopKExceedsReduceBank` (`top_k > 32`), `TrellisCodebookTableRateMissing`, `TrellisRaggedStreamingUnsupported`
  (grouped SSD streaming serves Flash-Next, DeepSeek-V4.1, and Hy4.1-Flash; pruned layers require resident load),
  `TrellisRateGroupsUnsupported` (archs without group support).

## `config.json`

```json
"expert_quant": { "format": "exl3", "k": 3, "codebook": "mcg", "window": 15 }
```

- `format`: `"exl3"` for `mul1`, `mcg`, `alpha` (`andonly` alias); `"stq"` for tabled codebooks (`std1`, `spec1`,
  `pair1`). Legacy format `"exs"`, legacy codebook names (`s1`, `dd1`, `beta`, `sushi1`, `cantona`), tabled codebooks
  under `"exl3"`, or legacy keys (`cantona_constants`, `cantona_scale`, `beta_multiplier`, `beta_mask`) refuse with
  `TrellisCodebookTableLegacyConfig`.
- `k`: JSON number (integer or fractional `n / 16`), widest billed rate in the pack.
- `codebook`: `mul1`, `mcg`, `alpha` (fixed `HashMask`), `std1`, `spec1`, `pair1`. Any unknown name refuses
  (`ExpertLayoutUnsupported`).
- `tile_order`: `"pair_major"` or absent (`TrellisTileOrderUnsupported` otherwise).
- `window`: absent means `16`. Scalar codebooks admit `8..16`. `pair1-w16-v1` admits `16` (`n = 24..64`), `18` (`n = 44..64`),
  or `"16+18"` (`W16` for `n = 24..46`, `W18` for `n = 48..64`; single-width shards stamp their physical width, mixed
  shards stamp `"16+18"` and widest `k`; re-encode older `16+18` packs that used W18 at `n = 44/46`). Unsupported
  widths refuse (`TrellisWindowUnsupported`). `pair1-w18-v3` requires `18` at every rate.

<a id="stq"></a>
### STQ: tabled codebooks (`src/trellis/sources/codebook_tables.zig`)

```json
"expert_quant": {
  "format": "stq", "k": 3, "codebook": "spec1", "window": 15,
  "codebook_table": "spec1-w15", "codebook_digest": "37f72431"
}
```

| Table | Codebook | Window | Admitted rates (`n`) | Pinned digest | Superseded legacy digest |
|---|---|---|---|---|---|
| `std1` | `std1` | any `8..16` | `24..64` (`K1.5..K4`) | `c5dba171` | — |
| `spec1-w15` | `spec1` | any `8..16` | `16..128` (`K1..K8`) | `37f72431` | `2ac2594d` |
| `spec1-w16` | `spec1` | any `8..16` | `16..128` (`K1..K8`) | `a8acacfc` | `753ffa03` |
| `pair1-w16-v1` | `pair1` | `16`, `18`, `"16+18"` | `24..64` (`44..64` for `18`) | `c089b4eb` | — |
| `pair1-w18-v3` | `pair1` | `18` | `32..80` (`K2..K5`) | `9ed5fd49` | — |

For W18 v3, `expert_quant` and each routed expert shard's `__metadata__` must both name
`codebook_table: "pair1-w18-v3"` and `codebook_digest: "9ed5fd49"`. A different table can decode
the same bytes to different weights at the same rate. Sushi rejects missing or mismatched v3 stamps.

- **Digest (`digestOf`):** first 8 lowercase hex digits of SHA-256 over lines `<n>,<c0>,...,\n` (8-hex-digit constants,
  ascending even `n`).
- **Decode:** `std1`/`spec1` hash one codeword (`p = cw * mult`, add the two f16 halves of `p & mask` in f16, scale by
  `4096`; `std1` uses `0x840C1F37`/`0x8FFE8FD0` at every rate). `pair1` decodes weights `2j` and `2j+1` from weight
  `2j+1`'s window with `(mult, rot, mask0, mask1)` (`Decode.pairForRate`).
- **Refusals (`codebook_tables.resolve`):** `TrellisCodebookTableUnknown` (missing/unknown table, incl. removed
  `*-partial`), `TrellisCodebookTableDigestMismatch`, `TrellisCodebookTableWindowMismatch`,
  `TrellisCodebookTableCodebookMismatch`, `TrellisCodebookTableRateMissing`, `TrellisCodebookTableUndecodable`,
  `TrellisCodebookTableLegacyConfig` (superseded digests `2ac2594d`/`753ffa03`, legacy table prefixes `s1-`/`sushi1-`/
  `beta-`/`dd1-`/`cantona-`, or legacy keys; update `config.json` metadata to migrate).
- **Config validation:** wrong JSON types or out-of-range values fail with `InvalidConfigField` (`InvalidQwen4Geometry`
  for invalid Qwen4 dimensions); served configs are pinned in `src/fixtures/model-configs/`.

## Architecture pack layouts

<a id="dsv41-stq"></a>
### DeepSeek-V4.1 STQ (`deepseek_v41`)

- `expert_quant` (STQ PAIR1): rate groups `model.layers.{L}.mlp.switch_mlp.{P}.gN.{trellis|trellis_pm,suh,svh}`
  (streamed) and DSpark `mtp.{i}.mlp.switch_mlp.{P}[.gN].*` (resident). Router `layers.{L}.ffn.gate.{weight,bias}`
  follows group order; `swiglu_limit` must be an integer.
- `trunk_quant` (STQ SPEC1): 128-grid linears stored as `<base>.{trellis,suh,svh}` (grouped `attn.wo_a` as
  `[o_groups, in/16, o_lora/16, n]`, head as `head.*`); off-grid `weights_proj` stays FP8.
- Embedding may be affine `embed.{weight,scales,biases}`. Engram shards stay BF16/cloned (`engram-model-*`).
- Refusals: `Dsv41WeightLayout`, `UnsupportedDsv41Config`, `ExpertLayoutUnsupported`.

<a id="qwen4-stq"></a>
### Flash-Next trellis trunk (`qwen4_exp` / `qwen4_moe`)

- `trunk_quant` (STQ tabled codebook; EXL3 codebooks refuse `InvalidQwen4ConfigField`): per-tensor 128-grid dense
  projections (`self_attn.{q,k,v,o}_proj`, `indexer.index_qk_proj`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`,
  `mlp.shared_expert.*`, dense `mlp.*`, `language_model.lm_head`, `mtp.layers.0.<same>`) stored as
  `<base>.{trellis,suh,svh}` with no affine triple beside them. `suh`/`svh` stay F16. Stacked decode groups (q/k/v,
  qkv/z, gate/up) require equal rates to fuse.
- `mtp_quant` (optional): STQ block overriding `expert_quant` for `language_model.mtp.layers.0.mlp.switch_mlp.*`
  (omitted inherits `expert_quant`; `pair_major` refused `TrellisTileOrderUnsupported`).
- Off-grid/small tensors (`in_proj_{a,b}`, HC mixes, routers, PLE `key`/`value`, `mtp.fc_*`, `embed_tokens`, norms)
  stay as stored. Refusals: `TrunkQuantMissing`, `TrunkStqLayout`, `TrellisCodebookTableRateMissing`.

### Mistral 5 (`mistral5_lossless_v1` & `mistral5_stq_v1`)

In `params.json`, `sushi_mistral5_pack` records `pack_version = 1`, `format` (`"mistral5_lossless_v1"` — `:lossless`
pack alias — or `"mistral5_stq_v1"`), `trunk_codec` (`fast6_g1` default or `fast8`), `output_codec` (`fast8` default in
lossless, `fast6_g1` in STQ, or `bf16`), `embedding_codec` (`fast8` default in lossless, `fast6_g1` in STQ),
`vision_codec` (`fast8` or `bf16`; `fast6_g1` refused), `expert_format` (`"mxfp4"` or `"pair1"`), optional
`hybrid_probe`, `prune_mode` (`per_expert` or `per_layer`), and `block32_only`. Both formats load on Sushi Cooler and
are accepted by `libsushi_engine.dylib` (`guest = true`). Without `sushi_mistral5_pack`, the loader reads the raw
consolidated checkpoint.

- **Dense codecs (`sm64_fwht128_v1` along K, `G = K / 128`, no bias):** multiply codes by scale, apply normalized
  128-point FWHT in F32, apply SplitMix64 signs indexed by column across blocks. Off-128 widths, vision adapters/norms,
  routers, indexer `wk`/`weights_proj`, convs, and biases keep source precision. Paired block-32 `.qscale_weight`
  matrices round to FP8 E4M3 (`±448`) before encoding and drop `.qscale_weight`.

| Codec | `.weight` | `.scales` | Cost |
|---|---|---|---|
| FAST8 (`I8-H128-B128H`) | `I8 [N, K]` (`-127..127`) | `F16 [G, N]` (contiguous in `N`) | `8.125` bpw |
| FAST6-G1 (`FAST6-V2-G1-EBCH12-C2K`) | `I32 [N, 24*G + 2*ceil(G/4)]` | `F32 [1, N]` | `6.125` bpw + row pad/scale |

  FAST6-G1 stores 24 LE words/block (16 low-nibble words + 8 2-bit high-magnitude/sign words, low lanes first) followed
  by `G` LE u16 metadata entries zero-padded to a multiple of 4 (bits `0..3` E2M2 scale, `4..10` linear mask, `11`
  inversion, `12..15` eBCH(128,12,56) Gold-trace coset).

- <a id="mistral-5-stq"></a>**Mistral 5 STQ (`format = "mistral5_stq_v1"`, `expert_format = "pair1"`):** stores W16 PAIR1 groups in router order
  (streamed or resident; MTP resident when enabled; squared-ReLU tanh clamp `16`; `top_k <= 16`). Each MoE layer has
  `experts.pair1_meta` (`U32 [G, 4]`: `[count, padded_H, rate_n1, rate_n2]`; legacy `[G, 3]` shares rate; even
  `24..64`) and 6 tensors per group `g0..g{G-1}`: `w1.trellis_pm` `U16 [C, H/32, L/16, 2, n1]`, `w2.trellis_pm`
  `U16 [C, L/32, H/16, 2, n2]`, plus F16 `suh`/`svh`. Temporary `hybrid_probe = true` packs may mix PAIR1 and MXFP4
  layers (resident-only; missing PAIR1 layers require complete ragged MXFP4 banks and router rows in
  `routers.safetensors`).
- **Mistral 5 MXFP4 resident layout (`mistral5_lossless_v1`):** each `layers.{i}.experts` / `mtp_layers.0.experts`
  shard stores `U32 expert_h[E]`, `U64 offsets[E+1]`, and per expert `w1.weight U8 [H, L/2]`, `w2.weight U8 [L, H/2]`
  (even lane low nibble; `H = 0` gets a neutral 32-row block in memory) plus inline UE8M0 scale encoding selected by
  `U8 weight_scale.mode[1]`:
  - Mode `0`: `U8 weight_scale[R, C]`.
  - Mode `1`: `U8 .lut[4]` (last byte 0) + `U8 .codes[ceil(R*C/4)]` + escapes.
  - Mode `2`: `U8 .row_base[R]` + `U8 .codes[R, ceil(C/4)]` + escapes.
  Modes 1–2 pack four 2-bit codes/byte (low first); code `3` reads `U32 .esc_idx[K]` (strictly ascending) and
  `U8 .esc_val[K]`.

<a id="hy4flash-stq"></a>
### Hy4.1-Flash STQ (`hy_v4_flash`)

- `expert_quant` (STQ PAIR1, `pair_major` only): routed rate groups `model.layers.{L}.mlp.switch_mlp.{P}.gN.{trellis_pm,suh,svh}`
  (uniform `4bpw` or 3-group Robust Fisher `2.0/2.25/2.5 bpw`); routers follow group order.
- `trunk_quant` (STQ SPEC1 `spec1-w15`): 128-grid BF16 weights for trunk, embedding, `lm_head`, and DFly2.1 5-layer
  drafter (`--drafter-k 4`, `model.dfly_layers.logit_correction.out_proj` kept at `K6`); off-grid tensors (`kv_a_proj_with_mqa`,
  norms, HC mixes, indexer, `mtp_fusion.gate*`, `confidence_head.*`) stay BF16.
- **Vision (`FAST8` default):** the 6 linear projections per `vit.layers.<L>.*` block (`q/k/v/o_proj`, `dense_h_to_4h`,
  `dense_4h_to_h`) store `I8 [N, K_pad]` (`K_pad = alignUp(K, 128)`, `sm64_fwht128_v1`) + `F16 [K_pad/128, N]` `.scales`
  (`--vision-codec bf16` keeps BF16); embeddings, norms, biases, and `vit.perceive.*` stay BF16.
- **Engram (`sym_i8_row` default):** `model.layers.{L}.engram_layer.multi_head_embedding.*` shards store `U8 [rows, head_dim + 2]`
  (`i8[head_dim]` codes + LE `f16` row scale; `98 B/row`, `__metadata__.engram_format = "sym_i8_row"`, `config.json`
  `"engram_tables": "sym_i8_row"`), or BF16 clones (`--engram-codec bf16`).

<a id="pack-revision"></a>
## Pack revision

Prevents serving folders that mix two uploads under the same model name (`src/pack_stamp.zig`, checked first in
`model.loadWeightsForConfig`, headers only):
- `config.json`: `"pack_revision": {"id": "2.0", "unstamped": ["engram-model-00047-of-00048.safetensors"]}`
  (`unstamped` optional; matches basename or pack-relative path). Packs without `pack_revision` load as legacy.
- Every indexed shard (or every `.safetensors` one directory deep if no usable index) outside `unstamped` must carry
  `__metadata__["pack_revision"] = "<id>"`; otherwise load fails with `PackRevisionMixed` (HTTP 503
  `pack_revision_mixed`), naming each mismatched shard (unstamped reads as `1.0`).
- `/v1/models` exposes `meta.pack_revision` and `/props` exposes `pack_revision` (`null` if absent).
- `sushi pull` writes `.sushi-pull.json` (v2: repo, commit, file size, content ID, and inode/mtime seal for binary
  files); the engine requires a valid seal on pulled packs ([server-lifecycle](server-lifecycle.md#pack-state)).

<a id="the-shard-stamp"></a>
## The shard stamp

Safetensors `__metadata__` string keys read by the engine (`pack_index.validateShardStamps` / `trellis.shardStampAgrees`):

| Key | Value |
|---|---|
| `format` | `exl3` or `stq` |
| `k` | Rate as written (`2.25`, `4`); narrower passes, wider refuses |
| `codebook` | `mul1` \| `mcg` \| `alpha` \| `std1` \| `spec1` \| `pair1` (legacy shard stamps `s1`/`beta`/`sushi1` -> `spec1`, also accepted by `std1`; `dd1`/`cantona` -> `pair1`) |
| `window` | Codeword width (`12`, `15`, `16`, `18`, `16+18`) |
| `tile_order` | `pair_major` on `trellis_pm` shards; absent on pack-order shards |

Disagreement refuses before upload (`TrellisShardStampMismatch`); unstamped legacy shards are admitted. `validateTileOrderCatalog`
runs across all `.trellis_k4` packs. Stored-affine shards stamp `format: affine`, `bits`, `group_size`.

<a id="expert-cache-profile"></a>
## Optional sidecars: `expert_cache_profile.json` and `expert_usage.json`

- **`expert_cache_profile.json`:**
  `{"version": 1, "experts": E, "top_k": K, "tokens": N, "source": "...", "layers": [[c0..c(E-1), cold], ...]}` where
  `c[d]` is LRU hits gained from the `(d + 1)`-th cache slot. Greedily allocates the ledger's uniform slot total by
  hits/byte above each layer's floor (`max(1 per group, uniform/4)`). Invalid/missing files fall back to uniform; logs
  `[expert-stream] slots per layer: profile (min..max)` or `uniform (n)`.
- <a id="expert-usage"></a>**`expert_usage.json`** (`src/expert_usage.zig`):
  `{"version": 1, "source": "...", "tokens": N, "top_k": K, "layers": [[count per expert in shard order], ...]}` used by
  `--drop-expert n` (`n` must be a multiple of `8`, `E <= 512`, `n + top_k < E`, never emptying any rate group). Ranks
  by count ascending, ties by expert ID. Refusals: `ExpertUsageMissing`, `ExpertUsageVersion`, `ExpertUsageShape`,
  `ExpertUsageMalformed`, `DropExpertTooMany`, `DropRouterTooWide`, `DropEmptiesRateGroup`.

Neither sidecar touches a shard, so adding one requires no re-stamp.

## Component packs, fixtures, quality bar, and loader invariants

- **Component packs:** flat layout separating embeddings, output head, trunk shards, one routed-expert shard/layer,
  MTP, and vision with unchanged tensor names in `model.safetensors.index.json` and `ngram_table.bin` outside
  safetensors. Shared files are immutable (replace, never edit in place).
- **Fixtures:** `src/trellis/sources/fixtures/exl3_*_linear.safetensors` and `exl3_pair1_tiles.safetensors` are `@embedFile`d by
  `src/trellis/sources/expert_trellis.zig` (`exl3_k2p5_mcg_w12_linear.safetensors` pins window-12 decoding).
- <a id="quality-bar"></a>**Quality bar:** judge packs by KLD vs the lossless teacher (`sushi kld capture|compare`,
  [quality-kld](quality-kld.md)), never byte-identity against an affine pack.
- **Universal loader rules:**
  - Expert layout solves from packed shapes (`src/expert_store.zig`); affine bits outside `{2,3,4,5,6,8}` refuse at
    parse.
  - Quant modes resolve per weight from scales dtype (`fp8` vs `affine`); dense checkpoints load without `.scales`.
  - A table may be quantized only where the reader has a quantized-gather path.
  - When two shards hold the same tensor name, `CheckpointCatalog` loads from the shard named in the index.
