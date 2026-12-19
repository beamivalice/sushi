# Pack format — the consumer contract

What this engine reads out of an EXL3 pack, and what `src/encoder/` writes back.
`bento pack` ([encoder](encoder.md)) writes a whole pack; the numerical core and the shard writer are
[engine-exl3-encoder](engine-exl3-encoder.md).
A change to any line here is a format change.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related:
[encoder](encoder.md), [engine-exl3-experts](engine-exl3-experts.md), [quality-kld](quality-kld.md),
[qwen4-arch](qwen4-arch.md), [mimo2-arch](mimo2-arch.md).

Readers in this repo: `src/expert_store.zig`, `src/pack_index.zig` (`validateShardStamps`, `validateExl3Catalog`, `validateTileOrderCatalog`), `src/pack_stamp.zig` (pack revision), and `src/exl3/pack.zig` (layout), `src/exl3/root.zig`
(`expert_quant` parse), `src/exl3/codebook_tables.zig` (STQ tables), `src/exl3/expert_exl3.zig` (decode), `src/mimo2/mimo_source.zig` (`validateShardStamps` delegation), `src/dsv41/dsv41_source.zig`, `src/qwen4/qwen4_load.zig`, `src/hy4flash/hy4_load.zig` / `hy4_census.zig` / `hy4_stq.zig`,
`src/model_weights.zig` (weight loading).

## Routed-expert tensors

Routed experts are stacked per layer and projection, expert `e` on axis 0, so a
gather kernel indexes it directly. Per MoE layer `L` and projection `P` in
`{gate_proj, up_proj, down_proj}`:

| tensor | dtype | shape |
|---|---|---|
| `<prefix>.layers.{L}.mlp.switch_mlp.{P}.trellis` | `U16` | `[E, in/16, out/16, n]` |
| `<prefix>.layers.{L}.mlp.switch_mlp.{P}.suh` | `F16` | `[E, in]` |
| `<prefix>.layers.{L}.mlp.switch_mlp.{P}.svh` | `F16` | `[E, out]` |

`<prefix>` is the arch's own nesting: `language_model.model` for `qwen4_exp`,
`model` for `mimo_v2`. Every other module keeps the trunk's own names and
layout; only the routed banks are EXL3.

`n` is the packed halfwords per 256-weight tile and it, not an integer K, is
what every reader keys on: weight `t`'s codeword is the configured window ending at
`((t+1)*n)>>4`. Even `n` in `[16, 128]` is admitted (K1 to K8) — 24 = K1.5, 36 = K2.25, 48 = K3,
64 = K4. `k` printed anywhere reads 2.25, never 36. The per-tensor rate is read
from the trellis shape, so a shard at or below the config's rate is over-billed
rather than refused; a wider one refuses.

`in` and `out` are the tile grid times 16, and the Hadamard block is 128
(`H128`), so both must be multiples of it.

<a id="tile-order"></a>
### Tile order: `trellis` and `trellis_pm`

A pack stores a routed expert's tiles either in the pack order above, `[IT][OT][n]` per expert (`IT` = in/16, `OT` =
out/16), or in the order the decode and prefill kernels read, `pair_major`: `[OT/2][IT][2][n]` per expert, so an
output tile pair's whole K range is one run (`layout.tileMajor` maps the first into the second). `expert_quant.tile_order`
names it; absent is the pack order.

| `expert_quant.tile_order` | trellis tensor | dtype | shape |
|---|---|---|---|
| absent | `…{P}[.gN].trellis` | `U16` | `[E, IT, OT, n]` |
| `"pair_major"` | `…{P}[.gN].trellis_pm` | `U16` | `[E, OT/2, IT, 2, n]` |

- The bytes of expert `e` of a `trellis_pm` tensor are `layout.tileMajor` of the bytes of expert `e` of the `trellis` it
  replaces. `suh`, `svh` and every other tensor keep their names, shapes and bytes. The rename is deliberate: a build
  that does not know `trellis_pm` finds no `trellis` and refuses the pack, never reading tiles in the wrong order.
- It covers every routed trellis of the pack, the layers' and an MTP or DSpark head's (`mtp.{i}.mlp.switch_mlp…`).
- A shard that holds routed trellis tensors carries `tile_order` in its safetensors `__metadata__` (`pair_major`; the
  pack order stamps nothing).
- A reader takes `IT`, `OT` and `n` from the 5-D shape (`OT = 2 * shape[1]`, `IT = shape[2]`, `shape[3] = 2`).
- **Shard layout.** A layer shard's data runs, for gate, up, down, each by group `gN` ascending: `trellis_pm`, its
  `.suh`, its `.svh`; then every other tensor in source order. The header is padded with spaces to a 16 KiB multiple
  and every `trellis_pm` starts on a 16 KiB page of the file. Where the previous tensor does not end on a page, a
  zero-filled `__pad__.<shard stem>.<i>` tensor (`U8`, 1-D, under 16384 bytes) fills the gap and is listed in the index
  (safetensors readers reject gaps). The engine skips every `__pad__.` key: it is not loaded, billed or validated.
  The index's `total_size` counts the tensors, never the pads.
  The published DeepSeek revision 2.0 starts 43 of its `trellis_pm` tensors on a 4 KiB block rather than a 16 KiB
  page; the loader accepts any start, and only the direct-read share depends on it.
- Only `deepseek_v41`, `hy_v4_flash`, and `step5_vl` read `pair_major` (their `config_facts.reads_pair_major`; the parse refuses the order under any other arch). `hy_v4_flash` and `step5_vl` read nothing else (`reads_pack_order` false): a pack-order pack is refused at parse, `Exl3TileOrderUnsupported`, and migrated by `sushi repack <pack>`. The refusal keys on the routed experts: dense trunk or drafter banks stay in the pack order. A load skips every `__pad__.` key. The streaming engine lands the bytes in the slot pools unchanged: no CPU
  reshuffle, and a read whose file offset, length and destination lie on pages goes straight into the slab. A
  pair-major pack's rate-group pools always start on pages (the layer's bill grows by under one page per pool, per
  projection), so a trellis that is off its page costs only its own reads their direct path.
- Refused by name: `Exl3TileOrderUnsupported` (a value other than `pair_major`, `pair_major` under another
  architecture, or the pack order under Hy4-Flash), `Exl3TileOrderMixed` (both keys in one pack or layer), `Exl3TileOrderMismatch` (the index names the
  other order than the config), `Exl3GroupGeometry` (a `trellis_pm` shape that is not its projection's grid),
  `Exl3ShardStampMismatch` (a shard of routed trellis tensors whose stamp is not the config's order),
  `Exl3TileOrderNeedsGroups` (a `pair_major` layer that is not rate-grouped).
- `model.loadWeightsForConfig` checks every routed shard's order, grid and stamp (`pack_index.validateTileOrder`) for every
  EXL3/STQ pack, resident or streamed, whatever the arch, before any weight is read.

<a id="repack"></a>
#### `sushi repack <pack>`

`sushi repack <pack>` (one positional; options below; a path, relative directory or known alias, never downloaded) turns a
pack-order STQ pack into the pair-major one, in place. It is the one repacker, and shared: an arch whose packs can be
pair-major (`deepseek_v41`, `hy_v4_flash`, `step5_vl`) declares `repack` in its `arch.zig` (the key text before a routed
projection, `.mlp.switch_mlp.` for each, and the `text_config` key of the expert's hidden width: `hidden_size` for
DeepSeek and Step-5, `routed_expert_hidden_size` for Hy4, whose experts are narrower than its trunk), any other arch is `RepackArchitectureUnsupported`.

- It repacks every routed rate group (`<layer>.mlp.switch_mlp.<proj>.g<N>.trellis`, a trunk layer's or a head's) and
  nothing else: a dense trellis bank (a SPEC1 trunk matrix, a DFly2 drafter layer) has no pair-major form and its shard
  is left byte for byte. Qwen3.8-Flash-Next STQ packs stay in the pack order, the one exemption.

- It writes the shard layout above (trellis, scales, pads; `__metadata__` keeps its source fields and adds `tile_order`).
- Refusals before any write: `RepackNotDownloaded`, `RepackArchitectureUnsupported`, `Exl3TileOrderUnsupported` (not
  STQ, or another `tile_order`), `Exl3ShardStampMismatch`, `Exl3TileOrderMixed` (a shard with both orders, or a
  pair-major shard not written by this command), `Exl3TileOrderNeedsGroups`, `RepackShardIsLink` (a routed shard that
  is a symlink), `RepackNoSpace` (free disk under the largest remaining shard plus 1 GiB), `RepackPackLocked`
  (`.sushi-repack.lock` holds a live pid; a dead pid's lock is taken over), `RepackPackInUse` (another process has a
  shard open: a running server would read pair-major bytes under the pack order). A pack whose config already says
  `pair_major` prints "already pair-major" and exits 0.
- Per shard: write `<shard>.repack-tmp` (parallel workers at fixed offsets, so the bytes do not depend on the thread
  count), `F_FULLFSYNC`, re-read it with `F_NOCACHE` and compare with the original (every `trellis_pm` expert through
  `layout.tileMajorInverse`, every other tensor byte for byte, pads zero, header equal to the plan), rename over the
  shard, fsync the directory. Peak extra disk is one shard. Then the index (renamed keys, pads), then `config.json`
  (`tile_order` inserted into `expert_quant`, every other byte unchanged), then a check of the result as a loader reads it
  (config and index name pair-major, every routed shard passes the structure check, each grid is a pair-major grid of
  the pack's hidden and expert widths).
- A run cut short leaves shards in both orders under a pack-order index and config, which the loader refuses
  (`Exl3TileOrderMixed` / `Exl3TileOrderMismatch`); repeating the command skips the pair-major shards that pass the
  structure check and finishes. The output is byte-identical run to run and box to box.

<a id="pack-revision-writer"></a>
#### Stamping a pack revision (writer side)

`sushi repack <pack> --pack-revision <id>` stamps a pack with a revision; the loader's check is [Pack revision](#pack-revision).

- Format: `config.json` gains a top-level `"pack_revision": {"id": "<id>", "unstamped": [<shard file names>]}` (replaced
  where it stands, else the last member; every other byte and key order unchanged). Every other `.safetensors` shard of
  the pack directory gets `__metadata__["pack_revision"] = "<id>"`; the other metadata keys, the tensor entries and
  every data byte are unchanged. An id is 1 to 64 characters from letters, numbers and `. _ - +`.
- Header: 8-byte little-endian length, the JSON, spaces to alignment, then the data (`data_offsets` are relative to the
  data start, so they do not change). The padding keeps a page-aligned data start page-aligned (pair-major tiles are
  read from page-aligned offsets); any other shard stays 8-byte aligned.
- `--shards <name-or-glob>` (repeatable; `*` and `?`) stamps only the matching shards, so a revision can land in steps;
  `config.json` is written last, and a loader refuses the pack until every shard not in `unstamped` carries the id. A
  pattern that matches nothing is `RepackNoShardMatch`, before a write. On a pack-order STQ pack of an arch that declares `repack` the whole
  pack is repacked first (a partial repack is no pack); `--shards` narrows only the stamping.
- A symlinked shard is never rewritten through the link: `--unstamped <shard>` (repeatable) lists it, and an unlisted
  one is `RepackShardIsLink` naming it; a listed name that is no shard is `RepackUnknownShard`.
- Safety as for the repack: `<shard>.stamp-tmp` beside the shard, `F_FULLFSYNC`, re-read (header equal to the original
  plus the one key, data section SHA-256 equal), rename, directory fsync; free disk of the largest shard plus 1 GiB
  (`RepackNoSpace`); the `.sushi-repack.lock` and the in-use refusal. A shard already carrying the id is skipped, so a
  rerun resumes; another id in a shard or in `config.json` is `RepackStampConflict`, naming it; re-run with that id.
- `--check` (read only, optionally with `--pack-revision` and `--shards`): `config.json` has the member and every shard
  not in `unstamped` carries its id (`RepackStampMissing`, `RepackStampConflict`).

### MTP bank

The MTP head's own MoE layer is the same three tensors under the head's prefix
(`language_model.mtp.layers.0.mlp.switch_mlp.{P}.{trellis,suh,svh}`) and is read
by the same decoder. It shares the trunk's geometry, which is why a converter's
resume names its shards `mtp-…`: geometry alone cannot tell the two apart.

Its rows ride the decode chain and refuse wider
(`Exl3MtpRowsExceedDecode`).

### suh / svh, and the g-scale

`suh` scales the input before the Hadamard and `svh` scales the output after it
(`expert_exl3.prepareInput` / `finishOutput`), both through f16 rounding. The
converter's per-expert global codebook scale is **folded into `suh`** — it is
divided out there and never stored as a separate field, so the engine applies
one scale vector per side and nothing else.

<a id="rate-groups"></a>
### Rate groups (per-expert rates, uneven expert counts)

A layer's routed experts may be split into **rate groups**: contiguous runs of experts, each group an ordinary
stacked bank per projection with its own rate, read from its own trellis shape.
- Names: `<prefix>.<gate|up|down>_proj.gN.<trellis|trellis_pm|suh|svh>`, `N` from 0 with no gaps, at most 32 groups;
  `<prefix>` is `language_model.model.layers.L.mlp.switch_mlp` (Qwen), `language_model.mtp.layers.0.mlp.switch_mlp`
  (Qwen MTP), `model.layers.L.mlp.switch_mlp` (MiMo, DeepSeek-V4.1, Hy4-Flash), or `mtp.i.mlp.switch_mlp` (DSpark). A layer without `.gN` names is one group, as before; a layer
  never mixes the two.
- Each group holds all nine tensors: U16 trellis `[E_g, in/16, out/16, n]` (or `[E_g, OT/2, IT, 2, n]` `trellis_pm`), F16 `suh` `[E_g, in]`, F16 `svh`
  `[E_g, out]`. Gate, up and down may each have their own n.
- The layer's expert count is the sum of its group sizes and must equal the router's rows; router rows (and MiMo's / Hy4's
  correction bias) follow the concatenated group order, so router index e is (group, local) by cumulative sizes.
  Pruned experts are simply absent. Top-k must fit the layer.
- No new config field: `expert_quant.k` stays the ceiling every group's rate must fit under.
- Refused by name: `Exl3GroupNameInvalid`, `Exl3GroupMissing`, `Exl3GroupGeometry`, `Exl3GroupDtype`,
  `Exl3MixedGroupLayout`, `Exl3TrellisGeometry` (a rate this build cannot decode), `Exl3RouterWidthMismatch`,
  `Exl3TopKExceedsExperts`, `Exl3RaggedStreamingUnsupported` (SSD streaming of a rate-grouped layer is supported on Flash-Next, DeepSeek-V4.1, and Hy4-Flash; pruned expert layers and other archs' rate groups require resident loading,
  [engine-expert-streaming](engine-expert-streaming.md#rate-groups)) and `Exl3RateGroupsUnsupported` (a GLM layer cannot
  be grouped: Qwen, MiMo, DeepSeek-V4.1, and Hy4-Flash serve groups).
- A group's rates are checked against the pack's codebook table like any bank (`Exl3CodebookTableRateMissing`).
- The engine serves any group count with one decode dispatch per projection stage and each GEMM once per group at
  prefill ([engine-exl3-experts](engine-exl3-experts.md#rate-groups)): the decode cost is the rate mix, not the count.

## `config.json`

```json
"expert_quant": { "format": "exl3", "k": 3, "codebook": "mcg", "window": 15 }
```

- `format` — `exl3` for MUL1, MCG and alpha; `stq` for the codebooks that name a table (`std1`, `spec1`, `pair1`). Any other
  string, or a table codebook under `exl3` or MCG/MUL1/alpha under `stq`, is refused (`ExpertLayoutUnsupported`; a
  config naming a name from before STD1, SPEC1 and PAIR1 (codebook `s1`, `dd1`, `beta`, `sushi1` or `cantona`, a table `s1-*`, `sushi1-*`, `beta-*`,
  `dd1-*` or `cantona-*`, format `exs`, a table codebook under `exl3`) is `Exl3CodebookTableLegacyConfig`: migrate its config by tool).
- `k` — the rate, a JSON number and possibly fractional. It names the WIDEST
  rate a layer packs and is what the engine bills.
- `codebook` — `mul1` or `mcg`. MCG is the codebook for new packs; MUL1 serves
  turboderp's packs; `alpha` (`andonly`, its earlier name) is accepted too and decodes as `decodeHashMask(cw, ALPHA)` says;
  `std1` and `spec1` (together: the codebooks called `s1`, `beta` and `sushi1` before STD1, SPEC1 and PAIR1) decode the same way
  with one `(multiplier, mask)` row per bank rate and must name their codebook table (`codebook_table`, `codebook_digest`). `std1` is the
  standardized codec: its one table `std1` holds the pair `0x840C1F37`/`0x8FFE8FD0` at every rate, the pair every pack used before the
  per-rate tables, and decodes at every `window` 8..16. `spec1` is the special per-rate, per-window codec: `spec1-w15`
  (digest `37f72431`, every even n 16..128, so K1 to K8) or `spec1-w16` (digest `a8acacfc`, every even n 16..128, so K1 to K8), the table's window being where it
  was tuned, so a SPEC1 pack may use any `window` 8..16. Each table holds one row per even n of its own run; a bank
  rate outside it is `Exl3CodebookTableRateMissing`. `spec1-w15` grew from n 24..64 (digest `2ac2594d`) and `spec1-w16`
  grew from n 24..64 (digest `753ffa03`) with those rows unchanged: a config still stamped with either superseded digest
  is `Exl3CodebookTableLegacyConfig`, re-stamped by sashimi's
  `codebook_table_migrate.py` (config only, no shard is touched). A pack that names no table
  is refused, a table's old name (`s1-w15`, `s1-w16`, `s1-global`, `sushi1-*`, `beta-*`) is `Exl3CodebookTableLegacyConfig`,
  a config carrying the global pair as `beta_multiplier` and `beta_mask` is `Exl3CodebookTableLegacyConfig` too: sashimi's
  `codebook_table_migrate.py` rewrites them (the global pair to `std1`). The window-15 partial table (`s1-w15-partial`) was removed and is an unknown
  table (`Exl3CodebookTableUnknown`): such a pack is reconverted;
  `pair1` (`dd1` before) is the pair-wise codec at window 16 or 18. Weight t reads the window of weight `t | 1`, and one product decodes
  both weights of the pair with its rate's row (`pair1Pair`). The config names its table (`pair1-w16-v1`)
  and digest at both widths. An unknown table, a digest, window (PAIR1) or codebook mismatch, a legacy `cantona_constants` or `beta_multiplier` config or a
  bank at a rate the table has no row for is refused by name (`Exl3CodebookTable*`; `src/exl3/codebook_tables.zig`);
  any other name is `ExpertLayoutUnsupported` (in a shard
  stamp, `Exl3ShardStampMismatch`). The codebook and window follow the MODEL: `exl3.moe` sets them
  (`expert_exl3_kernels.setDecodeParams`) before every dispatch, so packs with
  different codebooks can be resident together, and every weight kernel
  inlines its `exl3_pairh`.
- `tile_order` — `pair_major` when the routed trellises are stored `trellis_pm` ([tile order](#tile-order)); absent
  for the pack order. Any other value is `Exl3TileOrderUnsupported`.
- `window` — the codeword width the search hashed, 8..16 or 18 for PAIR1 at even n = 44..64. **Absent means 16.**
  PAIR1 also accepts `"window":"16+18"` across the full table. Each bank uses 16 bits at even n = 24..46
  and 18 bits at even n = 48..64. A shard holding both widths stamps `16+18` and its widest K.
  A single-width shard can stamp the physical width matching its K.
  Re-encode older `16+18` packs that used W18 at n44 or n46 before loading them. A mixed stamp
  records only the widest K and cannot distinguish the old cutoff from the current one.
  The same bitstream decodes to different weights at each width, so a window
  this build cannot decode is `Exl3WindowUnsupported`, never a fallback to 16.

`num_experts_per_tok` must be ≤ 32 (the decode reduce bank,
`Exl3TopKExceedsReduceBank`).

<a id="stq"></a>
### STQ: codebooks that name a table

```json
"expert_quant": { "format": "stq", "k": 3, "codebook": "std1", "window": 15,
                  "codebook_table": "std1", "codebook_digest": "c5dba171" }
```

`format: stq` carries `std1`, `spec1` or `pair1`. The config names the codebook table whose constants every bank
decodes with and that table's digest; `src/exl3/codebook_tables.zig` holds the tables, and a pack names one the build
holds or is refused. Other keys in the block (provenance) are not read. `k` is the ceiling every bank's rate fits
under, as for `exl3`, and must itself be a rate the table has a row for.

| table | codebook | window | rates (n) | digest |
|---|---|---|---|---|
| `std1` | `std1` | any 8..16 | 24..64 | `c5dba171` |
| `spec1-w15` | `spec1` | any 8..16 | 16..128 (K1 to K8) | `37f72431` |
| `spec1-w16` | `spec1` | any 8..16 | 16..128 (K1 to K8) | `a8acacfc` |
| `pair1-w16-v1` | `pair1` | 16, 18 or `16+18` | 24..64 (16 or mixed), 44..64 (18) | `c089b4eb` |

- A table holds one row of constants per even n of its own range; a bank at a rate outside it is
  `Exl3CodebookTableRateMissing`. The digest is the first 8 hex digits of sha256 over one text line per row, ascending
  n: `<n decimal>` then each constant as `,` and 8 lowercase hex digits, then a newline (`digestOf`).
- `std1` and `spec1` decode one codeword to one weight: `p = cw * mult`, the two f16 halves of `p & mask` are added
  in f16, and the sum is scaled by 4096 (exact). A row is `(mult, mask)`; `std1` has the one pair `0x840C1F37` /
  `0x8FFE8FD0` at every rate. The table's window is where its rows were tuned and nothing more: these two decode at
  any window, masked as for MCG.
- `pair1` decodes the pair of weights 2j and 2j+1 from the window of weight 2j+1 with its rate's row
  `(mult, rot, mask0, mask1)`; it hashes the low 16 or 18 bits of the circular stream without adding tile padding.
- Refused by name at load: `Exl3CodebookTableUnknown` (no table, or a name this build does not hold),
  `Exl3CodebookTableDigestMismatch`, `Exl3CodebookTableWindowMismatch`, `Exl3CodebookTableCodebookMismatch` (the table
  is for another codebook), `Exl3CodebookTableRateMissing`, `Exl3CodebookTableUndecodable` (a PAIR1 table whose
  rows the kernels have not compiled), and `Exl3CodebookTableLegacyConfig`: a digest this build retired. `spec1-w15`
  held n24..64 under digest `2ac2594d` and `spec1-w16` held n24..64 under digest `753ffa03` before growing to n16..128;
  their rows at n24..64 are unchanged, and only the config's digest field changes for a pack to load.

The parser trusts no field: a wrong JSON type or a value outside its field's range is `InvalidConfigField`
(`cfgField`/`cfgInt`/`cfgF32`), a JSON `null` leaves the default (`sliding_window: null` still disables), and a
qwen4_exp geometry the forward divides by or indexes with is `InvalidQwen4Geometry`. The served packs' configs, cut
to what the engine reads, are committed in `src/fixtures/model-configs/` and pinned by a parse test.

<a id="dsv41-stq"></a>
### DeepSeek-V4.1 STQ packs (`deepseek_v41`)

A `deepseek_v41` pack may store its routed experts, its trunk linears and its head as trellis banks; every tensor it
does not convert keeps the release's own name and format (FP8 + scale, or dense).
- `expert_quant`: an STQ block (PAIR1 for the routed experts). The banks are rate groups under the routed nesting,
  `model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj.gN.{trellis,suh,svh}`, every layer, and they stream; the router
  rows `layers.{L}.ffn.gate.{weight,bias}` follow group order. `swiglu_limit` must be a whole number (the clamp the
  trellis chain applies). DSpark stage `i`'s experts: `mtp.{i}.mlp.switch_mlp.{P}[.gN].{trellis,suh,svh}`, resident.
- `trunk_quant`: an STQ block of the same shape (SPEC1); its `k` is the widest trunk bank. A linear `<base>` stored as
  `<base>.trellis` U16 `[in/16, out/16, n]`, `<base>.suh` F16 `[in]`, `<base>.svh` F16 `[out]` replaces
  `<base>.weight`; the grouped `attn.wo_a` is the bank form `[o_groups, in/16, o_lora/16, n]`. The head is `head.*`.
  Both sides on the 128 grid; a linear off it (the indexer's `weights_proj`) stays FP8.
- The embedding may be MLX's affine triple `embed.{weight,scales,biases}` (bits and group from the shapes), gathered by row.
- Refused by name: `Dsv41WeightLayout` (a trellis bank without `trunk_quant`, a bank that is not U16 with F16 scales,
  a stage group set that does not cover the stage's experts), `UnsupportedDsv41Config` (a fractional clamp, a quant
  block naming a non-STQ codebook), `ExpertLayoutUnsupported` (an index without every routed group).

<a id="qwen4-stq"></a>
### Flash-Next trellis trunk (`qwen4_exp`)

A `qwen4_exp` pack may store dense trunk projections as trellis banks, the DeepSeek-V4.1 contract above, beside affine ones.
A pack without `trunk_quant` is read exactly as before.
- `trunk_quant`: an STQ block (a tabled codebook; EXL3 codebooks are `InvalidQwen4ConfigField`). Its table must hold a row
  for every bank's rate (`Exl3CodebookTableRateMissing`: STD1 stops at K4); `k` is the widest bank, the head included.
- `mtp_quant` (optional): an STQ block describing `language_model.mtp.layers.0.mlp.switch_mlp.*` when the MTP head's
  routed experts use a different codebook, window, or rate ceiling than `expert_quant` (for example, a K=4 `spec1-w15`
  MTP head shipped beside K=2.5 `pair1-w16-v1` routed layers). Omitted inherits `expert_quant`. Non-STQ codebooks are
  `InvalidQwen4ConfigField`; `tile_order: "pair_major"` is `Exl3TileOrderUnsupported`.
- A projection `<base>` stored as `<base>.trellis` U16 `[in/16, out/16, n]`, `<base>.suh` F16 `[in]`, `<base>.svh` F16
  `[out]` replaces `<base>.weight`, `.scales` and `.biases`, which the index must not list beside it. Each bank's rate is its
  own `n`; both sides on the 128 grid. The choice is per tensor:

| `<base>` under `language_model.model.layers.{L}` | trellis? |
|---|---|
| `self_attn.{q,k,v,o}_proj`, `self_attn.indexer.index_qk_proj` | yes |
| `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` | yes |
| `mlp.shared_expert.{gate,up,down}_proj`, a dense layer's `mlp.{gate,up,down}_proj` | yes |
| `language_model.lm_head`; the MTP head's layer as `language_model.mtp.layers.0.<same bases>` | yes |
| `linear_attn.in_proj_{a,b}` (48 rows), hyper-connection `input_mix_weight_*` and `block_inject_weight`, `mlp.gate`, `mlp.shared_expert_gate`, PLE `key_proj`/`value_proj`, `mtp.fc_*`, `embed_tokens`, norms | no, stays as stored |

- The 1-D F16 `.suh`/`.svh` stay F16 at load; the loader's 1-D F16 to bf16 narrowing skips them.
- A bank without `trunk_quant` is `TrunkQuantMissing`; a bank that is not U16 with F16 scales, is off the 128 grid, has a
  scale missing or a rate no tile carries is `TrunkStqLayout`. Shard stamps of a trunk shard are not checked.
- The decode widths (up to eight rows) stack the projections that share an input into one launch (q/k/v, GDN qkv/z, shared
  expert gate/up, dense gate/up) when all are trellis banks of one input width and one rate: give those the same rate.
- The bill is the stored bytes; a trellis head keeps no coarse rerank copy ([engine-memory-admission](engine-memory-admission.md)).

<a id="hy4-stq"></a>
### Hy4-Flash STQ packs (`hy_v4_flash`)

Written by `bento pack` ([encoder](encoder.md#hy4-flash)) and loaded by `src/hy4flash/hy4_load.zig`, `hy4_census.zig`, `hy4_stq.zig`, `hy4_model.zig`, and `hy4_vision.zig`. Every tensor keeps the release's own name unless a line below renames it.
- **Routed experts**, `model-layer-LL.safetensors` per MoE layer: rate groups under the routed nesting,
  `model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj.gN.{trellis_pm,suh,svh}` (pair-major `[E_g, OT/2, IT, 2, n]`; `hy4_census.zig` refuses pack-order `.trellis`), `expert_quant` an STQ PAIR1 block
  (`pair1-w16-v1`, window 16). The fused `mlp.experts.gate_up_proj` `[E, 2I, L]` is split: gate is rows `0..I`, up rows
  `I..2I`, each a bank `[E_g, L/16, I/16, n]` (in = the 1,536-wide latent `L`, out = `I`); down is `[E_g, I/16, L/16, n]`. The
  fused source names are not in the pack. The router's `mlp.gate.weight` and `mlp.gate.e_score_correction_bias` rows follow group
  order (row i is the source's row `perm[i]`, the groups' ids concatenated); a uniform layer is one group `g0` in source order.
  `swiglu_limit` 10 is whole, as the clamped chain needs.
- **Trunk banks**, `trunk_quant` an STQ SPEC1 block (`spec1-w15`, `k` 6): every BF16 `<base>.weight` on the 128 grid of the
  attention (`q_a_proj`, `q_b_proj`, `kv_b_proj`, `o_proj`, `linear_gate`), the dense layer's MLP, the shared expert, the latent
  `routed_expert_{down,up}_proj` and the DFly2 drafter (its layers' attention and MLP, `hidden_correction.{gate,up,down}_proj`,
  `mtp_fusion.eh_proj`) is `<base>.trellis` U16 `[in/16, out/16, n]` (n 96 at K6; the drafter's banks at `drafter_quant`'s `k`),
  `<base>.suh` F16 `[in]`, `<base>.svh` F16 `[out]` in place of `<base>.weight`, as DeepSeek's trunk. The loader reads each
  bank's rate from its shape. `kv_a_proj_with_mqa` (576 rows) is off the grid and stays BF16; so do the
  `confidence_head` and every 1-D tensor.
- **Head**: `lm_head.{trellis,suh,svh}`, a K6 bank `[3072/16, 120832/16, 96]` (in 3072, out the vocabulary), computed in f32.
- **Embedding**: `model.embed_tokens.{trellis,suh,svh}`, the same K6 bank form and orientation as the head: the stored
  `[vocab, dim]` weight read as a linear with in = dim and out = vocab. Token t's row is column t of the decoded `[dim, vocab]`
  matrix. The output-side Hadamard mixes 128 consecutive vocabulary ids, so a gather decodes the 128-id block holding t: the
  tiles of output-tile columns `8b .. 8b+7` (b = t / 128) over all `dim/16` input tiles, the input side's Hadamard and `suh`, the
  output side's Hadamard over the block and its 128 `svh`, then takes column t mod 128.
- **Kept as stored**: norms, sinks, the iHC `fn`/`base`/`scale` (f32), the router bias (f32, reordered as above), the whole
  compressed indexer, Engram's projections, norms, scales and `lookup_table`, the drafter's 1-D tensors and confidence head,
  and the vision tower (BF16 as the encode writes it; the shipped pack's is affine 8, [below](#hy4-vision-affine8)).
- **Engram tables** (`engram_layer.multi_head_embedding.embedding.weight`): BF16 as stored, in the source's own shards cloned as
  `engram-<shard>` (copy-on-write; the clone's other tensors are not indexed). `config.json` says `"engram_tables": "bf16"`.
- **Shards**: `model-trunk-LL` (layer LL's trunk banks and every other `model.layers.LL.` tensor), `model-dfly`,
  `model-globals` (embedding, head, final norm, `hc_head`), each stamped `format` stq, `codebook` spec1, `codebook_table`
  spec1-w15, `window` 15, `k` 6 (`model-dfly`: the drafter's rate); the expert shards carry the routed stamp. Every shard but the clones carries `pack_revision`,
  `synthetic` and `hessian` (`none` for random codes, `identity` for a pack rounded with no calibration capture, `capture` for
  one rounded from a calibration capture's Hessians).
- **`config.json`**: the release's config plus top-level `expert_quant`, `trunk_quant` and, with a drafter, `drafter_quant`
  (the same SPEC1 block at the drafter's `k`; each naming its `hessian`),
  `engram_tables`, `synthetic` (true for a `--synthetic-codes` pack, whose codes are random: the format is real, the weights
  are not) and `pack_revision` (`{"id": "synthetic-<12 hex>"` or `"identity-<12 hex>", "unstamped": [the clones]}`). `hy4_model.zig` logs a warning when reading `"synthetic": true`.

<a id="hy4-vision-affine8"></a>
#### Hy4-Flash vision tower at affine 8

Written by `bento vision --pack <pack> --out <dir>` over an encoded pack ([encoder](encoder.md#hy4-flash)).
- **`model-vision.safetensors`** holds every `vit.*` tensor; the shard that held them (`model-globals`) is written again
  without them, its stamp and other tensors' bytes unchanged, and every other file is the pack's, cloned.
- **Affine matrices** (`hy4_census.visionAffine`): each block's `self_attn.{q,k,v,o}_proj` and `mlp.dense_h_to_4h`,
  `mlp.dense_4h_to_h` where the group divides its input, and the merger's `perceive.proj.0` / `proj.2` (convolutions read
  as `[out, C·kh·kw]`). Each is MLX's affine triple under its name: `<base>.weight` U32 `[out, in/4]`, `<base>.scales` and
  `<base>.biases` BF16 `[out, in/group]`, as `mx.quantize(w, group, 8)` gives them.
- **Group**: the widest of 128, 64 and 32 dividing the tower's width (the release's 1152: 128; the tiny's 32: 32).
- **Kept BF16, by name**: a matrix no MLX group divides. On the release, the 27 `vit.layers.N.mlp.dense_4h_to_h.weight`
  (4304 = 16 × 269 inputs, 267,743,232 bytes). The patch embedding, position table, norms, biases and `image_newline` are
  not matrices of this list and stay as stored.
- **Bytes**: the release's tower is 933,258,720 bytes BF16 and 630,438,816 at affine 8.
- **`config.json`** `vision_quant`: `{"format": "affine", "bits": 8, "group_size": <group>, "bf16_kept": [{"tensor": <name>,
  "reason": <why>}, ...], "encoder": <version>}`. A stamp whose format or bits differ, whose group is not the rule's,
  or whose `bf16_kept` is not exactly the matrices no group fits (missing, extra, twice, no reason) is
  `UnsupportedHy4Config`. The shard stamps `format` affine, `bits` 8, `group_size` and the pack's `pack_revision`.
- **Loader** (`hy4_vision.Tower.init`): under `vision_quant` each affine matrix must be the triple at the stamped group;
  every other matrix, and every matrix without `vision_quant`, BF16 or f32. Codes the config does not state, a stamped
  matrix stored as a float, grids beside a float weight or beside no tower matrix, or any other dtype is
  `Hy4VisionTensorFormat`, naming the tensor. The codes multiply through `quantized_matmul`, BF16 rows in and out as the
  BF16 weight's.

<a id="step5-stq"></a>
### Step-5 STQ packs (`step5_vl` / `step5`)

Written by `bento pack` ([encoder](encoder.md#step5)) and `bento vision`, and loaded by `src/step5/{step5_load,step5_census,step5_stq,step5_model,step5_mtp,step5_vision}.zig`.
- **Routed experts** (`model-layer-LL.safetensors`, MoE layers `3..90`, skipping dense prefix `0..2` and trailing dense `91`): `pair_major`-only PAIR1 (or SPEC1) rate groups under `model.layers.{L}.mlp.switch_mlp.{gate,up,down}_proj.gN.{trellis_pm,suh,svh}` (pack-order `.trellis` is refused by name). Source 3D `bf16_split` banks (`model.layers.{L}.moe.{gate,up,down}_proj.weight`) are split into group order with `moe.gate.weight` and `moe.router_bias` rows permuted to match. Uses post-SiLU clamped SwiGLU (`limit = 7`, `min(silu(g), 7) * clamp(u, -7, 7)`).
- **Trunk banks** (`trunk_quant` SPEC1 `spec1-w15`): large 128-grid trunk projections (`self_attn.{q,o}_proj`, dense `mlp.{gate,up,down}_proj`, `share_expert.{gate,up,down}_proj`) are stored at `--trunk stq --trunk-k N` (default K6, or K5/K4) in `model-trunk-LL.safetensors`; `lm_head` and `model.embed_tokens` stay at K6 (`n = 96`) in `model-globals.safetensors`, with `trunk_quant.k` stamped to the ceiling `max(trunk_k, head_k)`.
- **Kept BF16 / F32 & optional MTP-3**: `self_attn.{k,v}_proj`, all DSA indexer tensors (`sparse_indexer_{q,k,z}` BF16, `sparse_indexer_w` and `sparse_indexer_{q,k}_norm` F32), `self_attn.g_proj`, `moe.gate`, `moe.router_bias`, `ssmax_s`, off-grid trunk linears, and all norms stay as stored. When MTP-3 layers (`92..94`) are present, each layer is written into `model-mtp-LL.safetensors` (`eh_proj`, `self_attn.{q,o}_proj`, and `mlp.{gate,up,down}_proj` as STQ at `trunk_rate`, untied `shared_head.output` at K6, and `k/v/g_proj` + norms kept BF16/F32) and loaded when `--mtp` is enabled.
- **Vision tower at affine 8**: `bento vision --pack <pack> --out <dir>` moves `vision_model.*` and `vit_large_projector.weight` into `model-vision.safetensors`, quantizing all 191 affine-eligible matrices (47×4 resblock linears, 2 3×3 downsamplers flattened `[out, C*9]`, and projector) at group `visionGroup(width)` (`128` on release, `0` matrices kept BF16; `conv1`, positional embedding, norms, biases, and LayerScale gammas stay BF16) and stamping `vision_quant` in `config.json`.

### Stored-affine trunk linears (`mimo_v2`)

A MiMo pack may STORE `o_proj` (every layer's `model.layers.{L}.self_attn.o_proj`),
`lm_head` and `model.embed_tokens` packed, each as MLX's affine triple under the
source name:

| tensor | dtype | shape |
|---|---|---|
| `<base>.weight` | `U32` | `[out, in * bits / 32]` |
| `<base>.scales` | `BF16` | `[out, in / group_size]` |
| `<base>.biases` | `BF16` | `[out, in / group_size]` |

The index points all three names at the shard holding them; a source shard that
still carries the bf16 `<base>.weight` is simply not indexed for it. The engine
serves the bytes as stored (o_proj and lm_head through `quantized_matmul`, the
embedding through the quantized row gather) and bills them as stored; there is
no load-time quantization. (bits, group_size) is solved from the shapes like
every affine weight (bits 2, 3, 4, 5, 6, 8; group 32, 64, 128); a triple that is
incomplete, or grids beside a bf16 weight, is `AffineTrunkIncomplete`, shapes
that solve to no admitted width are `MimoTensorShapeMismatch`. Any subset of
the three linears may be stored; the rest stay bf16. The original checkpoint
`kld capture` reads stores all three bf16, so the teacher is unchanged. The
engine quantizes nothing at load: a `config.json` `trunk_quant` block is
`UnsupportedMimoV2Config`.

<a id="pack-revision"></a>
## Pack revision

A pack that is re-uploaded under the same name carries a revision, so a folder that mixes two uploads (files of one
revision beside files of another, which `sushi pull` once left when a file kept its size) is refused instead of served.

- `config.json`, top level: `"pack_revision": {"id": "2.0", "unstamped": ["engram-model-00047-of-00048.safetensors"]}`.
  `id` is a non-empty string. `unstamped` is optional (default empty): shard names, or paths relative to the pack folder
  (`mtp/x.safetensors`), admitted whatever their header says (files copied byte-identical from the source checkout,
  identical across revisions).
- Every other `.safetensors` shard carries `__metadata__["pack_revision"] = "<id>"` in its header.
- **Load rule** (`pack_stamp.zig`, run first in `model.loadWeightsForConfig`, headers only, every arch): a config
  without `pack_revision` is a legacy pack and loads as before. With it, every shard the loader reads (the index's files,
  MTP files included; with no usable index, every `.safetensors` one folder deep) must carry the stamp, except the
  `unstamped` names. Another revision or no stamp is `PackRevisionMixed` (503 `pack_revision_mixed`; `--model` exits),
  and the log names each file: `model-trunk-03.safetensors is pack revision 1.0 (unstamped), the pack is 2.0: the folder
  mixes two revisions; run `sushi pull <name>` again or re-download it`. An unstamped shard reads as revision 1.0.
- A shard the check cannot open is left to the loader, whose every shard open (`expert_io.openHinted`) logs the path and
  errno, and for a link to nothing its target: `cannot open <pack>/engram-model-00047-of-00048.safetensors: a link to
  <target>, which does not exist` (a folder copied from another Mac with its unstamped links pointing into that Mac's).
- `/v1/models` loaded rows carry `meta.pack_revision` and `/props` carries `pack_revision`: the id, or `null` for a pack
  that names none.
- `sushi pull` leaves `.sushi-pull.json` in the folder (not a pack file; discovery ignores it) so the next pull compares
  contents ([usage](usage.md#sushi-pull-and-sushi-list)). The record (v2) holds the repo, the commit and per file its
  size and content id; every file but the small hand-edited text ones (`config.json`, `generation_config.json`,
  `tokenizer*.json`, `special_tokens_map.json`, `chat_template*`, `*.jinja`, `*.md`, `*.txt`) also holds the stat
  (inode, mtime in ns) taken right after its content check passed. The engine loads a pulled pack only when that record
  seals it (every sealed file still stats as recorded); a record it cannot read, or from a newer sushi, refuses the
  folder; a folder with no record keeps the content rule (`config.json`, every file the index names or a `.safetensors`,
  no `.partial` of a file it needs). A v1 record, with no stats, seals nothing: the next pull hashes each file once and
  rewrites it as v2. [Pack state](server-lifecycle.md#pack-state).

Writers: `sushi repack <pack> --pack-revision <id>` ([writer side](#pack-revision-writer)); the private converter
stack writes the same format, keeping a page-aligned data start page-aligned.

## The shard stamp

Each written shard carries a safetensors `__metadata__` map — every value a
string, because that is all safetensors stores. The engine reads these keys:

| key | value |
|---|---|
| `format` | `exl3`, or `stq` for `std1`, `spec1` and `pair1` |
| `k` | the rate as written, e.g. `2.25` or `4` |
| `codebook` | `mul1` \| `mcg` \| `alpha` \| `std1` \| `spec1` \| `pair1` (a shard stamped before the rename says `s1`, `beta` or `sushi1`: read as `spec1` (and accepted by a `std1` pack, the global pair having been stamped so), or `dd1` or `cantona`: read as `pair1`) |
| `window` | the codeword width, e.g. `12` |
| `tile_order` | `pair_major` on a shard holding `trellis_pm` tensors ([tile order](#tile-order)); absent otherwise |

A converter adds its own provenance keys beside them; the engine reads none of
those. `bento pack` writes `encoder`, `quantizer`, `global_scale_search`, `calib_sha256` (generic driver), `calib_tokens` and
`hessian_min_rows` (own-writer STQ drivers like Hy4-Flash and Step-5 stamp `pack_revision`, `hessian`, `synthetic`, `pin_pass`, `calib_tokens`, `hessian_min_rows`, and `quantizer`; [encoder](encoder.md#what-is-written)).

A stored-affine trunk shard stamps `format: affine` with its `bits` and
`group_size`, and carries no `k`, `codebook` or `window`, so the load check
below has nothing to compare on it.

**Load (`pack_index.validateShardStamps`, called via `mimo_source.validateShardStamps` and `pack_index.validateExl3Catalog` for `PackLayout.stamped` architectures `mimo_v2` and `glm5_next`; `pack_index.validateTileOrderCatalog` runs for all `.exl3_k4` packs, while `qwen4_exp`, `hy_v4_flash`, `deepseek_v41`, and `step5_vl` validate tile order/census/revision instead of legacy EXL3 shard stamps).**
Before any bytes are uploaded, a stamped shard's `codebook`, `window` and `k` are checked against `expert_quant`.
A disagreement is `Exl3ShardStampMismatch` — a named refusal, never garbage
weights. An **unstamped** shard is legacy and is admitted. `k` is compared as
halfwords: at or below the config's rate passes, wider refuses.

<a id="expert-cache-profile"></a>
## Optional: `expert_cache_profile.json`

A pack may carry a sidecar that tells a streamed load how to split its expert cache between rate-grouped layers.

Format: `{"version": 1, "experts": E, "top_k": K, "tokens": N, "source": "...", "layers": [[c0, ..., c(E-1), cold], ...]}`.
- One row per routed layer, in layer order. `c[d]` is the hits a layer's LRU cache gains from its (d+1)-th slot,
  counted as stack distances over calibration routes in token order.
- `cold` counts first touches.

How a load uses it:
- The engine spends the ledger's uniform total, unchanged, greedily by hits per byte. Each layer starts at a floor:
  one expert of every rate group, or a quarter of the uniform share, whichever is larger.
- Pools stay rate-sized inside a layer.
- A load without the file falls back to the uniform split, as does a file with a wrong version, layer count or expert
  count, a negative count, bad JSON, or a routed layer that is not rate-grouped.
- The load line names the split: `[expert-stream] slots per layer: profile (min..max)` or `uniform (n)`.
- The file never touches a shard, so adding it needs no re-stamp.

<a id="expert-usage"></a>
## Optional: `expert_usage.json`

A DeepSeek-V4.1 pack or a Qwen3.8 quantized pack may carry the routing counts `--drop-expert n` ranks
([dsv41-arch](dsv41-arch.md#drop-expert), [qwen4-arch](qwen4-arch.md#drop-expert)). The counts are in the pack's own expert
order: an STQ pack reorders experts into rate groups, so a list taken in the source's order is mapped by router rows.

Format: `{"version": 1, "source": "...", "tokens": N, "top_k": K, "layers": [[count per expert id], ...]}`.
- One row per routed layer, in layer order, one count per expert id in the router's numbering (the shard order).
- Experts rank by count ascending, ties by expert id; the first `n` of a layer are dropped.
- A flag with no file, a wrong version, a layer or expert count that is not the model's, or a negative count is
  refused before any weight loads. The file never touches a shard, so adding it needs no re-stamp.

## Component packs

The flat component layout keeps embeddings, the output head, two layer-aligned
trunk shards, one routed-expert shard per layer (gate/up/down together), MTP and
vision in separate files. `model.safetensors.index.json` maps the **unchanged**
tensor names onto them; `ngram_table.bin` stays outside safetensors. Legacy
shard names still load. Payload bytes are identical either way — repacking never
decodes or requantizes. See README.md.

## Fixtures

`src/exl3/fixtures/exl3_*_linear.safetensors` are committed and `@embedFile`d by
`src/exl3/expert_exl3.zig` (`fixtures`, which `src/test_support.zig` reads). They are produced by the
private converter; regenerate one only to change the format, and keep the one
searched and decoded at window 12 (`exl3_k2p5_mcg_w12_linear.safetensors`),
which is what certifies a narrowed window against the converter's own decode
rather than against our own masking of a w16 bitstream.

## Quality bar

A pack is judged by KLD against the bf16 teacher (`sushi kld capture` /
`kld compare`, see [quality-kld](quality-kld.md)), never by bytes against an
affine pack: the EXL3 kernel arms round once and are not byte-identical to any
composite.

## Loader rules the engine applies to every pack

- **Expert layout is solved from PACKED shapes** (`expert_store.zig`): affine
  (bits, group_size) from `w_cols*32 / in_dim`; EXL3 K from the trellis shape;
  `expert_layout` decides `moeExl3` vs the affine kernels and the streaming byte
  plan (`exl3ExpertBytes`). No literal quant width at any
  `mlx_quantized_matmul`/`mlx_dequantize` site — `affineParamsFromGeometry`.
  Affine bits outside {2,3,4,5,6,8} reject at PARSE.
- A trellis whose packed shape does not match the config's rate or expert
  geometry is refused by name at load; a config `k` narrower than a shard would
  under-bill, which on this engine is a Metal OOM rather than an error.
- MiMo EXL3 gate and up trellises in each layer must have equal packed rates (`n`); a mismatch refuses before upload as `Exl3GateUpRateMismatch`; down may use a different admitted rate.
- **Quant modes resolve PER WEIGHT** (`computeQuantParams`; scales dtype decides
  fp8 vs affine; `.biases` mandatory under affine, optional in `loadLinear`;
  `qLinearFwd` passes `mode.cstr()`). A layer-init path that DEMANDS `.scales`
  can't load a DENSE checkpoint (`getLayerScaleOpt`; every dense contracted
  weight owes `maybeTransposeForBf16`).
- **A gather-read table may be quantized only where the READER has a
  quantized-gather path**: LM `embed_tokens` via `Transformer.rawEmbedding` is a
  SIZE decision (our packs quantize it).
- A component pack's shared files are immutable: a converter replaces a
  hard-linked file, never modifies it in place.
- **A tensor two shards carry loads from the shard the index names** (`CheckpointCatalog`): the MiMo 2.3bpw pack's
  source shard still holds bf16 `o_proj`, `embed_tokens` and `lm_head` beside the affine ones, and the generic loader
  kept whichever file the directory listed last and leaked the other's name. An owner shard that is not on disk
  claims nothing (a partly stale index); without an owner the later file stands and the earlier is released. The
  served MiMo path reads through `mimo_source`, which refuses a duplicate.

## Experimental Mistral 5 dense weights

In `params.json`, `sushi_mistral5_pack` records `format = "mistral5_lossless_v1"`,
`pack_version = 1`, `trunk_codec` (`fast6_g1` by default or `fast8`),
`output_codec` (`fast8` by default, `bf16` or `fast6_g1`),
`embedding_codec` (`fast8` by default or `fast6_g1`),
`expert_format = "mxfp4"`, `prune_mode` (`per_expert` or `per_layer`) and
`block32_only`. Dense quantization is lossy. Expert UE8M0 scale coding is lossless.

For an eligible trunk or MTP matrix of shape `[N,K]`, let `G = K / 128`.
Both codecs use `sm64_fwht128_v1` along K. To decode, multiply the signed
values by their scales, apply the normalized 128-point Walsh-Hadamard
transform in F32, then apply SplitMix64 signs indexed by the column within
the row. Signs continue across blocks. Neither codec has a bias tensor.

| Codec | `.weight` | `.scales` |
|---|---|---|
| FAST8 (`I8-H128-B128H`) | I8 `[N,K]` in −127…127 | F16 `[G,N]`, contiguous in N |
| FAST6-G1 (`FAST6-V2-G1-EBCH12-C2K`) | I32 `[N,24*G + 2*ceil(G/4)]` | F32 `[1,N]`, one scale per row |

FAST8 uses 8.125 bits per weight. FAST6-G1 stores 24 little-endian words
per block, followed after all blocks by G little-endian 16-bit metadata
values, zero-padded to a multiple of four. Each block starts with 16 words
of low nibbles and eight words of two-bit fields (high magnitude bit,
then sign), low lanes first. Metadata bits 0–3 select the E2M2 scale,
4–10 the linear mask, 11 its inversion and 12–15 the Gold-trace coset
of eBCH(128,12,56). This costs 6.125 bits per weight plus row padding
and the F32 row scale.

In lossless-v1 packs, token embeddings default to FAST8 when
K is a multiple of 128. Other widths for embeddings and trunk matrices
retain the original dtype. Pixtral vision and adapters, routers, indexer
`wk` and `weights_proj`, norms, convolutions, biases and vectors retain
their source precision. A re-encoded BF16 matrix with a paired block-32
`.qscale_weight` is first rounded to that FP8 E4M3 grid (nearest-even,
saturating at ±448), the weights the raw checkpoint serves, and the pack
omits the `.qscale_weight`. Dry-run payload totals exclude headers and JSON.

### Mistral 5 STQ

With `format = "mistral5_stq_v1"` and `expert_format = "pair1"`, Nano-95B
and Flash-422B store W16 PAIR1 groups in router order. Cooler can stream
trunk experts from SSD or keep all 512 per layer resident when they fit.
The MTP head stays resident when enabled. Hybrid probes are resident-only.
The squared-ReLU tanh clamp is 16 and the router selects at most 16 experts.
Resident and streamed loaders require exactly one metadata tensor and six tensors per declared group, numbered 0 through G−1.
Each row of `experts.pair1_meta` (U32, G × 4) gives the expert count, padded hidden
width, W1 rate and W2 rate. A legacy G × 3 row uses its last value for
both projections. Each rate is an even integer from 24 through 64 in
sixteenths of a bit per weight (1.5 to 4.0 bpw in 0.125 steps).
Flash banks can exceed 2 GiB per projection. Resident prefixes store
offsets in 32-bit words, with the low five bits encoding words per tile
minus one. The tag stores the first expert (9 bits), height in units of
128 (6 bits) and hidden sign offset in units of 128 (17 bits).

For a group of C experts, hidden width H and latent width L,
`experts.g{i}.w1.trellis_pm` is U16 [C,H/32,L/16,2,rate_n1] and
`w2.trellis_pm` is U16 [C,L/32,H/16,2,rate_n2]. Billing sums the actual
bytes of both trellises, their F16 signs and scales, and the metadata.
A partial cache reserves each column’s largest per-expert slice in that
layer. Its page-rounded slab also holds a U32 [slots, 3] prefix table and
a U32 router-to-slot map. Each prefix describes one slot as a group of
one, so the resident kernels can address the six columns directly.

For multi-token NAX calls, PAIR1 stages one INT8 value per hidden element
and one FP32 scale per 128 elements while the FP32 up-projection is live.
With at most 256 routed rows and a bank maximum H of at least 256, W2
splits each expert after floor(H / 256) blocks of 128. A 128-wide expert
writes zeros to the first plane. Both planes scatter into route order and
finish adds them before the Hadamard transform. Scratch admission covers
the larger of staging, projection and finish, including both FP32 planes.

Embeddings and the output head can use FAST6-G1. Single and batched MTP
drafts use the same coarse2 bucket search for eligible FAST8 and FAST6-G1
heads. FAST6-G1 builds the sign table from decoded blocks and rescores
candidates with F32 logits. With MTP enabled, the resident bill includes
one sign bit per weight and one F16 mean per vocabulary row, rounded
separately to the pool size classes. Verification uses the full head.

For a 262144-row FAST6-G1 or FAST8 head, lazy greedy decode can reduce
FP32 scores directly to a token ID when MTP is disabled. Suppressed scores
and NaNs count as negative infinity. Ties go to the lowest token ID.
MTP keeps full logits even during temporary plain decoding.

Resident NAX scheduling has a 128-row ceiling. Plain decode joins up to
64 slots in one forward. Grouped MTP shares a 32-row verification budget
across seeds and drafts, so at most 16 slots can draft together.

Only temporary STQ packs with `hybrid_probe = true` may mix PAIR1 and
MXFP4 banks. Each missing PAIR1 layer needs a complete ragged bank with
`expert_h` and its original router rows. The probe links whole expert shards
and copies the matching gate and bias tensors into `routers.safetensors`.
Every linked shard must own every tensor in its header. The resident bill
includes the expanded MXFP4 data and lookup tables for these layers.

### Mistral 5 resident layout

Without `sushi_mistral5_pack` the loader reads the raw consolidated checkpoint.
Version 1 uses the codec metadata for eligible matrices, including narrow GDP
outputs and the MTP head. The loader also accepts BF16 embeddings. It widens
residual logits and GDP decay vectors to F32 and joins the Q, K and V convolution
weights in channel order once. Preflight prices these resident slots.

Each MXFP4 `layers.{i}.experts` or `mtp_layers.0.experts` shard ends with U32
`expert_h[E]` and U64 `offsets[E+1]`. Offsets delimit experts in bytes from
the start of the shard payload. For height H and latent width L, each expert
has U8 `w1.weight[H,L/2]` and `w2.weight[L,H/2]`. A zero height becomes a
neutral 32-row block in memory. Both projections use 16-byte units for
resident weight offsets. In SIMD decode and small groups, each lane loads
one aligned `uint4` per row for a 32-weight block. A SIMD group handles
two rows. At L = 1536, each half of the group takes the last 16 W1 blocks
of one row. This requires no extra padding in the pack.

For a projection with R rows and C blocks of 32 columns, U8
`weight_scale.mode[1]` selects the inline UE8M0 decoder.

| Mode | Scale payload |
|---|---|
| 0 | U8 `weight_scale[R,C]` |
| 1 | U8 `.lut[4]` and `.codes[ceil(R*C/4)]` |
| 2 | U8 `.row_base[R]` and `.codes[R,ceil(C/4)]` |

Modes 1 and 2 pack four two-bit codes per byte, low bits first. Code 3
uses U32 `.esc_idx` and U8 `.esc_val` with matching lengths. The loader
checks exact escape coverage in increasing, unpadded expert-local order.
Empty resident streams bind one dummy element. All offsets, padding and
dummy elements are included in the mapped weight bill.
