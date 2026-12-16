# DeepSeek-V4.1 serving memory

How `deepseek_v41` spends memory under CED prefill: the ledger, the per-layer cache split, the 1M-token state, the
prefill that borrows decoder pools and the fully resident load. Index: [AGENTS.md](../AGENTS.md#docs-index); related:
[dsv41-arch](dsv41-arch.md), [engine-expert-streaming](engine-expert-streaming.md).

## Engram host RAM

Auto uses **1M rows per table with scales on SSD** at every RAM size and memory budget.
The two release caches together use about **0.57 GB**, including the scales of cached rows.
The separate scale buffer costs 0 GB. Admission and loading use the same caps.

| Rows per table | Scale storage | Host RAM across both tables |
|---|---|---:|
| Off | SSD | 0 GB |
| 1M (Auto) | SSD (Auto) | 0.57 GB |
| 1M | RAM | 2.09 GB |
| 4M | SSD | 2.29 GB |
| 4M | RAM | 3.76 GB |

Use `--engram-resident-scales on` or **On (1.5 GB)** in Advanced to keep losslessly compressed
scales in RAM. The separate buffer adds about 1.54 GB and replaces the inline scales in cached rows.

The two tables have 384,006,168 and 384,016,682 rows of eight e8m0 bytes. Each table keeps its four
most frequent bytes in a lookup table. The loader counts frequencies, then reads the shard again in
batches of up to 8 MiB, using unwritten output as scratch. Each row takes two bytes. A bit per 64 rows
flags blocks with exceptions. An exception stores a sorted 32-bit row ID and all eight original bytes.
The allocation reserves one such record per 4,096 rows. Only a flagged block and an all-ones code
trigger a search, and only a matching ID overrides the ordinary codes.

For R rows of width D the sidecar storage is R × ceil(D/4) + ceil(R/512) + floor(R/4096) × (4 + D),
capped at the raw size. The release payload is 1,536,045,700 bytes plus 1,500,046 flag bytes and
2,250,060 exception bytes, totaling 1,539,795,806 bytes. Admission also counts each heap owner, including
two 104-byte scale structs (1,539,796,014 bytes with storage) and one struct per allocated row cache. Tables up to 4 KiB stay raw. A 16-value
nibble representation is an option when it fits the same bill. A table outside the budget keeps scales
on disk and skips its row cache if inline scales would exceed the released allowance.

Use [Engram settings](usage.md#engram-settings) to pin either choice independently. Only an explicit
override can increase the cap above 1M, including 8M or 16M rows (about 5.98 or 10.42 GB with resident scales). The `[engram]` load
line reports allocated cache and scale RAM, including partial scale residency or a mapped table with no row cache.

## The ledger (historical pre-Cooler-static-ledger snapshot: STQ pack, `--ssd-budget-gb 96` = 103.08 GB, no vision tower; the [tower](#vision-requant) adds 0.50 GB)

> [!NOTE]
> On current `main`, DeepSeek-V4.1 defaults to **Sushi Cooler** (`static_ledger != null`), running on **`static_bill`**
> (`dsv41_bill.ledgerTerms`, `restCap = 0`, `billedParkedBytes = 0`, D97 `ArenaHost` with `.within_wide` tail-aliasing of
> streamed decoder layers via `aliasEngineForServing` / `makeArenaWithBorrowBudget`) and `--memory-budget-gb` (total
> unified RAM budget; `--ssd-budget-gb` is deprecated and removed in 2.0). Live `dsv41_source.dsparkBytes` bills
> resident DSpark at **~7.9 GB** (not the earlier `3.92 GB` pre-`dsparkHeldBytes` figure in the historical snapshot below),
> and runtime `dsv41_borrow.beforeForward` / `beforeRowsForward` plus `dsv41_pool_bytes` (1 GiB) apply only on the
> legacy **`--ds41-mlx-engine` (`ds41_cooler: false`)** opt-out, which is cut in Sushi 2.0.

| term | GB |
|---|---|
| trunk (resident STQ banks, head, the 384-expert routers as stored in bf16, the 0.37 GB embedding) | 4.62 |
| DSpark stages (resident; pre-`dsparkHeldBytes` snapshot — live `dsv41_source.dsparkBytes` is ~7.9 GB) | 3.92 |
| union workspace (one layer's 384 experts at the widest layer) | 3.70 |
| bounce + selected | 0.60 |
| MLX buffer pool, decode cap (`dsv41_pool_bytes`, 1 GiB; legacy MLX opt-out only — `0` on Cooler `static_bill`) | 1.07 |
| expert cache (what is left; whole slots a layer — ~4 GB less on live builds once ~7.9 GB DSpark is counted) | 89.2 |

Routed experts by layer, rate-sized (shard headers): the encoder (layers 0-19) holds 57.13 GB (6.8-9.6 MB an
expert), the decoder (20-39) holds 62.46 GB (7.1-9.2 MB), 119.6 GB in all. The cache holds 75% of it.

- Without a profile the ledger allots each layer the same bytes: 234 slots of 9.62 MB, the largest layer average, which
  makes 2.25 GB a layer. Inside a layer the rate-group pools split that allotment by bytes, so a small-expert layer
  caches more experts (layer 0: 331 of 384) and layer 15 caches 234.
- A pack's `expert_cache_profile.json` ([pack-format](pack-format.md#expert-cache-profile)) moves slots between layers by
  decode hits per byte at the same total bytes: the layers that miss most (0, 1, 19, 23) take 340-374 slots, the
  steadiest (16, 25) about 215. On a 4k and a 16k prompt with a 1024-token decode at budget 96 the decode speed matched
  the uniform split (68.9 and 63.8 tok/s against 68.1 and 65.0), hits being ~99% in both; the profile matters for long
  decodes over changing documents, and the larger the cache the more of the remaining misses it removes.
- **Making the encoder fully resident does not speed up prefill.** CED runs only layers 0-19 on three prefill chunks
  of four, and the profile is tuned for decode, so those layers miss most in a prefill. With layers 0-19 at their full
  bytes and the profile spending the rest on 20-39 (a throwaway knob on `42c364c6`, `--ssd-budget-gb 108`, same cache
  bytes, replies byte-equal), a 25.8k-token prefill reads 16.2 GB from the SSD in place of 42.9, and its tok/s does
  not move: cooled pair, one binary, `tests/bench.sh --rungs 32k`, code windows 4k to 32k 1,350 / 1,552 / 1,649 /
  1,554 / 1,539 against 1,351 / 1,615 / 1,651 / 1,571 / 1,556 with the profile split, prose within 4% both ways,
  decode at 32k equal. On the 25.8k request the GPU's idle time fell from 2,515 to 1,522 ms and its busy time rose
  from 15,392 to 16,426 ms (`[engine]` line; arms back to back), and in the cooled pair the resident arm's GPU clock
  reads lower from 16k on (1,463 and 1,513 MHz against 1,495 and 1,540): a sustained prefill is bound by the heat of
  its GPU work, so idle time won back is paid in clock ([perf-gpu-power](perf-gpu-power.md)). What speeds a long
  prefill is less GPU work per token, not fewer waits.
- **The MLX buffer pool (`--ds41-mlx-engine` legacy opt-out / pre-static-ledger) vs. Cooler `static_bill`.** On legacy MLX, `server.applyMlxCacheLimit` caps freed buffers at RAM/16
  (8 GiB here), and that pool sat outside the plan: a bench went 118 to 126 GB against a 125 GB wired limit. Measured
  (`--ssd-budget-gb 96`, 4k to 128k code and prose, 150 ms samples of `/props`): every 8k prefill window and the cold
  4k prefill fill the pool to 7.2-8.0 GB at every depth, so the peak is the cap, not a demand below it; decode and a
  DSpark round keep it under 1.1 GB, and 0.3 MB between turns. Active bytes run 94.0 GB at rest, 97.3-98.0 GB in a
  prefill window. On **`--ds41-mlx-engine`** (`ds41_cooler: false`, removed in 2.0), the cap follows the forward's rows
  (`dsv41_borrow.enterForward`, on the inference thread, from `beforeForward`; `poolCap` is the pure rule):
  - **Decode** (a forward of up to 17 rows, DSpark's widest verify is 16): `dsv41_pool_bytes`, 1 GiB, billed on MLX as the `mlx pool` term (`capMlxPool` at load, `[mem] MLX buffer-pool cap ... from the ssd-budget ledger`), so
    the cache gives up ~3 slots a layer instead of ~24. On default **Sushi Cooler** (`static_ledger != null`), `dsv41_bill.billedParkedBytes` is `0` and `arch/cooler.zig` `restCap` is `0`.
  - **Kept scales** (an STQ pack on Sushi Cooler): host memory, not Metal's, 0.68 GB on the 1.75bpw pack, the ledger's
    `kept scales` term ([engine-expert-streaming](engine-expert-streaming.md#budget)): two slots a layer at 108 GiB.
  - **Prefill** (a wider forward on legacy MLX): the RAM-wide cap, with no cap of its own. The transient cap
    ([below](#transient-caps)) bounds the pool together with the forward's allocations, so MLX trims the pool on demand
    at it and the parked pool never passes what was billed. On Cooler (`static_bill`), forwards execute inside the load-measured
    D97 `ArenaHost` (`dsv41_plan.Plans`: per-model narrow arena + shared wide arena with `.within_wide` tail-aliasing via
    `aliasEngineForServing` / `makeArenaWithBorrowBudget`), skipping `dsv41_borrow.beforeForward` and `beforeRowsForward`.
    On MLX admission, `bills.prefillNeededAtChunk` bills the decode cap beside every request;
    on Cooler the bill holds no pool term, so admission adds none back (`billedParkedBytes` = `0`).
  - Unloading a DeepSeek model gives the next model the process-wide cap `applyMlxCacheLimit` installed, MLX's and the
    engine's free cap both (`gpu_mem.restoreMlxPool`); `dsv41_flags.zig` skips `unloadModelMlx`, `enterVisionMlx`, and
    `leaveVisionMlx` whenever `bills.ledgerArch(config)` is true (default Cooler), running them only on legacy MLX.
  - A request that ends, by finish, cancel or error, drops the pool cap to the decode cap and lifts the transient cap
    (`endRequest`, in the scheduler's slot cleanup), so a prefill with no decode forward after it does not leave the
    raised pool parked, and the next request's restore allocates its state uncapped.
  - Measured (STQ-1.75bpw, M5 Max, one cold 14,766-token prefill, three live-state repeats with a 31-row tail, one turn
    adding 1,000 rows; DSpark default, fans max, die < 50 °C):

    | build, `--ssd-budget-gb` | slots/layer | expert hits | 31-row repeat | 1,000-row turn | peak wired | decode wired |
    |---|---|---|---|---|---|---|
    | before, 108 | 263 | 98.62% | 141 tok/s | — | 126.3 GB | 118.5 GB |
    | this, 108 | 260 | 98.50% | 138 tok/s | — | 124.8 GB | 117.0 GB |
    | this, 114 | 277 | 99.24% | 146-152 tok/s, no release | 541 tok/s, no release | 127.7 GB | 123.6 GB |

    At 114 a cold prefill releases layers 37..39 (8.15 GB) once and reads them back before decode (~1.4 s a request).
    The 1,000-row turn parks ~4 GB of pool on top of decode, which is the peak. A 2 GiB prefill pool cost 12% of cold
    prefill (666 against 760-781 tok/s); those rows are from before the transient cap, which replaced the pool's own
    prefill cap.
- The per-request state (890 B a token, 0.93 GB at 1M) and the prefill transient are not in the SSD budget. They come
  from the serving budget (the GPU ceiling less everything resident), billed per request. `/props`
  `memory.kv_cache_bytes` and a live `/metrics` row's `state_bytes` count it (`dsv41_model.stateBytes` plus the live
  points) while the request runs; between requests the model parks it and `kv_cache_bytes` still counts it
  (`sched.parkedStateBytes`).

<a id="transient-caps"></a>
## Transient caps (legacy `--ds41-mlx-engine` / pre-static-ledger)

On legacy MLX (`--ds41-mlx-engine` / `ds41_cooler: false`, removed in 2.0), MLX allocates through a patched allocator that can refuse a buffer ([engine-mlx-gotchas](engine-mlx-gotchas.md#transient-cap)).
Every DeepSeek MLX phase runs under a cap on the bytes MLX allocates itself beyond what it holds when the phase starts: the
cap is `limit = active - imported + (the phase's bytes + the decode pool)`, set on the inference thread by
`dsv41_borrow.enterForward` before each forward (prefill chunk, decode, DSpark verify; the draft runs under the cap of
the forward before it) and by `enterVision` around an image encode. On default **Sushi Cooler** (`static_ledger != null`),
forwards run inside the pre-allocated D97 static `ArenaHost` (`restCap = 0`, `dsv41_bill.ledgerTerms`) rather than per-phase `TransientCapExceeded` caps. The pool counts in the MLX cap, so the allocator trims the
pool on demand and the phase's bytes plus the pool never pass the limit. A request that reaches it fails as
`TransientCapExceeded` (503) and the server keeps serving. A request's end lifts the cap. There is no flag.

The phase's bytes are the bill: `Config.forwardCap(rows, seq)` for a forward, `request_media.visionEncodeBill` for an image.

    prefill-width forward (> 17 rows):  shape sum(rows, seq) + 256 MiB
    decode or verify forward (<= 17):   seq x 16 x 4 x 3 + 123 MiB + 256 MiB
    joined decode forward (a row each): the sum of each request's decode term at its own seq, + 379 MiB once
    prefill-width forward on MLX:       rows x dim x 480 + grid step + 123 MiB + 256 MiB

The per-context term is a decode block's scores (16 rows, 3 copies, f32) alone: a request's row stores are made at its
last row before its first forward (`dsv41_model.bindRequest`, the rows of `Config.storeRows`), so none grows and a forward's
cap carries no slack or old copy for them; the request bill holds them whole, each buffer at its pool size class
(`Config.stateReservedBytes`); when the request ends, early or not, they go back to the rows it used and a sixteenth over (`Request.reset`, `Config.keptStoreBytes`), so a parked state or a slot's holds no reserve. A restored request's stores are made once, at its last row, from the point's rows (`restoreState` leaves them shared; a live state rolled back to a point regrows from its own, the old rows beside the new buffer, which the bill's restore point in flight, `checkpointReserve`, prices). The 123 MiB is the 0.12 GiB of small
tensors a decode forward holds (`forward_held_bytes`) and the 256 MiB the bill's one margin (`BILL_MARGIN_BYTES`); no
term is multiplied. A last chunk absorbs a tail, so a chunk bills `chunk + 511` rows (`chunkCap`).
On MLX the row stores grow on MLX's page grid (`Rows.pagedCap`), so each append writes in place, and the MLX caps add
the grid's step of every store (`rowsGridBytes`, 1.6 MiB on the release).
A store's grow builds every part's new buffer before it frees any old one (`Rows.growTo`), so a failed MLX call leaves each part and `cap` as they were.
The request bill (`dsv41_bill.requestBill`) takes the larger of the chunk's cap and the decode cap at the reply's end
(`seq + max_tokens + 17`, where the last verify runs), and on Sushi Cooler the cap less its margin: `bills.billMargin`
adds the one margin, which a cap taken whole billed twice (512 MB, not 256).

A prefill chunk's cache growth is priced by the rule the stores grow by, from the rows each layer holds at the chunk's boundary (`dsv41_bill.chunkGrowthBytes`, `dsv41_config.grownRows`), not by the KV cache's +25% step.

<a id="wide-shape-sum"></a>
**The shape sum** (`dsv41_wide_bytes.bytes`, Sushi Cooler) is what the engine's pool holds in use at the fullest point
of a wide forward, each tensor at its pool size class, from the shapes the forward makes. A layer's intermediates live
in its scope to its end, its attention's and its routed chain's in child scopes, so the fullest point is the end of one
layer's attention or of its routed chain, at the layer holding the most: an encoder layer that is an Engram layer, a KV
source and an index owner (the tiny's 2, the release's 14). L is the chunk's rows, hc 4, n = L x top_k:

| owner | live tensors (bf16 = act unless named) |
|---|---|
| pass | `pipe_depth` (2) streams `[L,hc,D]`; the collapse weights `[L,hc]` f32; each Engram layer's rows read so far `[L x cols, ehd]` f32; each ratio-2 source's open group, copied out, `[1,hd]` f32 twice; positions `[L]`, `[L/r]` and two `[span]` a span to eight arrays; each span's index top-k `[span, topk]` i32; the state rows appended so far (FP4 codes and scales, at the worst compression phase); STQ trunk: `linear.gemmInputs` row tables for `[L]` and `[o_groups x L]` |
| Engram write | the rows `[L, cols x ehd]`, `wkv` `[L,(hc+1)D]`, eight f32 `[L,hc,D]`, value `[L,D]` f32, sixteen `[L,hc]` f32, the sign mask, the new stream `[L,hc,D]` |
| hc, twice | mixes `[L,(2+hc)hc]` f32, pre and post `[L,hc]` f32, comb `[L,hc,hc]` f32, the normed input `[L,D]`; the FFN stage's stream expanded `[L,hc,D]`, and where the fused expand does not serve (the priced config's `wide_arms`, which its load records, before it the parse's GPU class: a non-NAX GPU, whose f32 matmul `hcExpandFused` does not reproduce, or the fused kernels off) `hcExpandOps`'s chain beside it: four f32 `[L,hc,D]` (the stream's copy, the product, the matmul, their sum) and the output's f32 `[L,D]` |
| attention (child) | `wq_a`, `q_norm` `[L,q_lora]`, `wkv` and the window rows `[L,hd]`, `wq_b` and the roped queries `[L,H,hd]`; the compressor (f32 input `[L,D]`, its projections and their join to the pending rows `[L+r-1,hd]` f32, the new pending rows copied out, softmax and pool, latents, index keys, FP4 codes); every span's heads; the last span's band, indexer (queries f32, scores `[span, min(keys, 32768)]` f32, the keys it unpacks) and the head kernel's or `attnCore`'s scores `[span,H,window+span+topk]` f32 |
| after attention | its output `[L,D]`; the window rows `[L,hd]`, which the ring write's source keeps in use until the layer's pass runs |
| last expand (after the routed chain's scope) | the routed sum `[L,D]`, the new stream `[L,hc,D]`, and on the chain arm `hcExpandOps`'s four f32 `[L,hc,D]` and f32 `[L,D]`; a wide forward never folds it into the routed chain (`foldsExpand` is decode-wide only), so a layer peaks at its attention, its routed chain or this |
| router | the input `[L,D]` f32, the weight `[E,D]` f32, a `[2048,E]` f32 tile at a time and their concat, the picks and weights `[L,top_k]` |
| routed chain (child), STQ fused (`moePrefillSharedFusedFrom`, up to 6 pools) | slots, sort and order `[n]`, the shared and routed prep `[L,D]`, `[n,D]` twice each, shared gate and up `[L,I]`, the window table, a gate and an up plane `[n,I]` per pool, the SwiGLU `[n,I]`, shared `[L,I]` and `[L,D]`, a down plane `[n,D]` per pool, the f32 sum `[L,D]` |
| routed chain, STQ combined (`moePrefillFrom`, more than 6 pools) | the shared expert as ops (gate, up, eight f32 `[L,I]`, down), sort, prep `[n,D]` twice, gate and up combined and the SwiGLU `[n,I]`, a down plane per pool and their combine `[n,D]` |
| routed chain, FP4 (`moeWide`) | the shared expert as ops, six `[n]` index arrays, the gathered rows `[n,D]`, gate, up, SwiGLU `[n,I]`, down `[n,D]`, the sum `[L,D]` |

The shape sum is the in-use peak. The pool's held bytes (what Metal counts and the cap's limit reads) pass it by what a pass frees and keeps pinned until it ends: 1.4 to 6.3 MB on the STQ tiny at 64 to 2048 rows, the 5 to 31 MiB seen past a release prefill's shape sum. The cap installs the shape sum and the bill's one margin, so that growth is inside it, and `a wide forward's pool growth ... stays within its cap` holds it.

The data-dependent maxima are the bill's: a streamed route reads each rate group from its cache pool and its spill
pool, so it bills `2 x rate_groups` pools (`ModelConfig.expert_rate_groups`, the pack's widest layer; above 6 pools the
combined chain), and a ratio-r compressor bills `r - 1` pending rows. A resident plan's cache holds every expert, so its
route reads one pool a group and bills `rate_groups` (`Config.spill_pools`: the expert plan sets it, `adoptPlan`, and the
load sets it from its own engine plan, which the trunk's and the caller's configs take). Decode forwards keep their scores term and `forward_held_bytes`.
The expand and Engram arms are the priced model's (`Config.wide_arms`): two loads, or a load under
`SUSHI_DSV41_COMPOSED`, each bill their own, and the load hands its arms to the trunk's and the server's configs.
A config that bills a load's forwards takes the load's arms through `model_load/weights.initTrunk`; one left at the parse's guess
under-bills a load whose probe serves the expand chain by 68 B a hidden channel a row (136 MB at 8,192 rows of the tiny).

Measured (`dsv41 engine: a wide forward's in-use peak is its cap's shape sum, a resident load's cap pricing no spill
pool`, DSV41_STQ_TINY and DSV41_TINY at 512 to 8192 rows, one row in, all experts cached; the pair-major tiny is left out: tile order is fixed at the slab fill, never in the forward pool): the shape sum at the pools taken sits over the
in-use peak by 10 pages on the STQ tinies (9 at 512 rows) and 1 page on DSV41_TINY (3 at 512): page-sized tables and
constants a route reuses. On a non-NAX GPU (M1 Max) the expand's chain, at the attention's expand and at the layer's last
expand, keeps every tiny inside its bill at every width: the STQ tiny was 46.2 MB in use against 40.5 MB billed at 512
rows, DSV41_TINY about 600 B a row over (its routed chain is smaller than the last expand's chain); DSV41_TINY now sits
108 KB under at 512 rows and 536 KB under at 8,192. The STQ tiny's sum at 8192 rows is 358.4 MB at six pools and 282.9 MB at the three its
resident route makes (the cap bills the latter); the release's sums are in the table below.

| release (STQ-1.75bpw) rows | shape sum, streamed (10 pools), GB | shape sum, resident (5 pools), GB | resident cap at seq = rows, GB |
|---|---|---|---|
| 363 | 0.500 | 0.433 | 0.702 |
| 2,048 | 2.696 | 2.327 | 2.597 |
| 4,096 | 5.391 | 4.653 | 4.923 |
| 8,192 | 10.775 | 9.299 | 9.571 |

(Streamed caps at seq = rows: 0.769, 2.966, 5.662 and 11.047 GB; `dsv41_config` pins both sums.)

Measured on the M5 Ultra, the release pack resident, one 8,192-row chunk (2026-11-21): the engine's pool held 10.247 GB
under a bill of 10.288 GB at ten pools, and 8.872 GB under 8.913 GB at the five a resident route makes, the same eight
tokens; the in-use peak was 7.78 GB. Held sits 41 MB under the bill on both arms.

The release checkpoint itself (FP4 experts, FP8 trunk) on Sushi Cooler: 1.333 GB of shapes at 2,048 rows (pinned).

**MLX keeps the measured row term** (`Config.mlxForwardCap`, the 480 B a channel below): MLX's graph holds what its
evaluation order keeps, and the recorded MLX peaks sit above the engine's shape sum (2,048 rows: 4.57 GiB against the
engine sum's 2.70 GB).

Measured peaks of MLX's own bytes, imported weights left out and the state's rows in (the reading then counted what
was resident at the phase's start; it now counts only what the phase adds past it) (`SUSHI_TRANSIENT_PEAK=1`,
binary 26a28040, STQ-1.75bpw, `--ssd-budget-gb 108`, DSpark, one 225k-token cold prefill, raw
`p2b-1028`), and the cap beside them (the pool allowance, 1 GiB, is added on top):

| phase | rows | context | measured peak, GiB | cap, GB |
|---|---|---|---|---|
| decode | 1 | 9k / 225k | 0.116 / 0.336 | 0.40 / 0.53 |
| DSpark draft, verify | 5, <= 17 | 225k | 0.304, 0.327 | 0.53 |
| prefill chunk | 2048 | 2k / 225k | 4.57 / 4.77 | 5.4 / 5.5 |
| prefill chunk | 256 / 1000 / 1183 | short | 0.57 / 2.25 / 2.48 | 1.0 / 2.9 / 3.3 |
| vision encode | 8463 patches (1031 tokens) | | 1.11 | 1.47 (`visionEncodeBill`) |

A cap is over the level its phase starts from, which holds the state: each MLX cap covers the measured peak less the
state of the context (`dsv41 forward cap: on MLX` test); the 363-row chunk is the one whose rows and fixed bytes alone
fall short (by 74 MB, inside the margin). Extrapolated to 1M tokens: a decode or verify forward 1.03 GB, a 2048-row chunk 5.9 GB and a
tail-merged one (2559 rows) 7.1 GB. The decode slope the measurements give beyond the state's 890 B a token is 204 B; the
cap carries 603 B.

**What the bill is on MLX** (`bills.prefillNeededAtChunk`, the borrow's `prefillNeed`; the earlier pre-refit bill was
`transientBytes x 5/4 + (8 GiB - 1 GiB)` pool growth for a prefill and `decodeTransientBytes(17) x 5/4` for a decode):

| term | context | old, GB | new, GB |
|---|---|---|---|
| borrow need, 2048 rows | 14.8k / 225k / 1M | 15.1 / 15.3 / 15.8 | 5.4 / 5.5 / 5.9 |
| chunk bill, 2048 + 511 rows | 14.8k / 225k / 1M | 16.4 / 16.6 / 17.1 | 6.7 / 6.8 / 7.1 |
| decode or verify block | 9k / 225k / 1M | 0.55 / 0.71 / 1.33 | 0.40 / 0.53 / 1.03 |
| image encode | any | unchanged: the bill already covered the measured peak by a quarter | |

Those are MLX's; on a pre-D97 Cooler load (the shape sum) a 2048-row chunk needed 2.97 / 3.06 / 3.38 GB at 2k / 225k / 1M streamed, 2.60 / 2.69 / 3.01 GB resident.

On current **Sushi Cooler** ([engine-own-forward](engine-own-forward.md#load), [engine-memory-admission](engine-memory-admission.md#the-ledger-a-load-on-the-static-bill)),
requests bill on **`static_bill`** (`dsv41_bill.ledgerTerms`) with a load-fixed static prefill chunk (`bills.fixStaticPrefillChunk`, `perRequestPrefillChunk` = `false`, offering up to `8192` regardless of physical RAM via `dsv41_bill.ledgerWideChunkMax` / `bills_ledger.effectiveLedgerChunkMax` and letting the static memory budget pick the fitting rung):
forwards run in the measured D97 `ArenaHost` (with `.within_wide` tail-aliasing of streamed decoder layers via
`aliasEngineForServing` / `makeArenaWithBorrowBudget`), `restCap = 0` (`arch/cooler.zig`), `billedParkedBytes = 0`,
and runtime `dsv41_borrow.beforeForward` / `beforeRowsForward` layer-unwiring is skipped. In historical pre-D97 Cooler
and legacy `--ds41-mlx-engine` builds, the request bill was the state plus one forward's cap (with `0.26 GB` parked
under `arch_config.expertPoolBytes`), described below:
- **The caps belong to a side** (`dsv41_borrow`): a request's end or a forward of a model on MLX moves MLX's caps
  only, a Cooler model's the engine's budget only, so one model's request end never takes the other's room
  (`a Cooler model beside a model on MLX, in phases`, its pool-room phase).
- **A restore reserves the rows' slack** (`Rows.reserve`): the first step after a restore from a point someone keeps
  copied every layer's rows (1,441,792 bytes on the tiny fixture against 163,840 cold); it now takes 196,608 and does
  not grow with the context.
- **The engine's cap is the forward's own** (`dsv41_borrow.enterForward`, `enterRows`), whether or not `serve`
  installed MLX's: off serve (`sushi kld`, tests) a request's end left its rest cap (0.26 GB) in force, which refused a
  4096-row chunk of the tiny from the load's second request on, and the first ran under no cap at all.
- **A decode forward's fixed bytes** (`cap_fixed_bytes`, 379 MB) hold its small tensors; a wide forward's are in its
  shape sum, page by page, and on MLX's stream the router's zero pad of a short tile (42 MB at the release's width,
  [dsv41-arch](dsv41-arch.md#prefill-width)) sits in the MLX cap's fixed bytes.
- **A wide forward copies a compressor's open group out** (`compress`): the pending rows are the tail of the kv and gate
  joined to the rows before them, and a slice of it would keep the whole `[rows + r - 1, head_dim]` f32 pair in use
  until the next chunk (1 KB a row on the STQ tiny; 25 MB after a 2,048-row chunk of the release, three ratio-2 sources),
  past the state term (`stateFixedBytes`, `r - 1` rows). A decode or verify forward keeps the slice of its few rows: a
  copy there is an op a token (`between two 2,048-row chunks the pool holds no more than the request's billed state`).

The live headroom the borrow reads (`dsv41Headroom`) is the ceiling less `gpu_mem.activeBytes`, which holds the
engine's pool buffers bound to live tensors (the state rows, window rings and rollback record) beside MLX's active
bytes, and the weights and expert slabs, which a Cooler load's engine wraps itself; the ceiling's footprint adds
`gpu_mem.cacheBytes`, which holds the engine's free buffers. The headroom also
takes off the engine's free buffers (`engine.poolFree`): MLX makes what a borrow frees room for, and nothing on MLX's
side can reclaim a buffer the engine holds. The cap bills the pool's growth over its tensors in use; the live read
counts what it holds now. A tensor lent to MLX is in both counters, so the headroom errs low
([engine-memory-admission](engine-memory-admission.md#gpu-memory-readers)).

The advertised context is priced on admission's own available with no engine buffer free (`bills.contextBudget`, the
least admission reads at that ceiling): the parked pool comes off it as it comes off admission, and admission credits
the free buffers an earlier request left as its forwards reuse them. Priced on the ceiling less active alone, a Cooler
load with 1 GiB of room advertised 404 tokens, whose request needed 968 MB where admission read 644, and 0 once an
earlier request left 1 GiB of free buffers.

The pool growth (7.5 GB) was most of the old bill and the cap replaces it: a 2048-row chunk's need falls 8.3-8.7 GB,
the rest being the measured per-row rate against the old formula. At wired 124000 with DSpark and the SSD tier on (the
`with its decoder pools lendable` test), budget 117 and no decoder pool to lend, the advertised context is 581,632
tokens where it was under 262,144.

**Gates** (09977e23 vs main b66f36a8, budget 108, DSpark): greedy code, prose and image answers and their SSD-restore
follow-ups are byte-identical; a 225,674-token cold prefill runs 764.7 tok/s against 753.1 (AC, fans max, both started
under 50 °C, one run each); no `TransientCapExceeded` over that prefill, an image, or 445 chunks at `--prefill-chunk
512` (the flag used in that `09977e23` run; `--prefill-chunk` was later removed in favor of `--prefill-chunk-max` and `--prefill-chunk-min`). The peak diagnostic slows a cold prefill by itself (a diag run read 414 tok/s on the same prompt): never time
with it on.

**A larger budget slows prefill past 108.** The same 225,674-token cold prefill (09977e23, AC, fans max, each run
started under 50 °C, wired 125000): budget 108 764.7 tok/s, 111 709.1, 114 647.0. The bill admits all three with 1M
context, but at 111 and 114 a 2048-row chunk's compute (`other_ms`) ran 2.9x and 3.3x the 108 chunk's while its SSD
fill fell. The cause is macOS's `vm.global_user_wire_limit` (116.82 GB by default), which the startup `[mem] warning:`
checks ([engine-memory-admission](engine-memory-admission.md#metal-oom)). With both user-wire sysctls at 125 GB, 111
prefilled the 225k prompt at 759.0 tok/s; 114 still ran a cold 32,888-token prompt at 622.6 tok/s against 108's 792.7
(one run each), so 111 is the raised-limit launch.

<a id="vision-requant"></a>
## The vision tower, requantized

The pack keeps the tower bf16 (266 tensors, 0.971 GB); the load requantizes the 322 block and aligner matrices to MLX
affine 8-bit, group 128, and frees each bf16 copy as its codes exist ([dsv41-arch](dsv41-arch.md#image-input)); `--vision-bf16` skips it and the ledger bills the tower as stored (0.971 GB). The
ledger's `vision` term is what the load holds: 501,303,296 B (codes at a byte a weight, a bf16 scale and bias per group,
the 588-wide patch embedding, norms, biases and the 40 image biases bf16), from `dsv41_source.visionBytes`, which applies
the load's own rule (`dsv41_vision.quantizesAtLoad`) to the shard headers. The codes are allocations, not
sushi-owned mappings: the engine's pool buffers on a Sushi Cooler load, MLX's on the MLX route. `[dsv41-mem]` does not
count them and `active_bytes` does.

| STQ-1.75bpw, `--ssd-budget-gb` (deprecated; now `--memory-budget-gb`) | vision term | slots/layer without tower | with tower | stored bf16 tower would give |
|---|---|---|---|---|
| 96 | 0.50 GB | 239 | 238 (-1) | 237 (-2) |
| 108 | 0.50 GB | 273 | 272 (-1) | 270 (-3) |

A slot a layer is 0.385 GB (the ledger's per-slot bytes). Measured on the real tower (`tower.safetensors` of the
vision fixture) with house.jpeg letterboxed to a 58 x 93 grid (642 span tokens), requantized against bf16, both in one
process (`SUSHI_VISION_Q8_REPORT=1`, the `requantized tower stays within bf16's drift` test; base 2db0e8d5 plus this
change, M5 Max, GPU lock held, QUIET, `taskpolicy -a`):

| stage | cosine | max abs | relative RMS |
|---|---|---|---|
| after 16 blocks | 0.99967 | 88 (a massive-activation channel) | 0.0257 |
| after 31 blocks | 0.99966 | 88 | 0.0260 |
| final norm | 0.99906 | 0.052 | 0.0434 |
| span (aligner out) | 0.99957 | 0.045 | 0.0295 |

- Load: 322 linears requantized in 49 ms (`[vision] tower requantized at load: bf16 0.97 GB -> affine8 g128 0.50 GB`).
  A linear's codes weigh exactly its bill (the aligner's `w1`: 48,660,480 B active for 48,660,480 B billed).
- Time, 642 tokens, median of 9 interleaved warm runs: bf16 tower 291.9 ms, q8 300.9 ms (+3%); with the aligner 294.0 and
  303.0 ms. A quantized matmul over 5,394 rows is compute-bound and the dequantizing kernel does not beat bf16's, so the
  gain is memory, not speed.
- The encode's transient peak is the same on both arms (1.198 GiB in that process, which also holds the codes); the quantized
  matmul reads the codes in its kernel and makes no dequantized copy, so `visionEncodeBill` and the phase cap stand.
- On a Sushi Cooler load the encode's scratch is the engine pool's, not MLX's: `enterVision` sets the pool budget to
  the encode's bill for the whole encode (each image's patches, its pass and the join of the spans), and each pass
  trims the pool when it ends, so the bill and the phase cap stand; the weights are MLX's buffers, imported, and the
  span the pass returns is the pool's until the trunk is done with it.

<a id="owned-weights"></a>
## Weight memory sushi owns

The weight load builds every long-lived weight of 1 MiB or more in a mapping of its own that MLX imports without a copy
(`model.ownedRegion` and `wrapOwned`); a Cooler load maps every weight, whatever its size (`model.importFloor`), since a
weight in the engine's pool sits under every forward's cap, which counts what tensors ask, not the size classes they
take. `/props` `memory.owned_bytes` and the `[dsv41-mem]` load line report it, the pool's share apart.
- `model.wrapOwned` takes the caller's region handle and nulls it before anything can fail, so a builder's
  `errdefer` over the handle never frees a region the wrap has released (a failed wrap of a stack crashed on it).
- A shard tensor is read into its mapping (`readTensorArray`); the weight load refuses one MLX copied instead
  (`OwnedImportCopied`), since a copy would sit outside the ledger.
- The DSpark stage's trellis experts are nine regions (trellis, `suh`, `svh` per projection), the groups' bytes back to
  back, copied on the host; each group's source is dropped after its copy, so a stage's load peak is its storage plus
  one group (`owned_weights.raggedOwned`, into `Ragged.initPools`).
- The DSpark stage's mxfp4 experts (the release's layout) are six regions (codes and scales per projection), every
  expert's bytes back to back, copied on the host (`owned_weights.stack`, `.experts`). An op would make the bank in the
  engine's pool on a Cooler load, where a forward's cap would count it (7.5 GB on the release pack).
- f32 widenings (bf16 to f32 is the bits shifted up, as MLX's cast), the fp8 block scales repeated down their 32 rows
  (`owned_weights.repeatRows`) and the fused-stack bank of `fuseShared` are built in regions; the slices stay views.
- Left outside the regions (MLX's, or the engine's pool on a Cooler load): tensors under the floor, the meta tables, the
  rope tables, Engram's q.k product (its q and k are dropped once it is made) and the vision tower's requantized codes
  ([above](#vision-requant)), billed at the pool's size classes on a Cooler load.
- The bill (`dsv41_source.sumBytes`, per side) rounds each tensor from the load's floor, and each DSpark (stage,
  projection, part) as one region (a bank under the floor is a stack's, at its stored bytes), up to the page. It holds
  a pooling compressor's weights and Engram's product in f32. A test holds the bill to what each side's load of the
  release layout holds (`the trunk bill is what the release layout's load holds`). MLX refuses no page-aligned mapping; it also accepts a start inside a page, so the
  `OwnedImportCopied` check is the data-pointer test, not an alignment rule.

## The prefill region's band

A prefill chunk keeps its small scratch asks apart from its large ones, so a large block sits at the same offset at
every chunk start. The chunk runs as a wide execution begun with `plan.region.wide_band_limit`, 64 MiB
(`ArenaHost.beginWideBand`). Asks up to that size take first fit in a band laid down from the region's top, and larger
asks take first fit from offset 0 (`plan_region.Split`). The indexer's span temporaries grow with the chunk's start and
peak at 32 MiB (a 256-row span against a 32,768-key score tile in f32). The long-lived prefill blocks start at 96 MiB,
and in the band the temporaries never split a gap one of them needs. The two halves never share a byte within a chunk,
because each carries only its own tenants' barrier marks, so the region is the sum of their peaks
(`plan_region.needSplit`). `regionAt` records it at the state's start, its deepest chunk, the pending-KV boundary and,
per index ratio, the last start whose spans all still scan densely, where the band's temporaries are largest.
Fragmentation inside the band still moves the band's own peak with the start: on the STQ 2.7 pack at TP4 the 512-row
region from the sampled starts fell 3.8% short of the worst aligned start. So `regionAt` also sweeps every aligned
multiple of the chunk width below reach (plain and CED split independently) via exact structural boundaries, verified
affine trace interpolation across clean intervals, and live-verified steady-state streaming periodicity (`sweepRegion`),
keeping cold-load dry probes O(1) in context length while covering every aligned start; the cached envelope (keyed on
`wide_band_limit`) skips it after. A warning names any ask whose size changes with the start past the band limit (each
plain/CED mode checks against its own deepest-start sizes). `SUSHI_DSV41_REGION_SWEEP=1` logs the sweep's worst start
against what the sampled starts alone recorded. Other wide executions keep plain first fit.

The sweep covers aligned starts only. A chunk after a prefix or SSD restore can start anywhere, and nothing proves those
starts fit. A refused wide chunk logs its rows, its start (read non-mutatingly from existing state) and the matching
recorded scratch or host-ring bound, so a field refusal names this case. The structural fix is still open: split the
band itself into long-lived and span-lived asks, so the band's peak stops depending on the start.

On the STQ 2.7 pack at TP4 (upstream INT8 prefill defaults), the band raised the arena from 6,489 to 6,835 MB on the
640-wide rank 0 (+346 MB) and from 6,580 to 6,796 MB on the 512-wide rank 2 (+216 MB, 0.43% of its model bill). On
rank 2 about 50 MB of that is chunk-16384 scratch the three sampled starts used to miss.

## Plans that lost

Replayed on recorded routes, two plans were dropped. Pinning the encoder's experts resident (layers 0-19) saves prefill
fill but costs decode misses on the decoder layers, and decode reads all 40 layers: it loses once a turn decodes more
than about a fifth of its new prompt tokens. Swapping the encoder and decoder halves between phases moves ~29.5 GB a
flip (about 3.3 s at 9 GB/s) and loses at every decode length, with the swap in the foreground or the background.

## The 1M KV reserve

An auto boot serves 1,000,000 tokens (`ModelConfig.defaultContext`) whenever the margined memory context
(`safeAutoContext`, 93% of what the bill admits, so the memory search runs past the checkpoint's window to about
1.08M tokens) reaches it, and the checkpoint's window caps it. A box whose margined context falls short keeps that
margined value and logs one warning naming both numbers. A request that omits
`max_tokens` gets 256,000 (`defaultMaxTokens`); admission reserves 8192 of it, so the budget bills nothing more up front.
`--ctx-size` and `--max-tokens` outrank both, and `model-settings.json` also supports `max_tokens`.

With no `--memory-budget-gb` (or deprecated `--ssd-budget-gb`, removed in 2.0) and no `memory_budget_gb` / `ssd_budget_gb` setting, the load picks one from physical RAM (`streaming_budget.RamTier`: `.gb48`, `.gb64`, `.gb96`, `.gb128`, `.gb192`, `.gb256`, `.gb512`, via `solveMemoryBudgetForPack`): 80 GiB on 96 GB, 96 on 128 GB (108 with `iogpu.wired_limit_mb` at 120000 or more), while `48`, `64`, `192`, `256`, and `512 GB` Macs try resident first and otherwise take the largest streamed budget their limits and free RAM admit. The step-down bound is the lower of the residency limit (the declared wired limit, else Metal's working set) and `vm.global_user_wire_limit` / `vm.user_wire_limit`, each less its margin, beside the 1M request terms (`dsv41_bill.ledgerTerms` on Cooler, dynamic request bill on legacy MLX) and the image encode. The load then bounds it by every check it runs, on the readings at the load (`ramDefaultAtLoad`, using `LoadPlannerOf` whose refusals name budgets from): a default the budget check, the fit or the preflight refuses there (another model's buffers on the GPU, or free RAM short) takes the largest budget all of them admit, the one its refusal would name, so the default loads. The `/v1/load-model` registry gate bills the default before that bound (`ramDefaultFor` without `at_load`, never less than the load's), not a budget of 0.

The state (0.93 GB at 1M) is billed per request in admission. The SSD budget is fixed at load, so the expert cache
never squeezes the state.

What squeezed a 1M request was the prefill transient's context term: the indexer's scores, span x context x f32,
billed three copies (3.9 KB a context token with the keys unpacked and the growth). The indexer now streams key tiles
into a running top-k (`indexStream`), so one span's peak is flat in the context (44-81 MB at the release shapes, 948 MB
whole at 1M). The context-scaled bill is the decode block's scores, 192 B a token (it was 0.6 KB with the row stores'
growth slack and old copy, which stores made at the request's last row never take), on top of the state's 0.89 KB. The prefix cache's restore points no longer
hold RAM ([below](#borrow)), so a 1M request bills 3.4 GB.

<a id="borrow"></a>
## Admission bills the state: the prefill borrows the decoder pools (legacy MLX / pre-D97), restore points go to SSD

> [!NOTE]
> On default **Sushi Cooler** (`static_bill`), admission uses `dsv41_bill.ledgerTerms` + `fixStaticPrefillChunk` + D97
> `ArenaHost` with optional `.within_wide` tail-aliasing of streamed decoder layers (`makeArenaWithBorrowBudget`),
> skipping runtime `dsv41_borrow.beforeForward` / `beforeRowsForward`. The runtime layer-borrow narrative below applies
> to legacy **`--ds41-mlx-engine` (`ds41_cooler: false`)** (cut in 2.0) and historical pre-D97 builds.

Rules: a prompt's prefill working set must not limit the admitted context, and the prefix cache is SSD with RAM 0.

**What admission bills on MLX** (`bills.prefillNeededAtChunk`, x 5/4): the request's state (`(seq + max_tokens) x 890 B` and
the rings), the restore points in flight to SSD (below), and a decode or verify forward's working set
(`Config.forwardCap(17, seq)`, the transient cap of a verify block; 1.06 GB at 1M). The prefill working set is its cap
(`Config.chunkCap`, [below](#transient-caps)), billed only where the decoder pools a prefill may still release
(`ModelConfig.expert_borrow_bytes`, published live by the engine) do not cover it. At 1M: 3.4 GB in all.

**The borrow** (`src/dsv41/dsv41_borrow.zig`, `Engine.borrowLayer`/`restoreLayer`):
- Before every forward wider than 17 rows, its need, `Config.forwardCap(rows, seq)` (2.7 GB of shapes at 2048 rows on the STQ pack),
  against the live headroom (ceiling less MLX's active bytes). Short of it, whole decoder pools go, latest layer first
  (39 down to the CED split, 20): the plan is made from the pools' bytes before anything is released, a forward the
  pools cannot cover is refused (`PrefillDoesNotFit`) with nothing released. The planned pools go, the forward waits for
  the kernel to unwire them, and only then is the live headroom re-read: freed pages count in it once unwired, so a
  reading inside the release loop stays flat and released every pool (issue 105). Still short, one more pool goes and
  is waited for (`releaseUntil`). A refused forward names the widest `--prefill-chunk-max` whose rerun of the prompt fits
  (`chunkThatFits`): every forward that width makes, priced where it ends with the state grown to there, its tail merged
  only where the prompt has the rows (a full 511-row tail on every width offered a short prompt no width at all). A first
  chunk's refusal says it ran out at the first chunk: no chunk before it ran, and no shorter prompt is offered.
- A release drops the layer's bank, waits for the slabs' holder to let go of each (MLX, or on a Cooler load the
  engine, whose own wait is enough) and unmaps it: the active count falls by exactly the pool's bytes (tested), and the forward waits up to 1 s for 90% of them to leave the wired set.
- Under CED a decoder layer runs only the chunk's last 128 rows, so a released layer reads that chunk's picks (~130
  experts of ~8.1 MB, ~1.06 GB) into the union workspace, which stays resident, and the union bank serves them.
  Same bytes out as with a pool (tested on the tiny STQ pack, prefill and decode). Against a pool's ~30% misses that
  is about +0.075 s a borrowed layer a chunk at ~10 GB/s.
- The first decode or verify forward reads each released pool back with the experts it held, while each fits beside
  that forward's working set; one that does not stays released (union path) and is retried at the next forward.
  It runs under that forward's own cap, which holds it: a pool's slabs are host pages the engine wraps, outside the
  cap, and only its bank's meta table and resident map (about 14 KB a layer on the release) stay in the engine's pool.
  Eager, not on demand: the bytes are the same order (a cold layer refills its ~200-300 decode experts by misses
  either way) but as one ~9 GB/s read before the first decode step (~0.3 s a layer) instead of per-token stalls,
  which would also feed DSpark's measured round cost (a cold cache once drove it off wide verifies). Against a 2k-20k
  token decode at ~65 ms a token that is 0.02-0.2% a layer.
- Released pools are a lease of the request whose prefill runs over them (`Model.lessee`, `dsv41_borrow.Lease`): only
  its own decode-width forward (one row, a joined row or a DSpark verify) or its end reads them back. A joined row of
  another request decoding between its chunks runs over them released, never reading back what the next chunk releases.
- A release or a restore that fails leaves the layer as it was, and the borrow stops at the first failure: a released
  layer always has the union workspace, so a release that cannot make it takes its pool back. One whose take-back
  failed too is healed before the next forward (workspace, else pool), or that forward is `ReleasedLayerHasNoUnion`.
  The heal runs before that forward's cap goes in, as what is made between forwards does: its meta tables (the
  workspace's slabs are host pages outside the cap) are in use when the cap's base is taken, so the forward keeps its
  whole bill, and the cap in force, at least the resting cap a request's end leaves, holds the heal.
  A refused read-back never fails the decode: its layer and the ones after it stay released, served by the union
  workspace, and a later forward retries them.
- **Lent pools are no one else's free memory**: while pools stay released (a borrower that ended before any decode-width
  forward, a refused read-back), every reading whose promise outlives the lease holds them off (`gpu_mem.lentBytes`,
  [engine-memory-admission](engine-memory-admission.md#gpu-memory-readers)); only the lessee's borrow and read-back count
  them free, and only its own model's (`ModelConfig.expert_lent_bytes`): a second DeepSeek model's borrow and read-back
  hold the first's lent pools off like any promise.
  A request's bill nets out what its prefill may take (`bills.lendableBytes`: the pools still to release and the model's
  own lent ones, which its lease takes over), so a lent pool leaves the verdict once, by the hold-off, not again as
  lendable (the live width's chunk cost nets the same `lendableBytes` against the same held-off headroom, so a
  prefill's width never steps down for pools admission already priced). The `[admission]` line names that term as
  `lendable` beside `needed`: a resident prefill holds at most `needed + lendable`.
- **Every exit that leaves a layer lent publishes the change in admission's own reading, on every engine**: a pool is
  measured as it leaves (`gpu_mem.activeBytes`, MLX's and the engine's, less the free buffers admission credits) and
  published on every exit, a release whose workspace and take-back both failed included. The union workspace a resident
  pack's first release makes is not netted out: it stays in the active bytes until the last read-back drops it, so a
  promise holds it beside every pool the read-back takes back (tested by a fault sweep over every release, read-back,
  heal and unload exit, on Sushi Cooler and MLX).
- **A stranded layer holds back the workspace its heal makes**: a layer left released with no union workspace adds
  `Engine.unionReadBound` to the lent total until the heal makes it (its slabs, and each meta table at its pool class
  twice: one the heal takes from the free buffers leaves their credit too), so a request admitted then still fits.
- Log lines: `[dsv41-borrow] released layers a..39 (X GB) for a N-row forward at P: need, headroom before -> after,
  unwired in T ms` and `[dsv41-borrow] restored n layers (X GB) in T ms before decode`.

Why it never over-commits: admission proved each request's `state + max(decode, prefill - lendable) <= available`
against live memory, beside the requests already holding theirs. During the prefill each forward runs only once
`headroom >= need`, counting the bytes just released; its transient is freed before the next, so the state it promised
later still fits. A joined row decoding between the chunks runs under its own billed cap (`Config.joinedCap`) over the
leased pools released, reading its picks through the union workspace the first release paid for: it takes no byte the
prefill counted. A restore gives back exactly the bytes released, so the decode finds what admission promised it.

**Restore points** (`dsv41_prefix.captureShared`, `HotPrefixCache.writeThroughDsv41`): SSD-first, a point at or past the
tier's 512-token floor shares the request's compressed rows and index keys (views, no copy), and the prefill
write-through (armed for DeepSeek whatever the new span) stages it into the writer's bounded host buffers and releases
it before the next forward appends, the newest included; the prompt-end snapshot is staged before the final span. The
admission bill is the writer's permit (or one point, when smaller) and a point's fixed rings, where it was up to five
full copies (4.7 GB at 1M, 5.9 with the quarter). A RAM tier keeps the copies and the old bill. A write the SSD cannot
keep up with holds the prefill on the permit: `[dsv41-prefix] restore points to SSD at P: X GB staged, prefill held T ms`.
Restores are bit-identical (tested: a point staged mid-prefill restores the same bytes from a fresh tier and continues
like cold).

**What it unlocks** (wired 124000, DSpark, SSD tier on; the budget-100 boot's 122,170 MiB ceiling and 100,328 MiB active,
1 GiB more active a GiB of budget; lendable = half the cache; bill arithmetic, no boot):

| `--ssd-budget-gb` | pools held (profile split) | of 119.6 GB | memory context, borrow | without the borrow |
|---|---|---|---|---|
| 113 | 106.7 GB | 89.2% | 1M | 1M |
| 114 | 107.9 GB | 90.2% | 1M | 997,638 |
| 116 | 110.2 GB | 92.1% | 1M | 276,703 |
| 117 | 111.4 GB | 93.1% | 1M (advertised 974,848) | 924 |
| 118 | 112.1 GB | 93.8% | 1,011,346 | 505 |

Pools held are the profile split after each pool's floor rounding (0.65-0.75 GB under the billed cache), mirrored from
`visitWeightedAllot` and `sizePools` on the pack's headers; they match the boots' slot counts and active bytes.

- With the restore points on SSD alone, budget 113 already serves 1M; the borrow takes the working set from there.
- At 113 a 2048-row chunk borrows nothing until ~1M (one layer there). At 117 the headroom is ~4.6 GB, so every chunk
  of a prompt past a few thousand tokens borrows two layers: ~+0.15 s a chunk and ~0.6 s of refill a turn. Decode gains
  little for it: the simulated misses at 108-112 GB of cache are ~0.4-0.6 a token (~0.3% of a token's time).

- **A 32 GB Mac** (historical `--ssd-budget-gb 18`, pre-`dsparkHeldBytes` snapshot; live builds use `--memory-budget-gb` and `dsv41_source.dsparkBytes` bills resident DSpark at `~7.9 GB` instead of `3.85 GB`) serves the STQ 1.75bpw pack at 18: trunk 5.20, MTP 3.85,
  vision 0.50, workspace 3.70, bounce 0.54, pool 0.27, kept scales 0.68 GB, an expert cache of 4.23 GB (11 slots a layer).

<a id="resident"></a>
## Fully resident

A budget that holds every routed expert beside the trunk and DSpark loads the pack resident
([engine-expert-streaming](engine-expert-streaming.md#budget)): no union workspace (3.70 GB), selected slab or bounce,
every expert read at load, and each layer's picks mapped to slots on the GPU, so a forward never waits on a host read
of the picks. The borrow stays: a prefill past the headroom releases decoder pools, its first release paying for a
union workspace (3.54 GB, the widest decoder layer) that the last restore drops.

The 1M bill with the prefill borrowed is 3.4 GB (state 0.93, writer in flight 0.93, rings, x5/4, and the decode cap 1.06).
`--drop-expert` ([dsv41-arch](dsv41-arch.md#drop-expert)) frees bytes from the experts to make this fit: on an STQ pack
whose experts total 119.6 GB, dropping 8 per layer frees 2.1-2.5 GB and dropping 16 frees 4.3-5.0 GB.

- The near-resident arm with DSpark is the streamed path at the largest budget whose 1M bill fits (94% of the expert
  bytes cached). It keeps the 3.70 GB union and reads its misses from SSD; the lossy pick (`--expert-pick-tolerance`)
  swaps those misses on grouped layers.
- **No load term holds a resident load's wide forward.** The load bills the floor rung's warm; the warm takes the
  widest rung its live headroom holds; a request bills its forward's cap less the decoder pools it may release
  (`Engine.borrowableBytes`, the union workspace out), and the borrow releases them before a forward the headroom does
  not hold. A pack with no pool to lend (not STQ, or no CED split) bills the cap whole. A resident peak far over the
  preflight's need is that transient taken from free headroom, not an unbilled term.
- Every arm wires more than `vm.global_user_wire_limit` (116.82 GB); a decode measured at half speed past it once.
