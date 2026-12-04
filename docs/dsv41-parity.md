# DeepSeek-V4.1 against Qwen3.8-Flash-Next: serving parity

What `qwen4_exp` serves that `deepseek_v41` does not, or serves differently, with the evidence for each row. Both
architectures default to **Sushi Cooler** (`static_bill` + load-fixed `static_prefill_chunk`; the legacy MLX opt-outs
`--ds41-mlx-engine` and `--qwen-mlx-engine` are deprecated and cut in Sushi 2.0). Geometry, bills and the DSpark
drafter are in [dsv41-arch](dsv41-arch.md); memory is in [dsv41-memory](dsv41-memory.md); this file is the feature ledger.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Status words: **works** (proven by the named test or live log), **gap**
(named, with a design below), **N/A** (by design, said why), **main-wide** (the same defect on every arch; not a DeepSeek
item).

## Matrix

| Feature (Qwen) | DeepSeek | Evidence |
|---|---|---|
| Native speculative decode, greedy | works; text is the same at every round-width mix (`SUSHI_DSV41_DSPARK_EXACT=0` trades that for the faster arms) | `[spec-stats] mode=dspark` in the server log; `dsv41 generator: with exact DSpark rounds`. Adaptive DSpark picks plain or drafted rounds from measured timings, and each linear has one arm at every verify width, so greedy text does not depend on the mix; it can still part from `--no-mtp` at a near-tie, and a stream and a non-stream reply carry the same bytes ([dsv41-arch](dsv41-arch.md#dspark)) |
| Spec decode for sampled requests | works | point-mass draft, exact accept rule (`Generator.dsparkSampledVerdict`); sampled determinism test |
| Spec decode under repeat / presence penalty | works | verify rows shifted by `penaltyShiftRows`; distinct-id test |
| Spec decode under a thinking bound (Anthropic `budget_tokens`, `reasoning_budget_tokens`) | works | bound checked between rounds (a round is cut to the thought room), DSpark resumes for the answer; `a thinking bound that fires mid-round` |
| Spec decode with a forced call | N/A | MTP refuses it (`mtp_plan.mtpRefusal`); it decodes serially |
| Batched decode, several slots | done (resident, and streamed with working-set headroom) | resident loads join up to `maxJoinedRows` slots (`16` NAX / `8` SIMD), and multi-request streamed Cooler loads (`--max-concurrent > 1`) join up to `arch/sched.streamedRowsCap` slots, including Grouped DSpark (`group_sched.Runtime.groupForward` via `dsv41_sched.zig`, `rows_company_min = 2`); single-request streamed loads (`--max-concurrent 1`), tighter streamed caches, and non-width-exact loads stay at `1` (`dsv41_sched.coolerRows`, `ownsModuleDecodeState`; Qwen also batches up to 16 NAX / 8 SIMD rows on Cooler) |
| Hot / SSD prefix cache | works | restore points of the whole state, RAM and SSD tiers, bit-identical to cold ([dsv41-arch](dsv41-arch.md#prefix-cache)) |
| Prefill chunk sizing | fixed at load (Cooler); ladder on MLX opt-out | on Cooler (`static_bill`), `bills.fixStaticPrefillChunk` fixes one static chunk at load (`static_chunk_default = 2048`, `static_chunk_max = 8192`; `perRequestPrefillChunk` returns `false`, matching Qwen's Cooler `static_prefill_chunk` default `4096` / max `8192`); on legacy `--ds41-mlx-engine` (cut in 2.0), `perRequestPrefillChunk` runs the per-request rung ladder ([dsv41-arch](dsv41-arch.md#ced)) |
| Prompt-lookup / copy rounds | works | `dsv41_dspark.copyArm` and `drafter_round.zig` (`mtp_lookup`) replace stage drafts with verbatim context copies when suffix matches (`16`-row copy rounds on NAX, `8` without; [dsv41-arch](dsv41-arch.md#dspark)) |
| `--mtp-min-depth` / `--mtp-max-depth` | works | bound the DSpark verify width to depth + 1 rows; the boot log prints `[spec] DSpark verifies a..b rows a round` when either is given |
| `--kv-quant`, `--qwen-gdn`, `--mtp-head-kv-quant` | N/A, refused | no KV cache or GDN; a launch flag refuses the load before the weights (`archFlagRefusal`, `LaunchFlagUnsupported`), a model-settings `kv_quant` is ignored with one log line (`settingsKvQuantIgnoredLine`) |
| Image input | works | the release's processor and tower, on by default (`--no-vision` skips them) ([dsv41-arch](dsv41-arch.md#image-input)) |
| Video / audio input | N/A | refused by name (`mediaRejectReason`) |
| Image token spelled in text-only input | works | `deepseek_v41: the image token spelled in a text-only prompt is text`: no media, no placeholder check |
| Chat template | works | 14 byte-exact cases against the release's `encode_messages`; V4.1 is in the format-corpus family matrices (late system, forced tool_choice, continuation, tool traffic, non-object arguments, forced call parse-back, string value round trip) |
| Tool calls (DSML, both spellings) stream and non-stream | works | corpus `dsv41-dsml` entries incl. invoke markup inside a value and prose naming `<invoke>` |
| Forced `tool_choice` | works | `forcedCallText` reads the V4.1 template |
| Reasoning split, `reasoning_tokens` | works | reasoning is split from content as on Qwen |
| Effort words, default thinking | works | off, low 50, medium 62, high 75, xhigh 87, max 100 on the encoder's 1-100 scale. A request naming no thinking or effort thinks at `high` (`/v1/models` says so); an explicit field wins. No hard thinking budget for any built-in word (Qwen: low 2048, medium 8192); the effort table can set a cap per word |
| Stop sequences, EOS inside a speculative block | works | generic stop gate; `publishSpeculativeBlock` cuts at the first EOS |
| `ignore_eos`, `min_tokens` | main-wide | chat 400s `ignore_eos` by design on every arch, `/v1/completions` honours it; `min_tokens` is not read on any arch |
| `/v1/messages/count_tokens` | main-wide gap | not served by any arch |
| Anthropic `/v1/messages`, Responses, completions | works by construction | same handlers; the smoke matrix boots the arch |
| `/props` | works, three fields mislead | `mtp.depth` (6) and `mtp.adaptive` describe MTP, not the DSpark block; `model_info.quantization_bits` 0 |
| `/metrics` | works | `/metrics` and `/metrics.json` export per-mode `spec_stats` acceptance counters (`dspark`, `mtp`, `dflash`, `dfly2`: `requests`, `rounds`, `drafted`, `accepted`, `plain`, `rows`; `src/metrics.zig`, `src/spec_stats.zig`) |
| `sushi launch <agent>` | works by construction | rows come from `/v1/models`; the efforts list is the arch's four words |
| `model-settings.json` | works | `memory_budget_gb` (and deprecated `ssd_budget_gb`), `ds41_cooler`, `prefill_chunk_max`, `prefill_chunk_min`, `ssd_prefetch`, `expert_cache_bias`, `vision`, `max_concurrent`, `max_kv_tokens`, `max_tokens`, `yarn_factor`, `preserve_thinking`, `mtp`, `ctx_size`; `kv_quant` is ignored |
| `sushi kld` | works | capture and compare through the generic path; `--drop-expert` scores a pruned student ([quality-kld](quality-kld.md)) |
| Smoke and format matrices | works | `tests/test_smoke_matrix.sh` carries a `deepseek_v41` row; `tests/test_format_matrix.sh` attaches to every model pass |
| Engram read-ahead | works | every pass reads its rows on a thread from `beginPass` ([dsv41-arch](dsv41-arch.md#what-loads)) |

## Larger gaps

Ranked by what an agent client feels.

1. **Prefill throughput.** The routed experts' fill and grouped GEMM are about 55% of a warm chunk
   ([dsv41-arch](dsv41-arch.md#ced)). A layer-ahead read of the next layer's guessed experts was tried and cut: it guessed
   about a quarter of the picks and bought nothing.
2. **Hard thinking budgets per effort word.** None built in (Qwen caps low and medium); an operator can set one per word in the effort table.
3. **`/props` DSpark fields**, **`count_tokens`**: small, generic, outside this arch.

## Live checks (a real pack)

All with `--memory-budget-gb` sized to the box (or auto-budgeted on `48/64/96/128/192/256 GB` Macs; deprecated `--ssd-budget-gb` is removed in 2.0), a binary built from the head under test (stamp commit and mtime beside every
number), under the GPU lock.

1. `tests/run.sh --tier live --model dsv41 --only test_smoke_matrix.sh` (cells `default` and `nospec`; the pass SKIPs the
   KV cells): every check ok, and `dspark: a sampled request drafts`.
2. `tests/run.sh --tier live --model dsv41 --only test_format_matrix.sh`: tool-call fidelity, stream and non-stream.
3. Sampled speculation: one request at `temperature 1, top_p 0.95`, 14k to 28k context, thinking off. Expect
   `[spec-stats] mode=dspark` with `per_draft_pct` between the greedy and zero, and decode above the serial figure.
4. Thinking bound: Anthropic `/v1/messages` with `thinking: {type: enabled, budget_tokens: 256}`. Expect
   `[think-bound] reasoning budget 256 reached ...; thought closed`, then `[drafter] resumed after the forced thought close` and `[spec-stats] mode=dspark` counting rounds past the close.
5. Penalties: `repeat_penalty 1.2` request; expect `mode=dspark` in its stats line and no repeated-token run.
6. Boot log: `[kv-cache] off (default)`, no `[mtp] depth range` line; `--kv-quant 4` (and `--qwen-gdn 16`, `--mtp-head-kv-quant`) each exit at start with the named error before any weights load; a settings `kv_quant` boots with
   one ignored line. A request with no thinking field returns `reasoning_content`.
7. Forced tool call: `tool_choice` naming a declared function; expect the `[tool-choice] forced call` line and a parsed call.
8. `tests/test_media.sh`: image input live.
