# DeepSeek-V4.1 against Qwen3.8-Flash-Next: serving parity

Feature ledger comparing `deepseek_v41` against `qwen4_exp`. Both architectures serve exclusively on **Sushi Cooler** (`static_bill` + load-fixed `static_prefill_chunk`; legacy MLX opt-outs were removed in Sushi 2.0). Architecture details: [dsv41-arch](dsv41-arch.md); memory: [dsv41-memory](dsv41-memory.md).

Index: [AGENTS.md](../AGENTS.md#docs-index). Status words: **works** (proven by named test/code), **gap** (open), **N/A** (by design), **main-wide** (applies to every served architecture).

## Matrix

| Feature (Qwen) | DeepSeek | Evidence |
|---|---|---|
| Native speculative decode, greedy | works; round-mix invariant on STQ (`SUSHI_DSV41_DSPARK_EXACT=0` trades exactness for width-specialized arms) | `[spec-stats] mode=dspark`; `dsv41 generator: with exact DSpark rounds` ([dsv41-arch](dsv41-arch.md#dspark)) |
| Spec decode for sampled requests | works | Point-mass draft, exact accept rule (`dsv41_dspark.verdictOf`); seeded determinism via `random.drawKey` |
| Spec decode under repeat / presence penalty | works | Verify rows shifted by `penaltyShiftRows` |
| Spec decode under a thinking bound (`budget_tokens`, `reasoning_budget_tokens`) | works | Bound checked between rounds, DSpark resumes for answer (`a thinking bound that fires mid-round`) |
| Spec decode with a forced tool call | N/A | Refused by `dsv41_dspark.drafterEligible` (same rule as MTP); decodes serially |
| Spec decode with grammar / JSON schema | works | `row_grammar.zig` builds per-row masks over scratch grammar state ([dsv41-arch](dsv41-arch.md#dspark-grammar)) |
| Batched decode, several slots | works (resident, and multi-request streamed with headroom) | Resident Cooler joins up to `64` slots on NAX / `16` on SIMD (`max_joined_slots = 64`, `JOINED_NARROW_ROWS = 192` verify rows on NAX); multi-request streamed Cooler (`--max-concurrent > 1`) joins up to `arch/sched.streamedRowsCap`, including Grouped DSpark (`rows_company_min = 2`); `--max-concurrent 1`, tight caches, and non-width-exact checkpoints stay at `1` |
| Hot / SSD prefix cache | works | Full-state restore points, 8,192-token segments, live RAM rollback, RAM & SSD tiers, bit-identical to cold ([dsv41-arch](dsv41-arch.md#prefix-cache)) |
| SSD KV offload | works | Host-predictive exact (`dsv41_offload.zig`, `dsv41_bill.kv_offload`, 16 KiB compressed-KV slabs, Direct LUT -> Split-CB SSD) |
| Prefill chunk sizing | fixed at load | `bills.fixStaticPrefillChunk` fixes one chunk at load (`default = 2,048`, auto up to `8,192`, hard max `16,384`; `perRequestPrefillChunk = false`) |
| Prompt-lookup / copy rounds | works | `dsv41_dspark.copyArm` + `burstArm` + `mtp_lookup` verify verbatim context copies (`16` rows NAX / `8` off-NAX exact; up to `64` rows unseeded sampled BurstEdit on resident single-node NAX) |
| `--mtp-min-depth` / `--mtp-max-depth` | works | Bounds DSpark verify width to `depth + 1` rows (`[spec] DSpark verifies a..b rows a round`) |
| `--kv-quant 8` | opt-in | Default stays stock NVFP4 (`288 B/row`); `--kv-quant 8` stores compressed KV as `sym_i8_gs16` (`576 B/row`, f16 scales, skipping FP4 QAT on `comp` KV unless `SUSHI_DSV41_I8_KEEP_FP4_QAT=1`, zero hoist, incompatible with SSD KV offload); `--kv-quant 4/6/16/off`, `--qwen-gdn`, and `--mtp-head-kv-quant` are refused before weight load |
| Image input | works | Release processor + affine-8 requantized tower on by default (`--no-vision` skips; [dsv41-arch](dsv41-arch.md#image-input)) |
| Video / audio input | N/A | Refused by name (`mediaRejectReason`) |
| Image token spelled in text-only input | works | Treated as plain text (`Hash.DEAD` in Engram) |
| Looped reasoning (`--loop`) | works | Cooler-native recurrent core, `LoopCD-Hidden`, optional early exit (`--loop-exit-cos`), folded trunk/DSpark (`src/dsv41/dsv41_loop.zig`) |
| Chat template & tool calls (DSML) | works | Byte-exact against reference `encode_messages` (`tests/dsv41/dump_dsv41_template_cases.py`); both DSML spellings parsed; in format-corpus matrices |
| Forced `tool_choice` & reasoning split | works | `forcedCallText` reads V4.1 template; reasoning split & `reasoning_tokens` match Qwen |
| Effort words & default thinking | works | `off`, `low` 50, `medium` 62, `high` 75 (default), `xhigh` 87, `max` 100. No built-in hard thinking budgets per word (Qwen caps low/medium); operator effort table can cap any word |
| Stop sequences & EOS inside spec block | works | Generic stop gate; `publishSpeculativeBlock` truncates at first EOS |
| `ignore_eos` | works (main-wide) | Accepted across all endpoints (`chat`, `messages`, `responses`, `completions`; `src/request_fields.zig`) |
| `min_tokens` | main-wide | Not read on any architecture |
| `/v1/messages/count_tokens` | works (main-wide) | Served for all architectures (`src/anthropic.zig`, `tests/test_anthropic_count_tokens.sh`) |
| Anthropic `/v1/messages`, Responses, completions | works | Shared handlers; covered by smoke matrix |
| `/props` | works; minor generic fields | Reports `settings.drafter: "dspark"`, `settings.engine: "sushi-cooler"`, `settings.loop`, and `memory.ledger`; generic `mtp.depth` / `mtp.adaptive` still reflect MTP bounds and `model_info.quantization_bits` is `0` for native FP8/FP4 and STQ packs |
| `/metrics` | works | Exports per-mode `spec_stats` (`dspark`, `mtp`, `dflash`, `dfly2`: `requests`, `rounds`, `drafted`, `accepted`, `plain`, `rows`) |
| `sushi launch <agent>` | works | Reads capabilities and efforts from `/v1/models` |
| `model-settings.json` | works | `memory_budget_gb`, `weight_budget_gb` (alias `ssd_budget_gb`), `ds41_cooler`, `prefill_chunk_max`, `prefill_chunk_min`, `ssd_prefetch`, `expert_cache_bias`, `engram_cache_rows`, `engram_resident_scales`, `vision`, `max_concurrent`, `max_kv_tokens`, `max_tokens`, `temperature`, `top_p`, `top_k`, `preserve_thinking`, `mtp`, `ctx_size`, `prefix_cache_disk_gb`, `prefix_cache_mem_tenths`, `loop`, `loop_depth`, `loop_cd_omega`, `loop_cd_ref`, `loop_exit_cos`, `kv_quant` (`"8"` only); `yarn_factor` ignored |
| `sushi kld` | works | Generic capture/compare; `--drop-expert` scores pruned students ([quality-kld](quality-kld.md)) |
| Smoke & format matrices | works | `tests/test_smoke_matrix.sh` carries `deepseek_v41`; `tests/test_format_matrix.sh` runs on every model pass |
| Engram read-ahead | works | Persistent `ReadPool` prefetches layer-1/14 rows from `beginPass` and next-chunk prefill rows |

## Remaining gaps

1. **Streamed prefill throughput:** Routed expert fill and grouped GEMM remain ~55% of a warm prefill chunk (mitigated on single-GPU streamed STQ loads by `dsv41_macro.zig` layer-major prefill).
2. **Built-in per-effort thinking budgets:** None built in for `deepseek_v41` (unlike Qwen's built-in `low`/`medium` caps); operators can configure caps per word in the effort table.
3. **Minor `/props` fields (`mtp.depth`, `mtp.adaptive`, `quantization_bits`):** Generic across non-MLX-affine packs; `settings.drafter` already identifies `"dspark"`.

## Live verification checklist

Run with `--memory-budget-gb` sized to the host (or auto-budgeted on supported `RamTier` Macs):

1. `tests/run.sh --tier live --model dsv41 --only test_smoke_matrix.sh` (`default` and `nospec` cells; verifies `dspark: a sampled request drafts`).
2. `tests/run.sh --tier live --model dsv41 --only test_format_matrix.sh`: tool-call fidelity, streaming and non-streaming.
3. `tests/test_anthropic_count_tokens.sh`: `/v1/messages/count_tokens` parity with `/v1/messages` prompt token counts.
4. Sampled speculation (`temperature=1, top_p=0.95`, 14k–28k context, thinking off): `[spec-stats] mode=dspark` with decode speed above serial.
5. Thinking bound (Anthropic `thinking: {type: "enabled", budget_tokens: 256}`): `[think-bound]` close followed by `[drafter] resumed after the forced thought close`.
6. Penalties (`repeat_penalty=1.2`) and forced `tool_choice`: `[spec-stats] mode=dspark` on penalties; `[tool-choice] forced call` + parsed call on forced tool choice.
7. Flag guards: `--kv-quant 4/6/16/off`, `--qwen-gdn 16`, `--mtp-head-kv-quant` exit before weight load; `--kv-quant 8` logs `compressed KV: sym_i8_gs16 (576 B/row, ...)`; default request returns `reasoning_content`.
8. `tests/test_media.sh`: live image input.
