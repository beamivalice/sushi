# mlx-serve sync ledger

Review ledger tracking upstream `ddalcu/mlx-serve` commits (the engine Sushi forked from) against Sushi. Each pass evaluates upstream commits since the cursor and records whether any optimization or bug fix applies to Sushi. For the reverse integration (mlx-serve loading Sushi as a dylib), see [mlx-serve-integration](mlx-serve-integration.md).

Index: [AGENTS.md](../AGENTS.md#docs-index).

## Cursor

| Pass | Upstream `origin/main` | Sushi `main` | Date |
|---|---|---|---|
| Fork point | `ef5e667d` | — | 2026-09-17 |
| Pass 1 | `25e94c33` | — | 2026-10-04 |
| Pass 2 | `a21784b0` | `92446711` | 2026-10-09 |
| Pass 3 | `7b83ef30` | `eacf1f00` | 2026-10-11 |
| **Latest pass (reviewed through)** | `e1d2013c` | `8fe10823` | 2026-10-28 |

Next pass starts at `e1d2013c`. Upstream's plugin-host restructure (P4–P14, SDK moves, `abi/plugin.zig`) landed in `7b83ef30..e1d2013c` and does not exist in Sushi.

**Post-cursor status:** Sushi now serves five architectures on [Sushi Cooler](engine-own-forward.md) (`qwen4_exp`/`qwen4_moe`, `deepseek_v41`, `hy_v4_flash`, `step5_vl`, `mistral5`/`mistral_large5`), while legacy MLX (`glm5_next`, `mimo_v2`, and `1.x` opt-outs) is frozen in `1.x` and scheduled for removal in **Sushi 2.0** ([hy4-parity](hy4-parity.md#matrix)). Future sync passes therefore evaluate only shared host/server fixes and remaining pre-2.0 paths.

## Sync procedure

```bash
git -C <mlx-serve checkout> fetch origin
git -C <mlx-serve checkout> log --format='%h %ad %an %s' --date=short <cursor>..origin/main
```

1. Drop out-of-scope commits: image/audio/music/embeddings, llama.cpp, ds4, nemotron, Linux/CUDA, UI/app, and upstream plugin-host internals.
2. Speed candidates: inspect `git show --stat` and check against Sushi's per-arch `*-perf` / kernel ruled-out lists before proposing a port. For GLM candidates, consult the [GLM kernel map](#glm-kernel-map) first.
3. Bug fixes: read the upstream diff and trace Sushi's actual code (parsers, grammar, and sampler diverged post-fork; commit messages alone do not prove applicability).
4. Record every reviewed commit below and advance the cursor. Upstream timings come from other hardware/baselines and never substitute for local Sushi measurements.

## Speed verdicts (`ef5e667d..e1d2013c`)

| Upstream | Change | Verdict |
|---|---|---|
| `846977ac`, `c1fd12e8` | GLM DFlash2 confidence-driven row count, 1..15-draft verbatim copy chains, and `glm_mtp.zig` (`mtp.0` depth-3 head) | **Superseded / partial skip:** Sushi later landed its own adaptive 2..8-row `dflash_policy.zig` + online confidence calibration (`4bdcaaf2`, [glm5-perf](glm5-perf.md#glm-eight-row-verify)), while still skipping 15-draft copy chains (3-draft lookup stays) and `mtp.0` (owner decision 2026-10-11). |
| `c84a5a63`, `22f068f6` | GLM fused KDA verify / batched decode; KDA threadgroup probe | **Covered / skip:** grouped GLM forwards and KDA tree prework exist; fused T3 KDA core measured -0.7% ([glm5-kernels](glm5-kernels.md)). Threadgroup probe only affects virtualized GPUs with <1024 threads. |
| `03cc3ca2`, `340016fc`, `89283f81`, `d9b3243a` | Bonsai ternary; 16-lane affine MoE G17; M1–M3 `simd_qmm` 8–16 rows; CUDA `prefillDqGemm` | **Not applicable / skip:** experts are EXL3/STQ; GLM groups cap at 4 rows; A6 dequant-GEMM already exists at 2048 rows. |
| `431ac5d7`, `ad65559b`, `24e3646b` | Qwen HC 1-row up launch; persistent merged GDN state | **Covered:** row-grouped HC ([qwen4-perf](qwen4-perf.md)) and `PersistentSsmGroup` in `forwardMoeBatchedRows` already present. |
| `7a459ffa`, `e8fb6b5b`, `76949c1f` | Resume MTP/DFlash after reasoning budget closes thought | **Ported (Qwen/MiMo MTP):** `abf08717`. GLM DFlash2 and DeepSeek DSpark remain plain post-close. |
| `181eb7a9`, `468cd811`, `5d37cc82`, `3bb6cce0` | DeepSeek fused 1–6 row decode (mxfp8/affine); post-norm fold; DeepSeek C>1 batching | **Skip:** Sushi uses STQ/Cooler kernels (router read-as-stored landed in `8fe10823`); no block output norm on Qwen/DeepSeek. |
| `29c016e9`, `393e7cf5`, `8af32167`, `a80e3915` | Expert streaming lookahead, GPU-ceiling fill, scatter reads | **Covered / skip:** DeepSeek prefetches 3 layers ahead for 2–16 rows; STQ projections issue individual read jobs. |
| `3b2f1202`, `ba0088f7` | `--prefill-decode-share` 0.25 default; chunk-boundary admission | **Partial:** 0.25 default ported (`536127a2`); chunk-boundary admission on legacy MLX (GLM/MiMo) left open. |
| `431ee238` | Decode-end checkpoint for agent reply reuse | **Open (GLM only):** Qwen and DeepSeek keep decode-end checkpoints; MiMo keeps its ring. |
| `5d51b138`, `c24807ea`, `9ccdcfc5`, `64b6e535`, `fce88572` | Idle flush oldest owed; `--shutdown-persist-secs`; GLM dense DFlash; int8 Q/K prefill; median-of-5 n-gram calibration | **Skip:** replaced by 8192-token SSD grid (`b3ebb282`); flag dropped by owner; int8 Q/K alters output; MiMo has no unported upstream speed commits. |
| `178c43da` | Upstream runs Sushi packs in-process | **Not applicable:** upstream consuming our engine. |

## GLM kernel map

Upstream (`7b83ef30`) implemented GLM independently with composed MLX ops, oMLX-derived Metal kernels, and our v1.2.1 `sushi_exl3` module. Verdicts below hold unless new measurements change them (legacy MLX is frozen for Sushi 2.0):

| Stage | Upstream | Sushi | Verdict |
|---|---|---|---|
| MLA decode attention | `glmDsaAttn` + `headQmv` (scale folded into `embed_q`) | B1 FP32 GEMMs, block-masked on NAX (`glm5_attention_decode_batch.zig`) | **Skip:** bit-identical `headQmv` saved ~0.3% (1.20 → 1.09 ms on 38 ms token); scale fold changes rounding. |
| MLA verify (2–16 rows) | Folded causal attention + per-row select | B3/B4 batched FP32 + 4-row ancestry overlay | **Skip (owner):** wider copy chains skipped. |
| MLA prefill & indexer | NAX scores all pools; indexed K/V `sparseLatentNax` | Head-packed gather + SDPA (B16/B32); NAX 9–16 rows over 3584–8192 pools | **Skip:** indexed loads 85% slower; NAX >8192 pools fails drift screen ([glm5-kernels](glm5-kernels.md)). |
| Decode index select | Single-dispatch score + radix select | Tree scorer + ArgPartition | **Skip:** ranked decode selection ruled out. |
| KDA prefill | Per-core 12-token staged kernel (`>=64` GPU cores) | R4 value rows, single-dispatch prework | **Skip:** requires ≥64 GPU cores; staged schedules lost here. |
| KDA decode & verify | Threadgroup/head, in-kernel `f_b`/`g_b` | Same body + in-kernel BF16 `f_b`/`g_b` (separate for affine/FP8); tree prework tape + replay | **Landed:** bit-identical, -0.2% (within noise). |
| Router & top-k | Register top-k | FP32 GEMV, stable top-8 | **Skip:** ruled-out dead end. |
| Routed & shared FFN | EXL3 (`moeClamped`) / affine `moeDecode` | EXL3 lanes, group2, T2048 grid, `moeWithShared`, A6 dense-once @ 2048 | **Sushi ahead:** affine kernels not served. |
| Hyper-Connections (HC) | Single-dispatch `hcPre` + deferred expand | SIMD32 collapse (1–4 rows), RMS-fused 24-out, fused expand+norm at 3 rows | **Skip:** deferred expand changes FMA/RMS order and fails drift bound. |
| DFlash2 / MTP / Concurrency | Calibrated confidence policy, 15-draft copy, `glm_mtp.zig`, 8-row batch | A4 fused draft (~4.1 ms), adaptive 2..8-row `dflash_policy.zig` + 3-draft lookup, 4-row groups | **Partial skip:** adaptive 2..8-row policy landed (`4bdcaaf2`); 15-draft chains, `mtp.0`, and >4-row concurrent groups stay skipped on EXL3. |
| Prefill / Prefix cache / KV | Generic 4-layer eval; generic kv8/kv4 | 2048-row chunks (numerics), KDA checkpoints + MLA rows, kv8 latent + lossless pool | **Sushi ahead.** |

## Bug fixes (`ef5e667d..e1d2013c`)

### Open / optional items

| Upstream | Issue | Status |
|---|---|---|
| `2baca521` | Forced tool opener ends on lone `=` (multi-tool `required` starts off-distribution) | Open; needs live multi-tool `required` verification before changing. |
| `431ee238` | Prompt that does not fit unloads idle resident models first | Open (low priority; affects multi-resident setups). |
| `2137bd00` | Release handles on MTP head forward fault-injection paths | Open (low value; test fault injection only). |
| `00337561` | Reclaimable page-class available-memory accounting | Optional (Cooler uses static-bill ledger; relevant only to legacy MLX). |
| `2e22c489` | Quote needed/available bytes in `PrefillDoesNotFit` text | Optional (message wording). |
| `9c7fb2ae` | Bounded inference-thread join on SIGTERM | Optional (only if a streamed step never returns). |
| `a3804125` | Auto `--max-resident-mem` at 100% vs 80% working-set limit | Optional (our 80% cap bounds co-residence only; lone models bypass it). |

### Landed / closed in Sushi

All high-impact bugs identified through `e1d2013c` are resolved or not applicable:
- **Landed:** JSON schema `$ref`/typeless/`~0`/`~1` (`c7817d3b`, `d73273a5`); `min_p` sampling (`request_fields.minP`, `sampler`, `sampler_draw`); tool name escaping/missing `>` (`88c7773f`); `/v1/completions` token-id prompts + `echo` refusal (`5bbf5f5d`); grouped Qwen MTP verify GDN parity (`qwen4_forward.verifyRowsJoined`); Qwen decode-end SSM checkpoints (`handOverEndPoint`); thought-only loop closing (`closeThoughtOnLoopWith`); request reader 30 s deadlines, `Expect: 100-continue`, and saturating `Content-Length` (`http_conn.readRequestWithin`); SSD poison on corrupt restore (`prefix_cache_index.poisonUnreadable`); load-claim refcounting and latched MLX error clearing (`tryBeginLoadLocked`, `dropLatchedErrorUnless`); separate `frequency_penalty` vs `repeat_penalty`; Claude `<function_calls><invoke>` parsing (`BARE_INVOKE`), lone DSML closers (`07051636`), doubled GLM `<arg_key>`, and special-token opener repair (`125b7fa0`, `8af4da80`, `cdc7dc1b`); Responses plaintext `reasoning` replay (`bd3aa730`); `launch codex` base instructions (`fa616f49`); DeepSeek M1/M2 top-k threadgroup cap (`6b84c34a`); GIF/BMP image decoding (`2a5ee782`); API key redaction and default-device leak (`3f491972`, `e8eea45c`); purgeable-page accounting and cache reserve floor (`041190a0`, `76cb7812`); plus earlier pass items (GLM `ignore_merges`, predraft after budget/EOS, K/V 16-byte alignment, single-counted request outcomes, disk free-space probe, MTP sidecar admission).
- **Not affected / skipped:** `oneOf`/`anyOf` coercion (already handled), omp `reasoning_effort` (already sent), tokenizer `\s*[\r\n]+` (served archs use exact word rules), embedded 4-bit n-gram table (Sushi reads `ngram_table.bin` header), `/v1/completions` `echo` with prompt logprobs (skipped; GLM prefill computes last-row logits only), and upstream plugin-host / CUDA / GGUF / app / non-served model commits.
