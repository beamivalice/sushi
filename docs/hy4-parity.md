# Hy4-Flash against Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash: serving parity

Serving feature parity of Hy4-Flash (`hy_v4_flash`, shipped since Sushi 1.8.0, current `main`: `1.11.x`) against
Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash. Tiny checks run on the tiny fixtures (`test-fixtures/hy4-bf16-tiny`,
`hy4-bf16-tiny-stq`, `hy4-stq-tiny`, `hy4-stq-tiny-mixed`); live checks run on the shipped STQ `4bpw` and `2.25bpw`
packs. Architecture details: [hy4-flash-arch](hy4-flash-arch.md). DeepSeek matrix: [dsv41-parity](dsv41-parity.md).

<a id="matrix"></a>
## Matrix

| Feature | Qwen | DeepSeek | Hy4-Flash | Evidence or gap |
|---|---|---|---|---|
| Runs on Sushi Cooler | yes (MLX opt-out, cut in 2.0) | yes (MLX opt-out, cut in 2.0) | Cooler only | no MLX arm (`hy4_contract.mlx_arm = false`); MLX goes at 2.0 |
| BF16 release streamed | yes | yes | yes | fits 32 GB (internal teacher/capture path; 0.37 tok/s on 32 GB M1) |
| STQ pack (trellis trunk & experts) | yes | yes | yes (`hy4-flash:4bpw`, `hy4-flash:2.25bpw`) | trunk K4/K6, pair-major PAIR1 experts in rate groups, K6 GPU embedding gather (`src/hy4flash/arch.zig`) |
| Expert streaming from SSD | yes | yes | yes | rate groups stream in place (`fills_slabs_in_place = true`); no union workspace; `--ssd-prefetch` supported |
| KV cache widths | kv8 default, 4/6/8/off | none (own state) | kv8 default, 16/off | `4` and `6` are not offered and refused by name (`hy4_flags.kv_quant_choices`) |
| Hot (RAM) prefix cache | yes | yes | yes | whole-state live points on parked seats (`Model.seats`); next turn continues in place |
| SSD prefix tier | yes | yes | yes | `hy4-state-v2` small-state files + hard-linked 8,192-row segments; byte-exact restore |
| Restore point behind a reply | decode-end points | yes | yes | `hy4_prefix.publishLive` retains a post-reply live point (flushed by `flushLive`); unseated requests write via `writeEndPoint` |
| Image input | yes | yes | yes | release processor (≤1 ulp parity), 512-row chunked tower on static encode arena (`hy4_encode_plan`), chunked splice (`vision_on_streamed = true`) |
| Video / audio | Qwen video | refused | refused | no video processor, matching DeepSeek |
| Native speculative decode | MTP | DSpark | DFly2 (on by default) | engaged across all release-bench rungs (`v1.8.0`–`v1.10.0`) |
| Batched decode & grouped spec | yes (up to 64 NAX / 16 SIMD) | yes (resident or `streamedRowsCap > 1`) | yes (up to 16 concurrent slots; joined/grouped verify up to 64 NAX / 16 SIMD) | `hy4_config.max_concurrent_slots = 16`, `joinedRowsMax() = 64` NAX / `16` SIMD (resident or `streamedRowsCap > 1`); grouped DFly2 (`hy4_dfly.draftBatch`) runs up to `min(joined / 2, 16)` drafting slots (`total <= 64`) |
| Chat template, effort words | yes | yes | yes | byte-exact vs `apply_chat_template`; effort table (`off`/`minimal`/`low`/`medium`/`high`/`on`/`xhigh`/`max`) in `hy4_chat.zig` |
| Tool calls, forced `tool_choice` | yes | yes | yes | GLM `arg_key` family with `:opensource` tags + `<tool_calls:opensource>` wrapper; `none` and forced calls work |
| `sushi kld` | yes | yes | yes | f32-product BF16 capture (lossless teacher), compare as served (`STQ 4bpw` 8-cat KLD `0.019938`, `96.14%` top-1) |
| Warm & pipeline manifest | yes | yes | yes | writes `manifest.bin` + `archive.bin` + `<32-hex>.plan.bin`; 0 late PSO compiles, 0 `PlanEscape` |
| Static memory bill | yes | yes | yes | `hy4_ledger.zig` + `static_bill.zig` (`restCap = 0`, `visionEncodeArenaFloor`); `hy4_contract.specIsGreedy` runs on `HY4_STQ_TINY` |
| Engram | n/a (layer-1 PLE) | async SSD prefetch + row cache | async SSD prefetch + row cache | disk-backed BF16 tables via `src/engram.zig` (`Table`, `Prefetch`, headroom-gated `RowCache`); wired in `hy4_model.forwardSpliced` |
| Smoke & format matrices | yes | yes | yes | `tests/test_smoke_matrix.sh` and `tests/test_format_matrix.sh` support `--model hy4` (`tests/run.sh --tier live --model hy4`) |

## Remaining gaps

- **Image encode arena cost**: a 1536² encode still bills ~2× Qwen's (~2.88 GiB `visionEncodeArenaFloor`) because
  `hy4_vision.zig` keeps per-block linear buffers and tanh-GELU temporaries live to the end of each block rather than
  sharing Qwen's tower core.
- **KV4 / KV6**: intentionally omitted (only `kv8` default and `16`/`off` are supported).

*(Resolved since early 1.8.0 bring-up: decode pool retention is eliminated by D97 static arenas + `restCap = 0`.)*

## Live verification

- **Matrix gates** (`1.8.0`, `7c8d11d1`, M5 Max, STQ 4bpw resident, kv8, DFly2, `--max-concurrent 2`):
  - `tests/test_tool_choice_forced.sh`, `tests/test_tools_concurrent.sh`, `tests/test_stop_latency.sh`, and
    tool-eval-bench 3.1.0 forced `tool_choice` (kv8 & kv16) pass.
  - `tests/test_smoke_matrix.sh` passes 81/81 across default, mtp, and nospec configs (per-request `kv_quant` refused
    by design on static-bill loads); `tests/test_format_matrix.sh` 27/29 (both misses are row 15 prose vs shell tool
    choice). Both packs hot-swap cleanly with and without unload on unseen images.
- **Release ladder** (`1.10.0`, `462ee6e1`, M5 Ultra 256 GB, STQ 4bpw, [v1.10.0 summary](bench/v1.10.0/summary.md)):
  code prefill 2,208–1,939 tok/s and decode 162.2–82.5 tok/s (4k–128k), prose prefill 1,917–1,895 tok/s and decode
  69.0–61.0 tok/s, with `0` late PSO compiles and `0` `PlanEscape`.
