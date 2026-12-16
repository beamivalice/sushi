# Hy4-Flash against Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash: serving parity

What a Hy4-Flash (`hy_v4_flash`) load serves of what Qwen and DeepSeek serve, initially shipped in sushi 1.8.0 and current on `main` (`1.9.0-dev1`). "Tiny" evidence runs
on the beamster fixtures (`test-fixtures/hy4-bf16-tiny`, `hy4-bf16-tiny-stq`, `hy4-stq-tiny`, `hy4-stq-tiny-mixed`);
live checks ran on the released STQ 4bpw and 2.25bpw packs at `7c8d11d1` ([below](#live-checks-a-real-pack)). The
forward and its parts are in [hy4-flash-arch](hy4-flash-arch.md); DeepSeek's own matrix is
[dsv41-parity](dsv41-parity.md).

## Matrix

| Feature | Qwen | DeepSeek | Hy4-Flash | Evidence or gap |
|---|---|---|---|---|
| Runs on Sushi Cooler | yes (MLX opt-out, cut in 2.0) | yes (MLX opt-out, cut in 2.0) | Cooler only | no MLX arm (`hy4_contract.mlx_arm = false`); MLX goes at 2.0 |
| BF16 release streamed | yes | yes | yes | 0.37 tok/s decode on the 32 GB M1; fits 32 GB |
| STQ pack (trellis trunk and experts) | yes | yes | yes: `hy4-flash:4bpw` and `hy4-flash:2.25bpw` | trunk K4/K6, PAIR1 experts in rate groups at mixed K, K6 embedding gather; pre-release synthetic release-geometry pack served at decode 4.2 tok/s (`--ssd-budget-gb 18`, M1; deprecated in favor of `--memory-budget-gb`), and both real STQ packs are now shipped (`src/hy4flash/arch.zig`) |
| Expert streaming from SSD | yes | yes | yes | rate groups stream; no union workspace (Hy4 routes within its cache) |
| KV cache widths | kv8 default, 4/6/8/off | none (own state) | kv8 default, off | 4 and 6 are not offered and a launch flag naming one is refused (`hy4_flags.kv_quant_choices`) |
| Hot (RAM) prefix cache | yes | yes | yes | whole-state restore points; a next turn continues the live state in place |
| SSD prefix tier | yes | yes | yes | points stored as whole records; restored equals cold, byte for byte |
| Restore point behind a reply, stored | decode-end points | yes | yes | `hy4_prefix.publishLive` calls `keepLivePoint()` behind the reply (flushed by `flushLive`), and unseated requests persist via `hy4_sched.publishLive` -> `writeEndPoint` |
| Image input | yes | yes | yes | the release's processor (parity to one ulp), the tower by query-row chunks with a billed encode, the splice across prefill chunks (`vision_on_streamed = true`), and real-pack unseen-image swap checks ([below](#live-checks-a-real-pack)) |
| Video / audio | Qwen video | refused | refused | no video processor, as DeepSeek |
| Native speculative decode | MTP | DSpark | DFly2, on by default | engaged on every 1.8.0 release-bench sample of both packs |
| Batched decode (several slots) | yes | resident, or streamed (`streamedRowsCap > 1`) | yes, up to 16 (resident, or streamed `streamedRowsCap > 1`) | joined rows, each the bytes it gets alone (`arch/sched.streamedRowsCap`, DeepSeek Grouped DSpark at `rows_company_min = 2`); grouped DFly2 (`hy4_dfly.draftBatch`) runs up to `min(joined / 2, Drafter.max_batch_slots)` drafting slots (`total <= 64`, up to 8 slots at `joined = 16`) |
| Chat template, effort words | yes | yes | yes | renders as transformers' `apply_chat_template` on the reference cases; effort words as the owner ruled |
| Tool calls, forced `tool_choice` | yes | yes | yes | GLM's `arg_key` family under the `:opensource` spelling; `none` ends the turn at the call opener, a forced call commits once the thought closes |
| `sushi kld` | yes | yes | yes | capture at f32 products (lossless teacher), compare as served; KLD 0 on readback, kv8 small on the tiny |
| Warm and pipeline manifest | yes | yes | yes | a load writes its manifest; the next load makes its kernels from it |
| Memory bill | yes | yes | yes | forward, state a token and the load billed as held; `hy4_contract.specIsGreedy` skips `HY4_BF16_TINY` while running on `HY4_STQ_TINY` (and MLX-arm cells skip via `mlx_arm = false`) |
| Engram | n/a | read-ahead on a thread | read-ahead on a thread | disk-backed BF16 tables use `Table`, `Prefetch` and an [optional row cache](usage.md#engram-settings); `hy4_model.forwardSpliced` wires async `startEngramPrefetch` |
| Smoke and format matrices | yes | yes | yes | `tests/test_smoke_matrix.sh` and `tests/test_format_matrix.sh` support `--model hy4` (`tests/run.sh --tier live --model hy4`); initial `7c8d11d1` pass log is below |

## Larger gaps

- **Image encode cost.** An encode at the 1536² cap bills about twice Qwen's (each bf16 projection's four buffers and
  the tanh GELU's seven temporaries live to the end of their block); sharing Qwen's tower core is row 2b.
- **Decode pool (resolved).** Earlier pre-D97 builds saw the pool hold 89.5 MB after a 4,097-token prefill (64.6 of 65.1 MB
  in-use peak on the tiny, freed buffers not reused by a step); D97 static arenas (`hy4_plan.zig`) and `arch/cooler.zig`
  (`restCap = 0`, zero free buffer held past a request) have since eliminated this gap.

## Live checks (a real pack)

The 1.8.0 release tree (`7c8d11d1`), STQ 4bpw resident, kv8, DFly2, `--max-concurrent 2`, on the M5 Max:
- `test_tool_choice_forced`, `test_tools_concurrent` and `test_stop_latency` pass; tool-eval-bench 3.1.0's forced
  `tool_choice` case passes at kv8 and kv16.
- `test_format_matrix` 27/29: both misses are row 15, where the model answers in prose instead of calling a shell
  tool (the row asserts a model's choice). `test_smoke_matrix` passes its default, mtp and nospec configs (81/81);
  its per-request `kv_quant` configs are refused by name on a static-bill load, by design.
- Both packs swap with and without an unload, and read images unseen before each swap (M5 Ultra).
