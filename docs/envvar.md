# Environment variables

A temporary A/B knob is fine while a kernel, optimization or fix is being developed, tuned or bisected; once the answer is known, the knob goes together with its losing arm. What stays is a diagnostic (including a knob a correctness test, an equivalence, parity or byte test, needs) or a lever still in active development, read once through `diagEnvOn` (absent, empty or `0` = off). A setting a user picks for a tradeoff or to fit their machine (GDN state width for long-context precision, MTP depth bounds per chip) is a launch flag, never an env twin ([CLAUDE.md](../CLAUDE.md)). The map is the code's: every `getenv`, `diagEnvOn`, `diagEnvOnCached`, `diagEnvValueOn` and `readEnv*` read in `src/` (the three served architectures and their shared code). `HOME`, `TMPDIR`, the variable `--api-key-env` names, the `QWEN4_PROFILE_` prefix scan of the round-cost store and the agent-launch scripts `sushi launch` writes are not levers and are left out. Tooling that only `scripts/` and `tests/` read is in the last table.

**Reading the columns.** *where* is file:line of the read site (served path first; a group lists files). *read* is `once` (cached on first use on the served path), `boot` or `load` (once at startup or model load), `per request`, `per call` / `per forward` / `per round` (an uncached `getenv` on a repeated path), or `test` (never on the served path). Every diagnostic read treats empty and a leading `0` as off. *documented* is a hit in `docs/`, `README.md`, `tests/CLAUDE.md` or `--help`.

**Summary.** 161 vars. By kind: tradeoff levers 14, diagnostics 61, microbenches 19, test-only seams 55, paths and config 10, flag twins that are not equivalents 2.

## Tradeoff levers (14)

Two arms that trade speed, memory or exactness, or a policy a user may want to move.

| var | where | default → effect | read | documented |
|---|---|---|---|---|
| `MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER` | read by MLX (`device.cpp`), not sushi; mirrored by `server.resolveMlxCadence` | MLX's arch default (50 / 50 on Max and Ultra, 40 / 40 on base and Pro). A larger MB per buffer keeps more prefill inputs alive and the bill adds (MB - 50) MiB x 9/8 for it; ops per buffer is not billed (measured no effect) | once, at the first Metal device | yes: engine-memory-admission |
| `MLX_ENABLE_TF32` | `qwen4_qsa_select.zig:174, glm5_kld_capture.zig:196` | default on: the QSA score GEMM may use TF32 on NAX; `0` keeps f32. GLM teacher capture requires `0` | once | yes: glm5-kernels, glm5-kld, quality-kld, ... |
| `QWEN4_PLE_PREFETCH_PREFILL` | `qwen4_exp.zig:951` | wide n-gram gather arm: unset = kv gate (pool from 256k keys; below it the serial walk only while the warmed table is resident), `0` serial, `1` pool; both arms measured, the best flips with table residency | once | yes: qwen4-arch, qwen4-perf |
| `SUSHI_DECODE_ASYNC_LADDER` | `trunk.zig:1316` | unset: batched Qwen4 decode ladders every 4th layer, other paths serial; `0\|off` off, `auto` every 8th, `<n>` every n-th | boot | yes: engine-kernels, qwen4-perf |
| `SUSHI_DFLASH_QUANT_BITS` | `dflash.zig:461` | affine width of the DFlash sidecar requant (default 8; `0\|off` or an unsupported width keeps dense bf16) | load | no |
| `SUSHI_DSV41_DSPARK_EXACT` | `dsv41_serving.zig` (`initDsv41`) | default on: a DSpark round's trunk linears give a row the same bytes at every verify width (the NAX arm at one row too, the lm_head on the SIMD rows arm), so greedy text is the same at every round-width mix; `0` takes the faster arms (SIMD one-row step, NAX head), whose text may differ with the mix | load | yes: dsv41-arch |
| `SUSHI_LMHEAD_FULL` | `trunk.zig:5467` | `1` reads the full lm_head instead of the greedy top-32 shortlist (MiMo; the shortlist is not certified exact) | once | yes: engine-mtp |
| `SUSHI_LOOP_TRIM` | `slot_outcome.zig:68` | default on: trims displayed loop-stop replies; `0` keeps the whole degenerate tail for strict bytes | once | yes: server-http-apis |
| `SUSHI_MTP_ADAPTIVE_SERIAL` | `mtp_policy.zig:811` | default on; `0` disables the adaptive speculate-vs-serial vote at long KV | once | yes: mimo2-perf |
| `SUSHI_MTP_DRAFT_HEAD_BITS` | `mtp.zig:374, mimo_mtp.zig:33` | coarse rerank readout width (default 3, MiMo 2; `0\|off` disables); verification is untouched | load | yes: mimo2-mtp |
| `SUSHI_NGRAM_WARM` | `qwen4_exp.zig:148` | default on: pread the Flash-Next n-gram table at load; `0` skips it | once | yes: qwen4-arch, qwen4-perf |
| `SUSHI_QSA_SCORE_SHEET_MB` | `qwen4_qsa_attn.zig:1214` | QSA block-score sheet budget in MB (default 256); the memory bill reads it too, and a moved value is logged | once | no |
| `SUSHI_ROUND_COST_PERSIST` | `round_cost.zig:759` | `1` persists the measured MTP round-cost table across boots (default off) | once | yes: engine-mtp, mimo2-perf, qwen4-perf, ... |

## Diagnostics (69)

Log, trace or dump output, off by default, and the knobs a correctness test needs (the test is named in the row).

| var | where | default → effect | read | documented |
|---|---|---|---|---|
| `SUSHI_ENCODER_HY4_LAYERS` | `encoder/cli.zig` (`convertHy4`) | `<L,L,...>` writes only those layers' expert and trunk shards of a Hy4-Flash convert, each timed (a one-layer encode timing), no config or index | once | yes: encoder |
| `QWEN4_DEBUG_SCORES` | `qwen4_qsa.zig:1334, 1383` | prints QSA pooled shapes and score rows | once | no |
| `QWEN4_DUMP_QSA_BLOCKS` | `qwen4_qsa.zig:627` | `<path>` dumps the selected QSA block indices | once | no |
| `QWEN4_FIXTURE_ROWS` | `qwen4_fixture_test.zig` | prints per-row cos/margin in the Qwen4 fixture test | test | no |
| `SUSHI_METALLIB` | `metallib_path.zig` (`forThisProcess`) | unset: `sushi.metallib` beside the binary (`lib/`, `../lib/`, flat); a path loads that file instead. The build's test steps set it to `zig-out/lib/sushi.metallib` | per load | yes: engine-own-forward |
| `SUSHI_TEST_NO_GPU` | `mlx.zig` (`testNoGpuEnv`) | a test build sees no Metal backend, so `requireGpu` tests skip | test | yes: testsuite |
| `SUSHI_TEST_LOG` | `scripts/test_runner.zig` (`main`) | `<abs path>` (`-Dtest-log` sets it): every test appends `<UTC>\t<step>\t<PASS\|SKIP\|FAIL>\t<ms>\t<name>`, its at-rest check included, and each process a `DONE` line with its totals; prints nothing; a relative path panics | test | yes: testsuite |
| `SUSHI_TEST_STEP` | `scripts/test_runner.zig` (`main`) | the run step's name, which the log lines and a refusal carry (the build passes it on every test run step as `--env=`; the runner refuses a different value set at the invocation); `SUSHI_TEST_LOG` without it panics | test | yes: testsuite |
| `SUSHI_TEST_SELECT` | `scripts/test_runner.zig` (`main`, `isSelected`) | one test-name prefix a line, and `!<prefix>` lines that drop what they match: the process runs only the tests it selects; one that selects none fails, naming `SUSHI_TEST_STEP`; unset, every test runs | test | yes: testsuite |
| `SUSHI_TEST_FIXTURE_CUT` | `scripts/test_runner.zig` (`refuseUndeclaredCut`) | set by the build on a run step that can load the Qwen cut: `1` under `-Dfixture-cut=true`, `0` without, and a `0` step that sees `QWEN4_TEST_MODEL` fails before its first test, naming the flag | test | yes: testsuite |
| `QWEN4_GDN_CHECK` | `qwen4_gdn.zig:2703, 2849` | runs the composed GDN prework beside the fused kernel and compares | once | no |
| `QWEN4_NO_POOLED` | `qwen4_qsa.zig:1242` | forces `QsaPooledRequired` to exercise the pooled-key fallback | once | no |
| `QWEN4_OPCOUNT` | `qwen4_forward.zig:2940` | FFI op counts per block of the Qwen4 forward | once | no |
| `QWEN4_PROFILE_FWD` | `qwen4_profile_env.zig` (arms the persist guard); `qwen4_forward.zig:1454, 2936; qwen4_exp.zig:783; qwen4_hc.zig:1350; qwen4_fixture_test.zig:1600, 3481` | `1` times S 2..16 forwards per block with a sync each, `all` every S; also logs PLE reads and keeps verify off the grouped-rows path | once | no |
| `QWEN4_PROFILE_QSA` | `qwen4_qsa.zig:1359, qwen4_forward.zig:2521` | logs synced QSA indexer/gather laps | once | no |
| `QWEN4_STANDIN` | `qwen4_forward.zig:2898` | comma list (`gdn,attn,mlp,hc,moe_*,...`) replaces blocks with free stand-ins for ablation under the decode meter | once | yes: engine-kernels, qwen4-perf |
| `QWEN4_STREAM_F32` | `qwen4_forward.zig:1518, 1780, 1968` | runs the Qwen4 residual streams in f32 (math oracle) | once | yes: qwen4-arch |
| `SUSHI_TRANSIENT_PEAK` | `transient_peak.zig` (`arch/forward.zig`, `dsv41_model.zig`, `dsv41_vision.zig`) | `1` logs `[transient-peak]` per forward phase of any arch: the high-water of what MLX and the engine allocated past what was in use when the phase began, what the engine's pool grew to hold (`held_gb`, free buffers included), both pools' free bytes, and the bill the phase was admitted under where known; was `SUSHI_DSV41_TRANSIENT_PEAK`, DeepSeek only | load | yes: engine-mlx-gotchas |
| `SUSHI_DSV41_PREFILL_PROFILE` | `dsv41_serving.zig:41` | logs a synced per-stage `[dsv41-prof]` line per wide DeepSeek chunk | load | yes: dsv41-arch |
| `SUSHI_DECODE_FWD_GRAPH` | `model_load.zig:1872` | `<path>` writes one decode forward's primitive list at the forward meter; inert without `SUSHI_DECODE_FWD_UBENCH` | load | yes: mimo2-arch |
| `SUSHI_DECODE_PROFILE` | `forward_diag.zig:119, 127` | arms the decode sub-block profiler; `=<rows>` also times verify widths | once | no |
| `SUSHI_DSV41_ENGRAM_REUSE` | `dsv41_engram.zig` (test) | `<u32 tokens file>`: the Engram row cache's hit rate by capacity over a token stream | test | yes: dsv41-arch |
| `MLX_ENABLE_TF32`, `MLX_METAL_GPU_ARCH` | `tensor/matmul.zig`, `exl3/device.zig` | MLX's own variables, read as MLX reads them so the engine's matmul takes the kernel MLX takes: f32 on the NAX tiles (default on), and a GPU architecture name in place of the device's, which the [device profile](engine-kernels.md#the-device-profile) takes for every gate | once | yes: engine-own-forward, engine-kernels |
| `SUSHI_DSV41_NO_DECODE_ENGRAM_AHEAD` | `dsv41_serving.zig` | TEMPORARY A/B: decode-width passes read their Engram rows at the layer; deleted after the live measurement | load | no |
| `SUSHI_ENGINE_KERNEL_PROF` | `tensor/core.zig` (`kernelProfOn`) | `1` hands every engine op over as its own command buffer, no wait between, so the GPU times are per kernel and site; logs `[engine-prof] <name>: <n> dispatches, <ms> ms total, <us> us each, reads <r> B, writes <w> B a forward; at <addresses>` at debug level (addresses for `atos -i`), top 40 rows by GPU time (`all`: every row), in `[engine] since load:` and the decode meter (the forward runs slower: one command buffer per op) | once | yes: engine-own-forward |
| `SUSHI_ENGINE_KERNEL_DOUBLE` | `tensor/core.zig` (`doubleSwitch`, `kernelDoubled`) | `<text>` encodes every engine dispatch whose pipeline name holds the text twice, behind a barrier; the forward meter's difference against a load without it is the kernel's cost inside the forward. `0`, `off` or empty is off; a bare number or other characters fail the engine's start | boot | yes: engine-own-forward |
| `SUSHI_ENGINE_POOL_PEAK_TRACE` | `tensor/core.zig` (`peakTraceOn`) | `1` keeps every engine pool ask in use with its caller's return addresses and, at each new high-water since the process peak's reset, the set in use; logs `[engine-peak] <KB> in <n> tensors from:` and the symbolized stack, by call site, largest first, after `[engine] since load:` (how a bill's terms are proven against the forward's own buffers; one stack walk per ask) | once | yes: engine-memory-admission |
| `SUSHI_ENGINE_REFUSAL_TRACE` | `tensor/route.zig` (`traceRefusal`), `mlx.zig` | `1` prints the stack of every op the engine fails or refuses (an MLX stream inside a forward of ours included), to find the call that reached it | once | yes: engine-own-forward |
| `SUSHI_DSV41_READ_DIAG` | `dsv41_serving.zig`, `dsv41_model.zig` | `1` counts the blocking host reads of decode-width DeepSeek forwards by site (route-spec settle, settle before a successor, waiting-schedule picks, Engram rows, DSpark state, logits) and logs `[dsv41] reads/forward <site>` per 64 forwards at debug level | load | yes: engine-expert-streaming |
| `SUSHI_DSV41_COMPOSED` | `dsv41_serving.zig`, `dsv41_model.zig` | `1` runs deepseek_v41 on the op chains instead of the fused kernels (the KLD A/B's teacher arm; the load logs `[dsv41] fused kernels on\|off`) | load | yes: dsv41-arch |
| `SUSHI_DSV41_DSPARK_ROWS` | `dsv41_dspark.zig` | deepseek_v41 DSpark diagnostic: `sweep` cycles the verify width 1..8 per round, `<n>` forces it, `log` keeps the policy; each round logs `[drafter-round]` (ctx, rows, draft and verify ms, confidence logits) | request | yes: dsv41-arch |
| `SUSHI_HY4_DFLY2_ROWS` | `hy4_drafter.zig` (`diag_env`) | hy_v4_flash DFly2 diagnostic, as `SUSHI_DSV41_DSPARK_ROWS` reads: `sweep`, `<n>` or `log`; a forced width past a load's planned verify blocks is refused by name (`Hy4ReadoutPastBlock`) | request | no (this row) |
| `SUSHI_DSV41_VERIFY_PROFILE` | `dsv41_serving.zig`, `dsv41_model.zig` | `1` times every stage of decode-width chunks (a verify) as `[dsv41-prof]` lines, each stage evaluated before the next (the absolute ms inflate about 2x) | load | yes: dsv41-arch |
| `SUSHI_DSV41_CAPTURE_LEAN` | `kld_capture.zig` | `1` (only with `SUSHI_DSV41_HEAD_ROWS`) the layer-major capture writes only tokens, windows, fixture, layout and the head rows | once | yes: quality-kld |
| `SUSHI_DSV41_HEAD_ROWS` | `kld_capture.zig` | `1` the layer-major capture also writes `calib/head-in.bf16`, the head's input for every row | once | yes: quality-kld |
| `SUSHI_HY4_CAPTURE_LEAN` | `hy4_layer_major.zig` (`modeFromEnv`) | `1` (only with `SUSHI_HY4_HEAD_ROWS`) the Hy4-Flash layer-major capture writes only tokens, windows, fixture, layout and the head rows, and skips the rows, routes and sums and their GPU work; binds the run to it | once | yes: quality-kld |
| `SUSHI_HY4_HEAD_ROWS` | `hy4_layer_major.zig` (`modeFromEnv`) | `1` the Hy4-Flash layer-major capture also writes `calib/head-in.f32`, the head's input for every row, and binds the run to it (a resume without it is refused) | once | yes: quality-kld, hy4-flash-arch |
| `SUSHI_DFLASH_TRACE` | `generate.zig:4016` | `1` per-phase DFlash round wall-time trace | once | no |
| `SUSHI_DISPATCH_PROBE` | `trunk.zig:4334` | `<n>` injects n small dependent dispatches per MoE layer to price a dispatch | once | yes: mimo2-perf, tests/CLAUDE |
| `SUSHI_RESTORE_TAPE` | `restore_tape.zig` | `<abs file>` appends a JSONL row per lookup (what was restored, a SHA-256 per state family), per SSD flush (the tier's records) and per finished request (generated ids); the proof two builds restore the same bytes (`tests/diff_restore_tape.py`, `tests/replay_ssd_writes.py`) | once | yes: engine-prefix-cache, tests/CLAUDE |
| `SUSHI_DUMP_RESTORE` | `restore_dump.zig:31` | `<dir>` dumps prefix-restore tensors | once | no |
| `SUSHI_EXL3_STAGE_PROFILE` | `exl3/expert_exl3_kernels.zig:108` | syncs and times each stage of a routed MoE layer (pair GEMV, down, reduce, sort, token prepare, GEMMs), logged as `[exl3-stage]` | once | yes: engine-exl3-experts |
| `SUSHI_EXL3_SWIGLU_MAXABS` | `exl3/expert_exl3_kernels.zig:130` | dumps SwiGLU activation maxima (f16 overflow hunt) | once | yes: engine-exl3-experts |
| `SUSHI_EXL3_UNION_HIST` | `exl3/expert_exl3_kernels.zig:190` | logs per-layer expert-count histograms (`[exl3-counts]`) on prefill | once | yes: engine-exl3-experts, qwen4-perf |
| `SUSHI_EXPERT_DEFER_SYNC` | `qwen4_forward.zig:2007` | `1` forces synchronous expert verification for an exact schedule comparison | once | yes: engine-expert-streaming |
| `SUSHI_FORCE_GPU_FAMILY_FALLBACK` | `exl3/device.zig` | `1` withholds the matrix units from every kernel arm of ours to rehearse the M1-M4 path on an M5 ([device profile](engine-kernels.md#the-device-profile)); tests use `device.withProfile` instead | once | yes: glm5-arch, glm5-kernels, glm5-perf, ... |
| `SUSHI_KERNEL_BUILD_LOG` | `mlx_kernel_keys.zig` (the `mlx_fast_metal_kernel_*` wrappers of `mlx.zig`) | `1` logs every custom-kernel library key MLX has not compiled yet as `[kernel-build] #N name src=... template args -> outputs in: inputs`; each is a Metal compile on the inference thread | once | yes: engine-mlx-gotchas |
| `SUSHI_KERNEL_RAW_SOURCE` | `mlx.zig` (`mlx_fast_metal_kernel_new`) | `1` hands MLX every custom kernel's source and header as written instead of minified and shaken, so a Metal compile error names the source lines | once | yes: engine-mlx-gotchas |
| `SUSHI_MLX_CALLS_TRACE` | `mlx.zig` (`callNamesTraced`) | `1` tallies every call into mlx-c by entry point, each custom kernel launched on MLX's side as `kernel <name>`, and each attention call MLX runs as `sdpa <route> <mask> D<dim> q<rows> ...` (the route `attention.routeOf` gives it), and prints the tally as `[mlx-calls]` debug lines after each request's end | once | yes: engine-own-forward |
| `SUSHI_KVQ_PARITY_TRACE`, `SUSHI_MIMO_VISION_DIAG`, `SUSHI_EXL3_PARITY_TRACE` | `test_support.zig`, `mimo_forward.zig`, `mimo_vision.zig`, `mimo_fixture_test.zig`, `exl3/trunk_gemm.zig` | prints extra parity / vision diagnostics inside a test (the EXL3 one: the MiMo EXL3 tests' relative RMS, and the trunk GEMM's differing outputs per real-pack shape) | test | yes: CLAUDE |
| `SUSHI_DSV41_CENSUS_TRACE` | `dsv41/dsv41_generate_test.zig` | prints, inside the census test, each phase's calls into mlx-c by entry point (a Sushi Cooler load asks nothing; a row that is not zero names what does) | test | yes: engine-own-forward |
| `SUSHI_PLAN_AUDIT` | `hy4flash/hy4_plan_audit_test.zig` | `<abs file>`: the audit's table, one TSV row a dry recording of the release (phase, rows, keys, the arena packed with and without the level rule, and the host ring) | test | yes: bill_redesign |
| `SUSHI_LAYER_CAP` | `forward_diag.zig:63` | `<n>` runs only the first n layers so a ms-vs-layers slope is measurable (`tests/fwd_ubench.sh`) | once | yes: tests/CLAUDE |
| `SUSHI_LMHEAD_SHORTLIST_AUDIT` | `trunk.zig:1622` | `1` re-reads the full head on every shortlist row and counts disagreements | once | yes: engine-mtp, mimo2-perf |
| `SUSHI_MOE_DUMP` | `forward_diag.zig:168` | `<dir>` writes one forward's MoE tensors as raw f32 | once | no |
| `SUSHI_VQMM_PARITY_DEBUG`, `REPLAY_DUMP_SOFT` | `verify_qmm.zig`, `tool_traffic_replay_test.zig` | extra prints inside a test | test | no |
| `SUSHI_MTP_TRACE` | `mtp_policy.zig:488, round_cost.zig:785` | `1` per-round MTP phase trace; also disarms round-cost persistence | once | yes: mimo2-perf, qwen4-perf, tests/CLAUDE |
| `SUSHI_MTP_TRACE_SYNC` | `mtp_round.zig:1718` | drains the GPU before the verify build so the `sync` lap is separable; read only while tracing | once | no |
| `SUSHI_PROFILE_ATTN` | `qwen4_forward.zig:3024` | `1` logs synced indexer/projection/QSA/tail laps per Qwen4 forward | once | yes: qwen4-qsa-long-context |
| `SUSHI_PREFILL_CHUNK_PEAK` | `generate.zig` | at `--log-level debug`, resets the peak (MLX's and the engine's pool) after each `[prefill-trace] mem` line, so each line's `peak_bytes` (and `pool_in_use_peak_bytes`, the engine pool's in-use high-water a Cooler bill is held to, beside `pool_in_use_bytes` now) is its own chunk's | once | yes: dsv41-arch |
| `SUSHI_RAW_DUMP_FILE` | `anthropic.zig:1718`, `generation_stream.zig:1678` | `<abs path>` appends the full pre-parse buffer of every tools request (corpus harvest) | per tool request | yes: server-tool-calling |
| `SUSHI_EXL3_GEMM_WIN`, `SUSHI_EXL3_WIN_ALIGN` | `exl3/expert_exl3_kernels.zig` | prefill GEMM window rows (default 32) and `0` unaligns it; the window-geometry parity tests drive both | once | yes: engine-exl3-experts |
| `SUSHI_MTP_COST_TABLE` | `mtp_policy.zig:223` | `0` uses the prior only, no measured round costs; `tests/test_mtp_equivalence.sh` needs it for a seeded sampled byte comparison | once | yes: engine-mtp, tests/CLAUDE |
| `SUSHI_MTP_HEAD_PERSIST` | `generate.zig:413` | default on: Qwen4 MTP head history rides the prefix cache; `0` turns it off (kill switch; no script boots it) | once | no |
| `SUSHI_PREFILL_INTERLEAVE` | `scheduler.zig:3960` | default on: decode streams tick between another request's prefill units; `0` runs a prefill that started to its end before another, one tick of the streams after each (kill switch; no script boots it) | once | yes: server-lifecycle |
| `SUSHI_QSA_NAX` | `qwen4_qsa_gather.zig:356, 432` | `0` runs the stock QSA arm instead of the NAX path (dev A/B lever; `tests/qwen4/test_qsa_nax_prefill.py` runs the default NAX arm) | once | no |
| `SUSHI_VISION_CHUNKED` | `prefill_plan.zig:329` | `0` restores the whole-prompt vision prefill and its full-width bill; `tests/test_vision_chunked_prefill.sh` boots both arms | once | yes: tests/CLAUDE |

## Microbenches (21)

In-process meters. Load-time meters run on the served binary; the rest are tests that skip when unset.

| var | where | default → effect | read | documented |
|---|---|---|---|---|
| `SUSHI_DECODE_FWD_UBENCH` | `model_load.zig:1762` | `<n>` times n decode-width forwards at load (no sampling, no cache bookkeeping), then resets the KV | load | yes: engine-kernels, mimo2-arch, mimo2-perf, ... |
| `SUSHI_DECODE_FWD_UBENCH_S`, `SUSHI_DECODE_FWD_UBENCH_KV` | `model_load.zig` | `<rows>[,...]` verify widths to time; `<tokens>` prefill before timing | load | yes: perf-baselines |
| `SUSHI_DECODE_FWD_UBENCH_PROFILE` | `model_load.zig` | one extra profiled pass per width | load | no |
| `SUSHI_DECODE_TICK_UBENCH` | `generate.zig:70, exl3/expert_exl3_kernels.zig:1080` | `<n>` times n decode ticks end to end | once | no |
| `SUSHI_HY4_DFLY_PROBE`, `SUSHI_HY4_DFLY_PROBE_TEXT` | `hy4_load.zig` (`warmUbench`), `hy4_dfly.zig` (`probe`) | `<tokens>[,<every>]` on a Hy4-Flash load with `--mtp`: DFly2's teacher-forced acceptance at load, each prompt decoded greedily with a block drafted at every `every`-th position, logged as `[dfly-probe]`; `<file>` one chat-formatted prompt in place of the built-in code and prose pair | load | yes: hy4-flash-arch |
| `SUSHI_GLM_ROUND_UBENCH`, `SUSHI_GLM_ROUND_UBENCH_CTX`, `SUSHI_GLM_ROUND_UBENCH_TEXT` | `glm5_rows_tick.zig`, `model_load.zig` | `<n>` greedy DFlash2 rounds per arm at load; context list in tokens; `<file>` text prompt | load | yes: glm5-perf |
| `SUSHI_GLM_ROWS_UBENCH`, `SUSHI_GLM_ROWS_UBENCH_CTX`, `SUSHI_GLM_ROWS_UBENCH_TEXT` | `glm5_rows_tick.zig`, `model_load.zig` | `<n>` rounds per width B in 1..4 of plain decode at load, then one request's 1..8-row chain verify (ms, and bit-equality of every row against serial decode) and a routed layer's feed-forward at 1..8 rows; context list; `<file>` text prompt | load | yes: glm5-kernels, mlx-serve-sync, perf-baselines |
| `SUSHI_VISION_Q8_REPORT`, `SUSHI_QWEN_VISION_UBENCH` | `dsv41_vision.zig`, `dsv41_thought_point.zig`, `qwen_vision.zig` | requantized-tower report (cosine, time) on a real tower, Qwen vision encoder meter (`<reps>`) | test | yes: mimo2-perf, tests/CLAUDE |
| `SUSHI_PREFILL_UBENCH`, `SUSHI_PREFILL_UBENCH_ARMS`, `SUSHI_PREFILL_UBENCH_KV`, `SUSHI_PREFILL_UBENCH_LEVER`, `SUSHI_PREFILL_UBENCH_ROWS`, `SUSHI_PREFILL_UBENCH_TEXT` | `model_load.zig` | `<n>` **iterations** of cold one-chunk prefills per arm at load (NOT chunk tokens — pass chunk width via `_ROWS`, e.g. `SUSHI_PREFILL_UBENCH=3 SUSHI_PREFILL_UBENCH_ROWS=4096`), the untimed first one logged; arm list; `<n>` tokens before each timed chunk (Hy4 rolls back to a mark, another arch prefills them again); `decoded`: arm 0 keeps the trunk on the sorted GEMM instead of the NAX reference body; chunk rows (capped at the admitted chunk, default 2025); `<file>` real text | load | yes: engine-kernels, mimo2-perf, qwen4-perf |
| `SUSHI_QSA_PREFILL_UBENCH`, `SUSHI_QSA_WIDE_UBENCH` | `qwen4_qsa_gather.zig` | QSA prefill/wide meters | test | no |

## Test-only seams (60)

Inputs and hooks that real-pack tests and scripts use.

| var | where | default → effect | read | documented |
|---|---|---|---|---|
| `DFLASH_FIXTURES`, `DFLASH_ASSISTANT_DIR`, `DFLASH2_FIXTURES`, `DFLASH2_ASSISTANT_DIR` | `dflash.zig` | DFlash oracle fixtures and sidecar dirs (set by the `tests/dump_dflash*_fixtures.py` dumpers) | test | no |
| `MIMO_V2_MODEL`, `MIMO_V2_SOURCE`, `MIMO_V2_FIXTURE`, `MIMO_V2_MTP_FIXTURE`, `MIMO_VISION_ORACLE`, `MIMO_STREAM_FIXTURE`, `MIMO_SLICED_REAL_FIXTURE`, `MIMO_SLICED_OUTPUT`, `MIMO_DIFFERENTIAL_FIXTURE`, `MIMO_DIFFERENTIAL_LAYER`, `MIMO_DIFFERENTIAL_PACK`, `MIMO_PACK_REFERENCE` | `mimo_fixture_test.zig`, `mimo_config.zig`, `mimo_generate_test.zig`, `mimo_mtp.zig`, `mimo_vision.zig` | MiMo pack, source checkpoint and oracle-fixture inputs for real-pack tests | test | yes: tests/CLAUDE, mimo2-arch |
| `SUSHI_CONTRACT_FIXTURE` | `cooler_contract_test.zig` (`selection`) | unset: every contract fixture, and a cell skips before any load when one is unset; a comma-separated list of fixture envs (`QWEN4_STQ_TINY,DSV41_STQ_TINY`): only those, and a cell that ran on them passes | test | yes: testsuite |
| `MTP_TEST_MODEL`, `MTP_LMHEAD_TEST_FILE` | `verify_moe.zig`, `qwen4_fixture_test.zig`, `qwen4_forward.zig`, `qwen4_generate_test.zig` | MTP real-pack tests (pack, lm_head blob, context length) | test | yes: tests/CLAUDE |
| `QWEN4_FIXTURE`, `QWEN4_FIXTURE_BF16`, `QWEN4_FIXTURE_VISION`, `QWEN4_ROWS_OLD`, `QWEN4_TEST_HF_MODEL`, `QWEN4_TEST_PREFIX_TOKENS`, `QWEN4_VERIFY_BENCH`, `QWEN4_YARN_FIXTURES`, `QWEN4_BF16_STREAM_MODEL` | `qwen4_fixture_test.zig`, `mrope.zig`, `expert_io.zig` | oracle fixtures, HF source dir and probe switches for the Qwen4 oracle tests | test | yes: tests/CLAUDE |
| `QWEN4_TEST_MODEL` | `qwen4_fixture_test.zig:474, 618, 641, +24`, `qwen4_generate_test.zig:387, 531, 640` | `<pack dir>` for the real-pack Qwen4 tests; they skip without it; `zig build test` takes `-Dfixture-cut=true` beside it (`SUSHI_TEST_FIXTURE_CUT`) | test | yes: mlx-serve-sync, server-lifecycle, tests/CLAUDE |
| `QWEN_VISION_TEST_MODEL`, `QWEN_VISION_FIXTURE`, `QWEN_PREPROCESS_FIXTURE`, `QV_GH`, `QV_GW`, `QWEN_MID_SYSTEM_MODEL_DIR` | `qwen_vision.zig`, `chat.zig` | Qwen vision/preprocess oracle inputs and a chat-template pack | test | yes: server-tool-calling, tests/CLAUDE |
| `SUSHI_DSV41_REAL_PACK`, `SUSHI_DSV41_PROBE_AT`, `SUSHI_DSV41_PROBE_WIDTH`, `SUSHI_DSV41_PROBE_TEXT`, `SUSHI_DSV41_PROBE_VERBOSE` | `dsv41_generate_test.zig` | the real-pack width probe (skips without `SUSHI_DSV41_REAL_PACK=<pack dir>`): at each context in `PROBE_AT` (comma list, default 17) of `PROBE_TEXT` (a text file with more tokens than the largest context + width + 1) a `PROBE_WIDTH`-row verify (default 4) must give every row the bits of its own one-row round, layer by layer; `PROBE_VERBOSE` prints each differing tensor | test | yes: dsv41-arch, testsuite |
| `SUSHI_TEMPLATE_DIFF`, `SUSHI_TEMPLATE_DIFF_START` | `template.zig` | `<abs path>` of JSONL cases: the `template differential` test writes one result line per case to `<path>.out`, from case `START` on, for `tests/template_differential.py`; unset, it does nothing | test | yes: server-tool-calling, tests/CLAUDE |
| `SUSHI_TEMPLATE_ORACLE_DUMP` | `template_oracle_test.zig` | `<abs path>`: the corpus test writes every engine call it captured there for `tests/dump_template_oracle.py render`, and compares nothing | test | yes: server-tool-calling |
| `SUSHI_FORCE_BATCHED` | `scheduler.zig:1209` | `1` routes single-slot ticks through the batched kernel (`tests/test_batched_equivalence.sh`) | boot | yes: tests/CLAUDE |
| `SUSHI_MEMORY_AUDIT_MODEL`, `SUSHI_TOKENIZER_PARITY_FIXTURE` | `bills.zig`, `model_load.zig`, `tokenizer.zig` | memory-bill audit pack and tokenizer parity fixture | test | no |
| `SUSHI_MLX_FAULT_CHUNK`, `SUSHI_MLX_FAULT_STEP` | `mlx.zig` | `<n>` latches a synthetic Metal OOM at the n-th prefill-chunk check / decode step (`tests/test_mlx_error_recovery.sh`) | once | yes: tests/CLAUDE |
| `SUSHI_TEST_CRASH_AFTER_LANDINGS` | `kv_disk_writer.zig` (`noteLanding`) | `<k>` kills the process (SIGKILL) once the SSD writer has landed k of a tier's files (a rename, or an op's publish on the content-addressed layer; never the pace probe), so a crash test cuts the writer between two landings (`tests/replay_ssd_writes.py` flow `crash`) | once | yes: engine-prefix-cache, tests/CLAUDE |
| `SUSHI_TEST_LOAD_DELAY_MS` | `model_load.zig` (`startupLoadDelayMs`) | `<ms>` holds the `--model` startup load after its refusals, before the weights, so a test can observe the server listening during the load (`tests/test_early_listener.sh`) | load | yes: server-lifecycle, tests/CLAUDE |
| `SUSHI_TEST_ENV_DUMP` | `test_env.zig` | `<abs path>`: the `test env` test writes the process's `SUSHI_*` variables there as `NAME=VALUE` lines, which `tests/test_build_cache_env.sh` reads to prove an env set at the invocation reaches the test; unset, it skips | test | yes: testsuite |
| `SUSHI_MODELS_DIR` | `test_models.zig:7` | root for real-pack tests (`${SUSHI_MODELS_DIR:-~/.sushi/models}`); the engine itself does not read it | test | yes: tests/CLAUDE |
| `SUSHI_NO_SUCH_DIAG_SWITCH_PROBE` | `trunk.zig` | unit probe that `diagEnvOnCached` honors `0`/empty/set | test | no |
| `SUSHIBAR_TEST_POLLS`, `SUSHIBAR_TEST_ACTIONS` | `sushibar_main.zig` (`readTestSeams`) | `sushibar` (not the engine): `N` prints each poll's title, status, Port data, version, note, header (stat labels and spoken text too) and button lines to stderr and quits after N polls; `start@2,stop@10,load@4,unload@8,check@3,update@4,menu@2,port18802@2,remove18802@3,type8080@3,lan@2,confirm@1` runs that action at that poll (`models<port>` asks that sushi listener for its models, as opening the Port submenu asks every one) (`remove<port>` forgets that added port, as its x button does; `type<N>` types N into the Port field and applies it; `lan` flips the Listen on LAN switch, as its menu item does; `confirm` answers every stop confirmation Yes; without it a test never stops a sushi it did not start) (`tests/test_sushibar.sh`) | once | yes: tests/CLAUDE |
| `SUSHIBAR_TEST_TICK_MS` | `sushibar_main.zig` (`readTestSeams`, `ticked`) | `sushibar` (not the engine), with `SUSHIBAR_TEST_POLLS` set: `<ms>` (10..1000) is the menu tick, and the poll thread's waits shrink by the same ratio, so a test that only reads what is already up runs its polls at that pace (`tests/test_sushibar.sh`, `TICK=`) | once | no |
| `SUSHIBAR_TEST_MULTIMONITOR` | `sushibar_main.zig` (`readTestSeams`) | `sushibar` (not the engine): `1` forces the main-monitor-only `NSPanel` path (`main_bar.zig`) on a single-display Mac for testing | once | yes: server-lifecycle |
| `SUSHIBAR_RENDER_HEADER` | `sushibar_main.zig` (`main`) | `sushibar` (not the engine): `<dir>` draws the menu's header card for fixed sample states (stopped, port taken, no sushi, starting, connecting, loading, not answering, no model, key needed, running, updates), the Port field (empty, invalid), the Log/Update/Quit button row (normal, hover, pressed, update waiting, Homebrew, checking, up to date, failed, Quit & Stop), the Port rows, the menu bar item (live, last, badge, offline) and the log window (sample text, no file, a real file read and then grown while scrolled up), light and dark, at 2x into PNGs in `<dir>` and exits, without a screen or a menu bar item | once | yes: server-lifecycle |
| `SUSHI_HF_ENDPOINT` | `hf_pull.zig` (`endpoint`), read by `pack_update.zig` too | replaces `https://huggingface.co` for `sushi pull`, `sushi list` sizes, the web page's Available list (its catalog and downloads) and the pack-revision lookups, so a stub repo is served offline (`tests/test_pull_integrity.sh`, `tests/test_pack_update.sh`, `tests/test_downloads.sh`) | per call | yes: usage, server-lifecycle, tests/CLAUDE |
| `SUSHI_UPDATE_API` | `update.zig:28` | replaces `https://api.github.com` for the update check (`tests/test_self_update.sh`) | per update check | yes: server-lifecycle, tests/CLAUDE |

## Paths and config (10)

A path, a credential or an output location.

| var | where | default → effect | read | documented |
|---|---|---|---|---|
| `HF_TOKEN`, `HF_TOKEN_PATH`, `HF_HOME` | `cli.zig` `HfEnv` | Bearer token for `sushi pull` and `sushi list`: `HF_TOKEN`, else the file `HF_TOKEN_PATH`, else `$HF_HOME/token`, else `~/.cache/huggingface/token` (the standard Hugging Face names); curl reads it from a 0600 temp header file, never argv | per call | yes: usage |
| `HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME` | `model_discovery.zig` (`hfHubCacheRoot`) | Hugging Face Hub cache scanned read-only when `--hf-cache` or `server.hf_cache` opts in: `HF_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub` (off by default) | boot / per call | yes: usage, server-lifecycle, server-webui, --help |
| `SUSHI_HIDDEN_OUT`, `SUSHI_HIDDEN_SPOOL_BYTES`, `SUSHI_HIDDEN_SPOOL_FIRST` | `hidden_capture.zig` | `<abs dir>` enables hidden-state block-boundary capture; spool budget and first window index of its spool mode | boot | yes: engine-expert-streaming, glm5-arch, quality-kld |
| `SUSHI_IMATRIX_OUT` | `imatrix.zig:34` | `<abs>.safetensors` enables expert-imatrix capture (also the file a DeepSeek-V4.1 layer-major capture writes it to) | boot | yes: engine-expert-streaming, quality-kld |
| `SUSHI_NGRAM_BF16_DIR` | `model.zig:1086` | serves a Flash-Next pack with the original bf16 n-gram table (KLD isolation) | load | yes: engine-expert-streaming, quality-kld, qwen4-arch |

## Flag twins that are not equivalents (2)

Kept because the launch flag cannot express what the env does.

| var | where | default → effect | read | documented |
|---|---|---|---|---|
| `SUSHI_MTP_ADAPTIVE` | `mtp_policy.zig:467` | `0` selects the windowed depth controller, a different algorithm that can also disable MTP; `--mtp-min-depth n --mtp-max-depth n` pins a depth but cannot express it | once | yes: engine-mtp, tests/CLAUDE, --help |
| `SUSHI_PREFIX_CACHE_DIR` | `disk_placement.zig:484` | absolute directory for the SSD prefix cache (default under `~/.sushi`); `--prefix-cache-disk` sets a size, not a directory | boot | yes: engine-prefix-cache, tests/CLAUDE, --help |

## Reads to fix

- *Stale scripts*: benches that export `SUSHI_ROUND_COST_PERSIST=0` set the default (persistence is opt-in); `SUSHI_QSA_NAX_PRECISION` is script-side only.

## Removed 2026-11-28

- `SUSHI_PREFIX_FS`: the SSD prefix tier now runs solely on the content-addressed VFS layer (`<root>/v/`); the legacy plain-file (`real`) backend and its `mlx_{load,save}_safetensors` path were removed in favor of native Zig `safetensors.zig`.

## Removed 2026-11-19

- `SUSHI_TEST_TIMES`: the runner's `<ms>\t<test name>` per test, replaced by `-Dtest-log` (`SUSHI_TEST_LOG`,
  `SUSHI_TEST_STEP`), whose lines also carry the time, the step and the status.

## Removed 2026-11-18

- `SINGLE_MTP_TEST_CONTEXT`: the context length of the real-pack `single-stream verify optimizations` test, cut with it
  (a verify path held to the forward it replaced).

## Removed 2026-11-16

- `SUSHI_QWEN4_COOLER`: the dev lever that put a served Qwen STQ load on Sushi Cooler. Qwen runs there by default;
  `--qwen-mlx-engine` and the `qwen_cooler` setting opt out.

## Removed 2026-11-13

- *Read by the engine, set by nothing*: `MLX_SDPA_BLOCKS` (the two-pass attention's block count; a value changed the kernel's split and its bytes with no log line). MLX's own route still reads it inside MLX; the engine of our own does not.

## Removed 2026-11-11

- *Measured, then adopted*: `SUSHI_DSV41_ENGINE` (DeepSeek STQ decode on the engine of our own; now the path on a GPU with matrix units, decided at the load: [engine-own-forward](engine-own-forward.md#where-it-serves)).

## Removed 2026-10-11

Cut from the code with the arm only they reached; the defaults are unchanged.

- *Speculation* (MTP planner, drafting, DFlash): `SUSHI_MTP_BATCH_CORR`, `_EARLY_DISPATCH`, `_PREDRAFT`, `_EV_SEED`, `_EXT_DRY`, `_LIVECOST`, `_REGIME`, `_BATCHED`, `_GROUP_PLANNER`, `_DRAFT_RERANK`, `_KV_ONLY`, `_QWEN4_PROFILE`, `_ADAPTIVE_CONFIRM`, `_ADAPTIVE_MARGIN`, `_ADAPTIVE_MIN_KV`, `_DRAFT_GREEDY`, `_DRAFT_TEMP`, `_EV_COSTS`; `SPEC_GATE_WARMUP`, `SPEC_YIELD_WARMUP`, `DFLASH_GATE_WARMUP`, `SUSHI_DFLASH_SELECTOR`, `SUSHI_DFLASH_MARKOV` (a sidecar's Markov chain always runs).
- *Attention, QSA and KV*: `SUSHI_QSA_FUSED`, `_GATHER`, `_DECODE_GATHER`, `_BATCHED_GATHER`, `_VERIFY_GATHER`, `_SELECT_KERNEL`, `_SELECT_SPLIT`, `_SCORE_FUSED`, `_ATTN_KERNEL`, `_HISTORY_SHARE`, `_ATTN_BK`, `_ATTN_NSPLIT`, `_ATTN_MIN_S`, `_GATHER_BK`, `_GATHER_MIN_KV`, `_VERIFY_GATHER_MIN_KV`, `_SELECT_TG`; `SUSHI_KV_GROW`, `SUSHI_KV_RESERVE`, `SUSHI_ATTN_PD_NAX`, `SUSHI_NAX_SDPA`, `SUSHI_QK_NORM_ROPE_FUSED`, `SUSHI_SDPA_SPLIT`, `SUSHI_SLIDING_BLOCK_TRIM`, `SUSHI_FUSED_256_BUDGET`, `SUSHI_FUSED_256_CAUSAL`.
- *Qwen4 GDN, hyper-connections and PLE*: `SUSHI_GDN_DECODE_FUSED`, `_PREFILL_FUSED`, `_PREWORK`, `_BLOCKED`, `_BLOCK_T`; `SUSHI_HC_FUSED`, `SUSHI_HC_PREFILL`; `QWEN4_NO_HCFUSE`, `QWEN4_PLE_PREFETCH`, `QWEN4_PLE_PREFETCH_PREFILL_MIN_KV`.
- *MoE, verify-qmm and expert kernels*: `SUSHI_EXPERT_BF16_KERNELS`, `SUSHI_MOE_DOWN_REDUCE_FUSED`, `_GATEUP_FUSED`, `_ROUTER_FUSED`, `_ROWS_FUSED`, `_GATHER_DECODE`; `SUSHI_SWIGLU_FUSED`, `SUSHI_PREFILL_DQ_GEMM`; `SUSHI_VERIFY_QMM`, `_MIXED_PLAIN`, `_NAX_MIXED`, `_NAX_MIN_M`; `SUSHI_VQMM_BN`, `SUSHI_VQMM_KPARTS`.
- *Prefix cache, prefill and load policy*: `SUSHI_PREFIX_SSD_FIRST`, `SUSHI_RESTORE_MOVE`, `SUSHI_SSD_CHUNK_SHARE`, `SUSHI_PREFILL_CHUNK_CTX_BAR`, `_PER_REQUEST`, `_ADAPTIVE`, `SUSHI_F16_NARROW_1D`, `SUSHI_MLX_ERROR_LATCH`, `SUSHI_SUPPRESS_RESERVED`.
- *Fixed policy, no knob*: `SUSHI_CACHE_LIMIT`, `SUSHI_WIRED`, `SUSHI_WIRED_SLACK_MB` (the policy is always the one the code names).
- *A launch flag is the control*: `SUSHI_DFLASH` (`--no-drafter`), `SUSHI_MTP_TOKENV3` and `SUSHI_MTP_TYPICAL` (`--mtp-tokenv3`, `--mtp-typical`, since removed too), `SUSHI_PREFILL_CHUNK` (`--prefill-chunk`, itself since removed for `--prefill-chunk-max`/`-min`; the env also bypassed the safety cap), `SUSHI_PREFILL_DECODE_SHARE`, `SUSHI_PREFILL_TRACE`, `SUSHI_NO_UPDATE_CHECK`, `SUSHI_DECODE_ATTN_QUANT` (the env outranked the flag).
- *Duplicates of another env*: `SUSHI_KVQ_FORCE_SPLITK`, `SUSHI_MOE_GATHER_QMV_OFF`, `SUSHI_VERIFY_QMM_NAX`.
- *Rejected or never-adopted experiments*: `SUSHI_DFLASH_CHOOSER`, `_DRAFT_HEAD_BITS`, `_SAMPLED_DRAFTS`, `SUSHI_MTP_ADAPTIVE_REENTRY_TOKENS`, `SUSHI_MTP_BATCHED_QWEN4`, `SUSHI_FUSED_QKV`, `SUSHI_LMHEAD_PRUNE`, `_PRUNE_TRACE`, `SUSHI_LMHEAD_UBENCH` (its meter), `SUSHI_MOE_BATCHED_DECODE`, `SUSHI_MOE_VERIFY_PAIRED_GU`, `SUSHI_VERIFY_QMM_CROSSROW`, `SUSHI_ADD_RMSNORM_FUSED` (the gated entry only; the kernel stays, MiMo wires it), `SUSHI_COMPILE_FORWARD`.
- *Decode-attn-quant*: `SUSHI_DECODE_ATTN_QUANT_NVFP4_FROM` with the nvfp4 tail, then the whole int8 requantization of dense attention at decode (it engaged only on the BF16 source checkpoint).
- *Kill switches of adopted arms*: `SUSHI_FUSED_256` (the hd-256 `sushi_attn_p256` kernel; the composed path still serves declined shapes and is the tests' parity oracle) and `SUSHI_SSD_WRITE_THROUGH` (the prefill write-through to the SSD tier, always on once its gates pass).
- *Measured, then adopted or dropped*: `SUSHI_DSV41_PREFILL_PIPELINE` (two DeepSeek prefill layers in flight, adopted: [dsv41-arch](dsv41-arch.md#prefill-pipeline)), `SUSHI_GDN_PIPELINED` (the software-pipelined GDN prefill kernel is the NAX Qwen route, +3.8% prefill at 32K) and `SUSHI_QSA_ATTN_BALANCED` (the balanced split-K arm: no gain, not bit-identical; [qwen4-perf](qwen4-perf.md#gdn-pipelined)).
- *Dead or leftover*: `CODEX_SANDBOX`, `HY3_MODEL_DIR`, `MINICPM5_MODEL_DIR`, `PERF_REPORT`, `REAL_BLOB`, `SUSHI_DSV4_DSPARK`, and the `--dspark` flag that only set it.

## Removed 2026-10-26

- *The Qwen3.5/3.6 MTP sidecar loader*: `SUSHI_MTP_HEAD_QUANT_BITS` (requant of a dense sidecar head's trunk) went with `MtpModel`, which no served architecture reaches.

## Removed 2026-10-13

- *Kill switches of a dead arm*: `SUSHI_KV_ATTN_KERNEL` and `SUSHI_KV_ATTN_VERIFY` (the SIMD packed decode / verify kernels; Flash-Next's gqa 12 x dk 256 never fit their threadgroup budget, and no other served model reached them).
- *Packed-read switches MiMo never moves at its default*: `SUSHI_KV_ATTN_FUSED` (`0` sent every MiMo global decode to the whole-cache rebuild and turned batched decode off) and `SUSHI_KV_ATTN_MIN_TK` (replaced the 4096-key floors; no test set it). The floors are constants now.

## Tooling-only variables

Read by `scripts/` and `tests/` (shell and Python), not by the engine. Engine vars the scripts export are in the tables above.

| var | used by | meaning |
|---|---|---|
| `SUSHI_BINARY`, `SUSHI_BIN` | ~50 `tests/*.sh`, bench scripts | the binary under test; a control binary must sit in `zig-out/bin/` for its rpath |
| `SUSHI_MODELS_DIR` | ~100 scripts, `src/test_models.zig` | pack root, `${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/<pack>`; the engine does not read it |
| `SUSHI_TEST_EXTRA_ARGS` | `test_mtp_equivalence.sh`, `test_soak_24h.sh`, 2 more | extra server flags appended to every boot |
| `QWEN4_MODEL`, `QWEN_MODEL`, `QWEN_VISION_MODEL`, `MIMO_MEDIA_MODEL`, `MIMO_STREAM_MODEL`, `MIMO_SSD_BUDGET_GB`, `GLM_MODEL`, `MTP_ADAPTIVE_MODEL`, `MTP_BATCHED_MODEL`, `MLX_HYBRID_MODEL`, `DFLASH_TEST_MODEL`, `DFLASH_TEST_DRAFTER` | per-script live tests | a per-script pack override that wins over `SUSHI_MODELS_DIR` |
| `DFLASH_TEST_PORT`, `DFLASH_ON_REQS`, `QWEN4_AB_PORT`, `QWEN4_AB_OUT`, `BENCH_MODEL`, `BENCH_OUT`, `BENCH_LABEL` | `test_dflash.sh`, `qwen4_ab.sh`, bench scripts | ports, labels and output roots |
| `GPU_LOCK_DIR`, `GPU_LOCK_OWNER`, `GPU_LOCK_POLL_S` | `scripts/gpu-lock.sh`, scripts that take the lock | lock directory, holder name, poll interval |
| `SUSHI_RUNS_DIR`, `RUNS_DIR` | bench scripts | run output roots |
| `MTP_FORCE_ENABLE`, `MTP_EXPECT_AUTO_DEPTH`, `MTP_EXPECT_AUTO_PROFILE`, `MTP_TEST_OUTPUT_DIR`, `MIMO_BATCH_OUTPUT_DIR`, `SUSHI_PROMPT_MODEL`, `SUSHI_PROMPT_OUTPUT_DIR`, `MIMO_CLI_TEST_HOME`, `MIMO_CLI_TEST_TIMEOUT` | MTP, batched and CLI tests | expected profile/depth pins, output dirs, private HOME |
| `SUSHI_QSA_NAX_PRECISION` | `qsa_nax_precision.py` | verbose mode of the Python precision harness; not read by the engine |
| `QWEN4_REF_DTYPE`, `QWEN4_TEACHER_FIXTURE`, `MIMO_V2_REF`, `MIMO_V2_FIXTURE_DEBUG`, `HF_HUB_OFFLINE`, `PYTHONPATH`, `KLD_JSON`, `QWEN_PREPROCESS_FIXTURE`-family (`QWEN_PREPROCESS_MIN_PIXELS`, `_MAX_PIXELS`, `_DOWNSCALE_*`) | `tests/dump_*_fixtures.py`, parity scripts | oracle dumpers and preprocessing parity inputs |
| `MLX_SRC`, `MLX_SHA`, `MLXC_SRC`, `MLXC_SHA`, `MLXC_PATCH`, `MLX_DEPLOYMENT_TARGET`, `MLX_STAGE`, `ZIG`, `ZIG_VERSION`, `GH_REPO` | `scripts/build-mlx.sh`, `fetch-zig.sh`, `release.sh` | pinned build inputs and release plumbing |
