# tests/ — integration & guard matrix (auto-loads here)

- TDD policy and the rules every test obeys (no stdout, silent pass, behaviour not source text, no flaky test):
  [root AGENTS.md](../AGENTS.md) ("Testing — TDD is mandatory").
- What a test may be, tiers, the script header, the boot helper, runner flags, what a change runs:
  [docs/testsuite.md](../docs/testsuite.md) (see its "Integration scripts" and "What a change runs" sections).
- This file has one row per script under `tests/`. `tests/run.sh --check` fails when a `hermetic|host|pack|live` script
  has no row, or when a row names a file that is gone. It reads only the **first cell** of each `|` row, so put the
  script path(s) there and never a `|` character.

## Rules that apply in this folder

- Packs come from `${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/<pack>`. `SUSHI_TEST_PACK_<MODEL>` overrides one pack.
  Run output goes to `~/.sushi/runs/`. No tracked file names a machine's own directories (`tests/test_no_local_paths.sh`).
- Exit codes: 0 pass, 1 fail, 3 SKIP plus one line that names what is missing. A real-pack unit test skips silently
  when its env is unset, so a green `zig build test` without the fixture envs proves nothing about it. Read the skip
  count in `--summary all`.
- Start servers only through `tests/lib/boot.sh` (Python: `tests/lib/sushi_boot.py`). The helper takes the GPU lock and
  gives each boot a private HOME and prefix-cache root. A script that runs `--serve` without the helper passes `--port`
  and `--log-file off` and sources `tests/private_cache.sh`.
- An attach script (`boot=api|exact|ram|knobs`) never launches `sushi`. It reads a once-per-process log line (for
  example an `engaged` line) from the whole `$SUSHI_LOG`, not only from its own slice.
- Assert invariants, never what a model chooses to think, answer or call. Every log line a script greps must exist in
  `src/`. Run the script in the same commit that changes such a line or a default.
- With `set -o pipefail`, never pipe into a reader that can exit early (`grep -q`, `grep -m`, `head`, `sed q`,
  `awk exit`): the pipeline reports 141. `tests/shell_guards.py` refuses this pattern.
- One heavy GPU job at a time on the machine (`scripts/gpu-lock.sh`). Benches and live scripts take the lock.

## Build steps and options

| Command | What it does |
|---|---|
| `zig build test` | Every unit-test run step, plus `lint`. Real-pack tests need the fixture envs of `tests/lib/fixture_envs.sh`. |
| `zig build test-host` | The MLX-free tier (`src/tests_host_text.zig`, `src/tests_host_bills.zig`, `src/tests_host_core.zig`, `test-host-encoder`, plus each arch's `host_tests`). No GPU lock; safe beside a live server. |
| `zig build test-build` / `test-plan` | Compile the test binaries without running them / write `zig-out/test-plan.json`. |
| `zig build test-litegpu` | Zero-MLX pure-Metal shader tests. `-Dlite-arch=all\|shared\|dsv41\|qwen4`, `-Dlite-filter=<substr>`. |
| `zig build test-encoder-nomlx` / `build-encoder-nomlx` | Encoder tests with `enable_mlx=false` and no libmlxc link (run / compile only). |
| `zig build lint` | The `scripts/lint/` rules over `src/` (allowlist: `tests/guards/lint.allow`, one reason per entry). |
| `zig build arch-slice -Dslice-arch=<arch>` | Compile one arch folder alone against the host stub; nothing links or runs. |
| `zig build ubench` | Build `zig-out/bin/sushi-ubench` (microbenches; no test step builds them). |

| Option | Effect |
|---|---|
| `-Dtest-filter=<substr>` | Run only tests whose name contains the substring (repeatable). Hermetic families: `"format corpus"`, `"tool traffic"`. |
| `-Dmodel=<arch>` | Make one arch folder's step (`test-qwen`, `test-mimo`, `test-glm`, `test-deepseek`, `test-hy4`, `test-step5`, `test-mistral5`) plus the shared steps. |
| `-Dtest-step=<step>` / `-Dtest-skip-step=<step>` | Run only / leave out a run step named in `test-plan.json` (repeatable). |
| `-Dfixture-cut=true` | Required when `QWEN4_TEST_MODEL` names a Qwen cut or pack: steps that load it declare 16 GiB. |
| `-Dtest-profile=auto\|32g\|80g\|200g\|off` | Resource-lane concurrency; `-Dgpu-jobs=N` / `-Dpso-jobs=N` override the GPU / PSO-compile caps. |
| `-Dtest-cache=false` | Rerun steps that `.zig-cache/test-results/` would reuse (or `SUSHI_TEST_CACHE=0`). |
| `-Dtest-log=<abs path>` | Append one line per test (UTC, step, PASS/SKIP/FAIL, ms, name); `tests/gate.sh` reads it. |
| `-Darchs=a,b` | Build only these architectures (default: every one in `src/arch/registry.zig`). |

## Shared boots (`tests/lib/profiles.sh`)

`tests/run.sh` boots each profile once per model pass (`--model qwen4|mimo2|glm5|dsv41|hy4|shared`). Every profile adds
`--metrics --log-level debug`. DeepSeek serves one slot under an SSD budget (`SUSHI_TEST_DSV41_BUDGET`, default 96).

| Profile | Flags beyond the common ones |
|---|---|
| `api` | `--max-concurrent 4`, default prefix cache (SSD tier). |
| `exact` | `api` + `--prefix-cache-mem off --prefix-cache-disk off`; Qwen/MiMo fix MTP depth at 3. |
| `ram` | `api` + `--prefix-cache-mem 2GB --prefix-cache-disk off`. |
| `knobs` | `--think medium`, both prefix caches off. |

Step-5 (`step5_vl`, experimental) and Mistral 5 (`mistral5`/`mistral_large5`, NemoChonk) have no shared-boot pass; they
are covered by pack-tier recipe tests, `tests/test_mistral5_prompt_tokens.sh` and their unit steps. `tests/glm5/`
(`glm5_next`, shipped on legacy MLX, cut in 2.0) and `tests/mimo2/` (`mimo_v2`, unsupported from 1.5.1) are still kept.

## Matrix

Tier column: `herm` = hermetic (no binary), `host` (binary, no weights, no lock), `pack` (real weights or a fixture env,
CPU/GPU, no server), `live:<profile>` (attaches to a shared boot), `own <pack> ×N` (boots itself N times).
`tool`, `bench` and `lib` are never run by `tests/run.sh`.

### Runner, gate and repo hygiene

| Script | Tier | Pins |
|---|---|---|
| `tests/run.sh` | tool | The runner: reads headers, runs a tier one model pass at a time on shared boots; `--list`, `--check`, `--only`, `--keep-going`. |
| `tests/gate.sh` | tool | Local release gate on one commit in a clean worktree: front-end build, `zig build test` + fixture envs, hermetic guards; writes the record `release.sh` needs; `--continue <ref>` reuses unchanged steps. |
| `tests/hermetic_guards.sh` | tool | The hermetic guard list that every landing runs (a skip counts as a failure; needs PyYAML). |
| `tests/test_run.sh` | herm | `run.sh` and `boot.sh` on a fixture tree with a stub `sushi`: `--check` refusals (header, matrix row, attach), lock, END marker, crash and timeout reports. |
| `tests/test_gate.sh` | herm | `gate.sh` logic with stub zig, taskpolicy and python: green path, stop at first failure, record, `--continue` reuse. |
| `tests/test_test_keys.sh` | herm | `tests/lib/test_keys.py`: two builds of the same code hash alike; a real edit changes the key. |
| `tests/test_doc_links.sh` | herm | Every `tests/<file>` path in docs, AGENTS.md, README, CONTRIBUTING, src, .github and this file exists; `docs/source-map.md` File column exists. |
| `tests/test_no_local_paths.sh` | herm | No tracked file names a development machine's directories. |
| `tests/test_private_cache.sh` | herm | No script boots a server on the real `~/.sushi/kv-cache`. |
| `tests/test_shell_guards.py` | herm | `tests/shell_guards.py` catches each pipefail early-exit reader form and passes near misses. |
| `tests/test_gpu_lock.sh` | herm | `scripts/gpu-lock.sh`: acquire, wait, FIFO queue, dead holder/waiter freed, `run` releases on exit and SIGTERM. |
| `tests/test_lint.sh` | herm | `scripts/lint/`: a red probe per rule, the allowlist, a stale entry, the real tree. Compile only. |
| `tests/test_test_count_guard.sh` | herm | `scripts/test_count_guard.zig`: a test binary with no tests fails by name. |
| `tests/test_test_runner_quiet.sh` | host | A passing test prints nothing on stdout or stderr (`TEST_STEP=` picks the step). |
| `tests/test_test_bins.sh` | host | One MLX test binary per `test_domains` entry; a test file in no domain fails configure; exl3 binaries per area. |
| `tests/test_release.sh` | herm | `release.sh`: SemVer parse, zon/CHANGELOG agreement gate, gate record required for the commit it cuts. |
| `tests/test_release_workflow_gates.sh` | herm | `.github/workflows/release.yml` event gating: never on a pull request, runs no test tier. |
| `tests/test_bench_lock_refusal.sh` | herm | A refused second `bench.sh` never clears QUIET, resets fans or releases a lock it did not take. |
| `tests/test_greedy_ab.sh` | herm | `greedy_ab.sh` fails loudly on a failed arm or empty output (no "IDENTICAL (0 bytes)"). |
| `tests/test_tape.py` | herm | `tape.py` names the first differing case and position. |
| `tests/test_restore_tape_diff.sh` | herm | `diff_restore_tape.py`: equal tapes exit 0; a changed field exits 1 and names row and field. |
| `tests/test_replay_ssd_writes.py` | herm | `replay_ssd_writes.py` ceiling and per-kind delta logic. |
| `tests/test_kld_by_category.py` | herm | `kld_by_category.py` table output. |
| `tests/test_mtp_equivalence_strict.py` | herm | The byte-exact `check()` of `test_mtp_equivalence.sh` cannot pass on different bytes. |

### Build and toolchain

| Script | Tier | Pins |
|---|---|---|
| `tests/test_build_cache_env.sh` | herm | A change to a fixture or engine env reruns the tests, never replays a cached pass. |
| `tests/test_build_test_filter.sh` | herm | `-Dtest-filter=` with an apostrophe configures; the pure filter helper picks the right binaries. |
| `tests/test_build_test_step.sh` | herm | `-Dtest-step=` runs one step and compiles only its binary; `-Dmodel=` makes the folder step + shared; an unknown name fails. |
| `tests/test_build_mlx_pins.sh` | herm | `scripts/build-mlx.sh` refuses a submodule checkout that is not the pinned revision. |
| `tests/test_mlx_staged_nax.sh` | herm | The self-built MLX is NAX-enabled (deployment target 26.2). Static guard. |
| `tests/test_brewfile_covers_build_tools.sh` | herm | The Brewfile lists every Homebrew formula the build needs. |
| `tests/test_arch_drop.sh` | herm | Delete `src/<arch>/` + its registry line: the rest builds and passes the host tier. Run only when an arch joins or leaves (`--since <ref>`). |
| `tests/test_arch_drop_self.sh` | herm | `test_arch_drop.sh` itself, on toy archs with a stand-in zig. |
| `tests/test_arch_slice.sh` | herm | `arch-slice` passes a folder that reaches the engine only through `arch_host`; an import by path fails. |
| `tests/test_cache_rdma_verbs.sh` | herm | The verbs shim against a fake provider (`tests/cache_rdma/`): frames, credits, queue depth, partial chunks, QP reuse, cancel, loss, cleanup. |
| `tests/test_serving_deps.sh` | host | Runtime link dependencies and refusals of the served binary (no stray system library). |
| `tests/test_bento.sh` | host | `zig build bento` builds the converter without `sushi`; it links no MLX, libc++, libwebp or Homebrew path. |

### CLI, process lifecycle, models and downloads (no weights)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_cli_flags.py` | host | Launch-flag refusals, subcommand help, request framing of a model-less server. |
| `tests/test_prompt_flags.py` | host | One-shot CLI regressions; `SUSHI_PROMPT_MODEL` enables the live arms. |
| `tests/test_stdout_append.sh` | host | `--version >> f` / `--help >> f` append, never write at offset 0. |
| `tests/test_port_conflict.sh` | host | A busy port (listener, silent socket, `0.0.0.0`, `run`, a second sushi) exits non-zero with `port N is already in use` before any load. |
| `tests/test_early_listener.sh` | host | A `--model` boot listens before the load; requests sent during load complete; a failed load exits non-zero by name. |
| `tests/test_headless_spec_flags.sh` | host | Headless serve mode honours the launch flags. |
| `tests/test_oom_preflight.sh` | host | A memory pre-flight refusal exits cleanly with a named error (no double free). |
| `tests/test_connection_thread_reaping.sh` | host | A completed request does not keep its pthread stack. |
| `tests/test_route_404_no_load.sh` | host | An unknown route answers 404 and loads no model. |
| `tests/test_multi_model_dir.sh` | host | `--model-dir` is repeatable and every folder is served. |
| `tests/test_multi_model_load_failure.sh` | host | A model that fails to load answers a named 500; a weightless dir is not a load failure. |
| `tests/test_model_rescan.sh` | host | `POST /v1/models/rescan` adds models downloaded after boot. |
| `tests/test_rescan_retry.py` | host | A failed load becomes retryable through rescan. |
| `tests/test_load_retry.py` | host | `/v1/load-model` after a failed load runs a new attempt. |
| `tests/test_metrics_enable.sh` | host | `--no-metrics` then `POST /metrics/enable`: 503 before, foreign Origin refused, counters after. |
| `tests/test_prefix_cache_admin.sh` | host | Prefix-cache admin API and settings API on a private HOME and cache root. |
| `tests/test_memory_bill.sh` | host | `sushi memory-bill <pack>` dry-load breakdown: flags, refusals, dense and static-bill fixtures, `--json`. |
| `tests/test_repack_stamp.sh` | host | `sushi repack --pack-revision` stamps shards; refuses symlinks and empty patterns before writing. |
| `tests/test_pack_update.sh` | host | Pack-revision update notice in `sushi list` against a stub Hugging Face. |
| `tests/test_pull_integrity.sh` | host | `sushi pull` keeps a file only when its content matches the listing (`tests/hf_stub.py`). |
| `tests/test_partial_download.sh` | host | An interrupted pull resumes; a dir with only `config.json` is not a present model. |
| `tests/test_downloads.sh` | host | Downloads API on a headless server: offline list, stub HF list, download, cancel, resume. |
| `tests/test_self_update.sh` | host | Self-update end to end against a local release server (`SUSHI_UPDATE_API`). |
| `tests/test_run_quiet.sh` | host | `sushi run` (REPL) prints no `[discovery] skip` lines. |
| `tests/test_sushibar.sh` | host | Menu bar app: refusals, no MLX link, start/stop of its own server, foreign-server confirm path, update notice. |
| `tests/test_webui.sh` | host | `GET /`, `/chat`, `/dashboard` serve the build-time page; other methods 405; matches `tests/lib/webui_html.cjs`. |
| `tests/test_bench_inprocess.sh` | host | `sushi bench --model` in process on the tiny DeepSeek fixture: rungs, decode, prefix-cache restore. |
| `tests/test_exl3_launchers.py` | host | The standalone launcher scripts in `scripts/`, without a model. |
| `tests/test_dsh_launch.py` | host | `sushi launch dsh` against a stub `/v1/models`; the user's own patch layer stays byte-identical. |
| `tests/test_zcode_launch.py` | host | ZCode launch contract; `--zcode` adds the real-client leg. |
| `tests/test_opencode_compat.py` | host | Generated launch scripts against both OpenCode CLI flag contracts. |
| `tests/test_opencode_settings.py` | host | OpenCode effort selection and persistent settings against a stub models API. |
| `tests/test_omp_buffered_stream.mjs` | herm | omp client with mocked SSE (bun, `OMP_AI_MODULE`): empty deltas do not defeat the progress timeout. |

### API surfaces (live)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_smoke_matrix.sh` | live:api | Request configs (`SMOKE_CONFIGS`) × every API surface on the pass model; quick hot smoke, not an oracle. |
| `tests/test_format_matrix.sh` | live:api | Thinking on/off/truncated splits, stream + tools routing, across chat, messages and responses. Hermetic layer: `-Dtest-filter="format corpus"`. |
| `tests/test_api_edges.sh` | live:api | Request validation: status and error shape for malformed, out-of-range and unsupported requests (`tests/guards/error_body_probes.txt`). |
| `tests/test_anthropic_api.sh` | live:api | `/v1/messages`: non-stream, stream, tools, errors, usage and cache reporting. |
| `tests/test_anthropic_count_tokens.sh` | live:api | `count_tokens` equals the prompt that `/v1/messages` prefills. |
| `tests/test_output_config.sh` | live:api | Anthropic `output_config` effort is honoured on `/v1/messages`. |
| `tests/test_responses_api.sh` | live:api | `/v1/responses`: text, instructions, tool round trip, `text.format` JSON schema. |
| `tests/test_responses_streaming.sh` | live:api | `/v1/responses` streams deltas incrementally, not one final delta. |
| `tests/test_models_capabilities.sh` | live:api | `/v1/models` advertises capabilities and modalities; `id` is the pack name. |
| `tests/test_json_schema.sh` | live:api | `response_format.json_schema` is grammar-enforced. |
| `tests/test_tool_choice_forced.sh` | live:api | A forced `tool_choice` (`required`, `any`, named) is honoured on every surface. |
| `tests/test_continuation.sh` | live:api | A trailing assistant message is continued, not restarted. |
| `tests/test_completion_ids.py` | live:api | Concurrent response IDs are distinct across requests and stable within an SSE stream (SKIP without batching). |
| `tests/test_timings.sh` | live:api qwen4 | llama.cpp-style `timings` block on JSON and the final SSE chunk. |
| `tests/test_metrics.sh` | live:api qwen4 | `/metrics` (Prometheus) and `/metrics.json` counters. |
| `tests/test_launch_cmd.sh` | live:api | `sushi launch <agent>` writes configs with the server's advertised context. |
| `tests/test_loop_stop_signal.sh` | live:api | The degenerate-tail stop has its own wire signal on every surface, not "max tokens". |
| `tests/test_reasoning_budget_stream.sh` | live:api | A reasoning budget ends the thought through the model; the answer still arrives within `max_tokens`. |
| `tests/test_stq_load.sh` | live:api | An STQ pack logs its codebook `engaged` line and two greedy replies agree (SKIP when not STQ). |
| `tests/test_sleep_inhibit.sh` | live:api | The Mac stays awake only while work is in flight. Runs last on the boot. |
| `tests/test_pad_run_replay.py` | live:api | Optional `SUSHI_PAD_REPLAY_REQUEST`: warm concurrent waves with no pad-run stop; tools never run. |
| `tests/test_request_defaults.py` | live:knobs | `--think` default budget on chat, messages and responses; explicit budgets; repetition-penalty aliases. |
| `tests/test_effort_table.sh` | own each ×1 | Thinking-effort table edits through `POST /v1/settings` apply with no reload; reset restores built-ins (MiMo skips). |
| `tests/test_run_repl.py` | own default ×1 | `sushi run` on a real TTY: prompt, one streamed reply, clean `/bye`. |

### Tools, streaming and cancellation (live)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_tools_concurrent.sh` | live:api | Concurrent agent loops each get their own tool calls under batched decode. |
| `tests/test_tools_long_context.sh` | live:api | A tool call still parses at long context (sliding-window trim × spec verify). |
| `tests/test_stream_keepalive.sh` | live:api | A buffering stream never stays silent past the keepalive interval (class guard; `tests/lib/stream_keepalive_probe.py`). |
| `tests/test_cancel_mid_tool_buffer.sh` | live:api | A disconnect during tool-detection buffering leaks no slot and wedges nothing. |
| `tests/test_cancel_mid_tick.sh` | live:api | Stopping one stream while another MTP stream decodes does not crash. |
| `tests/test_concurrent_cancellation.sh` | live:api | Repeated mid-stream kills leak no slot; in-flight counts return to 0. |
| `tests/test_disconnect_cancel.sh` | live:api | A client disconnect during a long prefill cancels the work. |
| `tests/test_stop_latency.sh` | live:api | A cancelled stream stops decoding within about 100 ms. |
| `tests/test_cancel_commit.sh` | live:ram | Cancelled requests commit their KV (decode-phase and prefill-phase cancel). |
| `tests/test_shutdown_midstream.sh` | own default ×2 | SIGTERM with streams in flight shuts down without a crash. |
| `tests/test_mlx_error_recovery.sh` | own default ×1 | An injected MLX error (`SUSHI_MLX_FAULT_CHUNK` / `_STEP`) fails one request, never the server. |

### Scheduler, batching and speculative decode (live)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_batched_equivalence.sh` | own default ×2 | `SUSHI_FORCE_BATCHED=1` (N=1 through the batched kernel) gives the same bytes as the single-slot path. |
| `tests/test_batched_features.sh` | live:exact | Six requests with different per-request features in one batched tick each keep their contract. |
| `tests/test_batched_transition.sh` | live:exact | A slot that moves from single-slot to batched decode keeps its bytes. |
| `tests/test_prefill_interleave.sh` | live:exact | A decode stream beside a cold prefill keeps its greedy bytes. |
| `tests/test_penalty_paths.sh` | live:exact | `repeat_penalty` / `presence_penalty` reach the default (MTP) decode path. |
| `tests/test_kv_quant_per_request.sh` | live:exact | Per-request `kv_quant` overrides are applied and logged; a static-bill load refuses other widths by name. |
| `tests/test_mtp_batched.sh` | live:exact | Concurrent MTP streams at fixed depth are byte-identical to their solo runs. |
| `tests/test_mtp_batch_stops.py` | live:exact | EOS and cancel parity between grouped and solo MTP at fixed depth. |
| `tests/test_mtp_equivalence.sh` | own each ×3 | Native MTP head: engagement and byte equality with serial decode (Qwen, MiMo). |
| `tests/test_mtp_adaptive.sh` | live:api | The adaptive serial switch stops speculating when a planned round loses. |
| `tests/test_model_concurrency.sh` | own qwen4 ×1 | `max_concurrent` and `max_kv_tokens` hold, wait and refuse on a real pack. |

### Prefix cache (live)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_prefix_reuse.sh` | live:api | SSD-tier reuse on every arch: a repeat answers the same bytes and `cached_n` covers the prompt. |
| `tests/test_prefix_cache_disabled.sh` | live:exact | Caches off: zero RAM, no cached tokens, no `[hot-cache]` line. |
| `tests/test_prefix_cache_workloads.sh` | live:ram | Workload-fair hot-cache eviction: a document sweep does not evict the conversation. |
| `tests/test_late_system_prefix_reuse.sh` | live:api | A mid-conversation system/developer turn keeps the prefix cache. |
| `tests/test_prefix_cache_mem.sh` | own default ×1 | `--prefix-cache-mem` budget is never exceeded. |
| `tests/test_prefix_cache_rearm.sh` | own default ×2 | An SSD tier that the load declined (no room) comes back when space frees. |
| `tests/test_prefix_cache_restart.sh` | own each ×2 | SSD-only tier persists across a restart and restores. |
| `tests/test_prefix_cache_ssd_default.sh` | own default ×3 | Default tiers: no RAM retention, SSD tier sized per model. |
| `tests/test_prefix_cache_tiers.sh` | own glm5 ×2 | The SSD tier gets the whole entry on the commit turn, whatever the RAM tier keeps. |
| `tests/test_vision_prefix_cache.sh` | own default ×1 | Image conversations reuse the prefix cache. |

### Memory, loading and expert streaming (live / pack)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_cold_load.sh` | own default ×3 | `/v1/load-model`, launch-flag carry-over, `model-settings.json`, default re-point and idle eviction. |
| `tests/test_first_request_streamed.sh` | own default ×1 | First chat after a streamed load answers 200 and the load logs no `[mlx]` error. |
| `tests/test_exl3_streaming.sh` | own default ×2 | EXL3/STQ pack resident vs streamed (`SUSHI_TEST_STREAM_BUDGET_GB`): same greedy bytes, warm cache, MTP head resident. |
| `tests/test_sushi_memory_billing.py` | own qwen4 ×4 | Memory billing, KV override and context refusal on the default Qwen pack (and MiMo when present). |
| `tests/test_streamed_vision.sh` | own glm5 ×2 | Vision under SSD streaming: refusal without `--vision`, billed tower, image and video answers, cold reload. |
| `tests/test_tokenizer_reference.sh` | pack each | Pack tokenizer JSONs against HF `tokenizers` (CPU, no server). |

### Vision and media (live)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_media.sh` | live:api | Image and video input over HTTP on the pass model's vision arch; advertised modalities. |
| `tests/test_vision_chunked_prefill.sh` | own default ×2 | An image prompt prefills in chunks like text. |

### Per architecture

| Script | Tier | Pins |
|---|---|---|
| `tests/qwen4/test_qwen4_exp.sh` | live:exact | qwen4_exp end to end: greedy answer, tool round trip, clean stream deltas, prompt past the QSA budget. |
| `tests/qwen4/test_qwen4_mtp_head_persist.sh` | live:api | The MTP head's QSA history rides the prefix cache. |
| `tests/qwen4/test_qwen4_decode_end_point.sh` | own default ×2 | An MTP-ended turn leaves a decode-end restore point; the next turn restores there. |
| `tests/qwen4/test_prefix_inherit_qsa.sh` | own default ×1 | Inherited checkpoints never cause a later `QsaHistoryGap`. |
| `tests/qwen4/test_qsa_nax_prefill.py` | live:exact | Prefill past 8192 tokens through the NAX QSA gather recalls the passphrase. |
| `tests/qwen4/test_dflash2_qwen.sh` | own qwen4 ×2 | DFlash2 drafter engages and is byte-equal to serial decode. |
| `tests/qwen4/test_bf16_streaming.sh` | own qwen4-bf16 ×1 | BF16 source streamed from SSD: KLD vs teacher, repeatable greedy, 4k prompt. |
| `tests/qwen4/test_qwen_preprocessing_parity.sh` | pack | CPU image preprocessing parity with the pinned mlx-vlm processor. |
| `tests/qwen4/test_qwen_vision_parity.sh` | pack | Qwen3-VL vision encoder parity with the mlx-vlm reference. |
| `tests/glm5/test_dflash.sh` | live:ram | GLM DFlash2 drafter: probe classifies it, rounds engage, bytes match. |
| `tests/glm5/test_glm_prefix_reuse.sh` | own glm5 ×1 | KDA checkpoints on the chunk grid and prompt end restore byte-identically. |
| `tests/dsv41/test_ds41_mlx_engine.sh` | own dsv41 ×2 | `--ds41-mlx-engine` moves decode to MLX and changes no byte. |
| `tests/dsv41/test_g13_rehearsal.sh` | pack | DeepSeek engine tests as an M1–M4 GPU runs them (`MLX_METAL_GPU_ARCH`). |
| `tests/dsv41/test_pair_major_refusal.py` | host | An older build refuses a pair-major pack by name. |
| `tests/test_hy4_pack_recipe.sh` | pack | Hy4-Flash STQ pack recipe end to end on the tiny BF16 source (`HY4_BF16_TINY_STQ`). |
| `tests/test_hy4_capture_convert.sh` | pack | Hy4-Flash `kld capture --layer-major` → `bento pack --capture` calibration contract. |
| `tests/test_step5_pack_recipe.sh` | pack | Step-5-Preview STQ pack recipe end to end on the tiny BF16 source (`STEP5_BF16_TINY_STQ`). |
| `tests/test_mistral5_prompt_tokens.sh` | own mistral5 ×1 | `usage.prompt_tokens` over HTTP equals mistral_common's ids for the template cases (release pack or `MISTRAL5_TINY`). |
| `tests/mimo2/test_mimo_batched_equivalence.sh` | live:exact | MiMo batched decode rows equal each slot's solo decode (strict bytes). |
| `tests/mimo2/test_mimo_ring_reuse.sh` | live:ram | Restore past the sliding ring at the prompt-end ring checkpoint. |
| `tests/mimo2/test_mimo_ring_fork_ssd.sh` | own mimo2 ×2 | Ring restore points survive side-request forks and a restart from SSD. |
| `tests/mimo2/test_mimo_streaming.sh` | own mimo2-src ×2 | MXFP4 source-checkpoint streaming: expert-pick tolerance, budget, cache preload. |
| `tests/mimo2/test_mimo_source_refusals.py` | host | Raw-source refusals without loading weights. |
| `tests/mimo2/test_dump_mimo_v2_fixtures.py` | herm | Contract of the mimo_v2 oracle dumper. |

### Web UI (node; `needs=playwright` scripts skip without Chromium)

| Script | Tier | Pins |
|---|---|---|
| `tests/test_webui_admin.cjs` | herm | Models/Settings pure functions (sizes, ages, Save payloads) under `node:vm`. |
| `tests/test_webui_admin_ui.cjs` | herm pw | Models and Settings tabs in a headless browser against a stub server. |
| `tests/test_webui_board.cjs` | herm | Board UI modules, presets, 404 degradation, CSS token use. |
| `tests/test_webui_chat.cjs` | herm pw | Chat tab against a scriptable stub: broken streams, deleted/shared chats, full store. |
| `tests/test_webui_chat_redesign.cjs` | herm | Chat page layout contract (header, sidebar, composer). |
| `tests/test_webui_dashboard.cjs` | herm pw | Chat/Dashboard navigator in a headless browser. |
| `tests/test_webui_dashboard_cards.cjs` | herm | Dashboard layout migration, histogram quantiles, request panels. |
| `tests/test_webui_downloads.cjs` | herm pw | Models tab Available list: rows, download, stop, resume. |
| `tests/test_webui_effort.cjs` | herm pw | Chat thinking-effort menu values. |
| `tests/test_webui_effort_table.cjs` | herm pw | Settings effort card and Models thinking line (`SUSHI_EFFORT_SHOTS` saves screenshots). |
| `tests/test_webui_expert_stream.cjs` | herm | Dashboard Expert streaming card reads `/metrics.json` `expert_stream`. |
| `tests/test_webui_models.cjs` | herm | Models page settings coverage from `src/settings_schema.zig`. |
| `tests/test_webui_prefix_cache.cjs` | herm pw | Chat SSD prefix-cache meter and dashboard write counters. |
| `tests/test_webui_primitives.cjs` | herm | `src/webui/js/primitives.js`: DOM, ARIA, keyboard, busy guard. |
| `tests/test_webui_read_meter.cjs` | herm | Prompt-read meter text (measured share, carried estimate). |
| `tests/test_webui_shell.cjs` | herm pw | Top bar, phone layout, Compact/Advanced, offline and metrics-off states. |
| `tests/test_webui_theme.cjs` | herm pw | Theme persistence, WCAG AA contrast, tooltips, reduced motion. |
| `tests/test_webui_tools.cjs` | herm pw | Tool-call rendering through the page's own functions. |
| `tests/test_webui_render.cjs` | tool | Writes a renderer regression page for a human to open and read as all PASS. |

### Benchmarks (tier bench: drivers, not tests)

| Script | Pins |
|---|---|
| `tests/bench.sh` | Release bench for one pack: boot, `sushi bench`, stop (QUIET, fans, GPU lock). |
| `tests/bench_concurrency_ladder.sh` | Per-stream and aggregate decode tok/s at N users, MTP on and off; CSV. |
| `tests/bench_mtp_lookup.sh` | MTP prompt-lookup workload (file copy/edit tasks vs tasks that copy nothing). |
| `tests/fwd_ubench.sh` | Decode forward micro-bench at load. |
| `tests/greedy_ab.sh` | Greedy on/off diff of a kill switch: two boots, temp-0 continuation compared. |
| `tests/prefill_ab.sh` | Prefill A/B of a kill switch from the server's `timings.prompt_ms`. |
| `tests/qwen4/qwen4_ab.sh` | Same-boot Qwen A/B (MTP vs serial, concurrency). |
| `tests/test_soak_24h.sh` | Concurrent soak (`SOAK_DURATION_HOURS`, default 24) for leaks and wedges. |

### Tools (tier tool: oracles, fixture builders, analysis)

| Script | Pins |
|---|---|
| `tests/tape.sh`, `tests/tape.py` | Characterization tapes (`record` / `check`): logit and serving tapes for refactor stages ([testsuite](../docs/testsuite.md#characterization-tapes)). |
| `tests/diff_restore_tape.py`, `tests/diff_restore_dump.py` | Compare two restore tapes (`SUSHI_RESTORE_TAPE`) / two restore-dump safetensors. |
| `tests/replay_ssd_writes.py` | SSD prefix-cache write replay on private servers. |
| `tests/kld_by_category.py` | Per-category tables of `sushi kld compare --json`. |
| `tests/harvest_tool_traffic.py` | Harvests (tool schema, raw output) pairs for the `"tool traffic"` corpus. |
| `tests/shell_guards.py`, `tests/suite_guards.py` | Shell pattern guard / folder test-count map for docs/testsuite.md (`--map`). |
| `tests/dump_template_oracle.py`, `tests/template_differential.py` | Chat-template corpus reference renders (Jinja2) / engine-vs-Jinja2 differential (`fuzz`, `cases`). |
| `tests/dump_tokenizer_rule_fixtures.py` | Hermetic BPE fixtures for the supported Split grammars. |
| `tests/qwen4/dump_qwen4_exp_fixtures.py`, `tests/qwen4/dump_qwen4_yarn_fixtures.py` | qwen4_exp oracle on a tiny model / YaRN oracle. |
| `tests/qwen4/cut_qwen4_pack.py` | A served Qwen pack cut to its first N layers (`QWEN4_TEST_MODEL` with `-Dfixture-cut`). |
| `tests/qwen4/build_qwen_preprocess_fixture.py`, `tests/qwen4/build_qwen_vision_fixture.py` | Qwen preprocessing / vision parity fixtures. |
| `tests/verify_qwen_stq_trunk.py` | Checks a `bento pack --trunk stq` pack against its source. |
| `tests/qsa_nax_precision.py` | Float64 oracle for the stock and NAX QSA gather kernels. |
| `tests/glm5/dump_glm5_layer_fixture.py`, `tests/glm5/dump_glm5_mla_fixture.py`, `tests/glm5/dump_glm5_vision_fixture.py` | GLM layer, MLA and vision oracles. |
| `tests/dsv41/dump_dsv41_fixtures.py`, `tests/dsv41/dump_dsv41_template_cases.py`, `tests/dsv41/dump_dsv41_token_map.py`, `tests/dsv41/dump_dsv41_vision_fixtures.py` | DeepSeek-V4.1 model, chat-template, Engram token-map and vision oracles. |
| `tests/dump_dsv41_expert_fixture.py` | Oracle for the encoder's DeepSeek routed-expert reader. |
| `tests/build_dsv41_stq_tiny.py`, `tests/build_dsv41_kld_prompts.py` | Tiny DeepSeek STQ pack (`DSV41_STQ_TINY`) / DeepSeek KLD prompt files. |
| `tests/dump_hy4_fixtures.py`, `tests/dump_hy4_template.py` | Hy4-Flash model oracle / chat-template reference. |
| `tests/dump_step5_fixtures.py`, `tests/dump_step5_template.py` | Step-5-Preview model oracle / chat-template reference. |
| `tests/dump_mistral5_tiny.py`, `tests/dump_mistral5_template.py` | Tiny Mistral 5 checkpoint (`MISTRAL5_TINY`) / mistral_common template reference. |
| `tests/mimo2/dump_mimo_v2_fixtures.py`, `tests/mimo2/dump_mimo_v2_mtp_fixtures.py`, `tests/mimo2/dump_mimo_vision_fixtures.py`, `tests/mimo2/prepare_mimo_stream_fixture.py` | MiMo model, MTP and vision oracles / tiny mixed-precision streaming pack. |
| `tests/dump_dflash_fixtures.py`, `tests/dump_dflash2_fixtures.py` | DFlash / DFlash2 drafter oracles. |
| `tests/dump_pair1_fixtures.py`, `tests/dump_pair1_search_fixtures.py`, `tests/dump_encoder_pinpass_fixture.py`, `tests/check_pair1_window_air.py` | EXL3/PAIR1 tile and encoder search fixtures; PAIR1 window specialization check of emitted Metal. |

### Libraries (tier lib: sourced or imported)

| Script | Pins |
|---|---|
| `tests/lib/boot.sh`, `tests/lib/profiles.sh` | Boot/attach helpers (`sushi_pack`, `sushi_boot`, `sushi_stop`, `sushi_attach`, `sushi_require`) / shared-boot flags. |
| `tests/lib/sushi_boot.py`, `tests/lib/sushi_test.py` | Python twins of `boot.sh` (own boots / attach helpers). |
| `tests/lib/fixture_envs.sh` | Tiny-fixture envs a full `zig build test` sets; sourced by `gate.sh`. |
| `tests/lib/test_log.py`, `tests/lib/test_keys.py` | Reads `-Dtest-log` output / run-step keys for `gate.sh --continue`. |
| `tests/lib/stream_keepalive_probe.py` | Raw-socket probe for `test_stream_keepalive.sh`. |
| `tests/lib/mini_dom.cjs`, `tests/lib/webui_html.cjs` | Zero-dependency DOM for node Web UI tests / page assembly matching `build/webui_gen.zig`. |
| `tests/private_cache.sh` | Private `SUSHI_PREFIX_CACHE_DIR` for scripts that boot without the helper. |
| `tests/hf_stub.py` | huggingface.co stand-in for the pull and downloads tests. |
