# Process: running a GPU job and recording a number

Step-by-step procedure behind `AGENTS.md`'s measurement rules: baseline lookup, binary stamping, GPU lock, QoS,
cooling, release bench, energy accounting, optimization tiers, and build environment setup.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [perf-baselines](perf-baselines.md),
[quality-kld](quality-kld.md), [process-ubench](process-ubench.md).

## 1. Find the baseline first

- Look up the matching cell in [perf-baselines](perf-baselines.md), [quality-kld](quality-kld.md), or
  [benchmarks.md](../benchmarks.md) (same pack, flags, and methodology).
- Found -> do **not** rerun it. Run only the new arm and cite the recorded commit, settings, and date beside the new
  number.
- Within one session, inherit the previous number. Rerun an old-binary baseline only in a clean new session or when no
  baseline exists for that exact setting; state which beside the number.
- Existing pack shards are the byte-identity baseline for converter changes at identical settings.

## 2. Build and stamp the binary under test

```sh
git diff --quiet HEAD || echo "tree is dirty: commit or stash your change first"
taskpolicy -a ./.zig-toolchain/zig build -Doptimize=ReleaseFast
echo "$(git rev-parse --short HEAD) $(stat -f %Sm zig-out/bin/sushi)" > <run>.binary.txt
```

- Rebuild right before the run (inside the queued script if queued). `zig build test` and cherry-picks do not refresh
  `zig-out/bin/sushi`.
- Reject any number whose binary stamp predates the change it claims to measure.

<a id="quiet-box"></a>
## 3. Take the lock for exactly one run

```sh
# one boot+probe, one KLD, one microbench, one pilot, or one trace
scripts/gpu-lock.sh run <owner> [--max-min N] -- <cmd...>
```

`sushi-ubench` takes and releases the lock itself ([process-ubench](process-ubench.md#quiet-box)).

- **When to take it (`scripts/gpu-lock.sh rule`):** quiet runs (which also touch `~/.sushi/runs/QUIET`), recorded
  timings/profiles, or big jobs whose memory beside other work could OOM the box. Conversions, tunes, KLD readings,
  byte comparisons, pilots, builds, and tests run beside the holder without the lock when total memory stays 30 GB
  under the box (on a 256 GB M5 Ultra, any single job >= 120 GB takes the lock). State any timing taken beside other
  work as `contended`.
- **Scope:** Acquire immediately before each run and release on exit — never across a queue/batch or while editing,
  building, or analyzing. An A B B A re-acquires per arm. All agents share `GPU_LOCK_DIR` (default
  `/tmp/sushi-gpu.lock.d`).
- **FCFS queue & settlement:** `acquire` creates an atomic symlink ticket `<pid> <owner>` in `${GPU_LOCK_DIR}.queue/`
  and only the lowest live ticket enters (dead waiters are pruned). Once acquired, `run` and `acquire` wait up to
  `GPU_LOCK_SETTLE_MAX_S` (default `60` s; `0` skips) until available memory stops rising so a departing process's
  pages return before preflight.
- **Liveness & `break`:** Prefer `run` (records the command PID and releases on any exit/signal) over bare
  `acquire`/`release`. Plain `acquire <owner> [--max-min N]` records no PID unless `--pid P` is passed, so it is never
  auto-freed; dead recorded PIDs are reaped by the next `acquire` or `status`. `--max-min N` (default `15`) flags
  `OVERDUE` in `status` without killing live processes; only the coordinator calls `scripts/gpu-lock.sh break <holder>`.
  `status` also reports a live `QUIET` marker (`GPU_LOCK_QUIET`, default `~/.sushi/runs/QUIET`) and its age.

## 4. Restore QoS for agent-launched jobs

Processes spawned from agent harnesses inherit background QoS (priority 4 vs 31) and can run ~2–4x slower. On the M5
Max, inherited QoS pins work to the 12 Performance cores and never reaches the 6 Super cores (CPUs 12–17).

- Wrap every timed job and CPU-heavy command (`zig build`, `zig build test`, test scripts, conversions) in
  `taskpolicy -a`, and record the QoS beside every number.
- `taskpolicy` is SIP-protected and strips `DYLD_*`; pass them after it:
  `taskpolicy -a env DYLD_LIBRARY_PATH=<stage> <bin>` (verify with `DYLD_PRINT_LIBRARIES=1`).
- Agent shells also run reniced (`nice 5`, detached jobs `nice 10`), which `taskpolicy -a` cannot lower and which caps
  the M5 Max GPU below 1 GHz (~30% slower decode). Start agent-managed servers as a user-domain `launchd` job
  (`launchctl bootstrap gui/$UID <plist>`, `ProcessType` `Interactive`, `Nice` `0`, `KeepAlive` `false`; stop via
  `launchctl bootout`). Never leave an agent-started `sushibar` running for the owner.
- With `SUSHI_TIMELINE_TRACE=<path.jsonl>`, only the trace writer and optional CPU sampler
  (`SUSHI_TIMELINE_CPU_SAMPLE_US`) request background scheduling; sort events by `ts_ns`, drain with
  `timeline.flush()` (or normal exit), and keep tracing out of signal handlers.

## 4b. Cool the box before a bench

- **M5 Max (laptop):** Throttles hard under sustained load. Before each server boot and between arms, set fans to max
  (`fanctl max --ttl 900`, renewed every 5 min on long runs) and idle until the hottest `fanctl status` die sensor is
  `< 50 °C` (capped at `180` s in `src/bench_box.zig` and `tests/bench.sh`). Never slot GPU work into that cooldown.
  Restore `fanctl auto` on exit (avoid resetting under another holder's lock when running manual scripts).
- **M5 Ultra (Mac Studio):** Does not throttle. `tests/bench.sh` detects `Model Name: Mac Studio` and skips fans and
  idle (recording that in the stamp); `src/bench_box.zig` skips cooldown when `fanctl status` returns no reading, and
  `sushi-ubench` stamps the die temperature as `unread`.
- Under this protocol, one A arm and one B arm suffice; run A B B A only when the expected delta is a few percent.

<a id="release-bench"></a>
## 4c. The release bench

**Target box & packs:** M5 Ultra, STQ packs (v1.11.0 covers Qwen3.8-Flash-Next STQ 4bpw, DeepSeek-V4.1-Flash-1214 STQ
2.7bpw, NemoChonk-Nano-95B-A7B-Preview-Sushi, and NemoChonk-Flash-422B-A24B-Preview-Sushi; Hy4-Flash STQ 4bpw in
v1.8.0–v1.10.0). M5 Max's last full release ladder is v1.7.4 (DeepSeek STQ 1.75bpw to 64k). EXL3-class packs are
rebenched only for changes touching them.

- **Wrapper (`tests/bench.sh`):**
  `tests/bench.sh --version <ver> <pack> [-- <serve flags>]` (or `--tag <t>` for non-release runs; passes `--rungs`,
  `--tokens` [default `256`], and `--port` [default `18950`] through). Enforces clean tree (ignoring dirty submodules),
  fresh `ReleaseFast` build, `QUIET` marker, AC power, GPU lock, cooldown on non-Studio Macs, `taskpolicy -a`, private
  `SUSHI_PREFIX_CACHE_DIR` under `~/.sushi/runs/bench-<tag>/`, and refusal if `sushi`, `sushi-repack`, or `sushi-grid`
  is live. Boots the server, runs `sushi bench --url`, and writes `bench.json`, `server.log`, `bench.log`, and (with
  `--version`) `docs/bench/v<ver>/<pack>.md`. Edit only in a worktree while queued release benches run from `main`.
- **In-process (`sushi bench --model`):**
  `sushi bench --model <pack> [--rungs 4k,16k] [--tokens 256] [--code-only | --prose-only] [<serve flags>]` runs the
  same schedule directly against the scheduler (`completions.completeIds`) with no HTTP listener. Accepts serve flags
  (`--memory-budget-gb`, `--kv-quant`, `--no-mtp`, `--ctx-size`, ...); refuses `--host`, `--port`, `--prompt`, and
  `--alias` (`src/cli_flags.zig`). Writes `bench.json` to `--out` (default `~/.sushi/runs/bench-<UTC>/`) with a private
  `<out>/cache` removed on exit unless `--out` was explicit. Does **not** take box hygiene (lock, `QUIET`, AC check,
  boot cooldown) — use `tests/bench.sh` for recorded numbers.

**Fixed protocol (`src/bench.zig`):**
- **Two arms:** Seeded synthetic TypeScript (`bench.Corpus`, seed `0x5a5a_c0de`) and *Pride and Prejudice*
  (`src/fixtures/prose_pride_and_prejudice.txt`, Project Gutenberg #1342, stripped of header/footer). Tokenized via
  `/tokenize` (or directly in-process), sent as token IDs: greedy, `ignore_eos`, `--tokens` decoded on code (default
  `256`; pass `--tokens 512` for Qwen/GLM release runs) and capped at `128` on prose, under the server's default
  speculative mode (`[spec-stats] mode=`). Code runs first, then prose on the same server and private prefix cache
  (different prefix -> cold 4k prompt, warm expert cache), with a `box.cooldown` between arms.
- **Schedule:** Cold 4k request, then `corpus[:8192*k]` for `k = 1..16`, each restoring the previous prompt-end
  checkpoint (~30–34 tokens before prompt end, so windows forward ~8,223 new tokens). Decode rungs:
  `4k, 8k, 16k, 32k, 64k, 128k` (ladder step + 2 immediate repeats restoring prompt end, ascending so per-entry
  checkpoint caps do not thin earlier rungs).
- **Metrics:** Prefill rate = `new_tokens / (prompt_ms - restore_ms)` (subtracting `[prefix]` / `[dsv41-prefix]`
  restore ms). `TTFT = wall_ms - predicted_ms`.
- **GPU clock & abort (`src/gpu_clock.zig`, `src/gpu_clock_live.zig`):** Polled every `500 ms` without `sudo`
  (IOReport P-state residency weighted by `pmgr` frequencies + `com.apple.system.thermalpressurelevel`). Keeps median
  active MHz of samples with >= 50% GPU utilization (`busy_residency = 50`) and worst thermal pressure. Busy clock
  `<= 1100 MHz` aborts the run and writes `bench-aborted.md` in `--out` (never `docs/bench/`); pressure alone is
  recorded only.
- **Validity:** Any missed restore (> 64 tokens short of target), missing restore log line, short decode, or
  in-request kernel compile (`[engine] compiled inside a request`) lands under `Warnings` and exits non-zero.
  Repetition-loop stops (`finish_details.type == "repetition_loop"`) are valid and listed under `Notes`.

For cross-engine comparisons, start the other engine and run
`npx -y llmprobe@latest <host:port> -m <id> --bench-only`, naming the engine beside every number.

<a id="energy-per-token"></a>
## 4d. Energy per token

Less work at equal speed wins: judge changes by host CPU joules, CPU time, instructions/token, and engine counts
(dispatches, command buffers, bytes read). Record GPU joules/token beside GPU clock as context only — never as a
verdict ([perf-gpu-power](perf-gpu-power.md)). All three sources run without `sudo`:

- **GPU joules (`src/energy.zig`):** IOReport `Energy Model` -> `GPU Energy` (`nJ`), validated with
  `IOReportChannelGetFormat == 1` (`kIOReportFormatSimple`) and duplicate-channel refusal. (CPU channels read 0 on M5
  Max.)
- **Process CPU work (`src/energy.zig`):** `proc_pid_rusage(pid, RUSAGE_INFO_V6)` (`ri_energy_nj`,
  `ri_user_time + ri_system_time` via Mach timebase, `ri_instructions`), sampled on a 5 ms timeline and split at
  prefill end (`--model` mode only; `--url` reads `n/a`).
- **System watts:** SMC key `PSTR` (lags 1–2 s; read over later seconds of a long request, never a first position).

Rules:
- Compare by identical request position across cooled loads (repeats within ~0.3%), never two positions of one load
  (drifts 4–5% with die heat). One load per arm; discard if the idle window shows GPU watts.
- In `sushi bench`, GPU mJ/token is attributed only to single-phase requests (prefill-only windows or decode repeats);
  mixed prefill+decode windows and unreadable/rolled-back counters read `n/a` (never `0`). Lost mid-run reads are
  counted and stored in `bench.json` under `energy`.
- Record commit, requests, boot/end temp, and `[spec-stats]` round mix beside every number. Baseline:
  [perf-baselines](perf-baselines.md#deepseek-v41-stq-decode-energy-per-token-2026-11-11).

<a id="optimization-tiers"></a>
## 4e. Optimization tiers: micro indicator, fast bench, release bench

Pass each tier before running the next; never use a higher tier to replace a lower one.

| tier | what runs | cost | what it answers | cadence |
|---|---|---|---|---|
| 1. micro indicator | named before coding: bytes (tiny-fixture test), counts (census tests, `[engine] since load`), or `sushi-ubench` interleaved arms in one process ([process-ubench](process-ubench.md)) | seconds to 1 min | is the lever real and how big | every experiment |
| 2. fast bench | `tests/bench.sh --tag <t> --rungs 4k,8k <pack> -- <serve flags>` (add `--rungs 4k,64k` for context-dependent paths) | ~2 min | served path takes it: same bytes/round mix, 0 Warnings, no regression | once per landing |
| 3. release bench | full 4k–128k ladder ([4c](#release-bench)) | ~10 min | recorded release number | end of series / phase close |

- **Tier 1 decides.** Interleaved in-process arms eliminate thermal drift; counts and byte diffs never drift. A lever
  without a micro indicator gets one first and stops if it does not move.
- **Tier 2 confirms.** One run of the new arm against the series head baseline (inherited until a landing moves it).
  Check in order: reply byte hashes (note DeepSeek's timing-driven width planner can change `[spec-stats]` on identical
  bytes), `Warnings`, verify ms at equal round mix, tok/s. A tok/s delta under 3% across two loads is inconclusive.
- **Heat budget:** Non-tier-3 pack loads last <= 3 min and stop after their last request. `SUSHI_ENGINE_KERNEL_PROF`
  runs one short request or forward meter, never a ladder.

## 5. Wait without hanging

- Never wait on `pgrep -f "<string>"` (your own `zsh -c` matches it forever). Wait on an END marker written on exit, a
  captured PID (`kill -0 $pid`), or `pgrep -x <binary>` / `ps -axo pid,comm`.
- `zsh` does not word-split unquoted expansions: write `${=ARMS}` or use an array.

## 6. Check what actually ran

- Launch flags override `model-settings.json`; verify `[kv-cache] ... (source)` and `[mtp] ... (source)` lines in the
  load log (and ~1.01 tok/step for MTP off).
- Prove A/B arms from engagement lines in each arm's own log, never from launch env.

## 7. Record

Write the number into the matching doc (and [benchmarks.md](../benchmarks.md) for release columns) in the same landing
with: commit, binary stamp, pack name, flags, QoS, lock owner, date, and baseline. Keep local raw-file paths in the
gitignored `docs/private/measurement-raw.md` only — never in a tracked doc.

## Build environment notes

- **Zig toolchain (`0.17.1`):** `scripts/fetch-zig.sh` pins `ZIG_VERSION` and SHA-256 hashes (replaces stale
  `.zig-toolchain` links with its own copy). Update both together on a green full suite.
- **Git worktrees:** Symlink `.zig-toolchain`, `lib/mlx`, and `lib/mlx-src/mlx` (inside a real `lib/mlx-src` dir) from
  the main checkout so `build/deps_check.zig` finds headers without dirtying git status.
- **Legacy MLX submodules (scheduled for removal in Sushi 2.0):** `lib/mlx-src` (`v0.32.3`, `64ea011cb`) and
  `lib/mlxc-src` (`56b2d39`) are needed only to rebuild `libmlxc` via `scripts/build-mlx.sh`. Since `build-mlx.sh`
  leaves patches applied, set `git config submodule.lib/mlx-src.ignore dirty` and
  `git config submodule.lib/mlxc-src.ignore dirty` on new boxes so `sushi-ubench` and `tests/bench.sh` see a clean tree.
  On a bump, check out the tag, stage the submodule, rerun `scripts/build-mlx.sh`, and re-diff `src/mlx.zig` externs
  against `lib/mlxc-src/mlx/c/*.h`.
- **Runtime deps:** Image decoding uses `stb_image` and pure-Zig WebP (`src/webp/`); `libmlxc` is the only non-system
  dylib (`tests/test_serving_deps.sh`). NAX requires macOS 26.2 (`tests/test_mlx_staged_nax.sh`).
