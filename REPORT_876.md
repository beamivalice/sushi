# Issue #876 — Per-model sampling defaults (temperature / top_p / top_k)

Branch: `feat/876-per-model-sampling-defaults` · Worktree: `/Users/beam/llm/.wt/sushi-fix-876`

## Precedence (5 tiers)

For requests omitting `temperature`, `top_p`, or `top_k`:

`request field > CLI flag (--temp / --top-p / --top-k) > model-settings.json > pack generation_config.json > engine fallback (1.0 / 1.0 / 0)`

Explicit `0` (`temperature: 0`, `top_k: 0`) is a real value at every tier, never treated as omitted. `src/models_api.zig` already resolves via `request_policy.sampling*(config, null)`, so `/v1/models` and the Chat UI pick up per-model overrides with no extra wiring.

## What changed

- **`src/settings_schema.zig`** — added `min_exclusive: bool = false` to `KeySpec`; added the 3 keys to `model_keys` (all `reaches_load = false`, with `--temp` / `--top-p` / `--top-k` cli_flag bindings).
- **`src/model_settings.zig`** — `validate()` enforces `(min, max]` when `min_exclusive` (also accepts `.number_string` for `.number`); `expectedText()` emits "a number above 0 and at most 1" for top_p; `Override` gains `temperature: ?f64`, `top_p: ?f64`, `top_k: ?u32`; `fromValue()` parses them via `accepts()` and canonicalizes `-0.0` → `0.0`. All three apply on every architecture (same as `max_tokens` / `preserve_thinking`). Load log line now prints the three fields.
- **`src/model.zig` / `src/model_load/settings.zig`** — `LoadOverrides` gains the same 3 fields; `applyModelSettings` copies them.
- **`src/request_policy.zig`** — `resolveSamplingDefault` takes the model-setting tier; `samplingTemperature/TopP/TopK` resolve request > CLI > model-settings > generation_config > fallback (f64 → f32 via `@floatCast`).
- **`src/cli_flags.zig`** — `pinLaunchFlags` accepts `temp_flag` / `top_p_flag` / `top_k_flag` and pins the three keys (including explicit `0`); the parse site passes the parsed `--temp` / `--top-p` / `--top-k` values through. (The task text called this `pinLocks`; the actual function is `pinLaunchFlags`.)
- **`src/settings_api.zig`** — `writeSpec` emits `min_exclusive`; `overrideValue` emits temperature/top_p cleanly (integer when whole); `loadedWith` reads the stamped overrides; `resolvedDefaults` populates from `gen_*` orelse fallbacks with f32→f64 format-cleaning (`0.6`/`0.95`, not `0.6000000238418579`); live hot-reconfig in `applyModelEditsOnEntry` updates `c.overrides.*` and `xfm.config.overrides.*` on set and on `null` clear when not flag-locked; exhaustiveness key lists updated.
- **WebUI** — `models.js`: generation domain quick keys + `keyApplyMode` returns `"now"` for the three keys; header now reads 27 per-model keys. `admin.js`: `KEY` entries (labels/help/`--temp`/`--top-p`/`--top-k`/live note), `STEP_KEYS` (`temperature`/`top_p`: `"0.05"`), `adminControlValue`/`adminProblem` honor `min_exclusive`, `defaultLabel` shows fractional defaults cleanly.
- **Tests** — Zig: 5-tier precedence + explicit-0 cases (`request_policy`), bounds/parsing/applies (`model_settings`), launch-lock pins (`cli_flags`), bounds + clean defaults + live hot-apply/null-clear/lock (`settings_api`). Node: `test_webui_admin.cjs` (value/problem incl. top_p 0 rejection) and `test_webui_models.cjs` (27/27 schema coverage, generation domain, live apply mode).

## Verification (host-only)

- `node tests/test_webui_admin.cjs` — passed.
- `node tests/test_webui_models.cjs` — passed (27/27 schema keys).
- `zig build lint -Doptimize=ReleaseSafe` — passed.
- `zig build test-host -Doptimize=ReleaseSafe` — **29/29 steps, 3253/3271 tests passed (18 skipped)**. Note: the runner prints one alarming `failed command: … test-host-bills …` line per invocation, then reports `test-host-bills 1213 pass, 4 skip` and a clean summary; this appears to be a pre-existing runner quirk unrelated to this change.

`lib/mlx-src` restored (`rm -f lib/mlx-src && mkdir -p lib/mlx-src`) before commit, per instructions.
