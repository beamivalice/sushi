# Web UI design (theme 2.0)

Design tokens, interaction invariants, and layout rules for the built-in Web UI (`src/webui/`, assembled and validated at build time by `build/webui_gen.zig` from `src/webui/manifest.json` → `src/webui.zig`). API contracts and page routes live in [server-http-apis](server-http-apis.md#chat-page-get--get-chat-get-dashboard-get-models-get-settings-get-downloads).

Guards: `build/webui_gen.zig` (build-time invariants) and `tests/test_webui_theme.cjs` (run by `tests/test_webui.sh`).

Index: [AGENTS.md](../AGENTS.md#docs-index).

## Core rules

- **Self-contained single HTML response**: assembled at build time with inline CSS, JS, logo, and DOMPurify 3.4.16 — zero framework, bundler, web font, or CDN. Page stays under 5 MiB (`tests/test_webui.sh`).
- **Five views in one shell**: **Dashboard** (`/`, `/dashboard`), **Chat** (`/chat`), **Models** (`/models` Installed | `/downloads` Available), **Settings** (`/settings`), and **Board** (`/board`).
- **CSS custom properties**: every color, duration, and easing lives in `:root` in `src/webui/styles.css`. Light and dark derive from the same tokens via `light-dark()`; `data-theme` (`system`, `day`, `night`, stored in `localStorage` `sushi-theme`) sets `color-scheme` only. Never rename existing tokens (charts and scripts depend on them); only add new ones.
- **Contrast**: text meets WCAG AA (4.5:1) on its surface in both themes; focus rings, status pairs (`--info`, `--ok`, `--warn`, `--err` on their `-soft` washes), and chart series meet 3:1 (4.5:1 for status text pairs, checked by `tests/test_webui_theme.cjs`).
- **Errors & refusals**: 400 and 503 messages render verbatim as the server wrote them (`refusalText`); generic recovery hints are added only for 404, 409, 429, or other 5xx (`tests/test_webui_admin.cjs`). Server-refusal toasts stay until dismissed (`stay: true`); other error toasts dismiss after 8 s, confirmations after 2.4 s.
- **Input validation**: Chat's Max tokens, Temperature, Top-p, Top-k, Min-p, and Thinking budget validate on input (`aria-invalid` + inline label message) and block Send; Settings and Models integer fields accept digits only (no `1e3`), and `ctx_size < 256` is refused (`tests/test_webui_chat.cjs`, `tests/test_webui_admin.cjs`).
- **Thinking budget box**: fills from the selected effort word's cap (`dataset.auto`) and updates on saved cap changes unless the user typed an override. Emptied, it sends no budget and shows `<cap> (level cap)`, `"no cap"`, or `"off"` (`tests/test_webui_effort.cjs`).
- **Numbers & sizes**: token counts format via `adminTokens` (`8,192`, `974.8k`, `1M`, base-1000). Pack sizes use two consistent names: **in-memory size** (`bytes_on_disk`: `*.safetensors` billed into RAM, excluding SSD-read Engram tables) and **full weight size** (`bytes_total`: all pack files including `ngram_table.bin`). List lines (`adminSizeLine`) show `X GiB in memory · Y GiB total` when total exceeds in-memory by >5% (streaming packs show total only; `tests/test_webui_admin_ui.cjs`).
- **URL safety**: release notes accept absolute `http(s):` URLs only. Chat attachments accept base64 `image/{png,jpeg,webp,gif,bmp}` data URLs and same-origin `http(s):` URLs; cross-origin URLs are dropped (`tests/test_webui_chat.cjs`).
- **Chat message actions & scroll**:
  - User messages offer **Edit** (refills composer/images, shows `"Editing your message"` banner; Send truncates from that message; Cancel/Escape/chat switch restores the draft; `tests/test_webui_chat.cjs`).
  - Assistant messages offer **Fork** when idle (copies through that reply and its tool results into `<title> (fork)` without stacking `(fork)`, preserving folder and Edit state; `tests/test_webui_tools.cjs`).
  - **Always allow** chip (`#alwaysAllowButton`) appears beside `#toolsButton` and `#editButton` only when Tools is on, tracks `toolSession.alwaysScope` for `(folder, edit)`, syncs with the approval modal, and resets when Tools/folder/Edit changes. Outbound `fetch_url`/`view_image` to non-allowlisted hosts after local file reads always prompt per call (`tests/test_webui_tools.cjs`).
  - Streaming containers auto-scroll only when the reader is already at the bottom before growth (`tests/test_webui_chat.cjs`).
  - Model picker follows the loaded model (or `sushi-last-loaded`), otherwise displays `"Choose a model"` — never guesses an unloaded model.
- **State freshness (`Store`)**: each server feed uses a monotonic `Store` (`seq`, `applied`, `text`, `value`, `error`); out-of-order responses are dropped, failed reads keep the last good value, and mutations (`modelStore.act`, Rescan, Save, Remove, Clear) call `invalidate` on affected stores.
  - `/v1/models` owns the model list; `/v1/settings` overlays settings. Before loading an unloaded model, Models queries `GET /v1/models/load-preview` (non-fatal fallback) to preview co-residence fit, donor headroom cede, idle unloads, or active-request blocks (`adminLoadPreviewNote`, `tests/test_webui_admin.cjs`).
  - Finished downloads poll (`landed`: 6 polls, 1 s apart) until the pack's folder appears in `/v1/models` (or its update clears; `tests/test_webui_downloads.cjs`).
  - Chat's SSD cache meter reads `/props?model=<id>` (`readPrefixCache`, `syncPrefixCache`) on model/load changes and after turns, clears, or cache-size saves (`tests/test_webui_prefix_cache.cjs`).
  - Destructive actions (skip memory check, disabling/clearing caches) prompt via `confirmAction`.
  - API-key overlay is modal only while 401 is active; keys persist in `localStorage` (`sushi-api-key`, or `sessionStorage` when Remember is unchecked), non-silent 401s clear a rejected stored key and re-prompt, the first authorized response on the triggering route hides it, and stale 401s from pre-key requests never reopen it.

## Palette

Neutrals are warm in light mode and cool in dark mode (`src/webui/styles.css`):

| Token | Light | Dark | Use / contrast |
|---|---|---|---|
| `--bg`, `--surface`, `--surface-2`, `--surface-3` | `#f7f5f2` `#ffffff` `#f1eeea` `#e8e4de` | `#0f1115` `#16191f` `#1d2129` `#262b35` | Page, cards, wells |
| `--text` | `#1d1b19` | `#eceef1` | Primary text (17.2 / 15.1 on surface) |
| `--text-2` | `#5c5752` | `#a9b0bc` | Secondary text (6.2 / 7.4 on surface-2) |
| `--text-3` | `#6b645e` | `#8a93a1` | Muted text / defaults (5.0 / 5.2 on surface-2) |
| `--accent` (salmon, text-safe) | `#b3452a` | `#ffa286` | Text & icons (4.8 / 8.3 on surface-2) |
| `--accent-fill` (light salmon) | `#f4896b` | `#ff9c7e` | Primary fills under `--on-accent-fill` |
| `--on-accent-fill` | `#3d1408` | `#2b1209` | Ink on accent fills (6.6 / 8.6) |
| `--accent-soft` | `#fdeee8` | `#3a231c` | Selected rows and conversations |
| `--focus` | `var(--accent)` | `var(--accent)` | Focus rings (5.5 / 9.0 on surface) |

- **Salmon restraint**: aside from the logo, salmon appears only on primary buttons/Send, focus rings, the active tab icon, composer focus edge, selected rows (wash + 3 px edge), unsaved/new-pack dots, the chat SSD meter, and chart series `--c1`.
- **Charts**: `--c1` (`#dc5a36` / `#ff9c7e`, decode/clock/footprint), `--c2` (`#1971c2` / `#5aa9f0`, prompt/blue), `--c3` (`#2f9e44` / `#63c27a`, green), `--c4` (`#7048e8` / `#a08bf5`, violet); `--chart-grid` (`--surface-2`), `--chart-axis` (`--text-2`), `--chart-ref` (`--warn`, dashed ceilings/restarts). Tooltips (`#tip` and `#dashTip`) share `--tip-bg`, `--tip-border`, `--tip-text`, `--tip-muted`.

## Motion and logo

| Token | Value | Use |
|---|---|---|
| `--dur-1` | `120ms` | Hover, press, color, tooltip in/out |
| `--dur-2` | `180ms` | View cross-fade, menus/dialogs (`pop-in`), toasts, status dots |
| `--dur-3` | `240ms` | Drawers, Installed/Available thumb, meters, theme cross-fade |
| `--ease-out` | `cubic-bezier(.2, .8, .2, 1)` | All transitions |

- Views cross-fade via opacity only (no layout shift). Explicit theme picks add `theme-fade` on `<html>` for 300 ms; first paint and OS changes do not.
- `prefers-reduced-motion: reduce` sets `--dur-1`/`2`/`3` to `0s` and disables animations/spinners.
- Dashboard canvas motion routes through `eased` (400 ms scale easing, active polls only, jumps under reduced motion or hidden tabs; `tests/test_webui_dashboard.cjs`). Tile numbers never animate/count up.
- **Logo**: single inline 96 px WebP (`LOGO`) rendered on `img.mark` (top bar, empty chat, API-key card) and favicon. Server state belongs to the status dot, not the logo.

## Tooltips and copy rules

- **Single tooltip component (`#tip`, `role="tooltip"`)**: bound via `data-tip` (plain text, `\n` line breaks) and optional `data-term` (appends muted `Technical name: …` line). Opens after 400 ms hover (immediately on focus-visible, touch, or tip-to-tip moves); dismisses on leave, blur, Escape, click, scroll, resize, or shortcut. Positioned above anchor (below near top bar; left inside `data-tip-side` containers), clamped 8 px inside viewport. Focusable non-controls take `tabindex="0"` and `.tip-u`.
- **Plain-language copy**: prefer user-facing terms (Generation speed, Prompt cache, KV cache precision, Vision) over internal jargon; keep technical keys/flags in `data-term`. Use **"generation"** (Generation speed, Generating, Generated) for token output — never "reply" for speeds/counts/states (`RETIRED_REPLY` guard in chat, dashboard, and `sushibar` tests).
- **Consistent labels**: chart titles match their picker labels (`chartAudit` in `tests/test_webui_dashboard.cjs`); request phases read `Reading prompt` / `Generating` / `Cached` (`Waiting` when queued only); prompt read progress formats via `readMeterText` (`4% (est. 26 s)`, `4% (est. 3:10)`, `4% (est. > 1 h)`, or `4%`). Native `title` is reserved for truncated text/paths/messages and icon buttons.

## Model settings controls

- **Streaming budgets & live stacked memory-bill bar (`src/webui/js/models.js`, `src/webui/js/admin.js`, `src/webui/styles.css`)**:
  - **Memory & SSD Streaming** Quick settings expose **Memory budget (GiB)** (`memory_budget_gb`), **Weight budget (GiB)** (`weight_budget_gb`, `0.1..512.0` in `0.1` GiB steps), and `expert_cache_bias` (7-segment bar: `Off | Very low | Low | Medium | High | Max | Auto`, unified across all 4 MoE arches); legacy whole-GiB `ssd_budget_gb` lives in tuning.
  - **Real-time validation (`syncBudgetErrors`)**: enforces `W <= M` across editable inputs and launch-locked flags, refuses setting `weight_budget_gb` alongside `ssd_budget_gb` (`aria-invalid`, Save blocked), and decouples launch locks (`--memory-budget-gb` locks only `memory_budget_gb`, while `--weight-budget-gb` and `--ssd-budget-gb` cross-lock each other).
  - **Migrate to Weight budget (`migrateSsdBudget`)**: when a valid unlocked legacy `ssd_budget_gb` is saved without `weight_budget_gb` and satisfies `W <= M`, offers an atomic 1-click **Migrate to Weight budget** button (`POST /v1/settings` `{ weight_budget_gb: N, ssd_budget_gb: null }`); falls back to **Remove legacy ssd_budget_gb** when `W > M` or `weight_budget_gb` is already set.
  - **Live stacked graphic memory-bill bar (`.budget-split-card`, `computeBudgetSplitSummary`)**: updates live on input/settings changes across four tones (`data-tone`):
    - `live` (green wash, ready model whose `/v1/settings` `streaming_plan` matches effective budgets): 3-segment stacked bar — **Resident weights & scratch** (`--c2`), **Expert cache (`slots/total`)** (`--c4`, non-resident loads), and **KV & prefill (`chunk N`)** (`--c3`), plus optional unallocated budget (`--text-3`) and `Live · slots · chunk · ctx` meta.
    - `plan` (blue wash; amber `data-overflow="true"` above GPU limit): dual `M + W` split (`≤ W` weights + cache / `≥ M - W` KV & prefill chunks), `M`-only auto-sized bar against GPU limit, or `W`-only bar showing remaining GPU headroom (with a red overflow segment if `W` exceeds the GPU limit).
    - `hint` (dashed neutral card): shown when neither budget is set on an unloaded streamable model, comparing `bytes_on_disk` against the GPU limit.
    - `error` (red wash): `W > M` conflict bar showing Memory budget (`--c2`) plus a red `+over` overflow segment (`--err`).
  - Guards: `tests/test_webui_models.cjs`, `tests/test_webui_admin_ui.cjs`.
- **Vision & Dynamic Vision (`Models → Capabilities & Engine`, hero pill, Dashboard tooltip)**: `vision_dynamic` (`defaultOn: false`) sits directly under `vision` in `DOMAINS.runtime.quick`, staying visible but disabled when `Vision` is off or the model is text-only (preserving **Remove saved value** and launch-flag locks via `--vision-dynamic` / `--no-vision-dynamic`). Ready dynamic models display `Vision · Dynamic (0 B at rest, X GiB on image)` (or `Dynamic (X GiB active)` while attached) in the Models hero pill and Dashboard memory tooltip (`tests/test_webui_models.cjs`, `tests/test_webui_admin_ui.cjs`, `tests/test_webui_dashboard.cjs`).
- **Prompt cache (`GROUP_OF` `"Prompt cache"`)**: `prefix_cache_disk_gb` (whole GiB, `0` = off, empty inherits server default; live-resizes active SSD tiers) and `prefix_cache_mem_gb` (0.1 GiB steps, `0` = off, empty inherits server default), locked when `--prefix-cache-disk` / `--prefix-cache-mem` is set.
- **Engram & prefetch controls (Advanced → Memory & SSD Streaming)**: **Engram rows per table** (`engram_cache_rows`) renders a `<select>` dropdown showing planned decimal GB per option (filtering unsupported tiers via `limits.engram_cache_rows.choices`), paired with segmented **Keep Engram scales in RAM** (`engram_resident_scales`) on scaled tables ([Engram settings](usage.md#engram-settings)). DeepSeek Auto shows 2.2 GB for 4M rows + 1.5 GB resident scales on `>= 256 GiB` (0.57 GB for 1M rows + 0 GB disk scales below `256 GiB`); Hy4.1 Flash exposes `256K–8M` and Auto shows 0.84 GB for 1M BF16 rows or ~0.46 GB for `sym_i8_row` (0 GB below 48 GiB). **SSD read-ahead (%)** (`ssd_prefetch`) pairs a `0–100` numeric input with an **Auto** toggle button (`auto` starts at 65% and adapts to hit/waste rates).
- **Context vs `max_kv_tokens`**: a model save that would leave `ctx_size > max_kv_tokens` clamps `ctx_size` and notifies via toast (`adminContextWithinBudget`); when `--ctx-size` locks context, a lower `max_kv_tokens` is refused inline before POST.
- **Looped reasoning (experimental)**: shown only when `loop.supported` is true (loop-eligible Cooler architectures; hidden on unsupported packs):
  - Missing `/loop` adapter (`supported && !baked_available && !active`): inline download panel naming official repo/size/version with **Download loop adapter** (`POST /v1/models/loop/download`), live progress/SHA-256 verification, and disabled notice for read-only HF cache packs (`download_blocked_reason: "hf_cache"`).
  - Installed adapter or active `--loop` (`baked_available || active`): **Enable looped reasoning** (`loop`), **Pass depth** (`loop_depth`, `1..8`), **LoopCD ω** (`loop_cd_omega`, `0..4`, step `0.05`), **Reference pass** (`loop_cd_ref`, `prev`/`first`), and on `exit_supported` models (DeepSeek-V4.1 Cooler) **Adaptive early exit (%)** (`loop_exit_cos`, `95.0–100.0%` in `0.1%` steps, stored as `0.95..1`). Shows installed adapter version with **Check for update** (`POST /v1/models/loop/check`) or atomic **Update loop adapter** banner. Launch flags lock individual controls with **Set at launch** (`tests/test_webui_admin.cjs`, `tests/test_webui_admin_ui.cjs`).
- **Models folder**: chosen in the Models header (**Change folder…** opens `/v1/tools` browse on loopback, or accepts an absolute path; disabled under `--model-dir`). **+ HF cache** / **HF cache: On** toggles `server.hf_cache` with immediate rescan (locked under `--hf-cache`).

## Settings sections and Thinking effort card

Settings (`#viewSettings`) groups cards under five `.sec-h` headings:
- **GPU memory**: `#wiredCard` (live sysctl wire limits, refetched on window focus; `#wiredWarn` on boot-vs-live mismatch; `#wiredSet` `sudo sysctl` generator stored only in `localStorage` `sushi-wired-limit-mb`; `#marginSet` for `server.wired_margin_gib`).
- **Storage**: `#hfCacheCard` (`server.hf_cache`), `#cacheCard` (`server.prefix_cache_disk_gb`, `server.prefix_cache_mem_gb`, per-namespace cache table).
- **Inference**: `#effortCard` (Thinking effort tables), `#concurrencyCard` (`server.max_concurrent`, inherited and clamped per model).
- **Server**: `#portCard` (`server.port`), `#mcpCard` (`server.mcp_port`), `#requestCard` (`server.max_request_mb`), `#repliesCard` (`server.continue_after_thought`), `#memoryCard` (`server.skip_mem_preflight`), `#updatesCard` (`server.update_check`, `server.pack_update_check`), `#aboutCard`.
- **Advanced** (`#secAdvanced`, `.adv` — Advanced mode only): `#banScriptCard` (`server.ban_script`), `#kvOffloadCard` (`server.kv_offload`, `server.kv_offload_dir`).

**Thinking effort card (`#effortCard`)**:
- `.seg` tab per built family (`EFFORT_FAMILY_LABEL`: **Qwen3.8FN** `qwen4_exp`, **Qwen4** `qwen4_moe`, **DeepSeek** `deepseek_v41`, **Mistral 5** `mistral5`, **Hy4.1 Flash** `hy_v4_flash`), keyboard-navigable with arrows/Home/End.
- Six-row `.tbl` (`off`, `low`, `medium`, `high`, `xhigh`, `max`) with Offered checkbox, Sends control (word select or 1–100 box with 50/75/100 chips on DeepSeek), Cap box (`none` clears), and Default radio. Shipped defaults render in `--text-3` labeled `"default"`. Fold rows display `"same as <target>"`.
- Preview line beneath the table shows resolved request behavior and exact template output (`effortTemplateText`). Drafts clear only after refreshed settings land. Under `--think`, the Default column is locked to the flag's word and keeps that word offered (`tests/test_webui_effort_table.cjs`).

## Dashboard charts

Eleven half-width cards (`#dashCharts`, `src/webui/js/dashboard.js`) organized into four domains:

| Domain | Cards (`data-chart` id → title) |
|---|---|
| Speed & Latency | `prefill` (Prompt speed), `decode` (Generation speed), `requests` (Requests), `latency` (Request latency & health) |
| Hardware & Memory | `gpu` (GPU speed and load), `memory` (Memory), `bandwidth` (Effective memory bandwidth) |
| Prompt Cache & Volume | `cachereuse` (Prompt cache health), `length` (Prompt & output length) |
| Engine Accelerators | `specaccept` (Speculative drafting), `experts` (Expert streaming) |

- **Defaults**: Compact shows 4 cards (`prefill`, `decode`, `gpu`, `memory`); Advanced shows all 11 (`ADVANCED_OFF = []`). Stored preferences live in `localStorage` `sushi-dash:charts` (`{order, hidden}`); legacy ids from earlier 15-card layouts (`memsplit`, `specmodes`, `cachetok`, `ttft`, `e2e`, `ptok`, `otok`, `cachetiers`, `cachewrites`, `outcomes`, `serial`, `specrows`) migrate automatically via `migrateLayout`.
- **Chart rules**: one axis per chart; parts of a whole stack (`Requests`, `Memory`), with subsets drawn as a line over the stack; prompt series use `--c2`, generation `--c1`, waiting `--text-3`; empty cards show a single-line status (`"No request in this window yet"`).
- **Effective memory bandwidth (`bandwidth`, `#dashCBw`)**: plots `metrics_history.process` `eff_bw_mbps` (SI MB/s ÷ 1000 → GB/s) as a `--c3` green line with `gapZero: true` (idle gaps; empty status `"No generation activity in this window"`), anchored to a dashed `--chart-ref` ceiling at `gauges.soc_peak_mem_bw_gbps` when known. Tooltips show share of SoC peak and live `ssd_read_mbps` when expert streaming reads SSD. Represents estimated active weights + KV read per decode step (`decode_step_bytes_total / decode_step_ns_total`, not hardware DRAM counters), matching the Hardware & Memory **Eff. Mem BW** KPI tile (`#dashTBw`).
- **Live prompt speed (`prefill`, `#dashCCpre`)**: prefers active session progress (`liveSessionPrefillRate`: `(processed - cache) / time_ms`), falling back to `nextPrefillRun` so chunk-stepped updates never spike on 2 s boundaries or drop to 0 between chunks (`tests/test_webui_admin.cjs`). The Prompt speed chart plots that same live rate line (`--c2`, broken cleanly across idle gaps) underneath finished-request lollipop dots, showing the empty note only when both live samples and finished requests are absent (`tests/test_webui_dashboard_cards.cjs`, `tests/test_webui_dashboard.cjs`).
- **Expert streaming** reads `/metrics.json` `expert_stream` ([server-http-apis](server-http-apis.md#expert-stream-counters)): in-memory vs SSD-fetched routed experts, hit share, SSD read rate between polls, wait-time share, and cache bytes.

<a id="dashboard-config-mode"></a>
## Dashboard config mode

- Clicking **Charts** opens an inline picker above the grid and attaches a reorder strip to each card (drag via pointer events with `touch-action: none`, or ▲/▼ buttons).
- Boundary arrows (first card's ▲, last card's ▼) remain in the DOM with `aria-disabled` so keyboard focus is preserved; `markEnds` updates them on every move, toggle, and Reset.
- Pressing Escape closes the picker (unless a higher-priority handler such as an open tooltip consumed it), returns focus to **Charts**, and cancels any active drag (`chartPicker` in `tests/test_webui_dashboard.cjs`).
