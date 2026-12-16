# Web UI design (theme 2.0)

The rules the Web UI (`src/webui/`, assembled and validated at build time by `build/webui_gen.zig` and exported by `src/webui.zig`) follows to look like itself. What it does and which API it calls lives in
[server-http-apis](server-http-apis.md#chat-page-get--get-chat-get-dashboard-get-models-get-settings-get-downloads).
Guard: `build/webui_gen.zig` (build-time invariants) and `tests/test_webui_theme.cjs` (run by `tests/test_webui.sh`).

## Rules

- Served as one self-contained HTML response assembled and validated at build time (`build/webui_gen.zig` + `src/webui/manifest.json` -> `src/webui.zig`), with no framework, external bundler, web font or CDN; a design change keeps the assembled page growth small.
- Every colour, duration and easing is a custom property in the `:root` block. Light and dark come from the same token
  through `light-dark()`; `data-theme` (`system`, `day`, `night`, stored as `sushi-theme`) only sets `color-scheme`.
- Token names are a contract with the dashboard's charts and any branch that draws in the page: rename none; add new ones.
- Text keeps WCAG AA (4.5:1) on every surface it sits on in both themes; a focus ring or a chart line keeps 3:1.
- A 400 or 503 is shown as the server wrote it (`refusalText`): every refusal carries the actions for its own bound, one per line, so the page adds a generic action only to a 404, 409, 429 or other 5xx. Guard: `tests/test_webui_admin.cjs`.
- A number field never sends or saves a value its own label rules out: the chat's Max tokens, Temperature, Top-p, Top-k, Min-p and Thinking budget flag the field (`aria-invalid` and a message in its label) on input and hold Send; Settings and Models whole-number boxes take digits only (no `1e3`), and a context length under 256 tokens is refused. Guards: `typed generation setting` in `tests/test_webui_chat.cjs`, `tests/test_webui_admin.cjs`.
- The chat's Thinking budget box takes the picked effort word's cap; emptied, it sends no budget, so the request runs
  under that cap, and its placeholder names it ("2,048 (level cap)" on Qwen's low). It reads "no cap" only for a word
  without one, and "off" when thinking is off. A saved cap change reaches a box still holding the value the page
  filled in (`dataset.auto`); a value typed over it stays. Guard: `tests/test_webui_effort.cjs`.
- A token count reads one way everywhere (`adminTokens`: `8,192`, `974.8k`, `1M`, thousands not 1024s). A pack has two sizes, always so named: **in-memory size** (the `*.safetensors` the engine loads and bills, `bytes_on_disk`: Engram tables, read from the SSD, are left out) and **full weight size** (everything the pack holds, `ngram_table.bin` included, which is what Hugging Face downloads). A model's list line reads `76.1 GiB in memory · 194 GiB total` (`adminSizeLine`): what
  memory takes (held, once loaded), then the total when it is over 5% more; a pack that streams from the SSD shows its total only. Models shows both for an installed catalog pack, Available shows the full weight size and, for an installed one, the in-memory size. Guard: `Models and Available each name both sizes` in `tests/test_webui_admin_ui.cjs`.
- Release notes accept absolute HTTP(S) links only. Chat attachments from history, tools and the composer accept base64 PNG, JPEG, WebP, GIF or BMP data URLs and same-origin HTTP(S) URLs, including relative paths. These previews have no outbound approval prompt, so the UI drops cross-origin URLs. Guards: the two `URL safety` tests in `tests/test_webui_chat.cjs`.
- A user message offers Edit (a button in its tools, shown on hover, on the last answer and on keyboard focus): it refills the composer and its images, marks the message, and shows a status banner "Editing your message" with Cancel. Send cuts the chat from that message and answers the new text; Cancel, Escape in the composer or switching chats restores the draft and returns the cursor to the Edit button. Guard: `a user message can be edited and resent` in `tests/test_webui_chat.cjs`.
- An assistant message offers Fork (a button in its tools, hidden while streaming): it copies the conversation through that reply (including any tool results belonging to its `tool_calls`) into a new chat titled `<title> (fork)` (without stacking `(fork)`), carries over the current folder and Edit setting, and opens it (clearing any active message edit and composer draft). Guard: `Web UI forkChatAt` in `tests/test_webui_tools.cjs`.
- The chat composer's **Always allow** chip (`#alwaysAllowButton`) sits beside `#toolsButton` and `#editButton`, visible only while Tools is on (`hidden` when Tools is off). Toggling it sets or clears `toolSession.alwaysScope` for the active `(folder, edit)` scope and stays synced with the approval modal's **Allow always (session)** choice; turning Tools off, changing folder, or toggling Edit resets/updates it so the chip never lies about the active scope. Even while **Always allow** is on, outbound `fetch_url` and `view_image` requests to non-allowlisted external hosts after local files have been read still require explicit per-call approval (noted in the chip's tooltip). Guard: `tests/test_webui_tools.cjs`.
- A streaming box (the chat, the Thinking panel) follows new text only while the reader is at its bottom, measured before the text grows; a reader who scrolled up stays put. Guard: `Thinking panel follows` in `tests/test_webui_chat.cjs`.
- The chat never picks a model for the user from a guess: the picker follows the loaded model, else the one loaded last, else reads "Choose a model" and Send asks for a pick.
- Status text pairs (`--info`, `--ok`, `--warn`, `--err` on their `-soft` washes) keep AA in both themes; the theme test checks all four.
- An action that can hurt the machine asks first (`confirmAction`): skipping the memory check, turning the cache off, clearing caches.
- A failure message belongs to one attempt: the action clears it (`adminAttempt`) before it sends, so Load, Save and Retry show only what the new attempt returned, and a refused value never blocks the next Save (`adminSaveRefused`). Guard: `tests/test_webui_admin.cjs`.
- A server answer lives in one `Store` (`seq`, `applied`, `text`, `value`, `error`): freshness is decided per store, never
  per request, so a read that answers after a newer one is dropped before its ok or its error is looked at, a failed read
  keeps the last good value, and text and value are stored together once applied; each store applies on its own, and a
  note the page writes (a refused load) carries the `seq` of the read it outlives. `modelStore.act` owns its
  `invalidate` (models, settings, the chat's cache meter), so no caller has to remember it.
- One refresh rule: the server's latest answer owns what the page shows. An action that moves server state (Rescan, a
  Save, a Remove, a clear, a load) calls `invalidate`, which reads the stores it names again; no view keeps a copy of
  an answer an action has outdated. A failed load is the server's `error` for a failed model; the page's own
  `modelStore.failed` note exists only for a refusal, which the server keeps no record of, and goes on the next Save,
  Remove, Rescan or restart. The model list is `/v1/models`; `/v1/settings` only adds each model's settings. Before loading an unloaded model, the Models tab also reads `GET /v1/models/load-preview` (non-fatal fallback when unavailable) to show whether the load fits beside current residents, would trim donor headroom, would unload specific idle models, or is blocked by pinned active requests (`adminLoadPreviewNote` in `tests/test_webui_admin.cjs`). Guards: the
  load-failure, refusal-note and rescan scenarios in `tests/test_webui_admin_ui.cjs`.
  A finished download is listed by the server a moment after it reports it done, so the page asks again (`landed`, six
  answers, one second apart) until the model at the pack's folder is listed (never by the folder's name: a model's id may
  be `org/name`), and for an Update until its row stops offering one.
  Guard: the finished-download blocks in `tests/test_webui_downloads.cjs`.
  The chat's prompt-cache meter is the chat model's: it reads `/props?model=<id>` (`readPrefixCache`, the latest read
  wins; bare `/props` answers for the server's default model) when the picked model or its loaded state changes
  (`syncPrefixCache`) and after a reply, a clear, a cache-size save or a reload; with no model chosen there is no meter.
  Guards: the meter scenarios in `tests/test_webui_admin_ui.cjs`, `tests/test_webui_prefix_cache.cjs`.
  The API-key overlay is modal only while the server asks for a key: the first authorized answer from any request hides it, and a 401 judges only the key its own request carried (`api`), so a slow one sent before a key was entered never reopens it.

## Palette

Neutrals are warm in light and cool in dark. Contrast is against the surface the token is used on.

| token | light | dark | use, contrast |
|---|---|---|---|
| `--bg`, `--surface`, `--surface-2`, `--surface-3` | `#f7f5f2` `#ffffff` `#f1eeea` `#e8e4de` | `#0f1115` `#16191f` `#1d2129` `#262b35` | page, cards, wells |
| `--text` | `#1d1b19` | `#eceef1` | 17.2 / 15.1 on surface |
| `--text-2` | `#5c5752` | `#a9b0bc` | 6.2 / 7.4 on surface-2 |
| `--text-3` | `#6b645e` | `#8a93a1` | 5.0 / 5.2 on surface-2 |
| `--accent` (salmon, text-safe) | `#b3452a` | `#ffa286` | 4.8 / 8.3 on surface-2, 4.9 / 7.5 on accent-soft |
| `--accent-fill` (light salmon) | `#f4896b` | `#ff9c7e` | fills only, under `--on-accent-fill` |
| `--on-accent-fill` | `#3d1408` | `#2b1209` | 6.6 / 8.6 on the fill, 5.7 / 10.2 on its hover |
| `--accent-soft` | `#fdeee8` | `#3a231c` | selected rows and conversations |
| `--focus` | = `--accent` | = `--accent` | 5.5 / 9.0 on surface |

Status colours (`--info`, `--ok`, `--warn`, `--err` and their `-soft` washes) are unchanged from 1.x.

**Salmon is a hint, not a flood.** Beside the logo's own salmon it appears only in: the primary button and Send (light salmon fill, dark
ink in both themes), the focus ring, the current tab's icon, the composer's focus edge, selected rows (wash + 3 px edge),
unsaved and new-pack dots, the chat's SSD meter and the decode series (`--c1`). Headings, links, tiles and charts'
other series stay neutral or keep their status colour.

**Charts**: series `--c1` (salmon: decode, clock, footprint) `#dc5a36` / `#ff9c7e` (3.8 / 8.6 on surface), `--c2` blue,
`--c3` green, `--c4` violet; `--chart-grid` (= surface-2), `--chart-axis` (= text-2), `--chart-ref` (= warn, dashed
ceilings and restarts). Tooltips: `--tip-bg`, `--tip-border`, `--tip-text`, `--tip-muted`; the chart tooltip `#dashTip`
and the page tooltip share them.

## Motion

| token | value | for |
|---|---|---|
| `--dur-1` | 120 ms | hover, press, colour, tooltip in/out |
| `--dur-2` | 180 ms | view cross-fade, menus and dialogs (`pop-in`: fade + 4 px, scale .98), toasts, status dots |
| `--dur-3` | 240 ms | drawers, the Installed/Available thumb, meters, theme cross-fade |
| `--ease-out` | `cubic-bezier(.2, .8, .2, 1)` | everything |

- Views cross-fade by opacity only (no transform, so layout and measurements never shift). A theme the user picks
  cross-fades the colours (`theme-fade` on `<html>` for 300 ms); the first paint and a system change do not.
- `prefers-reduced-motion: reduce` sets the three durations to 0 and zeroes every transition and animation (spinners
  stand still), so no rule can forget it.
- Dashboard charts move only to show a change: bars, meters and histogram columns ease to a new value (`--dur-3`, the
  poll updates the nodes in place); a canvas chart's time axis slides to the newest sample and its scale eases to a new
  top over 400 ms, the gridlines keeping their round values. All canvas motion goes through one helper (`eased`), which
  moves only after a poll that brought activity (a request running, waiting or finished) and jumps under reduced motion
  or in a hidden tab, so an idle or background page draws no extra frame. Tile numbers never count up: a tile is read as
  an exact value. Guard: `dashboardV2` in `tests/test_webui_dashboard.cjs`.

## Logo

- One logo: the nigiri-on-Mac-Studio art (`LOGO`, an inline 96 px webp) on its white tile, set on every `img.mark`
  (top bar, empty chat, API-key card) and as the favicon. Theme 2.0 keeps it as it was; the server's state is the
  status dot's job, not the logo's.

## Model inference switches (Sushi Cooler)

- DeepSeek 4.1 Inference: a model page whose server `keys` list `ds41_cooler` shows a heading `.grp > h4` with one
  checkbox (`.chk`, outside the More settings fold): "Use Sushi's Cooler Engine instead of MLX", ticked by default,
  with a "Report an issue on GitHub" link (`https://github.com/beamivalice/sushi/issues/new`). A tick saves nothing (or
  keeps an explicit `true`), an untick saves `ds41_cooler: false`; like every model key it applies at the next load and
  the Reload callout follows `loaded_with`. `--ds41-mlx-engine` locks it unticked and names the flag; every
  DeepSeek pack on every Mac is served by Sushi Cooler, so the server never disables it. A key group is one entry in `GROUP_OF`.
- Qwen3.8 Inference: the same checkbox for `qwen_cooler`, under its own heading; `--qwen-mlx-engine` locks it. Each arch's
  Cooler key is offered only on that arch's models (`model_settings.Fit.cooler_setting`). Both Cooler opt-out controls
  (`ds41_cooler`, `qwen_cooler`) are temporary `1.x` legacy controls (through `1.9`) that will be removed in Sushi `2.0` when MLX is removed.
- Prompt cache (`GROUP_OF` `"Prompt cache"`): every model page shows `prefix_cache_disk_gb` (SSD prompt cache in whole GiB, `0` = off, empty inherits the server default; resizes a loaded model's active SSD tier at once) and `prefix_cache_mem_gb` (RAM prompt cache in GiB with up to 1 decimal place, `0` = off, empty inherits the server default) outside the More settings fold; `--prefix-cache-disk` and `--prefix-cache-mem` lock both the server controls and every model's own controls.

## Tooltips

- One component: any element with `data-tip="plain text"` shares the single `#tip` (`role="tooltip"`; the anchor gets
  `aria-describedby="tip"` while it shows). No HTML in a tip; `\n` breaks a line; `data-term="…"` adds the "Technical name" line.
- Opens on hover after 400 ms (at once when moving from one tip to the next, or on touch) and on keyboard focus at once
  (`:focus-visible`). The pointer may move onto it. Leaving both, blur, Escape (focus stays), a press, a scroll of its
  container, a resize or a shortcut close it.
- Placed above its anchor, below when the top bar is in the way, and beside it (left) inside a `data-tip-side` container
  such as the chat's settings column, whose fields stack; clamped 8 px inside the window; never over the anchor.
- Copy is for someone who is not an engineer: the visible label says what a thing does for the user in plain words
  (Generation speed, Prompt cache, tokens/s), and its `data-tip` says what it is, why it matters and a sensible value.
  Prefer the term users know from other LLM apps (prompt cache, speculative decoding, KV cache, vision) over an invented
  phrase; invent only when no common term exists.
  Where the full form would wrap and read worse (the eight-tile row), the short form (`tok/s`, Gen speed, sushibar's GEN TOK/S)
  is allowed; its tip spells it out.
  One concept, one label: a chart's name is the same in its title, its card and the Charts picker (guard: `chartAudit`),
  a request step reads Reading prompt / Generating / Cached in the Sessions chips and the compact status (which reads Waiting when requests are only queued), in sentence case.
  sushibar's menu uses the same words (GEN TOK/S, PROMPT TOK/S); its menu bar shows a prompt read as the fish filling green, with READ over its percentage beside it. The chat's
  read bar and the dashboard's read the measured percentage of the work and the estimate that counts down on the read carried between reports (`readMeterText`): `4% (est. 26 s)`, `4% (est. 3:10)`, `4% (est. > 1 h)`, `4%` with no estimate yet.
  Reply is no speed, length or state word: thinking and answer are the same generated tokens, so the page and sushibar say
  generation (Generation speed, Generating, Generated); "reply" stays only where it means the answer's text (guard:
  `RETIRED_REPLY` in the chat and dashboard tests, the retired list in sushibar's wording test).
  Anything renamed from an engineering term ends its tip with `Technical name: …` through `data-term` (a settings key
  adds its `model-settings.json` key and launch flag; a label that is already the common term, such as KV cache
  precision, keeps only the key and flag): the term is plain text in a muted child of `#tip`, never in a label.
- A tip adds what the screen cannot say in place: what a metric means, its unit, where the number comes from, what a
  setting does, what a pack needs. Never needed content, an action, or a repeat of visible text.
- An anchor must be focusable: buttons, inputs and labels already are; a tile, fact or table heading takes
  `tabindex="0"`. Text anchors carry `.tip-u` (dotted underline), non-control anchors get the help cursor.
- Where tips are: Compact/Advanced and the theme toggle; every dashboard tile (Compact and Advanced; Memory and Cache
  reuse keep their live `#dashTip`); every dashboard chart's title, the Sessions heading and columns, and the Every and
  Window selects; every bar row and cached-vs-computed column of the dashboard's charts (one Tab stop per card, the
  arrow keys move along it); the chat's Last request rows, its System prompt, Max tokens, Temperature, Top-p, Top-k, Min-p and
  Thinking budget fields, its context and sees-images badges and the conversation cache section; a model's facts (on
  disk, linked, in memory, max context, sees images, runs partly from SSD); every setting's label on Models and Settings
  and every Saved, Set at launch, Now, Next load and Next start badge; Rescan and Check again; the Available list's
  "Recommended for this Mac" and "Needs N GB" badges and a pack name that says bpw; the Settings cache table headings;
  the Thinking effort card's column headings, Offered boxes, a word's "same as" Sends and the DeepSeek preset chips.
- Guards: the keyboard-tooltip checks in `tests/test_webui_admin_ui.cjs` (every setting and badge) and
  `tests/test_webui_dashboard.cjs` `chartAudit` (every chart title and Sessions column); the `data-term` line in
  `tests/test_webui_theme.cjs`, and the renamed-label lists in the dashboard, chat, admin-ui and effort-table tests.
- Native `title` stays where a full value rides it (a cut-off model name, a path, a server message) and on icon buttons.

## Settings sections and the Thinking effort card

- Settings groups its cards under small uppercase section labels (`.sec-h`): GPU memory (`#wiredCard`: `#wiredNow` with the three wire limits as they read now, refetched when the window regains focus as after Terminal, `#wiredWarn` with a restart line while `iogpu` differs from the limit sushi started with, `#wiredSet` with the `sudo sysctl` wired-limit
  command: copy button, a MB box that defaults to the Mac's memory in GB less 4 and is saved in the browser under
  `sushi-wired-limit-mb`, never on the server, plus `#marginSet` for `server.wired_margin_gib`; hidden when the RAM is unknown), Storage (Model discovery for the opt-in
  Hugging Face Hub cache toggle `server.hf_cache`, and `#cacheCard` Prompt cache with SSD Assigned space `#cacheSet` for `server.prefix_cache_disk_gb` and RAM cache size `#cacheMemSet` for `server.prefix_cache_mem_gb`),
  Inference (Thinking effort `#effortCard` and Concurrency `#concurrencyCard` with `#concurrentSet` for `server.max_concurrent`; `#secInference` stays visible whenever either card is shown, and unloaded models on the Models tab inherit `server.max_concurrent` clamped to each model's `limits.max_concurrent.max` as their `Default (N)` placeholder), Server (port `#portCard`, HTTP requests `#requestCard` with request size limit `#requestSet`, Replies `#repliesCard` with `#thoughtSet` for `server.continue_after_thought`, Memory `#memoryCard` with `#memorySet` for `server.skip_mem_preflight`, automatic update checks `#updatesCard`, about `#aboutCard`).
- The models folder is chosen on the Models page: the header shows the folders in use, **Change folder…** opens the
  chat's folder picker (`/v1/tools` browse, so this Mac's page on a loopback bind; elsewhere a typed absolute path is
  taken as is), and **+ HF cache** / **HF cache: On** toggles `server.hf_cache` read-only with a live rescan (disabled
  with its tooltip when `--hf-cache` locks it at launch). A pick saves `server.models_dir` and rescans at once; **Use the default folder** clears it; a
  `--model-dir` launch leaves no Change button. Only a saved folder that is gone (a 404) opens on its nearest parent;
  one the server will not open (a macOS privacy block, its permissions, a file) opens on itself with the server's reason.
- A toast that carries the server's refusal (a load, an update and its result, a Models or Settings action) stays until dismissed
  (`toast(..., "err", { stay: true })`); any other error toast leaves after 8 s, a confirmation after 2.4 s.
- Models → Advanced → Memory & SSD Streaming shows [Engram controls](usage.md#engram-settings) for eligible tables.
  Each segment shows the planned decimal GB for this model. Changing the scale setting updates row costs
  to include or omit inline scales. DeepSeek Auto shows 0.57 GB for 1M rows and 0 GB for separate scales.
  **On (1.5 GB)** enables resident scales. Hy4 Auto shows 0.84 GB for 1M rows or 0 GB below 48 GiB. Off stores an explicit zero cap. Auto clears the saved value.
  A pinned launch flag locks only its own control.
- A model's page shows no GPU memory limit: Settings' GPU memory card is its one place.
- The Thinking effort card: a `.seg` tab row per family (`Qwen`, `DeepSeek`, `GLM`, `Hy4 Flash`; arrow keys, Home and End move between tabs), then a `.tbl` of
  the six words with Offered (checkbox), Sends (a select of the family's values — Qwen `low|medium|xhigh`, GLM `low|high|max`, Hy4 Flash `high|max`; DeepSeek a 1-100 box with 50/75/100
  chips), Cap (a box; blank keeps the default, `none` removes it) and Default (radio). Default values show in grey
  (`--text-3`) as the select's first option or the box's placeholder; the copy names the shipped value "default" and
  never "built-in". A word the family has no level for (`fold_to`) reads "same as xhigh" with the tip "Qwen has no max level, so
  max uses xhigh" (and similarly for GLM `medium`/`xhigh`); Hy4 Flash (`hy_v4_flash`) maps `low`/`medium` to `high` under 2048/16384 caps and `xhigh`/`max` to `max` without folds, previewing `` `reasoning_effort = ${sends} (the template adds no instruction line)` `` in `effortTemplateText`.
- The selected row (click or focus) takes the selected-row wash and 3 px accent edge; an edited row keeps the edge and
  a small "changed" tag. A preview line under the table shows what a request for the selected word gets, and the exact
  template text. The card lists only the families with a table. A row's error stays in its word cell (`role="alert"`) and its box turns `aria-invalid`; Save stays
  disabled until every row is valid. Badges: Saved (the file holds a change) and Now.
- A save drops the family's drafts only after the refreshed settings are in; a render between the POST and the answer (the
  model list lands first) would rebuild them from the old settings and show the old cap with Save still offered.
- Under `--think` the Default column is locked and checks the word the flag serves (a save still writes the file's own
  default), and that word must stay offered, as the server requires.

- A model save that would leave `ctx_size` above `max_kv_tokens` lowers the context to the budget and says why in its
  toast, never refuses (`adminContextWithinBudget`); the API refuses the same save by name. A `ctx_size` a launch flag
  locks is never written: a budget below `--ctx-size` is refused on the `max_kv_tokens` row before the POST, in the
  server's words.
- **Looped reasoning (experimental)** (Models tab, per-model settings): rendered as its own **Looped reasoning (experimental)** group whenever
  `loop.supported` is true (from `props.settings.loop`, `/v1/settings` `models[].loop`, and `/v1/models` `meta.loop`), and hidden completely in both Compact
  and Advanced views for unsupported architectures or legacy MLX packs/loads (e.g. affine-EXL3 Qwen3.8 packs or `--*-mlx-engine` / `*_cooler: false`).
  - **Missing `/loop` adapter** (`supported && !baked_available && !active`): shows an inline download panel naming the official adapter repo, size, and latest version with a **Download loop adapter** button (`POST /v1/models/loop/download`), live download/SHA-256 verification progress, error/retry handling, and automatic reveal of the loop controls once installed (without reloading the page). Models living in the read-only Hugging Face Hub cache (`download_blocked_reason: "hf_cache"`) disable the button with an inline explanation.
  - **Installed `/loop` adapter or active `--loop` load** (`baked_available || active`): renders **Enable looped reasoning** (`loop`, Default (Off) / On / Off), **Pass depth** (`loop_depth`, `1..8`, showing the
  `Trained for N passes` hint and `Default (N trained)` placeholder when `trained_passes > 1`), **LoopCD ω**
  (`loop_cd_omega`, `0..4`, step `0.05`), **Reference pass** (`loop_cd_ref`, `prev` / `first`), and—only on models where
  `loop.exit_supported` is true (DeepSeek-V4.1 on Sushi Cooler)—**Adaptive early exit (%)** (`loop_exit_cos`, edited as
  `95.0–100.0%` in `0.1%` steps, `Default (100% · Off)`, stored as `0.95..1`). Unlocked controls
  display the **Next load** badge (and offer **Reload now** when the loaded model's settings differ); launch flags
  (`--loop`, `--no-loop`, `--loop-depth`, `--loopcd-omega`, `--loopcd-ref`, `--loop-exit-cos`) lock the corresponding controls with the
  **Set at launch** badge and flag note. When `baked_available` is true, an inline status row reports the installed version (`Adapter installed in /loop · <version>`) with a **Check for update** action (`POST /v1/models/loop/check`), or transitions to an **Update loop adapter** banner (`<installed> → <latest>`) whenever a newer upstream adapter fingerprint is detected (with rollback-safe atomic swap on update). Guards: `tests/test_webui_admin.cjs` and `tests/test_webui_admin_ui.cjs`.

## Dashboard charts

- Fifteen half-width cards, two per row: Prompt speed | Generation speed, Requests | Response time, GPU speed and load |
  Memory, Prompt cache reuse | Prompt cache storage, Draft acceptance | Prompt and generated length, Request outcomes | Why
  requests weren't batched, Prompt cache writes | Tokens verified per round (DSpark and DFly2 only, hidden until picked), Expert
  streaming.
- Expert streaming reads `/metrics.json` `expert_stream` ([server-http-apis](server-http-apis.md#expert-stream-counters)):
  bars of the routed experts found in memory and read from the SSD, since the server started; its foot gives the share in
  memory and the SSD read rate between two polls (`expertStream`, none across a restart), the share of forward time spent
  waiting on the SSD and the cache size. A server that streams nothing says so in the card.
- One axis per chart: two measures of different scale get two charts (prompt and generation speed) or a common base (the GPU
  clock as a share of its top speed beside utilization). Parts of a whole stack, so the top edge is the total (Requests,
  Memory); a subset of a part is a line over the stack (answered together).
- Live Prompt speed prefers active session progress (`liveSessionPrefillRate`: `(processed - cache) / time_ms`), falling
  back to cumulative run tracking (`nextPrefillRun`) so chunk-stepped `inflight_prefill_tokens` updates never spike on
  2 s sample boundaries or drop to `0` between chunks (`tests/test_webui_admin.cjs`).
- Two series over the same buckets share one histogram, side by side per bucket (first and last token, prompt and
  generated length); a single share is a number, not a two-slice donut (Prompt cache reuse).
- Series colours follow the meaning across cards: prompt `--c2`, generated `--c1`; waiting is `--text-3`.
- An empty card says what it waits for in one line across its width ("No request in this window yet"), never a blank box.
- A merged card's picker name is its title without the unit; a stored choice that names a card it replaced reads as the
  merged card ([server-http-apis](server-http-apis.md#chat-page-get--get-chat-get-dashboard-get-models-get-settings-get-downloads)).

## Dashboard config mode

- The Charts button opens the picker and puts a strip on every chart: drag it, or use its ▲/▼. The arrow at either end
  of the shown order (first chart's ▲, last chart's ▼) is `aria-disabled` and drawn faded, not removed, so the focus
  stays on it; `markEnds` re-reads the ends after every move, tick and Reset.
- Escape anywhere on the page while it is open closes it and returns the focus to the Charts button, unless a key
  handler already took the Escape (an open tip closes first). Closing it, by Escape, Done or the button, ends a drag in
  progress: the marks go and the release drops nothing.
- Guard: `chartPicker` in `tests/test_webui_dashboard.cjs`.
