# Sushi 1.10.0 — MCP Board Expansion & Non-Hacky Refactor Design

**Target Release:** Sushi `1.10.0` (strictly out of `1.9.3` feature freeze)  
**Development Branch:** `origin/feat/msgboard` (branched from `main` @ `ca89aa06a`)  
**Current MCP Footprint:** `src/mcp/` = **17,863 LOC** across 7 files (`native_worker.zig` **6,588L**, `stdio.zig` **3,909L**, `http_server.zig` **2,233L**, `worker_pool.zig` **1,783L**, `board.zig` **1,320L**, `http_client.zig` **1,147L**, `worker_log.zig` **883L**) + `src/webui/js/board.js` (**2,610L**).

> [!IMPORTANT]
> **Why Refactor First?** `src/mcp/native_worker.zig` is already **6,588 LOC** and duplicates workspace confinement + file tools from `src/repl_tools.zig`, while `src/mcp/http_server.zig` maintains a 2nd hand-rolled HTTP/1.1 parser. Bolting 90% auto-compaction, Fast Model routing, Read-only/Full-access enforcement, Pause/Resume, and the 260-word auto-namer directly onto `native_worker.zig` would turn it into an 8.5K-LOC monolith. **Phase 0 decomposes `src/mcp/` cleanly before Phase 1–4 land the 1.10.0 fleet features.**

---

## 1. Architecture Overview (Target 1.10.0 Module Graph)

```mermaid
flowchart TD
    UI["WebUI Board (board.js + create_modal + workers_table)"] --> HTTP["Main Server /api/board/* (http_routes.zig)"]
    MCP["External MCP Clients (stdio / :12347)"] --> Pool["mcp/worker_pool.zig"]
    HTTP --> Pool
    HTTP --> Board["mcp/board.zig"]
    HTTP --> Namer["mcp/namer.zig (260-word 10A..10Z)"]
    Pool --> Worker["mcp/native_worker.zig (thin actor loop)"]
    Worker --> SSE["mcp/sse_client.zig + Watchdog"]
    Worker --> Tools["mcp/worker_tools.zig (RO/RW Policy Gate)"]
    Tools --> WFS["src/workspace_fs.zig (shared w/ repl_tools.zig)"]
    Worker --> Comp["mcp/compactor.zig (90% Auto-Compact)"]
    Comp --> Fast["model_registry.resolveFastModel() (Headroom-Aware)"]
    Fast --> Reg["ModelRegistry + Billing Ledger"]
```

---

## 2. Phase 0 — Non-Hacky Structural Refactor (Zero Behavior Change)

Landed first on `feat/msgboard` so every 1.10.0 feature drops into clean, independently testable modules:

| Refactor Step | Source → Target | Why It Eliminates Hackiness |
|---|---|---|
| **0A. Shared `src/workspace_fs.zig`** | Deduplicate `native_worker.zig:424-1480` & `repl_tools.zig:72-1680` → `src/workspace_fs.zig` (`Policy{ allow_dotfiles, allow_create_parents }`, `openRegularFile`, `readFileRange`, `editFileExact`, `grepFiles`, `looksBinary`, `utf8Floor`) | One security boundary for symlink/TOCTOU/FIFO/path-traversal checks; removes ~1,500–2,000 duplicated LOC. |
| **0B. Split `native_worker.zig` (6,588L → ~1,200L)** | Extract `mcp/worker_types.zig`, `mcp/sse_client.zig` (HTTP/SSE stream + thinking watchdog), `mcp/worker_tools.zig` (tool policy gate + uniform head/tail output clipping), and `mcp/native_worker_test.zig` (move ~2,650L of inline tests out) | Clean ownership boundaries; adding `mcp/compactor.zig` & `mcp/namer.zig` requires zero surgery inside tool/SSE code. |
| **0C. Share `http_head.zig` in `mcp/http_server.zig`** | Reuse RFC 9112 request-head/framing validation from `src/http_head.zig` inside `mcp/http_server.zig` (keeping `wake_pipe` interruptible `poll` loop) | Eliminates drift between two raw-socket HTTP/1.1 parsers. |
| **0D. Split `src/webui/js/board.js` (2,610L)** | Keep buildless vanilla JS; split cleanly into `board_workers.js` (compact/table renderer), `board_create.js` (Create modal + presets), `board_log.js` (live log pane), and `board.js` (polling/composer orchestrator) | Prevents 4K-LOC single-file JS sprawl; keeps Node shell tests modular. |

---

## 3. Feature Specifications (Sushi 1.10.0 Minimal Functional Fleet)

### 3.1 Server-Level Optional Fast Model (Headroom-Aware Fallback)

- **Configuration Surface:**
  - CLI flag: `--fast-model <model-id>` (optional; unset = default to active/primary loaded model).
  - **Settings UI placement:** Normal Settings tab keeps ONLY a single **Enable / Disable MCP Board** switch. All agentic/board settings (**Fast Model**, **Default Auto-Compact %**, **Default Max Turns**, **Default Access Mode**, workspace root readout) live inside an **inline collapsible `⚙ Board Settings` pane** inside the Board tab (no modal pop-ups)!
  - Persisted in `model-settings.json` (`server.board.{enabled, fast_model, default_compact_pct, default_max_turns, default_access}`) + exposed in `GET /props` and `GET /api/board/workers` as:
    ```json
    "fast_model": {
      "configured": "Qwen4-35B-A3B-Sushi-STQ-4bpw",
      "active": "Qwen4-35B-A3B-Sushi-STQ-4bpw",
      "mode": "explicit_loaded" | "explicit_autoloaded" | "fallback_no_headroom" | "fallback_not_found" | "default_primary"
    }
    ```
- **Resolution & Headroom Contract (`model_registry.resolveFastModel(primary_id)`):**
  1. If `server.fast_model` is null/empty → return `primary_id` (`mode = .default_primary`).
  2. If `fast_model` is **already loaded** in `ModelRegistry` → return `fast_model` immediately (`mode = .explicit_loaded`, zero extra memory).
  3. If `fast_model` exists on disk → run a **non-evicting static-bill headroom check** (`canFitBesideLoaded` against `bills_ledger` budget minus currently committed primary model + KV/context reserve):
     - **Fits cleanly without evicting any loaded model** → lazy-load `fast_model` on first compaction (or optional eager preload) and return it (`mode = .explicit_autoloaded`).
     - **Insufficient headroom** → **NEVER evict the primary serving model!** Silently fall back to `primary_id` (`mode = .fallback_no_headroom`) and log a single info line.
  4. **Runtime eviction safety:** If a later user load evicts `fast_model`, the next `resolveFastModel` seamlessly falls back to `primary_id` with zero worker crashes.

---

### 3.2 Agent Context Management & 90% Auto-Compaction (`src/mcp/compactor.zig`)

- **Context Accounting (Per Worker):**
  - At spawn, query `/v1/models` (or `ModelRegistry` directly when hosted in-process) for the worker's bound model's `max_model_len` (`max_context_tokens`).
  - After every turn's SSE `usage.prompt_tokens` (or conservative char/3.5 fallback if a server omits usage), update:
    - `prompt_tokens`, `max_context_tokens`, `ctx_pct = (prompt_tokens * 100) / max_context_tokens`
    - `compact_threshold_pct` (default **`90`**, configurable `50..98`, `0` = off)
    - `compactions: u32`, `compacting: bool`, `last_compact_model: ?[]const u8`.
- **Two-Layer Context Protection:**
  1. **Prevent Single-Turn Blowouts (Before 90% Trigger):** Enforce uniform head+tail output clipping in `worker_tools.zig` (already `12 KiB + 12 KiB` on `bash`; extend cap to `grep` and large `read_file` results) so one runaway tool dump cannot jump from 65% → 115% context in a single turn.
  2. **90% Auto-Compaction + Manual Trigger (`POST /api/board/workers/compact` & MCP `agent_compact`):**
     - Triggers automatically between turns when `prompt_tokens >= (max_context_tokens * compact_threshold_pct) / 100` (and immediately on manual trigger or HTTP 400 context-overflow recovery).
     - **History Partition:** Preserve verbatim:
       - `messages[0]` (system prompt + pinned original user task brief)
       - The most recent `K = 2` completed assistant/tool turn pairs (capped at `<= 25%` of `max_context_tokens`).
     - **Summarization Call:** Send the middle slice (`messages[1 .. split]`) to `POST /v1/chat/completions` targeting `resolveFastModel(worker.model)` with `temperature = 0.1`, `thinking = "off"` (or minimum supported effort), `max_tokens = min(2048, max_context_tokens / 8)`, and a strict structured compaction prompt preserving:
       1. Current goal & constraints
       2. Files modified / created (exact paths)
       3. Key verified findings, line numbers, & test outputs
       4. Exact next step & open blockers
     - **Atomic Rewrite & Failure Fallback:** Replace `messages[1 .. split]` with a single structured `<compaction_summary>` message, increment `compactions += 1`, log a `compaction` event (`before_tokens -> after_tokens`, `model_used`, `elapsed_ms`) visible in the worker log viewer. If the compaction request fails or times out (30s cap), **never wedge the worker**: fall back to deterministic truncation of the oldest tool-result bodies while keeping system prompt + original goal + recent turns intact!
     - **Anti-Thrash Guard:** If two consecutive compactions occur within 2 turns (i.e., even compacted context exceeds 85%), emit a `@coordinator` board warning and pause the worker instead of burning GPU in an infinite compaction loop.

---

### 3.3 Curated 260-Word Auto-Namer (`src/mcp/namer.zig`)

- **Structure:** Exactly **260 curated lowercase ASCII words** — **10 words per letter `A` through `Z`** partitioned into **5 safe adjectives + 5 safe nouns per letter** (`130` adjectives × `130` nouns = **16,900** crisp, readable, non-offensive pairings):
  - Joining rule: `<word1>-<word2>-<seq>` where `<word1>` is drawn from the 130 adjectives (A–Z), `<word2>` from the 130 nouns (A–Z), and `<seq>` is a monotonic board-session counter starting at `1` (`1, 2, 3, ...`)!
  - Example outputs: `amber-falcon-1`, `honey-bee-2`, `lightning-maggot-3`, `cobalt-otter-4`, `velvet-quartz-5`.
  - **Safety guarantees:**
    - Every word matches `^[a-z]{3,10}$` (max combined `<w1>-<w2>-999` = 25 chars ≤ `MAX_AGENT_NAME_BYTES = 32`).
    - Zero reserved words (`all`, `coordinator`, `user`, `only`, `actives`, `idlers`).
    - Guaranteed collision-free against all active and previously spawned worker names in the session; monotonic suffix never reuses a killed worker's number.
  - **API:** `GET /api/board/namer/suggest` returns `{ "name": "honey-bee-2" }` (non-consuming preview; `spawn` atomically reserves & advances the counter if `name` is omitted or matches the suggestion).

#### Complete Curated 260-Word Table (10 per Letter: 5 Adjectives + 5 Nouns)

| Letter | 5 Adjectives (`word1`) | 5 Nouns (`word2`) |
|---|---|---|
| **A** | `amber`, `agile`, `arctic`, `astral`, `atomic` | `albatross`, `alpaca`, `anchor`, `ant`, `anvil` |
| **B** | `brisk`, `bronze`, `bright`, `bold`, `breezy` | `badger`, `beacon`, `bee`, `beetle`, `bison` |
| **C** | `cobalt`, `crisp`, `calm`, `clever`, `copper` | `camel`, `canyon`, `cedar`, `cobra`, `crane` |
| **D** | `daring`, `dusk`, `deft`, `dapper`, `dense` | `dingo`, `dolphin`, `dragon`, `drake`, `dune` |
| **E** | `eager`, `ember`, `emerald`, `even`, `exact` | `eagle`, `echidna`, `egret`, `elk`, `ermine` |
| **F** | `fierce`, `flint`, `frost`, `fleet`, `fluent` | `falcon`, `ferret`, `finch`, `fjord`, `fox` |
| **G** | `golden`, `granite`, `gentle`, `glint`, `grand` | `gecko`, `geyser`, `gibbon`, `glacier`, `gull` |
| **H** | `honey`, `hardy`, `hasty`, `hollow`, `humble` | `harbor`, `hawk`, `heron`, `hornet`, `husky` |
| **I** | `ivory`, `iron`, `icy`, `indigo`, `intact` | `ibex`, `ibis`, `iguana`, `impala`, `island` |
| **J** | `jade`, `jaunty`, `jolly`, `jagged`, `just` | `jackal`, `jaguar`, `jay`, `jelly`, `juniper` |
| **K** | `keen`, `kind`, `kinetic`, `khaki`, `knitted` | `kestrel`, `kiwi`, `koala`, `koi`, `komodo` |
| **L** | `lightning`, `lucid`, `lively`, `lunar`, `loyal` | `lemur`, `leopard`, `llama`, `lynx`, `maggot`* *(swap: `locust` at L, `maggot` at M!)* |
| **M** | `maple`, `misty`, `mighty`, `mellow`, `marble` | `maggot`, `magpie`, `manta`, `marmot`, `mink` |
| **N** | `nimble`, `noble`, `nordic`, `neat`, `nova` | `narwhal`, `newt`, `nebula`, `nest`, `numbat` |
| **O** | `obsidian`, `ochre`, `onyx`, `open`, `orbital` | `ocelot`, `octopus`, `orca`, `osprey`, `otter` |
| **P** | `plucky`, `polar`, `primal`, `prism`, `pure` | `panda`, `panther`, `pelican`, `pike`, `puffin` |
| **Q** | `quartz`, `quick`, `quiet`, `quirky`, `quaint` | `quail`, `quasar`, `quiver`, `quokka`, `quoll` |
| **R** | `rapid`, `ruby`, `rustic`, `radiant`, `rugged` | `rabbit`, `raccoon`, `raven`, `reef`, `robin` |
| **S** | `silver`, `solar`, `swift`, `steady`, `scarlet` | `salmon`, `seal`, `shark`, `sparrow`, `squid` |
| **T** | `timber`, `tidal`, `topaz`, `tidy`, `turbo` | `tapir`, `tern`, `tiger`, `toucan`, `turtle` |
| **U** | `ultra`, `umber`, `upbeat`, `urban`, `utmost` | `urchin`, `unicorn`, `upland`, `urial`, `umbra` |
| **V** | `velvet`, `vivid`, `valiant`, `vernal`, `vortex` | `viper`, `vole`, `vulture`, `valley`, `vessel` |
| **W** | `wild`, `winter`, `witty`, `woven`, `warm` | `walrus`, `wasp`, `weasel`, `whale`, `wren` |
| **X** | `xenon`, `xeric`, `xylem`, `xyloid`, `xanthic` | `xerus`, `xiphos`, `xolo`, `xenops`, `xenia` |
| **Y** | `yellow`, `young`, `yonder`, `yielding`, `yule` | `yak`, `yarrow`, `yeti`, `yew`, `yucca` |
| **Z** | `zephyr`, `zesty`, `zinc`, `zenith`, `zippy` | `zebra`, `zebu`, `zealot`, `zircon`, `zorilla` |

*(Count check: 26 letters × (5 adjectives + 5 nouns) = **130 + 130 = 260 words** exactly! Includes both `lightning` + `maggot` and `honey` + `bee` so `lightning-maggot-1` and `honey-bee-2` are natively producible!)*

---

### 3.4 Board `Create` Spawn API, Access Enforcement & Minimal Fleet Controls

#### New / Updated HTTP Endpoints (all `admin = true`, `CrossOriginGuard.always` in `src/http_routes.zig`)

| Method & Path | Purpose | Security / Contract |
|---|---|---|
| `GET /api/board/namer/suggest` | Preview next auto-generated `<adj>-<noun>-<n>` name | Read-only; does not burn sequence counter |
| `POST /api/board/workers/spawn` | Spawn a native worker from the Board UI | Validates `model` is currently loaded (or default loaded), enforces `access: "read_only" \| "full_access"` server-side (`read_only` strictly allows ONLY `read_file,grep,board_post,board_read`), confines `cwd` via `workspace_fs.confinePath`, optional `worktree: true` (full_access only, creates isolated worktree under `<root>/.sushi-worktrees/<name>`), accepts `prompt`, `max_turns` (`1..256`), `compact_threshold_pct` (`0` or `50..98`, default `90`), `thinking`, `preset` |
| `POST /api/board/workers/compact` | Trigger immediate manual compaction on worker `wid` | Non-destructive; wakes idle worker or queues compaction at end of active turn |
| `POST /api/board/workers/pause` | Cancel current generation without killing worker | Transitions to `.paused` (preserves full conversation history so user can `@steer`, compact, or resume) |
| `POST /api/board/workers/abort-all` | Emergency stop all active/paused workers | Single-click fleet kill switch |
| `POST /api/board/workers/delete` | Remove one ended/aborted worker (`wid`) or all ended/aborted workers (`target: "ended"`) from the pane | Refuses active/running workers (must Abort first); keeps board messages intact |
| `GET /api/board/workers` *(extended)* | Add `model`, `access_mode`, `cwd_rel`, `max_context_tokens`, `ctx_pct`, `compactions`, `compacting`, `last_compact_model`, `stall_sec` per worker + top-level `fast_model` object | Backwards-compatible additive JSON fields |

#### Board UI (`src/webui/js/board*.js`) Additions
1. **Board Header Bar (Zero Modal Pop-ups — Mutually Exclusive Inline Collapsible Panes):**
   - **`+ Create`** toggle button (expands inline **Create Worker** pane right below the header; disabled with tooltip if 0 models loaded).
   - **Fast Model** status chip (clicks toggle inline **`⚙ Board Settings`** pane; shows active compaction model + headroom fallback badge).
   - **`⚙ Board Settings`** toggle button (expands inline settings pane housing Fast Model selector, default Auto-Compact %, default Max Turns, default Access Mode, and `--mcp-root` readout — keeping the normal Settings tab strictly to a single Enable/Disable switch).
   - **`Abort All`** red button (when active workers > 0).
   - Workers subheader shows a subtle **`Clear Ended (N)`** button (only when finished/aborted agents > 0) to bulk-remove ended rows from the pane.
2. **Inline Collapsible `Create Worker` Pane (No Pop-up):**
   - **Model `<select>`:** Populated from `GET /v1/models` filtered to `loaded === true` (shows model ID + context window, e.g., `DeepSeek-V4.1-Flash-STQ-2.7bpw (128k)`).
   - **Access Toggle:** Segmented **Read-only** (`read_file, grep, board`) vs **Full-access** (`+ edit_file, bash`).
   - **Role Presets (3 chips):** *Coder (RW)*, *Reviewer (RO)*, *Researcher (RO)* — sets Access + concise system prompt addendum.
   - **Worker Name:** Pre-filled with auto-generated `adj-noun-N` + dice/reroll button + editable override.
   - **Task Prompt:** Textarea for the initial brief (auto-posted to board as `@<name>`).
   - **Collapsible Advanced:** Relative `cwd` inside workspace root, optional isolated git worktree checkbox (RW only), `max_turns` (default `96`), `compact_at` (default `90%`), `thinking` effort.
3. **Workers Table View (Table-Only — Compact Toggle Removed, 64×64 Pixel Worker Icons):**
   - **Table columns:** `Worker` (`64×64` pixel-art avatar + `@name` + `RO`/`RW` pill + `cwd` + stall badge if >120s on bash) · `Model` (shortened display name + full ID tooltip) · `State` · `Context` (`42k / 128k · 33%` bar, amber ≥75%, red ≥90%, compaction count `C:1`, inline `Compact` button) · `Turns` (existing live budget editor + `+32` / `+64 & Resume`) · `Actions` (`Pause` / `Abort` while active → switches to **`Delete`** once `aborted` or `done` so you can remove the agent directly from the pane).
   - **64×64 Pixel Avatars:** Bundled static 64×64 pixel-art sprite set (can be generated via Nano Banana 3) keyed by noun/name hash, with a deterministic 16×16 (`4×` crispEdges) pixel-creature SVG fallback so all 16,900 `adj-noun-N` combinations get an instant unique avatar with zero network calls and live preview inside the Create pane.

---

## 3.5 Minimal 2-Tool MCP Interface (`board` + `fleet`)

Collapses Sushi's current **10 separate board/worker MCP tools** (`board_post`, `board_read`, `board_wait`, `agent_spawn`, `agent_steer`, `agent_follow_up`, `agent_status`, `agent_log`, `agent_abort`, `agent_set_max_turns`) down to **exactly 2 tools** (~80% smaller tool-schema token footprint, clean privilege split):

| Tool | Audience | Actions | Parameters |
|---|---|---|---|
| **`board`** | **All members** (workers + coordinator) | `post`, `read`, `wait` | `action`, `text` (`post`, auto-routes `@name`/`@all`/`@only-actives`/`@only-idlers`), `since`, `limit`, `seqs` (`read`), `timeout_ms`, `mentions_only` (`wait`) |
| **`fleet`** | **Admin / coordinator ONLY** *(never exposed to workers)* | `status`, `models`, `spawn`, `steer`, `budget`, `compact`, `pause`, `abort`, `delete`, `log` | `action`, `prompt`/`name`/`model`/`access` (`read_only`\|`full_access`)/`cwd`/`worktree`/`max_turns`/`compact_at` (`spawn`), `target` (`<name\|wid\|all\|ended>`), `text`/`interrupt` (`steer`), `delta`/`max_turns`/`resume` (`budget`), `since`/`limit` (`log`) |

*(Legacy 10-tool names can optionally remain behind `--mcp-legacy-tools` for one release cycle, or be replaced directly in 1.10.0.)*

---

## 4. Phased Implementation Plan on `origin/feat/msgboard` (Post-1.9.3 Freeze)

| Wave | Scope on `origin/feat/msgboard` | Est. Size | Gate |
|---|---|---:|---|
| **M0** | **Refactor Foundation:** `src/workspace_fs.zig` + split `native_worker.zig` (`worker_types`, `sse_client`, `worker_tools`, `native_worker_test`) + `http_head` reuse in `mcp/http_server.zig` + modularize `board.js` | Net `-1,500` LOC | `lint`, `test-host`, `mcp` tests, WebUI Node tests, Neon-XHigh DeepReview |
| **M1** | **Fast Model + 90% Auto-Compaction:** `--fast-model` / `server.fast_model` + `model_registry.resolveFastModel()` (non-evicting headroom check) + `src/mcp/compactor.zig` + `POST /api/board/workers/compact` + MCP `agent_compact` | ~900 LOC | Host mock-server compaction + anti-thrash + fallback + headroom tests, Neon-XHigh DeepReview |
| **M2** | **260-Word Namer + Spawn/Pause/Abort-All/Prune APIs:** `src/mcp/namer.zig` + `POST /api/board/workers/{spawn,pause,abort-all,prune}` + server-side `read_only` enforcement + enriched `/api/board/workers` JSON | ~850 LOC | Host security (RO cannot invoke `edit_file`/`bash`, path traversal, CSRF/admin), namer uniqueness tests, Neon-XHigh DeepReview |
| **M3** | **WebUI Board Inline Collapsible `Create` & `Settings` Panes + Enriched Table View:** `board_create.js` + `board_workers.js` (Model/Mode/Ctx%/Compact/Pause/Abort/Delete/Clear-Ended + inline Board Settings pane) | ~750 LOC JS/CSS | WebUI Node tests + Playwright dark/light/compact/table visual verification, Neon-XHigh DeepReview |

---

## 5. Non-Goals (Keeping It Minimal)
- No persistent SQLite/database history across server restarts (in-memory ring buffer stays fast and simple).
- No complex DAG workflow editor in WebUI (coordination stays clean `@mention` messages on the board).
- No remote/multi-host worker execution (strictly workspace-confined local workers under `--mcp-root`).
