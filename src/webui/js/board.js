(() => {
  "use strict";

  const q = (id) => document.getElementById(id);
  const WAIT_TIMEOUT_MS = 25000;
  const WORKER_POLL_MS = 4000;
  const LOG_POLL_FAST_MS = 750;
  const LOG_POLL_IDLE_MS = 2500;
  const LOG_LIMIT = 200;
  const MAX_DOM_MESSAGES = 500;
  const MAX_DOM_LOG_ENTRIES = 500;
  const SPLIT_STORAGE_KEY = "sushi-board-split-pct";
  const SPLIT_DEFAULT_PCT = 52;
  const SPLIT_MIN_PCT = 30;
  const SPLIT_MAX_PCT = 70;
  const WORKERS_VIEW_STORAGE_KEY = "sushi-board-workers-view";
  const MAX_TURNS_TOPUP_LIMIT = 512;
  const LOG_CATEGORIES = [
    { id: "all", label: "All" },
    { id: "thinking", label: "Thinking" },
    { id: "tool", label: "Tool" },
    { id: "board", label: "Board" },
    { id: "assistant", label: "Assistant" },
    { id: "usage", label: "Usage" },
    { id: "lifecycle", label: "Lifecycle" },
  ];
  const VALID_LOG_CATEGORIES = new Set(["thinking", "tool", "board", "assistant", "usage", "lifecycle"]);
  const DELIVERY_MODES = [
    { value: "auto", label: "Auto", menuLabel: "Auto" },
    { value: "steer", label: "Steer", menuLabel: "Steer" },
    { value: "follow_up", label: "Follow-up", menuLabel: "Follow-up" },
    { value: "none", label: "Silent", menuLabel: "Silent (no wake)" },
  ];
  const DELIVERY_MODE_MAP = new Map(DELIVERY_MODES.map((m) => [m.value, m]));
  const MENTION_SKIP_TAGS = new Set(["CODE", "PRE", "A", "BUTTON", "SVG", "SCRIPT", "STYLE", "TEXTAREA", "INPUT"]);
  // All-lowercase Zig builtins & common CSS/doc @-tokens so un-backticked prose never gets false mention pills
  // (camelCase/PascalCase builtins like @Vector/@mulAdd/@floatFromInt are already excluded by lowercase-only matching).
  const NON_MENTION_BUILTINS = new Set([
    "abs", "as", "breakpoint", "call", "ceil", "clz", "cos", "ctz", "exp", "export", "extern",
    "fabs", "fence", "field", "floor", "fma", "import", "log", "max", "memcpy", "memset", "min",
    "mod", "panic", "prefetch", "reduce", "rem", "round", "select", "shuffle", "sin", "splat",
    "sqrt", "src", "tan", "trap", "trunc", "truncate",
    "media", "keyframes", "supports", "layer", "charset", "property", "scope",
    "deprecated", "override", "param", "return", "throws",
  ]);
  const BOARD_PURIFY_CFG = {
    IN_PLACE: true,
    USE_PROFILES: { html: true, svg: true },
    FORBID_TAGS: [
      "script", "style", "iframe", "object", "embed", "form", "img",
      "foreignObject", "animate", "animateMotion", "animateTransform", "set",
    ],
    ALLOW_DATA_ATTR: false,
    ADD_ATTR: ["target"],
  };
  const knownBoardAgents = new Set(["all", "only-actives", "only-idlers", "coordinator", "user"]);

  let active = false;
  let headSeq = 0;
  let boardClearGen = null;
  let seenSeqs = new Set();
  let waitAbort = null;
  let retryTimer = null;
  let loopGen = 0;
  let sending = false;
  let sessionSending = false;
  let stoppingTurn = false;
  let clearing = false;
  let offline = false;
  let workerTimer = null;
  let workersFetchGen = null;
  let logWorker = null;
  let logCategory = "all";
  let logHead = 0;
  let logSeenSeqs = new Set();
  let logGen = 0;
  let logTimer = null;
  let logAbort = null;
  let logFetchingGen = null;
  let coordOnline = null;
  let coordMentioned = false;
  let lastWorkers = [];
  let lastWorkerId = null;
  let inspectorCollapsed = false;
  let forceEmptyOpen = false;
  let splitPct = SPLIT_DEFAULT_PCT;
  let cancelSplitDrag = () => {};
  let deliveryMode = "auto";
  let deliveryMenuOpen = false;
  let workersView = "compact";
  let editingBudgetWorkerId = null;
  let editingBudgetDraft = "";
  const pendingBudgetWorkers = new Set();

  const panel = () => q("boardPanel");
  const isVisible = () => active && document.visibilityState === "visible";

  function clampSplitPct(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return SPLIT_DEFAULT_PCT;
    return Math.round(Math.min(SPLIT_MAX_PCT, Math.max(SPLIT_MIN_PCT, n)) * 10) / 10;
  }

  function loadSplitPct() {
    try {
      const raw = localStorage.getItem(SPLIT_STORAGE_KEY);
      if (raw !== null && raw.trim() !== "") return clampSplitPct(raw);
    } catch {}
    return SPLIT_DEFAULT_PCT;
  }

  function isNearBottom(node, threshold = 64) {
    return !!node && node.scrollHeight - node.scrollTop - node.clientHeight < threshold;
  }

  function applySplitPct(pct, { persist = false } = {}) {
    const feed = q("boardFeed");
    const sessBody = q("boardSessionBody");
    const feedPinned = isNearBottom(feed);
    const sessPinned = isNearBottom(sessBody);
    splitPct = clampSplitPct(pct);
    const workspace = q("boardWorkspace");
    if (workspace) workspace.style.setProperty("--board-split", `${splitPct}%`);
    const resizer = q("boardSplitResizer");
    if (resizer) resizer.setAttribute("aria-valuenow", String(Math.round(splitPct)));
    if (feed && feedPinned) feed.scrollTop = feed.scrollHeight;
    if (sessBody && sessPinned) sessBody.scrollTop = sessBody.scrollHeight;
    if (persist) {
      try { localStorage.setItem(SPLIT_STORAGE_KEY, String(splitPct)); } catch {}
    }
  }

  function pickDefaultWorker() {
    if (!lastWorkers.length) return null;
    if (lastWorkerId) {
      const prev = lastWorkers.find((w) => String(w.worker_id || w.name || "") === lastWorkerId);
      if (prev) return prev;
    }
    return (
      lastWorkers.find((w) => String(w.state || "") === "running") ||
      lastWorkers.find((w) => String(w.state || "") !== "exited") ||
      lastWorkers[0]
    );
  }

  function syncSplitState() {
    const drawer = q("boardLogDrawer");
    const emptyPane = q("boardInspectorEmpty");
    const resizer = q("boardSplitResizer");
    const workspace = q("boardWorkspace");
    const toggleBtn = q("boardSplitToggle");
    const drawerOpen = !!(drawer && !drawer.hidden);
    const showEmpty = !drawerOpen && ((lastWorkers.length > 0 && !inspectorCollapsed) || forceEmptyOpen);

    if (emptyPane) {
      emptyPane.hidden = !showEmpty;
      if (showEmpty) {
        const candidate = pickDefaultWorker();
        const titleNode = q("boardInspectorEmptyTitle");
        const subNode = q("boardInspectorEmptySub");
        const pickBtn = q("boardInspectorQuickPick");
        if (candidate) {
          const name = String(candidate.name || candidate.worker_id || "worker");
          if (titleNode) titleNode.textContent = "Select a worker to inspect its live stream";
          if (subNode) subNode.textContent = "Click any worker above to watch live tool calls, thinking, and steer directly.";
          if (pickBtn) {
            pickBtn.textContent = `Inspect @${name}`;
            pickBtn.hidden = false;
          }
        } else {
          if (titleNode) titleNode.textContent = "No active workers yet";
          if (subNode) subNode.textContent = "Once workers spawn via MCP, click any worker above to inspect its live stream here.";
          if (pickBtn) pickBtn.hidden = true;
        }
      }
    }

    const splitOpen = drawerOpen || showEmpty;
    const feed = q("boardFeed");
    const sessBody = q("boardSessionBody");
    const wasSplit = workspace ? workspace.classList.contains("is-split") : false;
    const feedPinned = wasSplit !== splitOpen && isNearBottom(feed);
    const sessPinned = wasSplit !== splitOpen && isNearBottom(sessBody);
    if (workspace) workspace.classList.toggle("is-split", splitOpen);
    if (resizer) resizer.hidden = !splitOpen;
    if (feed && feedPinned) feed.scrollTop = feed.scrollHeight;
    if (sessBody && sessPinned) sessBody.scrollTop = sessBody.scrollHeight;
    if (toggleBtn) {
      toggleBtn.setAttribute("aria-pressed", splitOpen ? "true" : "false");
      toggleBtn.classList.toggle("active", splitOpen);
      toggleBtn.title = splitOpen ? "Collapse worker stream split pane" : "Open side-by-side worker stream pane";
    }
  }

  function setStatus(tone, label) {
    const dot = q("boardStatusDot");
    const txt = q("boardStatusLabel");
    if (dot) dot.className = "dot" + (tone ? " " + tone : "");
    if (txt) txt.textContent = label;
  }

  function setFeedback(text, isError = false) {
    const node = q("boardFeedback");
    if (!node) return;
    node.textContent = text || "";
    node.classList.toggle("err", !!isError);
  }

  function setClearConfirmOpen(open) {
    const bar = q("boardClearConfirm");
    const btn = q("boardClear");
    if (bar) bar.hidden = !open;
    if (btn) btn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  function getDeliveryMode() {
    const trigger = q("boardDelivery");
    const raw = trigger?.dataset?.value || trigger?.value || deliveryMode;
    return DELIVERY_MODE_MAP.has(raw) ? raw : "auto";
  }

  function setDeliveryMenuOpen(open, { focusTrigger = false, focusIndex = null } = {}) {
    const trigger = q("boardDelivery");
    const menu = q("boardDeliveryMenu");
    const wrap = q("boardDeliveryWrap");
    const next = !!open && !offline && !(trigger && trigger.disabled);
    const wasOpen = deliveryMenuOpen;
    deliveryMenuOpen = next;
    if (menu) menu.hidden = !next;
    if (trigger) trigger.setAttribute("aria-expanded", next ? "true" : "false");
    if (wrap) wrap.classList.toggle("open", next);
    if (next && menu) {
      const opts = [...menu.querySelectorAll('.board-delivery-opt[role="option"]')];
      if (opts.length) {
        let idx = focusIndex;
        if (idx === null || idx < 0 || idx >= opts.length) {
          idx = opts.findIndex((o) => o.dataset.value === deliveryMode);
          if (idx < 0) idx = 0;
        }
        opts[idx]?.focus({ preventScroll: true });
      }
    } else if (!next && wasOpen && focusTrigger && trigger && !trigger.disabled) {
      trigger.focus({ preventScroll: true });
    }
  }

  function setDeliveryMode(value, { close = true, focusTrigger = false } = {}) {
    const mode = DELIVERY_MODE_MAP.get(value) || DELIVERY_MODES[0];
    deliveryMode = mode.value;
    const trigger = q("boardDelivery");
    const label = q("boardDeliveryLabel");
    const menu = q("boardDeliveryMenu");
    if (trigger) {
      trigger.value = mode.value;
      trigger.dataset.value = mode.value;
      trigger.setAttribute("aria-label", `Delivery mode: ${mode.menuLabel}`);
    }
    if (label) label.textContent = mode.label;
    if (menu) {
      for (const opt of menu.querySelectorAll('.board-delivery-opt[role="option"]')) {
        const selected = opt.dataset.value === mode.value;
        opt.setAttribute("aria-selected", selected ? "true" : "false");
        opt.classList.toggle("selected", selected);
      }
    }
    if (close) setDeliveryMenuOpen(false, { focusTrigger });
  }

  function setOffline(isOff, detail, { title = "MCP message board is off", tone = "warn", statusLabel = "Offline" } = {}) {
    offline = isOff;
    if (isOff) {
      cancelSplitDrag();
      stopWorkerPoll();
      stopLogPoll();
      setClearConfirmOpen(false);
      setDeliveryMenuOpen(false);
      editingBudgetWorkerId = null;
      editingBudgetDraft = "";
    }
    const clearBtn = q("boardClear");
    if (clearBtn) clearBtn.disabled = isOff || clearing;
    const sendBtn = q("boardSend");
    if (sendBtn) sendBtn.disabled = isOff || sending;
    const sessionSendBtn = q("boardSessionSend");
    if (sessionSendBtn) sessionSendBtn.disabled = isOff || sessionSending;
    const stopBtn = q("boardSessionStop");
    if (stopBtn) stopBtn.disabled = isOff || stoppingTurn;
    const splitBtn = q("boardSplitToggle");
    if (splitBtn) splitBtn.disabled = isOff;
    const deliveryBtn = q("boardDelivery");
    if (deliveryBtn) deliveryBtn.disabled = isOff;
    const offCard = q("boardOffline");
    const content = q("boardContent");
    if (offCard) offCard.hidden = !isOff;
    if (content) content.hidden = isOff;
    if (isOff) {
      const heading = q("boardOfflineTitle");
      if (heading) heading.textContent = title;
      const msg = q("boardOfflineDetail");
      if (msg && detail) msg.textContent = detail;
      setStatus(tone, statusLabel);
    }
  }

  function formatErrorBody(raw, fallback) {
    if (!raw) return fallback;
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed?.error === "string") return parsed.error;
      if (typeof parsed?.error?.message === "string") return parsed.error.message;
    } catch {}
    return raw.trim() || fallback;
  }

  function formatTime(tsMs) {
    if (!tsMs) return "";
    const d = new Date(Number(tsMs));
    if (Number.isNaN(d.getTime())) return "";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  }

  function insertMention(name) {
    const input = q("boardInput");
    if (!input || !name) return;
    const token = "@" + name + " ";
    const start = input.selectionStart ?? input.value.length;
    const end = input.selectionEnd ?? input.value.length;
    const before = input.value.slice(0, start);
    const after = input.value.slice(end);
    const pad = before.length > 0 && !/\s$/.test(before) ? " " : "";
    const next = before + pad + token + after;
    input.value = next;
    const caret = (before + pad + token).length;
    input.focus();
    input.setSelectionRange(caret, caret);
  }

  function isMentionName(name) {
    if (!name || !/[a-z]/.test(name)) return false;
    if (NON_MENTION_BUILTINS.has(name) && !knownBoardAgents.has(name)) return false;
    return true;
  }

  function makeMentionPill(name) {
    const pill = el("span", "board-mention" + (name === "all" || name === "only-actives" || name === "only-idlers" ? " all" : ""), "@" + name);
    pill.setAttribute("role", "button");
    pill.tabIndex = 0;
    pill.title = "Insert @" + name + " into composer";
    pill.addEventListener("click", () => insertMention(name));
    pill.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        insertMention(name);
      }
    });
    return pill;
  }

  function collectMentionTextNodes(node, out) {
    for (let child = node.firstChild; child; child = child.nextSibling) {
      if (child.nodeType === Node.TEXT_NODE) {
        if (child.nodeValue && child.nodeValue.includes("@")) out.push(child);
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        if (MENTION_SKIP_TAGS.has(child.tagName) || child.classList?.contains("board-mention")) continue;
        collectMentionTextNodes(child, out);
      }
    }
  }

  // Decorate lowercase `@name` roster mentions strictly outside `<code>`, `<pre>`, and `<a>`.
  function decorateMentions(root) {
    const textNodes = [];
    collectMentionTextNodes(root, textNodes);
    const re = /@([a-z0-9][a-z0-9_-]{0,31})/g;
    for (const textNode of textNodes) {
      const s = textNode.nodeValue || "";
      re.lastIndex = 0;
      let last = 0;
      let frag = null;
      let m;
      while ((m = re.exec(s)) !== null) {
        const at = m.index;
        const end = at + m[0].length;
        const name = m[1];
        const prevOk = at === 0 || !/[A-Za-z0-9_.+\-/]/.test(s[at - 1]);
        const nextOk = end >= s.length || (!/[A-Za-z0-9_(-]/.test(s[end]) && !(s[end] === "." && /[A-Za-z0-9_]/.test(s[end + 1] || "")));
        if (!prevOk || !nextOk || !isMentionName(name)) continue;
        if (!frag) frag = document.createDocumentFragment();
        if (at > last) frag.appendChild(document.createTextNode(s.slice(last, at)));
        frag.appendChild(makeMentionPill(name));
        last = end;
      }
      if (frag) {
        if (last < s.length) frag.appendChild(document.createTextNode(s.slice(last)));
        textNode.parentNode?.replaceChild(frag, textNode);
      }
    }
  }

  // Render Markdown via Sushi's DOM-node renderer, defense-in-depth sanitize via DOMPurify, then decorate @mentions.
  function renderBoardMarkdown(container, text, { mentions = false } = {}) {
    const s = String(text ?? "");
    const tmp = document.createElement("div");
    if (typeof renderMarkdown === "function") {
      tmp.appendChild(renderMarkdown(s, { allowImages: false }));
      if (window.DOMPurify?.isSupported) {
        DOMPurify.sanitize(tmp, BOARD_PURIFY_CFG);
      }
      // Restore trusted local SVG sprite icon on code-block copy buttons (DOMPurify strips <use> by design).
      for (const btn of tmp.querySelectorAll('.code-block .cb-actions button[aria-label="Copy code"]')) {
        if (!btn.querySelector("use")) btn.replaceChildren(icon("copy", 13));
      }
      for (const a of tmp.querySelectorAll("a[href]")) {
        if (!/^https?:\/\//i.test(a.getAttribute("href") || "")) a.removeAttribute("href");
        else {
          a.target = "_blank";
          a.rel = "noopener noreferrer";
        }
      }
    } else {
      tmp.appendChild(document.createTextNode(s));
    }
    if (mentions) decorateMentions(tmp);
    container.replaceChildren(...tmp.childNodes);
  }

  function buildMessageRow(msg) {
    const row = el("article", "board-msg");
    row.dataset.seq = String(msg.seq);
    const agentLower = String(msg.agent || "").toLowerCase();
    if (agentLower) knownBoardAgents.add(agentLower);
    if (!coordMentioned) {
      if (agentLower === "coordinator" || /(^|[^A-Za-z0-9_.])@coordinator(?![A-Za-z0-9_(-])/i.test(String(msg.text || ""))) {
        coordMentioned = true;
        updateCoordinatorBadge();
      }
    }

    const meta = el("div", "board-msg-meta");
    meta.appendChild(el("span", "board-seq num", "#" + msg.seq));

    const agentBtn = el("button", "board-agent", "@" + (msg.agent || "unknown"));
    agentBtn.type = "button";
    agentBtn.title = "Insert @" + (msg.agent || "") + " into composer";
    agentBtn.addEventListener("click", () => insertMention(msg.agent));
    meta.appendChild(agentBtn);

    const ts = el("time", "board-ts num", formatTime(msg.ts_ms));
    if (msg.ts_ms) {
      const d = new Date(Number(msg.ts_ms));
      if (!Number.isNaN(d.getTime())) ts.title = d.toISOString();
    }
    meta.appendChild(ts);

    const body = el("div", "board-msg-body board-md");
    renderBoardMarkdown(body, msg.text, { mentions: true });

    row.appendChild(meta);
    row.appendChild(body);
    return row;
  }

  function appendMessages(messages, { reset = false } = {}) {
    const feed = q("boardFeed");
    const empty = q("boardEmpty");
    if (!feed) return;

    const nearBottom = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 64;
    if (reset) {
      feed.replaceChildren();
      seenSeqs.clear();
      coordMentioned = false; // it is the only trace of a coordinator post
      updateCoordinatorBadge();
    }

    let added = 0;
    for (const msg of messages || []) {
      const seq = Number(msg.seq);
      if (Number.isFinite(seq) && seq > headSeq) headSeq = seq;
      if (seenSeqs.has(seq)) continue;
      seenSeqs.add(seq);
      feed.appendChild(buildMessageRow(msg));
      added += 1;
    }

    while (feed.children.length > MAX_DOM_MESSAGES) {
      const first = feed.firstElementChild;
      if (!first) break;
      seenSeqs.delete(Number(first.dataset.seq));
      first.remove();
    }

    if (empty) empty.hidden = feed.children.length > 0;
    if ((added > 0 || reset) && (nearBottom || reset)) {
      feed.scrollTop = feed.scrollHeight;
    }
  }

  function parseClearGen(value) {
    if (value === undefined || value === null || value === "") return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function formatChars(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return null;
    if (v < 1000) return String(Math.round(v));
    const k = v / 1000;
    return (k >= 10 ? Math.round(k) : Math.round(k * 10) / 10) + "k";
  }

  function loadWorkersView() {
    try {
      const raw = localStorage.getItem(WORKERS_VIEW_STORAGE_KEY);
      if (raw === "table" || raw === "compact") return raw;
    } catch {}
    return "compact";
  }

  function applyWorkersViewUi(mode) {
    const next = mode === "table" ? "table" : "compact";
    workersView = next;
    const card = q("boardWorkersCard");
    if (card) card.dataset.workersView = next;
    const toggle = q("boardWorkersViewToggle");
    if (toggle) {
      for (const btn of toggle.querySelectorAll("button[data-view]")) {
        const activeBtn = btn.dataset.view === next;
        btn.setAttribute("aria-pressed", activeBtn ? "true" : "false");
      }
    }
  }

  function setWorkersView(mode, { persist = true } = {}) {
    const next = mode === "table" ? "table" : "compact";
    if (next !== "table" && editingBudgetWorkerId !== null) {
      editingBudgetWorkerId = null;
      editingBudgetDraft = "";
    }
    applyWorkersViewUi(next);
    if (persist) {
      try { localStorage.setItem(WORKERS_VIEW_STORAGE_KEY, next); } catch {}
    }
    renderWorkers(lastWorkers, coordOnline);
  }

  function formatCompactTokens(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return null;
    if (v >= 1e6) return `${+(v / 1e6).toFixed(1)}M`;
    if (v >= 1e3) return `${+(v / 1e3).toFixed(1)}k`;
    return String(Math.round(v));
  }

  function formatAgeShort(tsMs) {
    const ts = Number(tsMs);
    if (!Number.isFinite(ts) || ts <= 0) return "";
    const sec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
    if (sec < 60) return `${sec}s`;
    if (sec < 3600) return `${Math.floor(sec / 60)}m`;
    if (sec < 86400) return `${Math.floor(sec / 3600)}h`;
    return `${Math.floor(sec / 86400)}d`;
  }

  function getWorkerTurnStats(w) {
    const turns = Number.isFinite(Number(w.turns)) ? Math.max(0, Number(w.turns)) : 0;
    const hasBurst = w.burst_turns !== undefined && w.burst_turns !== null && Number.isFinite(Number(w.burst_turns));
    const burst = hasBurst ? Math.max(0, Number(w.burst_turns)) : turns;
    const tb = Number(w.turn_budget);
    const mt = Number(w.max_turns);
    const budget = Number.isFinite(tb) && tb > 0 ? tb : (Number.isFinite(mt) && mt > 0 ? mt : 0);
    const maxTurns = Number.isFinite(mt) && mt > 0 ? mt : budget;
    const ratio = budget > 0 ? Math.min(1, Math.max(0, burst / budget)) : 0;
    const capped = budget > 0 && burst >= budget;
    const warn = budget > 0 && !capped && burst >= budget * 0.8;
    return { turns, burst, budget, maxTurns, ratio, capped, warn };
  }

  function formatFleetSummary(list) {
    if (!list.length) return "0 workers";
    let running = 0;
    let idle = 0;
    let errored = 0;
    let exited = 0;
    for (const w of list) {
      const st = String(w.state || "");
      if (st === "running") running += 1;
      else if (st === "idle") idle += 1;
      else if (st === "error") errored += 1;
      else if (st === "exited") exited += 1;
    }
    const parts = [`${list.length} ${list.length === 1 ? "worker" : "workers"}`];
    if (running) parts.push(`${running} running`);
    if (idle) parts.push(`${idle} idle`);
    if (errored) parts.push(`${errored} error`);
    if (exited) parts.push(`${exited} exited`);
    return parts.join(" · ");
  }

  function updateCoordinatorBadge() {
    const badge = q("boardCoordBadge");
    const dot = q("boardCoordDot");
    const stateEl = q("boardCoordState");
    if (!badge) return;
    const show = coordOnline !== null || coordMentioned;
    badge.hidden = !show;
    if (!show) return;
    const online = coordOnline === true;
    badge.classList.toggle("is-online", online);
    badge.classList.toggle("is-standby", !online);
    if (dot) dot.className = "dot " + (online ? "ok" : "off");
    if (stateEl) stateEl.textContent = online ? "online" : "standby";
    badge.title = online
      ? "Coordinator is online. Click to insert @coordinator into composer."
      : "Coordinator is on standby: posting @coordinator wakes it.";
  }

  function captureWorkerFocus() {
    const strip = q("boardWorkers");
    const ae = document.activeElement;
    if (!strip || !ae || !strip.contains(ae)) return null;
    if (ae.closest(".bw-budget-editor")) return null;
    const owner = ae.closest("[data-worker-id]");
    if (!owner || !owner.dataset.workerId) return null;
    const role = ae.dataset.focusRole || "pick";
    return { workerId: owner.dataset.workerId, role };
  }

  function restoreWorkerFocus(ref) {
    if (!ref) return;
    const strip = q("boardWorkers");
    if (!strip) return;
    const owner = [...strip.querySelectorAll("[data-worker-id]")].find((c) => c.dataset.workerId === ref.workerId);
    if (!owner) return;
    const target = owner.querySelector(`[data-focus-role="${ref.role}"]`) || owner.querySelector("button");
    if (target && typeof target.focus === "function") target.focus({ preventScroll: true });
  }

  function buildWorkerTooltip(w, wid, name, state, ts, activeTool, lastError, crashed, exitDetail) {
    const ptok = Number(w.prompt_tokens);
    const ctok = Number(w.completion_tokens);
    const cached = Number(w.cached_tokens);
    const hasPtok = Number.isFinite(ptok) && ptok > 0;
    const kvPct = hasPtok && Number.isFinite(cached) && cached > 0
      ? Math.min(100, Math.round((cached / ptok) * 100))
      : null;
    const pidSuffix = typeof w.pid === "number" && w.pid > 0 ? `, pid ${w.pid}` : "";
    let title = `Click to open @${name} live session (${wid}${pidSuffix}) · ${state}`;
    if (ts.budget > 0) {
      title += `\nTurns: ${ts.burst}/${ts.budget}`;
      if (ts.turns !== ts.burst) title += ` (${ts.turns} total)`;
    } else {
      title += `\nTurns: ${ts.turns}`;
    }
    if (activeTool) title += `\nTool: ${activeTool}`;
    if (state === "running") {
      const thinkPreview = typeof w.thinking_preview === "string" ? w.thinking_preview.trim() : "";
      if (thinkPreview) title += `\nThinking: …${thinkPreview}`;
    }
    if (hasPtok) {
      let tokLine = `\nTokens: ${formatCompactTokens(ptok)} in`;
      if (kvPct !== null) tokLine += ` (${kvPct}% cache)`;
      if (Number.isFinite(ctok) && ctok > 0) tokLine += ` · ${formatCompactTokens(ctok)} out`;
      title += tokLine;
    }
    if (lastError) title += `\nError: ${lastError}`;
    if (crashed) {
      title += ` · ${exitDetail}`;
      const stderr = typeof w.stderr_preview === "string" ? w.stderr_preview.trim() : "";
      if (stderr) title += `\n${stderr}`;
    }
    return title;
  }

  function openBudgetEditor(wid, initialBudget) {
    editingBudgetWorkerId = wid;
    editingBudgetDraft = String(initialBudget > 0 ? initialBudget : 96);
    renderWorkers(lastWorkers, coordOnline);
    const strip = q("boardWorkers");
    const inp = strip ? [...strip.querySelectorAll(".bw-budget-input")].find((elNode) => elNode.dataset.editWorkerId === wid) : null;
    if (inp) {
      inp.focus();
      inp.select();
    }
  }

  function closeBudgetEditor({ restoreFocusWid = null } = {}) {
    editingBudgetWorkerId = null;
    editingBudgetDraft = "";
    renderWorkers(lastWorkers, coordOnline);
    if (restoreFocusWid) {
      restoreWorkerFocus({ workerId: restoreFocusWid, role: "edit" });
    }
  }

  async function submitBudgetEdit(wid, name, rawValue, inputNode = null, applyBtn = null) {
    if (!wid || offline || pendingBudgetWorkers.has(wid)) return;
    const trimmed = String(rawValue ?? "").trim();
    const parsed = Number(trimmed);
    if (!trimmed || !Number.isInteger(parsed) || parsed < 1 || parsed > MAX_TURNS_TOPUP_LIMIT) {
      if (inputNode) inputNode.setAttribute("aria-invalid", "true");
      toast(`max_turns must be an integer between 1 and ${MAX_TURNS_TOPUP_LIMIT}`, "err");
      return;
    }
    if (inputNode) inputNode.removeAttribute("aria-invalid");
    if (applyBtn) applyBtn.disabled = true;
    try {
      const ok = await updateWorkerTurnBudget(wid, name, { max_turns: parsed, resume: false });
      if (ok && editingBudgetWorkerId === wid) {
        closeBudgetEditor({ restoreFocusWid: wid });
      }
    } finally {
      if (applyBtn) applyBtn.disabled = pendingBudgetWorkers.has(wid);
    }
  }

  async function updateWorkerTurnBudget(wid, name, payload) {
    if (!wid || offline || pendingBudgetWorkers.has(wid)) return false;
    pendingBudgetWorkers.add(wid);
    if (editingBudgetWorkerId !== wid) renderWorkers(lastWorkers, coordOnline);
    try {
      const resp = await api("/api/board/workers/max-turns", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ worker: wid, ...payload }),
      });
      const raw = await resp.text();
      if (resp.status === 403) {
        stopPolling();
        setOffline(true, formatErrorBody(raw, "MCP message board access is restricted."), {
          title: "Board access restricted",
          tone: "err",
          statusLabel: "Forbidden",
        });
        return false;
      }
      if (resp.status === 503) {
        stopPolling();
        setOffline(true, formatErrorBody(raw, "MCP message board is off (start with --mcp-port 12346)."));
        return false;
      }
      if (resp.status === 401) {
        setStatus("warn", "Locked");
        return false;
      }
      if (!resp.ok) {
        toast(formatErrorBody(raw, `Turn budget update failed (${resp.status})`), "err");
        return false;
      }
      const res = JSON.parse(raw);
      const target = lastWorkers.find((w) => String(w.worker_id || w.name || "") === wid);
      if (target) {
        if (typeof res.state === "string") target.state = res.state;
        if (typeof res.burst_turns === "number") target.burst_turns = res.burst_turns;
        if (typeof res.turn_budget === "number") target.turn_budget = res.turn_budget;
        if (typeof res.max_turns === "number") target.max_turns = res.max_turns;
        if (typeof res.turns === "number") target.turns = res.turns;
      }
      const nextBudget = res.turn_budget ?? res.max_turns;
      toast(
        res.resumed
          ? `Updated @${name} budget to ${nextBudget} & resumed`
          : `Updated @${name} turn budget to ${nextBudget}`,
        "ok",
      );
      if (isVisible()) {
        refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
        if (logWorker && logWorker.wid === wid && !q("boardLogDrawer")?.hidden) {
          startLogPoll({ reset: false });
        }
      }
      return true;
    } catch (err) {
      toast("Failed to update turn budget: " + (err?.message || err), "err");
      return false;
    } finally {
      pendingBudgetWorkers.delete(wid);
      if (editingBudgetWorkerId !== wid) renderWorkers(lastWorkers, coordOnline);
    }
  }

  function renderWorkersCompact(strip, list) {
    const frag = document.createDocumentFragment();
    for (const w of list) {
      const state = String(w.state || "unknown");
      const name = String(w.name || w.worker_id || "worker");
      knownBoardAgents.add(name.toLowerCase());
      const wid = String(w.worker_id || name);
      const crashed = state === "exited" && typeof w.exit_code === "number" && w.exit_code !== 0;
      const exitDetail = crashed
        ? (w.exit_code < 0 ? `signal ${Math.abs(w.exit_code)}` : `exit ${w.exit_code}`)
        : "";
      const lastError = typeof w.last_error === "string" ? w.last_error.trim() : "";
      const activeTool = state === "running" && typeof w.active_tool === "string" ? w.active_tool.trim() : "";
      const ts = getWorkerTurnStats(w);

      const card = el("div", "board-worker state-" + state + (lastError ? " has-error" : ""));
      card.dataset.workerId = wid;
      if (logWorker && logWorker.wid === wid) {
        card.classList.add("log-active");
        if (!logWorker.logPath && typeof w.log_path === "string" && w.log_path.trim()) {
          logWorker.logPath = w.log_path.trim();
          setLogPathDisplay(logWorker.logPath);
        }
      }

      const pickBtn = el("button", "board-worker-pick");
      pickBtn.type = "button";
      pickBtn.dataset.focusRole = "pick";
      pickBtn.title = buildWorkerTooltip(w, wid, name, state, ts, activeTool, lastError, crashed, exitDetail);
      pickBtn.addEventListener("click", () => {
        const lp = typeof w.log_path === "string" ? w.log_path : "";
        openLogDrawer(wid, name, lp, state, w);
      });

      const dot = el("span", "dot " + (state === "running" ? "ok" : state === "idle" ? "warn" : state === "error" ? "err" : "off"));
      pickBtn.appendChild(dot);
      pickBtn.appendChild(el("span", "board-worker-name", "@" + name));

      const turnText = ts.budget > 0 ? `${ts.burst}/${ts.budget}t` : `${ts.turns}t`;
      const turnCls = "board-worker-turns num" + (ts.capped ? " is-cap" : ts.warn ? " is-warn" : "");
      pickBtn.appendChild(el("span", turnCls, turnText));

      if (activeTool) {
        const toolTag = el("span", "board-worker-tool mono", activeTool);
        toolTag.title = activeTool;
        pickBtn.appendChild(toolTag);
      }
      if (lastError) {
        pickBtn.appendChild(el("span", "board-worker-err", "err"));
      } else if (crashed) {
        pickBtn.appendChild(el("span", "board-worker-err", exitDetail));
      }

      card.appendChild(pickBtn);
      frag.appendChild(card);
    }
    strip.replaceChildren(frag);
  }

  function populateWorkerNonEditorCells(tr, w, wid, name, state, ts) {
    const crashed = state === "exited" && typeof w.exit_code === "number" && w.exit_code !== 0;
    const exitDetail = crashed
      ? (w.exit_code < 0 ? `signal ${Math.abs(w.exit_code)}` : `exit ${w.exit_code}`)
      : "";
    const lastError = typeof w.last_error === "string" ? w.last_error.trim() : "";
    const activeTool = state === "running" && typeof w.active_tool === "string" ? w.active_tool.trim() : "";
    const flavor = typeof w.flavor === "string" && w.flavor.trim() ? w.flavor.trim() : "sushi";

    tr.className = "bw-row state-" + state + (lastError ? " has-error" : "") + (logWorker && logWorker.wid === wid ? " log-active" : "");

    // 1. Worker cell
    const workerTd = tr.querySelector('td[data-col="worker"]');
    if (workerTd) {
      const wrap = el("div", "bw-worker-cell");
      const btn = el("button", "bw-worker-btn");
      btn.type = "button";
      btn.dataset.focusRole = "pick";
      btn.title = buildWorkerTooltip(w, wid, name, state, ts, activeTool, lastError, crashed, exitDetail);
      btn.addEventListener("click", () => {
        const lp = typeof w.log_path === "string" ? w.log_path : "";
        openLogDrawer(wid, name, lp, state, w);
      });
      btn.appendChild(el("span", "dot " + (state === "running" ? "ok" : state === "idle" ? "warn" : state === "error" ? "err" : "off")));
      btn.appendChild(el("span", "bw-worker-btn-name", "@" + name));
      wrap.appendChild(btn);
      wrap.appendChild(el("span", "bw-flavor", flavor));
      workerTd.replaceChildren(wrap);
    }

    // 2. State & Activity cell
    const actTd = tr.querySelector('td[data-col="activity"]');
    if (actTd) {
      const cell = el("div", "bw-activity-cell");
      const stateLabel = crashed ? `exited · ${exitDetail}` : state;
      cell.appendChild(el("span", "bw-state-pill state-" + state, stateLabel));
      if (state === "running") {
        if (activeTool) {
          const toolChip = el("span", "bw-tool-chip mono", activeTool);
          toolChip.title = activeTool;
          cell.appendChild(toolChip);
        }
        const thinkPrev = typeof w.thinking_preview === "string" ? w.thinking_preview.replace(/\s+/g, " ").trim() : "";
        const streamCh = formatChars(w.streaming_chars);
        const thinkCh = formatChars(w.thinking_chars);
        if (thinkPrev) {
          const sn = el("span", "bw-snippet", thinkPrev);
          sn.title = thinkPrev;
          cell.appendChild(sn);
        } else if (streamCh) {
          cell.appendChild(el("span", "bw-snippet", `streaming ${streamCh} ch`));
        } else if (thinkCh) {
          cell.appendChild(el("span", "bw-snippet", `thinking ${thinkCh} ch`));
        } else if (!activeTool) {
          cell.appendChild(el("span", "bw-snippet is-muted", "working…"));
        }
      } else if (lastError) {
        const cleanErr = lastError.replace(/\s+/g, " ").trim();
        const sn = el("span", "bw-snippet is-err", cleanErr);
        sn.title = lastError;
        cell.appendChild(sn);
      } else if (state === "idle" && ts.capped) {
        cell.appendChild(el("span", "bw-snippet is-warn", "turn budget reached"));
      } else if (state === "idle") {
        cell.appendChild(el("span", "bw-snippet is-muted", "ready"));
      } else {
        cell.appendChild(el("span", "bw-snippet is-muted", "—"));
      }
      actTd.replaceChildren(cell);
    }

    // 4. Tools cell
    const toolsTd = tr.querySelector('td[data-col="tools"]');
    if (toolsTd) {
      toolsTd.textContent = String(w.tool_calls ?? 0);
    }

    // 5. Tokens cell
    const tokTd = tr.querySelector('td[data-col="tokens"]');
    if (tokTd) {
      const ptok = Number(w.prompt_tokens);
      const ctok = Number(w.completion_tokens);
      const cached = Number(w.cached_tokens);
      const hasPtok = Number.isFinite(ptok) && ptok > 0;
      const hasCtok = Number.isFinite(ctok) && ctok > 0;
      const kvPct = hasPtok && Number.isFinite(cached) && cached > 0
        ? Math.min(100, Math.round((cached / ptok) * 100))
        : null;
      const wrap = el("span", "bw-tokens-cell num");
      if (hasPtok || hasCtok) {
        const pStr = hasPtok ? formatCompactTokens(ptok) : "0";
        const cStr = hasCtok ? formatCompactTokens(ctok) : "0";
        wrap.appendChild(document.createTextNode(pStr));
        if (kvPct !== null) {
          wrap.appendChild(el("span", "bw-sep", "·"));
          wrap.appendChild(el("span", "bw-kv", `${kvPct}%`));
        }
        wrap.appendChild(el("span", "bw-sep", "·"));
        wrap.appendChild(document.createTextNode(cStr));
        let tip = `Prompt: ${Math.round(ptok || 0).toLocaleString("en-US")}`;
        if (kvPct !== null) tip += ` (${Math.round(cached).toLocaleString("en-US")} cached, ${kvPct}%)`;
        tip += `\nOutput: ${Math.round(ctok || 0).toLocaleString("en-US")}`;
        wrap.title = tip;
      } else {
        wrap.textContent = "—";
        wrap.classList.add("muted");
      }
      tokTd.replaceChildren(wrap);
    }

    // 6. Queue cell
    const queueTd = tr.querySelector('td[data-col="queue"]');
    if (queueTd) {
      const qs = Number.isFinite(Number(w.queued_steers)) ? Number(w.queued_steers) : 0;
      const qf = Number.isFinite(Number(w.queued_follow_ups)) ? Number(w.queued_follow_ups) : 0;
      const qNode = el("span", "bw-queue-cell num" + (qs > 0 || qf > 0 ? " has-queued" : ""), `S:${qs} F:${qf}`);
      qNode.title = `Queued steers: ${qs} · Queued follow-ups: ${qf}`;
      queueTd.replaceChildren(qNode);
    }

    // 7. Actions cell
    const actionsTd = tr.querySelector('td[data-col="actions"]');
    if (actionsTd) {
      const wrap = el("div", "bw-actions-cell");
      const mentionBtn = el("button", "bw-act-btn", "@");
      mentionBtn.type = "button";
      mentionBtn.dataset.focusRole = "mention";
      mentionBtn.title = `Insert @${name} into board composer`;
      mentionBtn.setAttribute("aria-label", `Insert @${name} into board composer`);
      mentionBtn.addEventListener("click", () => insertMention(name));
      wrap.appendChild(mentionBtn);

      if (state === "running") {
        const stopBtn = el("button", "bw-act-btn stop", "Stop");
        stopBtn.type = "button";
        stopBtn.dataset.focusRole = "stop";
        stopBtn.title = `Stop active turn for @${name} (keeps worker alive)`;
        stopBtn.setAttribute("aria-label", `Stop active turn for @${name}`);
        stopBtn.addEventListener("click", () => stopWorkerTurn(wid, name));
        wrap.appendChild(stopBtn);
      }

      const ageStr = formatAgeShort(w.last_event_ms);
      const ageEl = el("span", "bw-age num", ageStr || "—");
      if (w.last_event_ms) {
        const tStr = formatTime(w.last_event_ms);
        if (tStr) ageEl.title = `Last activity: ${tStr}`;
      }
      wrap.appendChild(ageEl);
      actionsTd.replaceChildren(wrap);
    }
  }

  function buildTurnsCellContent(wid, name, state, ts) {
    const cell = el("div", "bw-turns-cell");
    const top = el("div", "bw-turns-top");
    const readout = el("div", "bw-turns-readout");
    const isEditing = editingBudgetWorkerId === wid && state !== "exited";
    const isPending = pendingBudgetWorkers.has(wid);

    const turnTipParts = [];
    if (ts.budget > 0) turnTipParts.push(`Burst turns: ${ts.burst} / ${ts.budget}`);
    if (ts.turns !== ts.burst) turnTipParts.push(`Cumulative lifetime turns: ${ts.turns}`);
    if (ts.maxTurns > 0 && ts.maxTurns !== ts.budget) turnTipParts.push(`Configured max_turns: ${ts.maxTurns}`);
    if (state !== "exited") turnTipParts.push("Click to edit max_turns (1–512)");
    const turnTip = turnTipParts.join("\n");

    if (isEditing) {
      readout.appendChild(el("span", "bw-turns-burst num", `${ts.burst} /`));
      const editor = el("span", "bw-budget-editor");
      const inp = el("input", "bw-budget-input num");
      inp.type = "number";
      inp.min = "1";
      inp.max = String(MAX_TURNS_TOPUP_LIMIT);
      inp.step = "1";
      inp.value = editingBudgetDraft;
      inp.dataset.editWorkerId = wid;
      inp.setAttribute("aria-label", `Set max_turns for @${name}`);
      inp.addEventListener("input", () => {
        editingBudgetDraft = inp.value;
        inp.removeAttribute("aria-invalid");
      });
      editor.appendChild(inp);

      const applyBtn = el("button", "bw-topup-btn is-apply", "✓");
      applyBtn.type = "button";
      applyBtn.title = "Apply max_turns (Enter)";
      applyBtn.setAttribute("aria-label", `Apply max_turns for @${name}`);
      applyBtn.disabled = isPending;
      applyBtn.addEventListener("mousedown", (e) => e.preventDefault());
      applyBtn.addEventListener("click", () => submitBudgetEdit(wid, name, inp.value, inp, applyBtn));
      editor.appendChild(applyBtn);

      inp.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.isComposing) {
          e.preventDefault();
          submitBudgetEdit(wid, name, inp.value, inp, applyBtn);
        } else if (e.key === "Escape") {
          e.preventDefault();
          closeBudgetEditor({ restoreFocusWid: wid });
        }
      });

      const cancelBtn = el("button", "bw-topup-btn", "✕");
      cancelBtn.type = "button";
      cancelBtn.title = "Cancel edit (Escape)";
      cancelBtn.setAttribute("aria-label", "Cancel max_turns edit");
      cancelBtn.addEventListener("mousedown", (e) => e.preventDefault());
      cancelBtn.addEventListener("click", () => closeBudgetEditor({ restoreFocusWid: wid }));
      editor.appendChild(cancelBtn);

      readout.appendChild(editor);
    } else if (state !== "exited") {
      const label = ts.budget > 0 ? `${ts.burst} / ${ts.budget}` : `${ts.turns}`;
      const editBtn = el("button", "bw-turns-edit-btn num" + (ts.capped ? " is-cap" : ts.warn ? " is-warn" : ""));
      editBtn.type = "button";
      editBtn.dataset.focusRole = "edit";
      editBtn.title = turnTip;
      editBtn.setAttribute("aria-label", `Edit max_turns for @${name} (currently ${label})`);
      editBtn.appendChild(el("span", "", label));
      const editIc = icon("pencil", 11);
      editIc.classList.add("bw-edit-ic");
      editIc.setAttribute("aria-hidden", "true");
      editBtn.appendChild(editIc);
      editBtn.addEventListener("click", () => openBudgetEditor(wid, ts.budget || ts.maxTurns || 96));
      readout.appendChild(editBtn);
    } else {
      const staticEl = el("span", "bw-turns-static num" + (ts.capped ? " is-cap" : ts.warn ? " is-warn" : ""), ts.budget > 0 ? `${ts.burst} / ${ts.budget}` : `${ts.turns}`);
      if (turnTip) staticEl.title = turnTip;
      readout.appendChild(staticEl);
    }

    top.appendChild(readout);

    if (state !== "exited" && !isEditing) {
      const grp = el("div", "bw-topup-group");
      if (state === "idle") {
        const resumeBtn = el("button", "bw-topup-btn is-resume num", "+64 & Resume");
        resumeBtn.type = "button";
        resumeBtn.dataset.focusRole = "topup-resume";
        resumeBtn.disabled = isPending;
        resumeBtn.title = `Add 64 turns and wake @${name} to continue`;
        resumeBtn.addEventListener("click", () => updateWorkerTurnBudget(wid, name, { delta: 64, resume: true }));
        grp.appendChild(resumeBtn);

        const b32 = el("button", "bw-topup-btn num", "+32");
        b32.type = "button";
        b32.dataset.focusRole = "topup-32";
        b32.disabled = isPending;
        b32.title = `Add 32 turns to @${name} budget without waking`;
        b32.addEventListener("click", () => updateWorkerTurnBudget(wid, name, { delta: 32, resume: false }));
        grp.appendChild(b32);
      } else {
        const b32 = el("button", "bw-topup-btn num", "+32");
        b32.type = "button";
        b32.dataset.focusRole = "topup-32";
        b32.disabled = isPending;
        b32.title = `Add 32 turns to @${name} live (non-interrupting)`;
        b32.addEventListener("click", () => updateWorkerTurnBudget(wid, name, { delta: 32 }));
        grp.appendChild(b32);

        const b64 = el("button", "bw-topup-btn num", "+64");
        b64.type = "button";
        b64.dataset.focusRole = "topup-64";
        b64.disabled = isPending;
        b64.title = `Add 64 turns to @${name} live (non-interrupting)`;
        b64.addEventListener("click", () => updateWorkerTurnBudget(wid, name, { delta: 64 }));
        grp.appendChild(b64);
      }
      top.appendChild(grp);
    }

    cell.appendChild(top);

    const prog = el("div", "bw-progress");
    const fill = el("span", "bw-progress-fill" + (ts.capped ? " is-cap" : ts.warn ? " is-warn" : ""));
    fill.style.width = `${Math.round(ts.ratio * 100)}%`;
    prog.appendChild(fill);
    cell.appendChild(prog);
    return cell;
  }

  function buildWorkerTableRow(w) {
    const state = String(w.state || "unknown");
    const name = String(w.name || w.worker_id || "worker");
    knownBoardAgents.add(name.toLowerCase());
    const wid = String(w.worker_id || name);
    const ts = getWorkerTurnStats(w);

    if (logWorker && logWorker.wid === wid && !logWorker.logPath && typeof w.log_path === "string" && w.log_path.trim()) {
      logWorker.logPath = w.log_path.trim();
      setLogPathDisplay(logWorker.logPath);
    }

    const tr = el("tr", "bw-row");
    tr.dataset.workerId = wid;

    const cols = [
      { key: "worker", cls: "" },
      { key: "activity", cls: "bw-activity-td" },
      { key: "turns", cls: "" },
      { key: "tools", cls: "num-col num" },
      { key: "tokens", cls: "num-col" },
      { key: "queue", cls: "num-col" },
      { key: "actions", cls: "num-col" },
    ];
    for (const c of cols) {
      const td = el("td", c.cls);
      td.dataset.col = c.key;
      tr.appendChild(td);
    }

    populateWorkerNonEditorCells(tr, w, wid, name, state, ts);
    const turnsTd = tr.querySelector('td[data-col="turns"]');
    if (turnsTd) turnsTd.replaceChildren(buildTurnsCellContent(wid, name, state, ts));
    return tr;
  }

  function renderWorkersTable(strip, list) {
    // If the user is actively editing a worker's max_turns inline, patch rows around the live
    // edited row in place so the 4-second poll NEVER detaches or clobbers the focused input.
    if (editingBudgetWorkerId) {
      const editedWorker = list.find(
        (w) => String(w.worker_id || w.name || "") === editingBudgetWorkerId && String(w.state || "") !== "exited",
      );
      if (!editedWorker) {
        editingBudgetWorkerId = null;
        editingBudgetDraft = "";
      } else {
        const existingTbody = strip.querySelector("tbody.bw-tbody");
        const editedRow = existingTbody
          ? [...existingTbody.querySelectorAll("tr.bw-row")].find((r) => r.dataset.workerId === editingBudgetWorkerId)
          : null;
        if (existingTbody && editedRow && editedRow.querySelector(".bw-budget-input")) {
          const editedIdx = list.indexOf(editedWorker);
          for (const row of [...existingTbody.querySelectorAll("tr.bw-row")]) {
            if (row !== editedRow) row.remove();
          }
          for (let i = 0; i < list.length; i += 1) {
            const w = list[i];
            if (i === editedIdx) {
              const state = String(w.state || "unknown");
              const name = String(w.name || w.worker_id || "worker");
              knownBoardAgents.add(name.toLowerCase());
              const wid = String(w.worker_id || name);
              const ts = getWorkerTurnStats(w);
              if (logWorker && logWorker.wid === wid && !logWorker.logPath && typeof w.log_path === "string" && w.log_path.trim()) {
                logWorker.logPath = w.log_path.trim();
                setLogPathDisplay(logWorker.logPath);
              }
              populateWorkerNonEditorCells(editedRow, w, wid, name, state, ts);
              const burstNode = editedRow.querySelector(".bw-turns-burst");
              if (burstNode) burstNode.textContent = `${ts.burst} /`;
              const applyNode = editedRow.querySelector(".bw-topup-btn.is-apply");
              if (applyNode) applyNode.disabled = pendingBudgetWorkers.has(wid);
              const fillNode = editedRow.querySelector(".bw-progress-fill");
              if (fillNode) {
                fillNode.className = "bw-progress-fill" + (ts.capped ? " is-cap" : ts.warn ? " is-warn" : "");
                fillNode.style.width = `${Math.round(ts.ratio * 100)}%`;
              }
            } else {
              const newRow = buildWorkerTableRow(w);
              if (i < editedIdx) existingTbody.insertBefore(newRow, editedRow);
              else existingTbody.appendChild(newRow);
            }
          }
          return;
        }
      }
    }

    const wrap = el("div", "bw-table-wrap");
    const table = el("table", "bw-table");
    const thead = el("thead");
    const hr = el("tr");
    const headers = [
      { label: "Worker", cls: "" },
      { label: "State & Activity", cls: "" },
      { label: "Turns / Max", cls: "" },
      { label: "Tools", cls: "num-col" },
      { label: "Tokens", cls: "num-col" },
      { label: "Queue", cls: "num-col" },
      { label: "Actions", cls: "num-col" },
    ];
    for (const h of headers) {
      hr.appendChild(el("th", h.cls, h.label));
    }
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = el("tbody", "bw-tbody");
    for (const w of list) {
      tbody.appendChild(buildWorkerTableRow(w));
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
    strip.replaceChildren(wrap);
  }

  function renderWorkers(workers, coordinatorOnline = null) {
    const strip = q("boardWorkers");
    const countNode = q("boardWorkerCount");
    if (!strip) return;
    const list = Array.isArray(workers) ? workers : [];
    lastWorkers = list;
    if (countNode) countNode.textContent = formatFleetSummary(list);

    if (typeof coordinatorOnline === "boolean") {
      coordOnline = coordinatorOnline;
    } else if (coordinatorOnline === null && arguments.length >= 2) {
      coordOnline = null;
    }
    updateCoordinatorBadge();

    const focusRef = captureWorkerFocus();
    if (!list.length) {
      editingBudgetWorkerId = null;
      editingBudgetDraft = "";
      strip.replaceChildren(el("span", "board-workers-empty", "No active native workers. Mention @name once workers are spawned via MCP."));
      restoreWorkerFocus(focusRef);
      syncSplitState();
      return;
    }

    if (workersView === "table") {
      renderWorkersTable(strip, list);
    } else {
      renderWorkersCompact(strip, list);
    }

    restoreWorkerFocus(focusRef);
    syncSplitState();
  }

  function updateWorkerLogActive() {
    const strip = q("boardWorkers");
    if (!strip) return;
    const activeWid = logWorker ? logWorker.wid : null;
    for (const node of strip.querySelectorAll("[data-worker-id]")) {
      node.classList.toggle("log-active", !!activeWid && node.dataset.workerId === activeWid);
    }
  }

  function setLogPathDisplay(logPath) {
    const node = q("boardLogPath");
    if (!node) return;
    const clean = typeof logPath === "string" ? logPath.trim() : "";
    node.textContent = clean;
    node.title = clean;
    node.hidden = !clean;
  }

  function updateSessionHeader(data = {}) {
    if (!logWorker) return;
    if (typeof data.name === "string" && data.name) logWorker.name = data.name;
    if (typeof data.state === "string" && data.state) logWorker.state = data.state;
    if (typeof data.log_path === "string" && data.log_path.trim()) logWorker.logPath = data.log_path.trim();

    const titleNode = q("boardLogTitle");
    if (titleNode) {
      const label = `@${logWorker.name}`;
      titleNode.textContent = label;
      titleNode.title = label;
    }

    const stateNode = q("boardLogState");
    const stateDot = q("boardLogStateDot");
    const stateLabel = q("boardLogStateLabel");
    if (stateNode && stateDot && stateLabel) {
      const st = logWorker.state || "";
      if (st) {
        stateDot.className = "dot " + (st === "running" ? "ok" : st === "idle" ? "warn" : st === "error" ? "err" : "");
        stateLabel.textContent = st;
        stateNode.hidden = false;
      } else {
        stateNode.hidden = true;
      }
    }

    const statsNode = q("boardLogStats");
    if (statsNode) {
      const parts = [];
      if (typeof data.turns === "number" || typeof data.tool_calls === "number") {
        parts.push(`${data.turns ?? 0}t · ${data.tool_calls ?? 0}c`);
      }
      const ptok = Number(data.prompt_tokens);
      const ctok = Number(data.completion_tokens);
      const cached = Number(data.cached_tokens);
      if (Number.isFinite(ptok) && ptok > 0) {
        let pt = `${formatChars(ptok)} ptok`;
        if (Number.isFinite(cached) && cached > 0) {
          const pct = Math.min(100, Math.round((cached / ptok) * 100));
          pt += ` (${pct}% cached)`;
        }
        parts.push(pt);
      }
      if (Number.isFinite(ctok) && ctok > 0) {
        parts.push(`${formatChars(ctok)} ctok`);
      }
      if (parts.length > 0) {
        statsNode.textContent = parts.join(" · ");
        statsNode.hidden = false;
      } else if (data.resetStats) {
        statsNode.textContent = "";
        statsNode.hidden = true;
      }
    }

    setLogPathDisplay(logWorker.logPath);

    const stopBtn = q("boardSessionStop");
    if (stopBtn) stopBtn.hidden = logWorker.state !== "running";
    const termBtn = q("boardSessionTerminate");
    if (termBtn) termBtn.hidden = !logWorker.state || logWorker.state === "exited";

    const input = q("boardSessionInput");
    if (input) {
      input.placeholder = `Message @${logWorker.name}… (Enter to steer/wake)`;
      input.setAttribute("aria-label", `Message @${logWorker.name}`);
    }
  }

  function renderLogFilters(counts) {
    const bar = q("boardLogFilters");
    if (!bar) return;
    const map = counts && typeof counts === "object" ? counts : null;
    let total = 0;
    if (map) {
      for (const cat of VALID_LOG_CATEGORIES) {
        const n = Number(map[cat]);
        if (Number.isFinite(n) && n > 0) total += n;
      }
    }
    for (const btn of bar.querySelectorAll(".board-log-filter")) {
      const cat = btn.dataset.category || "all";
      const meta = LOG_CATEGORIES.find((c) => c.id === cat);
      const baseLabel = meta ? meta.label : cat;
      let count = 0;
      if (map) {
        if (cat === "all") count = total;
        else {
          const n = Number(map[cat]);
          if (Number.isFinite(n) && n > 0) count = n;
        }
      }
      btn.textContent = count > 0 ? `${baseLabel} (${count})` : baseLabel;
      const isActive = cat === logCategory;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", isActive ? "true" : "false");
    }
  }

  function buildLogEntryRow(entry) {
    const isErr = entry.is_error === true;
    const rawCat = String(entry.category || "other").toLowerCase();
    const safeCat = VALID_LOG_CATEGORIES.has(rawCat) ? rawCat : "other";
    const isInline = safeCat === "usage" || safeCat === "lifecycle";
    const row = el(
      "article",
      `board-log-entry entry-${safeCat}` + (isInline ? " entry-inline" : "") + (isErr ? " is-error" : ""),
    );
    if (entry.seq !== undefined && entry.seq !== null) row.dataset.seq = String(entry.seq);

    const head = el("div", "board-log-row-head");

    const ts = el("time", "board-log-ts num", formatTime(entry.ts_ms));
    if (entry.ts_ms) {
      const d = new Date(Number(entry.ts_ms));
      if (!Number.isNaN(d.getTime())) ts.title = d.toISOString();
    }
    head.appendChild(ts);

    if (entry.turn !== undefined && entry.turn !== null && entry.turn !== "") {
      head.appendChild(el("span", "board-log-turn num", "t" + String(entry.turn)));
    }

    head.appendChild(el("span", "board-log-cat cat-" + safeCat, rawCat));

    if (typeof entry.tool === "string" && entry.tool) {
      head.appendChild(el("span", "board-log-tool mono", entry.tool));
    }

    if (typeof entry.kind === "string" && entry.kind) {
      head.appendChild(el("span", "board-log-kind", entry.kind));
    }

    if (typeof entry.duration_ms === "number" && Number.isFinite(entry.duration_ms)) {
      head.appendChild(el("span", "board-log-dur num", `${Math.round(entry.duration_ms)}ms`));
    }

    if (isErr) {
      head.appendChild(el("span", "board-log-err", "error"));
    } else if (safeCat === "tool" && entry.is_error === false) {
      head.appendChild(el("span", "board-log-ok", "ok"));
    }

    const summaryText = typeof entry.summary === "string" ? entry.summary : "";
    const fullText = typeof entry.text === "string" ? entry.text : "";

    if (isInline) {
      if (summaryText) head.appendChild(el("span", "board-log-inline-text", summaryText));
      row.appendChild(head);
      if (fullText && fullText !== summaryText) {
        const details = el("details", "board-log-detail");
        details.appendChild(el("summary", "", "Details"));
        details.appendChild(el("pre", "mono", fullText));
        row.appendChild(details);
      }
      return row;
    }

    row.appendChild(head);

    if (safeCat === "thinking") {
      const thoughtBody = fullText || summaryText;
      if (thoughtBody) {
        const lenLabel = formatChars(thoughtBody.length) || String(thoughtBody.length);
        const details = el("details", "board-log-detail");
        details.appendChild(el("summary", "", `Thought · ${lenLabel} ch`));
        const body = el("div", "board-log-detail-md board-md");
        renderBoardMarkdown(body, thoughtBody, { mentions: false });
        details.appendChild(body);
        row.appendChild(details);
      }
      return row;
    }

    if (safeCat === "assistant") {
      const msgBody = fullText || summaryText;
      if (msgBody) {
        const body = el("div", "board-log-assistant-body board-md");
        renderBoardMarkdown(body, msgBody, { mentions: false });
        row.appendChild(body);
      }
      return row;
    }

    if (safeCat === "board") {
      const lead = summaryText || fullText;
      if (lead) {
        const sum = el("div", "board-log-summary board-md");
        renderBoardMarkdown(sum, lead, { mentions: true });
        row.appendChild(sum);
      }
      if (summaryText && fullText && fullText !== summaryText) {
        const details = el("details", "board-log-detail");
        details.appendChild(el("summary", "", "Details"));
        const body = el("div", "board-log-detail-md board-md");
        renderBoardMarkdown(body, fullText, { mentions: true });
        details.appendChild(body);
        row.appendChild(details);
      }
      return row;
    }

    if (summaryText) {
      row.appendChild(el("div", "board-log-summary" + (safeCat === "tool" ? " mono" : ""), summaryText));
    }

    if (fullText && fullText !== summaryText) {
      const details = el("details", "board-log-detail");
      details.appendChild(el("summary", "", safeCat === "tool" ? "Output" : "Details"));
      details.appendChild(el("pre", "mono", fullText));
      row.appendChild(details);
    }

    return row;
  }

  function renderSessionLive(live) {
    const container = q("boardSessionLive");
    if (!container) return false;
    const obj = live && typeof live === "object" ? live : null;
    const activeTool = obj && typeof obj.active_tool === "string" ? obj.active_tool.trim() : "";
    const activeToolArgs = obj && typeof obj.active_tool_args === "string" ? obj.active_tool_args.trim() : "";
    const thinkingText = obj && typeof obj.thinking_text === "string" ? obj.thinking_text : "";
    const assistantText = obj && typeof obj.assistant_text === "string" ? obj.assistant_text : "";
    const hasAny = !!(activeTool || thinkingText || assistantText);

    if (!hasAny) {
      container.hidden = true;
      container.replaceChildren();
      return false;
    }

    const scrollBox = q("boardSessionBody");
    const bodyNearBottom = scrollBox ? scrollBox.scrollHeight - scrollBox.scrollTop - scrollBox.clientHeight < 64 : false;
    container.hidden = false;

    // 1. Active tool card
    let toolCard = container.querySelector(".live-tool");
    if (activeTool) {
      if (!toolCard) {
        toolCard = el("div", "board-live-card live-tool");
        container.prepend(toolCard);
      }
      const head = el("div", "board-live-head");
      head.appendChild(el("span", "board-live-pulse"));
      head.appendChild(el("span", "", "Running"));
      head.appendChild(el("span", "board-log-tool mono", activeTool));
      if (activeToolArgs) {
        head.appendChild(el("span", "board-live-args mono", activeToolArgs));
      }
      toolCard.replaceChildren(head);
    } else if (toolCard) {
      toolCard.remove();
    }

    // 2. Live thinking stream card (preserve scroll position when user scrolls up)
    let thinkCard = container.querySelector(".live-thinking");
    if (thinkingText) {
      let body = thinkCard?.querySelector(".board-live-md");
      const wasNearBottom = !body || body.scrollHeight - body.scrollTop - body.clientHeight < 48;
      if (!thinkCard) {
        thinkCard = el("div", "board-live-card live-thinking");
        const head = el("div", "board-live-head");
        head.appendChild(el("span", "board-live-pulse"));
        head.appendChild(el("span", "board-live-label"));
        body = el("div", "board-live-md board-md");
        thinkCard.appendChild(head);
        thinkCard.appendChild(body);
        const existingAsst = container.querySelector(".live-assistant");
        if (existingAsst) container.insertBefore(thinkCard, existingAsst);
        else container.appendChild(thinkCard);
      }
      const tChars = Number(obj.thinking_chars);
      const tCount = Number.isFinite(tChars) && tChars > 0 ? tChars : thinkingText.length;
      const tFmt = formatChars(tCount) || String(tCount);
      const label = thinkCard.querySelector(".board-live-label");
      if (label) {
        const turnTag = obj.turn !== undefined && obj.turn !== null && obj.turn !== "" ? ` · t${obj.turn}` : "";
        label.textContent = `Thinking… (${tFmt} ch${turnTag})`;
      }
      if (body && body._rawText !== thinkingText) {
        body._rawText = thinkingText;
        renderBoardMarkdown(body, thinkingText, { mentions: false });
        if (wasNearBottom) body.scrollTop = body.scrollHeight;
      }
    } else if (thinkCard) {
      thinkCard.remove();
    }

    // 3. Live assistant stream card (preserve scroll position when user scrolls up)
    let asstCard = container.querySelector(".live-assistant");
    if (assistantText) {
      let body = asstCard?.querySelector(".board-live-md");
      const wasNearBottom = !body || body.scrollHeight - body.scrollTop - body.clientHeight < 48;
      if (!asstCard) {
        asstCard = el("div", "board-live-card live-assistant");
        const head = el("div", "board-live-head");
        head.appendChild(el("span", "board-live-pulse"));
        head.appendChild(el("span", "board-live-label"));
        body = el("div", "board-live-md board-md");
        asstCard.appendChild(head);
        asstCard.appendChild(body);
        container.appendChild(asstCard);
      }
      const sChars = Number(obj.streaming_chars);
      const sCount = Number.isFinite(sChars) && sChars > 0 ? sChars : assistantText.length;
      const sFmt = formatChars(sCount) || String(sCount);
      const label = asstCard.querySelector(".board-live-label");
      if (label) label.textContent = `Streaming… (${sFmt} ch)`;
      if (body && body._rawText !== assistantText) {
        body._rawText = assistantText;
        renderBoardMarkdown(body, assistantText, { mentions: false });
        if (wasNearBottom) body.scrollTop = body.scrollHeight;
      }
    } else if (asstCard) {
      asstCard.remove();
    }

    if (scrollBox && bodyNearBottom) {
      scrollBox.scrollTop = scrollBox.scrollHeight;
    }
    return true;
  }

  function appendLogEntries(entries, { reset = false, hasLive = false } = {}) {
    const list = q("boardLogList");
    const scrollBox = q("boardSessionBody");
    if (!list) return;

    const nearBottom = scrollBox ? scrollBox.scrollHeight - scrollBox.scrollTop - scrollBox.clientHeight < 64 : false;
    if (reset) {
      list.replaceChildren();
      logSeenSeqs.clear();
    }

    let added = 0;
    for (const entry of entries || []) {
      const seq = Number(entry.seq);
      if (Number.isFinite(seq)) {
        if (seq > logHead) logHead = seq;
        if (logSeenSeqs.has(seq)) continue;
        logSeenSeqs.add(seq);
      }
      if (added === 0) {
        const emptyNode = list.querySelector(".board-log-empty");
        if (emptyNode) emptyNode.remove();
      }
      list.appendChild(buildLogEntryRow(entry));
      added += 1;
    }

    while (list.querySelectorAll(".board-log-entry").length > MAX_DOM_LOG_ENTRIES) {
      const first = list.querySelector(".board-log-entry");
      if (!first) break;
      if (first.dataset.seq !== undefined) logSeenSeqs.delete(Number(first.dataset.seq));
      first.remove();
    }

    const hasEntries = !!list.querySelector(".board-log-entry");
    if (!hasEntries && (!hasLive || logCategory !== "all")) {
      list.replaceChildren(el(
        "div",
        "board-log-empty",
        logCategory === "all"
          ? "No session events yet for this worker."
          : `No ${logCategory} events yet.`,
      ));
    } else if (hasEntries || hasLive) {
      const emptyNode = list.querySelector(".board-log-empty");
      if (emptyNode && (hasEntries || (hasLive && logCategory === "all"))) emptyNode.remove();
      if (scrollBox && (added > 0 || reset) && (nearBottom || reset)) {
        scrollBox.scrollTop = scrollBox.scrollHeight;
      }
    }
  }

  function stopLogPoll() {
    logGen += 1;
    clearTimeout(logTimer);
    logTimer = null;
    if (logAbort) {
      logAbort.abort();
      logAbort = null;
    }
    logFetchingGen = null;
  }

  function scheduleNextLogPoll(gen, signal) {
    if (!logWorker || !isVisible() || offline || gen !== logGen || signal?.aborted) return;
    const d = q("boardLogDrawer");
    if (!d || d.hidden) return;
    clearTimeout(logTimer);
    const delay = logWorker.state === "running" ? LOG_POLL_FAST_MS : LOG_POLL_IDLE_MS;
    logTimer = setTimeout(() => {
      logTimer = null;
      if (!logWorker || !isVisible() || offline || gen !== logGen || signal?.aborted) return;
      const drawer = q("boardLogDrawer");
      if (!drawer || drawer.hidden) return;
      fetchWorkerLogs({ reset: false, gen, signal });
    }, delay);
  }

  async function fetchWorkerLogs({ reset = false, gen = logGen, signal = logAbort?.signal } = {}) {
    if (!logWorker || gen !== logGen || signal?.aborted || offline || !isVisible()) return;
    const drawer = q("boardLogDrawer");
    if (!drawer || drawer.hidden) return;
    if (logFetchingGen === gen) return;
    logFetchingGen = gen;
    const since = reset ? 0 : logHead;
    const wid = logWorker.wid;
    const cat = logCategory;
    const url = `/api/board/workers/${encodeURIComponent(wid)}/log?category=${encodeURIComponent(cat)}&since=${since}&limit=${LOG_LIMIT}`;
    let retryReset = false;
    let stopOn404 = false;
    try {
      const resp = await api(url, signal ? { signal } : {});
      if (gen !== logGen || signal?.aborted || !logWorker || logWorker.wid !== wid) return;
      if (resp.status === 403) {
        stopPolling();
        setOffline(true, formatErrorBody(await resp.text(), "MCP message board access is restricted."), {
          title: "Board access restricted",
          tone: "err",
          statusLabel: "Forbidden",
        });
        return;
      }
      if (resp.status === 503) {
        stopPolling();
        setOffline(true, formatErrorBody(await resp.text(), "MCP message board is off (start with --mcp-port 12346)."));
        return;
      }
      if (resp.status === 401) {
        stopPolling();
        setStatus("warn", "Locked");
        return;
      }
      if (resp.status === 404) {
        stopOn404 = true;
        stopLogPoll();
        renderSessionLive(null);
        const list = q("boardLogList");
        if (list) {
          list.replaceChildren(el("div", "board-log-empty", "Worker session no longer available (pruned)."));
        }
        return;
      }
      if (!resp.ok) {
        const errText = formatErrorBody(await resp.text(), `HTTP ${resp.status}`);
        if (gen !== logGen || signal?.aborted || !logWorker) return;
        const list = q("boardLogList");
        if (list && (reset || !list.querySelector(".board-log-entry"))) {
          list.replaceChildren(el("div", "board-log-empty", `Failed to load session: ${errText}`));
        }
        return;
      }
      const data = await resp.json();
      if (gen !== logGen || signal?.aborted || !logWorker || logWorker.wid !== wid) return;

      updateSessionHeader(data);
      renderLogFilters(data.counts);
      const hasLive = renderSessionLive(data.live);

      const entries = Array.isArray(data.entries) ? data.entries : [];
      const serverHead = Number(data.head);
      if (!reset && Number.isFinite(serverHead) && serverHead < logHead) {
        logHead = 0;
        logSeenSeqs.clear();
        retryReset = true;
        return;
      }
      appendLogEntries(entries, { reset, hasLive });
      if (entries.length < LOG_LIMIT && Number.isFinite(serverHead) && serverHead > logHead) {
        logHead = serverHead;
      }
    } catch (err) {
      if (err?.name === "AbortError" || gen !== logGen) return;
      const list = q("boardLogList");
      if (list && (reset || !list.querySelector(".board-log-entry"))) {
        list.replaceChildren(el("div", "board-log-empty", "Failed to load session."));
      }
    } finally {
      if (logFetchingGen === gen) logFetchingGen = null;
      if (stopOn404) {
        // Worker was pruned; keep polling stopped.
      } else if (retryReset) {
        fetchWorkerLogs({ reset: true, gen, signal });
      } else {
        scheduleNextLogPoll(gen, signal);
      }
    }
  }

  function startLogPoll({ reset = false } = {}) {
    if (!logWorker || !isVisible() || offline) return;
    const drawer = q("boardLogDrawer");
    if (!drawer || drawer.hidden) return;
    stopLogPoll();
    const gen = logGen;
    const ctrl = new AbortController();
    logAbort = ctrl;
    const signal = ctrl.signal;
    fetchWorkerLogs({ reset, gen, signal });
  }

  function openLogDrawer(wid, name, logPath = "", state = "", workerSnap = null) {
    if (!wid) return;
    const drawer = q("boardLogDrawer");
    if (!drawer) return;
    const sameWorker = logWorker && logWorker.wid === wid && !drawer.hidden;
    if (sameWorker) {
      updateSessionHeader({
        name,
        state: state || logWorker.state,
        log_path: logPath || logWorker.logPath,
        turns: workerSnap?.turns,
        tool_calls: workerSnap?.tool_calls,
      });
      if (!logTimer && logFetchingGen === null && isVisible() && !offline) startLogPoll({ reset: false });
      return;
    }
    stopLogPoll();
    logWorker = {
      wid,
      name: name || wid,
      logPath: typeof logPath === "string" ? logPath.trim() : "",
      state: typeof state === "string" ? state : "",
    };
    logCategory = "all";
    logHead = 0;
    logSeenSeqs.clear();

    updateSessionHeader({
      name: logWorker.name,
      state: logWorker.state,
      log_path: logWorker.logPath,
      turns: workerSnap?.turns,
      tool_calls: workerSnap?.tool_calls,
      resetStats: true,
    });
    renderLogFilters(null);
    const list = q("boardLogList");
    if (list) list.replaceChildren();
    renderSessionLive(null);
    inspectorCollapsed = false;
    forceEmptyOpen = false;
    lastWorkerId = wid;
    drawer.hidden = false;
    syncSplitState();
    updateWorkerLogActive();
    startLogPoll({ reset: true });
  }

  function closeLogDrawer() {
    stopLogPoll();
    logWorker = null;
    logHead = 0;
    logSeenSeqs.clear();
    inspectorCollapsed = true;
    forceEmptyOpen = false;
    const drawer = q("boardLogDrawer");
    if (drawer) drawer.hidden = true;
    renderSessionLive(null);
    syncSplitState();
    updateWorkerLogActive();
  }

  function selectLogCategory(cat) {
    if (!logWorker) return;
    const next = cat === "all" || VALID_LOG_CATEGORIES.has(cat) ? cat : "all";
    if (next === logCategory) return;
    logCategory = next;
    const bar = q("boardLogFilters");
    if (bar) {
      for (const btn of bar.querySelectorAll(".board-log-filter")) {
        const on = btn.dataset.category === logCategory;
        btn.classList.toggle("active", on);
        btn.setAttribute("aria-pressed", on ? "true" : "false");
      }
    }
    stopLogPoll();
    logHead = 0;
    logSeenSeqs.clear();
    const list = q("boardLogList");
    if (list) list.replaceChildren();
    startLogPoll({ reset: true });
  }

  async function sendSessionMessage() {
    const input = q("boardSessionInput");
    const btn = q("boardSessionSend");
    if (!input || !logWorker || sessionSending || offline) return;
    const raw = input.value.trim();
    if (!raw) return;

    const targetName = logWorker.name;
    const prefix = `@${targetName}`;
    const text = raw === prefix || raw.startsWith(prefix + " ") ? raw : `${prefix} ${raw}`;

    sessionSending = true;
    if (btn) btn.disabled = true;
    try {
      const resp = await api("/api/board/post", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agent: "user", text }),
      });
      const bodyRaw = await resp.text();
      if (resp.status === 403) {
        stopPolling();
        setOffline(true, formatErrorBody(bodyRaw, "MCP message board access is restricted."), {
          title: "Board access restricted",
          tone: "err",
          statusLabel: "Forbidden",
        });
        return;
      }
      if (resp.status === 503) {
        stopPolling();
        setOffline(true, formatErrorBody(bodyRaw, "MCP message board is off (start with --mcp-port 12346)."));
        return;
      }
      if (!resp.ok) {
        toast(formatErrorBody(bodyRaw, `Post failed (${resp.status})`), "err");
        return;
      }
      const res = JSON.parse(bodyRaw);
      input.value = "";
      const parts = [`Sent #${res.seq} to @${targetName}`];
      if (res.steered) parts.push(`steered ${res.steered}`);
      if (res.woken) parts.push(`woken ${res.woken}`);
      if (res.queued) parts.push(`queued ${res.queued}`);
      if (res.failed) parts.push(`failed ${res.failed}`);
      setFeedback(parts.join(" · "));
      if (isVisible()) {
        refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
        if (logWorker && !q("boardLogDrawer")?.hidden) {
          startLogPoll({ reset: false });
        }
      }
    } catch (err) {
      toast("Send failed: " + (err?.message || err), "err");
    } finally {
      sessionSending = false;
      if (btn) btn.disabled = offline;
      if (!offline) input.focus();
    }
  }

  async function stopWorkerTurn(wid, name) {
    if (!wid || stoppingTurn || offline) return;
    const stopBtn = q("boardSessionStop");
    stoppingTurn = true;
    if (stopBtn) stopBtn.disabled = true;
    try {
      const resp = await api("/api/board/workers/abort", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ worker_id: wid, terminate: false }),
      });
      const raw = await resp.text();
      if (!resp.ok) {
        toast(formatErrorBody(raw, `Stop failed (${resp.status})`), "err");
        return;
      }
      toast(`Stopped current turn for @${name}`, "ok");
      if (isVisible()) {
        refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
        if (logWorker && logWorker.wid === wid && !q("boardLogDrawer")?.hidden) {
          startLogPoll({ reset: false });
        }
      }
    } catch (err) {
      toast("Failed to stop worker turn: " + (err?.message || err), "err");
    } finally {
      stoppingTurn = false;
      if (stopBtn) stopBtn.disabled = offline;
    }
  }

  async function abortWorker(wid, name) {
    const ok = await confirmAction({
      title: `Terminate worker @${name}?`,
      body: "Sends abort and terminates the worker.",
      rows: [["Worker", `@${name} (${wid})`]],
      confirm: "Terminate",
    });
    if (!ok) return;
    try {
      const resp = await api("/api/board/workers/abort", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ worker_id: wid, terminate: true }),
      });
      const raw = await resp.text();
      if (!resp.ok) {
        toast(formatErrorBody(raw, `Abort failed (${resp.status})`), "err");
        return;
      }
      toast(`Terminated @${name}`, "ok");
      if (isVisible()) {
        refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
        if (logWorker && logWorker.wid === wid && !q("boardLogDrawer")?.hidden) {
          startLogPoll({ reset: false });
        }
      }
    } catch (err) {
      toast("Failed to abort worker: " + (err?.message || err), "err");
    }
  }

  async function refreshWorkers(signal, gen = loopGen) {
    if (signal?.aborted || gen !== loopGen) return true;
    if (workersFetchGen === gen) return true;
    workersFetchGen = gen;
    try {
      const resp = await api("/api/board/workers", signal ? { signal } : {});
      if (signal?.aborted || gen !== loopGen) return true;
      if (resp.status === 503) return false;
      if (!resp.ok) return true;
      const data = await resp.json();
      if (signal?.aborted || gen !== loopGen) return true;
      renderWorkers(data.workers, data.coordinator_online);
      return true;
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      return true;
    } finally {
      if (workersFetchGen === gen) workersFetchGen = null;
    }
  }

  function stopWorkerPoll() {
    clearInterval(workerTimer);
    workerTimer = null;
  }

  function startWorkerPoll(gen, signal) {
    stopWorkerPoll();
    workerTimer = setInterval(() => {
      if (!active || gen !== loopGen || signal.aborted || offline || !isVisible()) return;
      refreshWorkers(signal, gen).catch(() => {});
    }, WORKER_POLL_MS);
  }

  function stopPolling() {
    loopGen += 1;
    clearTimeout(retryTimer);
    retryTimer = null;
    stopWorkerPoll();
    stopLogPoll();
    if (waitAbort) {
      waitAbort.abort();
      waitAbort = null;
    }
  }

  async function startLoop({ reset = false } = {}) {
    stopPolling();
    if (!isVisible()) return;

    if (reset) {
      headSeq = 0;
      boardClearGen = null;
    }

    const gen = loopGen;
    const ctrl = new AbortController();
    waitAbort = ctrl;
    const signal = ctrl.signal;

    setStatus("warn", "Connecting…");
    try {
      const [msgResp, workersResp] = await Promise.all([
        api(`/api/board/messages?since=${headSeq}&limit=100`, { signal }),
        api("/api/board/workers", { signal }),
      ]);
      if (gen !== loopGen || signal.aborted) return;

      if (msgResp.status === 403 || workersResp.status === 403) {
        const raw = msgResp.status === 403 ? await msgResp.text() : await workersResp.text();
        setOffline(true, formatErrorBody(raw, "MCP message board access is restricted."), {
          title: "Board access restricted",
          tone: "err",
          statusLabel: "Forbidden",
        });
        return;
      }
      if (msgResp.status === 503 || workersResp.status === 503) {
        const raw = msgResp.status === 503 ? await msgResp.text() : await workersResp.text();
        setOffline(true, formatErrorBody(raw, "MCP message board is off (start with --mcp-port 12346)."));
        return;
      }
      if (msgResp.status === 401 || workersResp.status === 401) {
        setStatus("warn", "Locked");
        return;
      }
      if (!msgResp.ok) {
        throw new Error(formatErrorBody(await msgResp.text(), `HTTP ${msgResp.status}`));
      }

      const msgData = await msgResp.json();
      if (gen !== loopGen || signal.aborted) return;
      const initHead = Number(msgData.head);
      const initClearGen = parseClearGen(msgData.clear_gen);
      const initMsgs = Array.isArray(msgData.messages) ? msgData.messages : [];
      if (
        !reset &&
        ((initClearGen !== null && boardClearGen !== null && initClearGen !== boardClearGen) ||
          (Number.isFinite(initHead) && initHead < headSeq))
      ) {
        startLoop({ reset: true });
        return;
      }
      if (initClearGen !== null) boardClearGen = initClearGen;
      setOffline(false);
      appendMessages(initMsgs, { reset });
      // Advance `headSeq` from actually received messages so >100 initial histories drain via wait;
      // only jump to `initHead` when no messages were returned (empty board or evicted past `since`).
      if (initMsgs.length === 0 && Number.isFinite(initHead) && initHead > headSeq) {
        headSeq = initHead;
      }

      if (workersResp.ok) {
        const wData = await workersResp.json();
        if (gen !== loopGen || signal.aborted) return;
        renderWorkers(wData.workers, wData.coordinator_online);
      }
      setStatus("ok", "Live");
      startWorkerPoll(gen, signal);
      if (logWorker && !q("boardLogDrawer")?.hidden) startLogPoll({ reset: false });

      // Zero-CPU kernel condvar long-poll loop while active and visible.
      while (gen === loopGen && !signal.aborted && isVisible()) {
        const waitStart = Date.now();
        const waitResp = await api(`/api/board/wait?since=${headSeq}&limit=100&timeout_ms=${WAIT_TIMEOUT_MS}`, { signal });
        if (gen !== loopGen || signal.aborted) return;

        if (waitResp.status === 403) {
          setOffline(true, formatErrorBody(await waitResp.text(), "MCP message board access is restricted."), {
            title: "Board access restricted",
            tone: "err",
            statusLabel: "Forbidden",
          });
          return;
        }
        if (waitResp.status === 503) {
          setOffline(true, formatErrorBody(await waitResp.text(), "MCP message board is off (start with --mcp-port 12346)."));
          return;
        }
        if (waitResp.status === 401) {
          setStatus("warn", "Locked");
          return;
        }
        if (!waitResp.ok) {
          throw new Error(formatErrorBody(await waitResp.text(), `HTTP ${waitResp.status}`));
        }

        const waitData = await waitResp.json();
        if (gen !== loopGen || signal.aborted) return;
        const serverHead = Number(waitData.head);
        const serverClearGen = parseClearGen(waitData.clear_gen);
        const waitMsgs = Array.isArray(waitData.messages) ? waitData.messages : [];
        if (
          (serverClearGen !== null && boardClearGen !== null && serverClearGen !== boardClearGen) ||
          (Number.isFinite(serverHead) && serverHead < headSeq)
        ) {
          startLoop({ reset: true });
          return;
        }
        if (serverClearGen !== null) boardClearGen = serverClearGen;
        if (waitMsgs.length > 0) {
          appendMessages(waitMsgs);
        } else if (Number.isFinite(serverHead) && serverHead > headSeq) {
          headSeq = serverHead;
        }
        const caughtUp = !Number.isFinite(serverHead) || headSeq >= serverHead || waitMsgs.length === 0;
        if (caughtUp) {
          await refreshWorkers(signal, gen);
        }
        if (waitData.cancelled) {
          setStatus("warn", "Reconnecting…");
          retryTimer = setTimeout(() => { if (gen === loopGen && isVisible()) startLoop(); }, 2000);
          return;
        }
        setStatus("ok", "Live");
        if (waitData.timed_out && Date.now() - waitStart < 200) {
          await new Promise((resolve) => {
            const t = setTimeout(resolve, 250);
            signal.addEventListener("abort", () => { clearTimeout(t); resolve(); }, { once: true });
          });
        }
      }
    } catch (err) {
      if (err?.name === "AbortError" || gen !== loopGen) return;
      setStatus("err", "Disconnected");
      retryTimer = setTimeout(() => { if (gen === loopGen && isVisible()) startLoop(); }, 2000);
    } finally {
      // Only the generation that owns this loop may clear the periodic worker poll and abort its controller.
      if (gen === loopGen) {
        stopWorkerPoll();
        stopLogPoll();
        if (!signal.aborted) ctrl.abort();
        if (waitAbort === ctrl) waitAbort = null;
      }
    }
  }

  async function sendPost() {
    const input = q("boardInput");
    const btn = q("boardSend");
    if (!input || sending || offline) return;
    const text = input.value.trim();
    if (!text) return;

    setDeliveryMenuOpen(false);
    sending = true;
    if (btn) btn.disabled = true;
    setFeedback("Sending…");
    try {
      const body = { agent: "user", text };
      const delivery = getDeliveryMode();
      if (delivery === "none") body.notify = false;
      else if (delivery === "steer" || delivery === "follow_up") body.delivery = delivery;
      const resp = await api("/api/board/post", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const raw = await resp.text();
      if (resp.status === 403) {
        stopPolling();
        setOffline(true, formatErrorBody(raw, "MCP message board access is restricted."), {
          title: "Board access restricted",
          tone: "err",
          statusLabel: "Forbidden",
        });
        return;
      }
      if (resp.status === 503) {
        stopPolling();
        setOffline(true, formatErrorBody(raw, "MCP message board is off (start with --mcp-port 12346)."));
        return;
      }
      if (!resp.ok) {
        setFeedback(formatErrorBody(raw, `Post failed (${resp.status})`), true);
        return;
      }
      const res = JSON.parse(raw);
      input.value = "";
      const parts = [`Sent #${res.seq}`];
      if (res.steered) parts.push(`steered ${res.steered}`);
      if (res.woken) parts.push(`woken ${res.woken}`);
      if (res.queued) parts.push(`queued ${res.queued}`);
      if (res.failed) parts.push(`failed ${res.failed}`);
      setFeedback(parts.join(" · "));
      if (isVisible()) refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
    } catch (err) {
      setFeedback("Send failed: " + (err?.message || err), true);
    } finally {
      sending = false;
      if (btn) btn.disabled = offline;
      if (!offline) input.focus();
    }
  }

  async function clearBoard() {
    if (clearing || offline) return;
    const yesBtn = q("boardClearYes");
    const cancelBtn = q("boardClearCancel");
    const clearBtn = q("boardClear");
    clearing = true;
    if (yesBtn) yesBtn.disabled = true;
    if (cancelBtn) cancelBtn.disabled = true;
    if (clearBtn) clearBtn.disabled = true;
    setFeedback("Clearing…");
    try {
      const resp = await api("/api/board/clear", { method: "POST" });
      const raw = await resp.text();
      if (resp.status === 403) {
        stopPolling();
        setClearConfirmOpen(false);
        setOffline(true, formatErrorBody(raw, "MCP message board access is restricted."), {
          title: "Board access restricted",
          tone: "err",
          statusLabel: "Forbidden",
        });
        return;
      }
      if (resp.status === 503) {
        stopPolling();
        setClearConfirmOpen(false);
        setOffline(true, formatErrorBody(raw, "MCP message board is off (start with --mcp-port 12346)."));
        return;
      }
      if (resp.status === 401) {
        stopPolling();
        setClearConfirmOpen(false);
        setStatus("warn", "Locked");
        setFeedback("");
        return;
      }
      if (!resp.ok) {
        setFeedback(formatErrorBody(raw, `Clear failed (${resp.status})`), true);
        return;
      }
      appendMessages([], { reset: true });
      setClearConfirmOpen(false);
      setFeedback("Board cleared");
      if (isVisible()) startLoop({ reset: true });
      else {
        stopPolling();
        headSeq = 0;
        boardClearGen = null;
      }
    } catch (err) {
      setFeedback("Clear failed: " + (err?.message || err), true);
    } finally {
      clearing = false;
      if (yesBtn) yesBtn.disabled = false;
      if (cancelBtn) cancelBtn.disabled = false;
      if (clearBtn) clearBtn.disabled = offline;
    }
  }

  q("boardSend")?.addEventListener("click", () => sendPost());
  q("boardDelivery")?.addEventListener("click", () => {
    if (offline) return;
    setDeliveryMenuOpen(!deliveryMenuOpen);
  });
  q("boardDelivery")?.addEventListener("keydown", (e) => {
    if (offline) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setDeliveryMenuOpen(!deliveryMenuOpen);
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setDeliveryMenuOpen(true);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      const opts = q("boardDeliveryMenu")?.querySelectorAll('.board-delivery-opt[role="option"]');
      setDeliveryMenuOpen(true, { focusIndex: opts ? opts.length - 1 : 0 });
    } else if (e.key === "Escape" && deliveryMenuOpen) {
      e.preventDefault();
      setDeliveryMenuOpen(false);
    }
  });
  q("boardDeliveryMenu")?.addEventListener("click", (e) => {
    const opt = e.target.closest('.board-delivery-opt[role="option"]');
    if (!opt?.dataset?.value) return;
    setDeliveryMode(opt.dataset.value, { close: true, focusTrigger: true });
  });
  q("boardDeliveryMenu")?.addEventListener("keydown", (e) => {
    const menu = q("boardDeliveryMenu");
    if (!menu) return;
    const opts = [...menu.querySelectorAll('.board-delivery-opt[role="option"]')];
    if (!opts.length) return;
    const idx = opts.indexOf(document.activeElement);
    if (e.key === "ArrowDown") {
      e.preventDefault();
      opts[(idx + 1 + opts.length) % opts.length]?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      opts[(idx - 1 + opts.length) % opts.length]?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      opts[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      opts[opts.length - 1]?.focus();
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      const activeOpt = opts[idx >= 0 ? idx : 0];
      if (activeOpt?.dataset?.value) {
        setDeliveryMode(activeOpt.dataset.value, { close: true, focusTrigger: true });
      }
    } else if (e.key === "Escape") {
      e.preventDefault();
      setDeliveryMenuOpen(false, { focusTrigger: true });
    } else if (e.key === "Tab") {
      setDeliveryMenuOpen(false);
    }
  });
  document.addEventListener("pointerdown", (e) => {
    if (!deliveryMenuOpen) return;
    const wrap = q("boardDeliveryWrap");
    if (wrap && !wrap.contains(e.target)) setDeliveryMenuOpen(false);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && deliveryMenuOpen) {
      e.preventDefault();
      setDeliveryMenuOpen(false, { focusTrigger: true });
    }
  });
  setDeliveryMode("auto", { close: true });
  q("boardInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendPost();
    }
  });
  q("boardRefresh")?.addEventListener("click", () => {
    if (isVisible()) startLoop({ reset: true });
  });
  q("boardClear")?.addEventListener("click", () => {
    if (offline || clearing) return;
    setClearConfirmOpen(true);
    q("boardClearCancel")?.focus();
  });
  q("boardClearCancel")?.addEventListener("click", () => {
    if (clearing) return;
    setClearConfirmOpen(false);
    q("boardClear")?.focus();
  });
  q("boardClearYes")?.addEventListener("click", () => clearBoard());
  q("boardRetry")?.addEventListener("click", () => {
    if (isVisible()) startLoop({ reset: true });
  });
  q("boardOpenSettings")?.addEventListener("click", () => {
    q("navSettings")?.click();
  });
  q("boardLogClose")?.addEventListener("click", () => closeLogDrawer());
  q("boardInspectorEmptyClose")?.addEventListener("click", () => {
    inspectorCollapsed = true;
    forceEmptyOpen = false;
    syncSplitState();
  });
  q("boardInspectorQuickPick")?.addEventListener("click", () => {
    const candidate = pickDefaultWorker();
    if (!candidate) return;
    const name = String(candidate.name || candidate.worker_id || "worker");
    const wid = String(candidate.worker_id || name);
    const lp = typeof candidate.log_path === "string" ? candidate.log_path : "";
    const state = String(candidate.state || "");
    openLogDrawer(wid, name, lp, state, candidate);
  });
  q("boardSplitToggle")?.addEventListener("click", () => {
    const drawer = q("boardLogDrawer");
    const emptyPane = q("boardInspectorEmpty");
    const drawerOpen = !!(drawer && !drawer.hidden);
    const emptyOpen = !!(emptyPane && !emptyPane.hidden);
    if (drawerOpen) {
      closeLogDrawer();
      return;
    }
    if (emptyOpen) {
      inspectorCollapsed = true;
      forceEmptyOpen = false;
      syncSplitState();
      return;
    }
    inspectorCollapsed = false;
    const candidate = pickDefaultWorker();
    if (candidate) {
      const name = String(candidate.name || candidate.worker_id || "worker");
      const wid = String(candidate.worker_id || name);
      const lp = typeof candidate.log_path === "string" ? candidate.log_path : "";
      const state = String(candidate.state || "");
      openLogDrawer(wid, name, lp, state, candidate);
    } else {
      forceEmptyOpen = true;
      syncSplitState();
    }
  });
  (() => {
    const resizer = q("boardSplitResizer");
    const workspace = q("boardWorkspace");
    if (!resizer || !workspace) return;
    let dragging = false;
    let activePointerId = null;
    const pctFromClientX = (clientX) => {
      const rect = workspace.getBoundingClientRect();
      if (rect.width <= 0) return splitPct;
      return ((clientX - rect.left) / rect.width) * 100;
    };
    const onWindowMove = (e) => {
      if (!dragging) return;
      if (activePointerId !== null && e.pointerId !== undefined && e.pointerId !== activePointerId) return;
      applySplitPct(pctFromClientX(e.clientX), { persist: false });
    };
    const onWindowUp = (e) => {
      if (!dragging) return;
      if (activePointerId !== null && e.pointerId !== undefined && e.pointerId !== activePointerId) return;
      finishDrag({ persist: true });
    };
    const onWindowBlur = () => finishDrag({ persist: false });
    const finishDrag = ({ persist = true } = {}) => {
      if (!dragging) return;
      dragging = false;
      const pid = activePointerId;
      activePointerId = null;
      window.removeEventListener("pointermove", onWindowMove);
      window.removeEventListener("pointerup", onWindowUp);
      window.removeEventListener("pointercancel", onWindowUp);
      window.removeEventListener("blur", onWindowBlur);
      if (pid !== null) {
        try {
          if (typeof resizer.hasPointerCapture === "function" && resizer.hasPointerCapture(pid)) {
            resizer.releasePointerCapture(pid);
          }
        } catch {}
      }
      resizer.classList.remove("dragging");
      document.body.classList.remove("board-resizing");
      if (persist) applySplitPct(splitPct, { persist: true });
    };
    cancelSplitDrag = () => finishDrag({ persist: false });
    resizer.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || dragging) return;
      e.preventDefault();
      dragging = true;
      activePointerId = e.pointerId ?? null;
      resizer.classList.add("dragging");
      document.body.classList.add("board-resizing");
      window.addEventListener("pointermove", onWindowMove);
      window.addEventListener("pointerup", onWindowUp);
      window.addEventListener("pointercancel", onWindowUp);
      window.addEventListener("blur", onWindowBlur);
      if (activePointerId !== null) {
        try { resizer.setPointerCapture(activePointerId); } catch {}
      }
      applySplitPct(pctFromClientX(e.clientX), { persist: false });
    });
    resizer.addEventListener("lostpointercapture", () => finishDrag({ persist: true }));
    resizer.addEventListener("dblclick", () => applySplitPct(SPLIT_DEFAULT_PCT, { persist: true }));
    resizer.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        applySplitPct(splitPct - 2, { persist: true });
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        applySplitPct(splitPct + 2, { persist: true });
      } else if (e.key === "Home") {
        e.preventDefault();
        applySplitPct(SPLIT_MIN_PCT, { persist: true });
      } else if (e.key === "End") {
        e.preventDefault();
        applySplitPct(SPLIT_MAX_PCT, { persist: true });
      } else if (e.key === "Enter" || e.key === "0") {
        e.preventDefault();
        applySplitPct(SPLIT_DEFAULT_PCT, { persist: true });
      }
    });
  })();
  applyWorkersViewUi(loadWorkersView());
  q("boardCoordBadge")?.addEventListener("click", () => insertMention("coordinator"));
  q("boardWorkersViewToggle")?.addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-view]");
    if (!btn?.dataset?.view) return;
    setWorkersView(btn.dataset.view, { persist: true });
  });
  q("boardWorkersViewToggle")?.addEventListener("keydown", (e) => {
    const btns = [...(q("boardWorkersViewToggle")?.querySelectorAll("button[data-view]") || [])];
    if (!btns.length) return;
    const idx = btns.indexOf(document.activeElement);
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : -1) + btns.length) % btns.length;
      const target = btns[nextIdx];
      if (target?.dataset?.view) {
        setWorkersView(target.dataset.view, { persist: true });
        target.focus();
      }
    }
  });
  applySplitPct(loadSplitPct(), { persist: false });
  syncSplitState();
  q("boardSessionStop")?.addEventListener("click", () => {
    if (logWorker) stopWorkerTurn(logWorker.wid, logWorker.name);
  });
  q("boardSessionTerminate")?.addEventListener("click", () => {
    if (logWorker) abortWorker(logWorker.wid, logWorker.name);
  });
  q("boardLogFilters")?.addEventListener("click", (e) => {
    const btn = e.target.closest(".board-log-filter");
    if (!btn) return;
    const cat = btn.dataset.category;
    if (cat) selectLogCategory(cat);
  });
  q("boardSessionSend")?.addEventListener("click", () => sendSessionMessage());
  q("boardSessionInput")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendSessionMessage();
    }
  });

  document.addEventListener("visibilitychange", () => {
    if (!active) return;
    if (document.visibilityState === "visible") startLoop();
    else {
      cancelSplitDrag();
      setDeliveryMenuOpen(false);
      stopPolling();
    }
  });
  window.addEventListener("pagehide", () => {
    cancelSplitDrag();
    setDeliveryMenuOpen(false);
    stopPolling();
  });

  window.sushiBoard = {
    show(view) {
      const on = view === "board";
      active = on;
      const p = panel();
      if (p) p.hidden = !on;
      if (on && document.visibilityState === "visible") {
        startLoop({ reset: headSeq === 0 });
      } else {
        cancelSplitDrag();
        setClearConfirmOpen(false);
        setDeliveryMenuOpen(false);
        stopPolling();
      }
    },
    refresh() {
      if (isVisible()) startLoop({ reset: true });
    },
  };
})();
