(() => {
  "use strict";

  const UI = window.SushiUI;
  const mods = window.SushiBoardModules || {};
  const q = (id) => document.getElementById(id);

  const WAIT_TIMEOUT_MS = 25000;
  const WORKER_POLL_MS = 4000;
  const MAX_DOM_MESSAGES = 500;
  const SPLIT_STORAGE_KEY = "sushi-board-split-pct";
  const SPLIT_DEFAULT_PCT = 52;
  const SPLIT_MIN_PCT = 30;
  const SPLIT_MAX_PCT = 70;
  const WROWS_KEY = "sushi-board-workers-rows", WROWS_MIN = 2, WROWS_DEF = 4, WROWS_MAX = 16, WROW_H = 38, WHEAD_H = 29;
  const DELIVERY_MODES = [
    { value: "auto", label: "Auto", menuLabel: "Auto" },
    { value: "steer", label: "Steer", menuLabel: "Steer" },
    { value: "follow_up", label: "Follow-up", menuLabel: "Follow-up" },
    { value: "none", label: "Silent", menuLabel: "Silent (no wake)" },
  ];
  const DELIVERY_MODE_MAP = new Map(DELIVERY_MODES.map((m) => [m.value, m]));
  const MENTION_SKIP_TAGS = new Set(["CODE", "PRE", "A", "BUTTON", "SVG", "SCRIPT", "STYLE", "TEXTAREA", "INPUT"]);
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
  let clearing = false;
  let offline = false;
  let workerTimer = null;
  let workersFetchGen = null;
  let lastWorkerId = null;
  let inspectorCollapsed = false;
  let forceEmptyOpen = false;
  let splitPct = SPLIT_DEFAULT_PCT;
  let cancelSplitDrag = () => {};
  let workersRows = WROWS_DEF;
  let cancelWorkersDrag = () => {};
  let deliveryMode = "auto";
  let deliveryMenuOpen = false;

  const panel = () => q("boardPanel");
  const isVisible = () => active && (typeof document.visibilityState === "undefined" || document.visibilityState === "visible");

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
    return Boolean(node && node.scrollHeight - node.scrollTop - node.clientHeight < threshold);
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

  function clampWorkersRows(val) {
    const n = Number(val);
    return Number.isFinite(n) ? Math.round(Math.min(WROWS_MAX, Math.max(WROWS_MIN, n)) * 10) / 10 : WROWS_DEF;
  }
  function loadWorkersRows() {
    try { const raw = localStorage.getItem(WROWS_KEY); if (raw !== null && raw.trim() !== "") return clampWorkersRows(raw); } catch {}
    return WROWS_DEF;
  }
  function workersRowMetrics() {
    const card = q("boardWorkersCard");
    const th = card?.querySelector?.(".bw-table thead")?.getBoundingClientRect?.().height || 0;
    const tr = card?.querySelector?.(".bw-table tbody tr")?.getBoundingClientRect?.().height || 0;
    return { headH: th >= 18 && th <= 60 ? th : WHEAD_H, rowH: tr >= 24 && tr <= 72 ? tr : WROW_H };
  }
  function applyWorkersRows(rows, { persist = false } = {}) {
    workersRows = clampWorkersRows(rows);
    const { headH, rowH } = workersRowMetrics();
    const card = q("boardWorkersCard");
    if (card) card.style.setProperty("--bw-scroll-max", `${Math.round(headH + workersRows * rowH)}px`);
    const h = q("boardWorkersResizer");
    if (h) h.setAttribute("aria-valuenow", String(Math.round(workersRows)));
    if (persist) { try { localStorage.setItem(WROWS_KEY, String(workersRows)); } catch {} }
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

  function formatChars(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return null;
    if (v < 1000) return String(Math.round(v));
    const k = v / 1000;
    return (k >= 10 ? Math.round(k) : Math.round(k * 10) / 10) + "k";
  }

  function formatCompactTokens(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return null;
    if (v >= 1e6) return `${+(v / 1e6).toFixed(1)}M`;
    if (v >= 1e3) return `${+(v / 1e3).toFixed(1)}k`;
    return String(Math.round(v));
  }

  function shortenModelName(id) {
    const raw = String(id || "").trim();
    if (!raw) return "";
    const tail = raw.includes("/") ? raw.slice(raw.lastIndexOf("/") + 1) : raw;
    if (tail.length <= 24) return tail;
    return tail
      .replace(/-Sushi-STQ-/i, "-")
      .replace(/-STQ-/i, "-")
      .replace(/^DeepSeek-/i, "DS-")
      .slice(0, 24);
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
    node.classList.toggle("err", Boolean(isError));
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
    input.value = before + pad + token + after;
    const caret = (before + pad + token).length;
    input.focus?.();
    input.setSelectionRange?.(caret, caret);
  }

  function isMentionName(name) {
    if (!name || !/[a-z]/.test(name)) return false;
    if (NON_MENTION_BUILTINS.has(name) && !knownBoardAgents.has(name)) return false;
    return true;
  }

  function makeMentionPill(name) {
    const pill = UI.el("span", {
      class: "board-mention" + (name === "all" || name === "only-actives" || name === "only-idlers" ? " all" : ""),
      role: "button",
      tabindex: "0",
      title: "Insert @" + name + " into composer",
      text: "@" + name,
      onclick: () => insertMention(name),
      onkeydown: (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          insertMention(name);
        }
      },
    });
    return pill;
  }

  function collectMentionTextNodes(node, out) {
    for (let child = node.firstChild; child; child = child.nextSibling) {
      if (child.nodeType === 3) {
        if (child.nodeValue && child.nodeValue.includes("@")) out.push(child);
      } else if (child.nodeType === 1) {
        if (MENTION_SKIP_TAGS.has(child.tagName) || child.classList?.contains("board-mention")) continue;
        collectMentionTextNodes(child, out);
      }
    }
  }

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

  function attachImeGuard(input) {
    if (!input) return () => false;
    if (typeof window !== "undefined" && typeof window.createImeGuard === "function") {
      return window.createImeGuard(input);
    }
    let composing = false;
    let sawComposingEnter = false;
    let compositionEndAt = 0;
    const now = () => (typeof performance !== "undefined" && performance.now ? performance.now() : Date.now());
    input.addEventListener("compositionstart", () => {
      composing = true;
      sawComposingEnter = false;
      compositionEndAt = 0;
    });
    input.addEventListener("compositionend", () => {
      composing = false;
      compositionEndAt = sawComposingEnter ? 0 : now();
      sawComposingEnter = false;
    });
    return (event) => {
      const isEnter = event.key === "Enter" || event.code === "Enter" || event.code === "NumpadEnter";
      if (event.isComposing || composing || event.keyCode === 229 || event.which === 229) {
        if (isEnter && (composing || event.isComposing)) sawComposingEnter = true;
        compositionEndAt = 0;
        return true;
      }
      if (event.key === "Enter" && compositionEndAt && now() - compositionEndAt < 100) {
        compositionEndAt = 0;
        return true;
      }
      if (event.key !== "Enter") compositionEndAt = 0;
      return false;
    };
  }

  function renderBoardMarkdown(container, text, { mentions = false } = {}) {
    const s = typeof normalizeMarkdownNewlines === "function" ? normalizeMarkdownNewlines(text) : String(text ?? "");
    const tmp = document.createElement("div");
    if (typeof renderMarkdown === "function") {
      try {
        tmp.appendChild(renderMarkdown(s, { allowImages: false }));
        if (window.DOMPurify?.isSupported) {
          DOMPurify.sanitize(tmp, BOARD_PURIFY_CFG);
        }
        for (const btn of tmp.querySelectorAll('.code-block .cb-actions button[aria-label="Copy code"]')) {
          if (!btn.querySelector("use")) btn.replaceChildren(UI.icon("copy", 13));
        }
        for (const a of tmp.querySelectorAll("a[href]")) {
          if (!/^https?:\/\//i.test(a.getAttribute("href") || "")) a.removeAttribute("href");
          else {
            a.target = "_blank";
            a.rel = "noopener noreferrer";
          }
        }
      } catch {
        tmp.replaceChildren(document.createTextNode(s));
      }
    } else {
      tmp.appendChild(document.createTextNode(s));
    }
    if (mentions) decorateMentions(tmp);
    container.replaceChildren(...tmp.childNodes);
  }

  q("boardClearConfirm")?.addEventListener("keydown", (e) => {
    if (clearing && e.key === "Escape") {
      e.preventDefault();
      e.stopImmediatePropagation?.();
      e.stopPropagation?.();
    }
  }, true);

  const clearConfirmPane = UI.CollapsiblePane.bind(q("boardClearConfirm"), q("boardClear"), {
    id: "boardClearConfirm",
    closeOnEscape: true,
    canClose: ({ reason } = {}) => !clearing || reason === "api",
    onToggle: (open, { reason } = {}) => {
      if (!open && clearing && reason === "escape") {
        clearConfirmPane?.open({ reason: "guard" });
        return;
      }
      if (open) q("boardClearCancel")?.focus?.();
    },
  });

  function setClearConfirmOpen(open) {
    if (open) clearConfirmPane?.open({ reason: "api" });
    else clearConfirmPane?.close({ reason: "api", focusTrigger: false });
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
    const next = Boolean(open) && !offline && !(trigger && trigger.disabled);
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
        opts[idx]?.focus?.({ preventScroll: true });
      }
    } else if (!next && wasOpen && focusTrigger && trigger && !trigger.disabled) {
      trigger.focus?.({ preventScroll: true });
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

  let settingsMod = null;
  let createMod = null;
  let workersMod = null;
  let logMod = null;

  function syncSplitState() {
    const drawer = q("boardLogDrawer");
    const emptyPane = q("boardInspectorEmpty");
    const resizer = q("boardSplitResizer");
    const workspace = q("boardWorkspace");
    const toggleBtn = q("boardSplitToggle");
    const drawerOpen = Boolean(drawer && !drawer.hidden);
    const list = workersMod ? workersMod.getList() : [];
    const showEmpty = !drawerOpen && ((list.length > 0 && !inspectorCollapsed) || forceEmptyOpen);

    if (emptyPane) {
      emptyPane.hidden = !showEmpty;
      if (showEmpty) {
        const candidate = workersMod?.pickDefaultWorker();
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
          if (subNode) subNode.textContent = "Click + Create Worker above (or post an assignment to spawn workers via MCP) to inspect their live stream here.";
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

  function setOffline(isOff, detail, { title = "MCP message board is off", tone = "warn", statusLabel = "Offline" } = {}) {
    offline = Boolean(isOff);
    if (offline) {
      cancelSplitDrag();
      stopWorkerPoll();
      setClearConfirmOpen(false);
      setDeliveryMenuOpen(false);
      UI.CollapsiblePane.closeGroup("board-top-pane");
    }
    settingsMod?.setOffline(offline);
    createMod?.setOffline(offline);
    workersMod?.setOffline(offline);
    logMod?.setOffline(offline);

    const clearBtn = q("boardClear");
    if (clearBtn) clearBtn.disabled = offline || clearing;
    const sendBtn = q("boardSend");
    if (sendBtn) sendBtn.disabled = offline || sending;
    const splitBtn = q("boardSplitToggle");
    if (splitBtn) splitBtn.disabled = offline;
    const deliveryBtn = q("boardDelivery");
    if (deliveryBtn) deliveryBtn.disabled = offline;

    const offCard = q("boardOffline");
    const content = q("boardContent");
    if (offCard) offCard.hidden = !offline;
    if (content) content.hidden = offline;
    if (offline) {
      const heading = q("boardOfflineTitle");
      if (heading) heading.textContent = title;
      const msg = q("boardOfflineDetail");
      if (msg && detail) msg.textContent = detail;
      setStatus(tone, statusLabel);
    }
  }

  function handleAuthOrOffline(status, rawBody) {
    if (status === 403) {
      stopPolling();
      setOffline(true, formatErrorBody(rawBody, "MCP message board access is restricted."), {
        title: "Board access restricted",
        tone: "err",
        statusLabel: "Forbidden",
      });
      return true;
    }
    if (status === 503) {
      stopPolling();
      setOffline(true, formatErrorBody(rawBody, "Enable MCP Board in Settings (or start sushi with --mcp-port 12346)."));
      return true;
    }
    if (status === 401) {
      stopPolling();
      setStatus("warn", "Locked");
      return true;
    }
    return false;
  }

  const sharedCtx = {
    UI,
    q,
    api: (path, opts) => (typeof api === "function" ? api(path, opts) : fetch(path, opts)),
    toast: (msg, tone, opts) => (typeof toast === "function" ? toast(msg, tone, opts) : UI.toast(msg, tone, opts)),
    confirmAction: (opts) => (typeof confirmAction === "function" ? confirmAction(opts) : Promise.resolve(true)),
    isOffline: () => offline,
    isVisible,
    getModels: () => (typeof modelStore !== "undefined" && Array.isArray(modelStore.list) ? modelStore.list : []),
    isModelsAnswered: () => (typeof modelStore !== "undefined" ? Boolean(modelStore.answered) : false),
    getBoardDefaults: () => (settingsMod ? settingsMod.getDefaults() : { defaultCompactPct: 90, defaultMaxTurns: 96, defaultAccess: "read_only" }),
    formatErrorBody,
    formatTime,
    formatChars,
    formatCompactTokens,
    shortenModelName,
    renderBoardMarkdown,
    attachImeGuard,
    insertMention,
    setFeedback,
    handleAuthOrOffline,
    registerKnownAgent: (name) => {
      const lower = String(name || "").toLowerCase();
      if (lower) knownBoardAgents.add(lower);
    },
    getActiveLogWid: () => (logMod ? logMod.getActiveWid() : null),
    getLastWorkerId: () => lastWorkerId,
    syncLogWorkerMeta: (w) => logMod?.syncWorkerMeta(w),
    openLogDrawer: (wid, name, lp, st, snap) => logMod?.open(wid, name, lp, st, snap),
    closeLogDrawer: () => logMod?.close(),
    onLogOpened: (wid) => {
      inspectorCollapsed = false;
      forceEmptyOpen = false;
      lastWorkerId = wid;
    },
    onLogClosed: () => {
      inspectorCollapsed = true;
      forceEmptyOpen = false;
    },
    syncSplitState,
    updateWorkerLogActive: () => workersMod?.updateActiveRow(),
    abortWorker: (wid, name) => workersMod?.abortWorker(wid, name),
    refreshWorkers: () => {
      if (isVisible()) return refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
      return Promise.resolve();
    },
    afterWorkerMutation: (wid) => {
      if (!isVisible()) return;
      refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
      if (wid && logMod?.getActiveWid() === wid && !q("boardLogDrawer")?.hidden) {
        logMod.startPoll({ reset: false });
      }
    },
  };

  settingsMod = mods.createSettings ? mods.createSettings(sharedCtx) : null;
  createMod = mods.createSpawnPane ? mods.createSpawnPane(sharedCtx) : null;
  workersMod = mods.createWorkers ? mods.createWorkers(sharedCtx) : null;
  logMod = mods.createLogDrawer ? mods.createLogDrawer(sharedCtx) : null;

  if (typeof modelStore !== "undefined" && typeof modelStore.subscribe === "function") {
    modelStore.subscribe(() => {
      settingsMod?.onModelsChanged();
      createMod?.onModelsChanged();
    });
  }

  function buildMessageRow(msg) {
    const row = UI.el("article", { class: "board-msg", dataset: { seq: String(msg.seq) } });
    const agentLower = String(msg.agent || "").toLowerCase();
    if (agentLower) knownBoardAgents.add(agentLower);
    if (agentLower === "coordinator" || /(^|[^A-Za-z0-9_.])@coordinator(?![A-Za-z0-9_(-])/i.test(String(msg.text || ""))) {
      workersMod?.markCoordinatorMentioned();
    }

    const ts = UI.el("time", { class: "board-ts num", text: formatTime(msg.ts_ms) });
    if (msg.ts_ms) {
      const d = new Date(Number(msg.ts_ms));
      if (!Number.isNaN(d.getTime())) ts.title = d.toISOString();
    }
    const meta = UI.el("div", { class: "board-msg-meta" },
      UI.el("span", { class: "board-seq num", text: "#" + msg.seq }),
      UI.el("button", {
        type: "button",
        class: "board-agent",
        text: "@" + (msg.agent || "unknown"),
        title: "Insert @" + (msg.agent || "") + " into composer",
        onclick: () => insertMention(msg.agent),
      }),
      ts,
    );
    const body = UI.el("div", { class: "board-msg-body board-md" });
    renderBoardMarkdown(body, msg.text, { mentions: true });
    row.append(meta, body);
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
      workersMod?.resetCoordinatorMentioned();
    }

    let added = 0;
    const frag = document.createDocumentFragment();
    for (const msg of messages || []) {
      const seq = Number(msg.seq);
      if (Number.isFinite(seq) && seq > headSeq) headSeq = seq;
      if (seenSeqs.has(seq)) continue;
      seenSeqs.add(seq);
      frag.appendChild(buildMessageRow(msg));
      added += 1;
    }
    if (added > 0) feed.appendChild(frag);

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

  async function refreshWorkers(signal, gen = loopGen) {
    if (signal?.aborted || gen !== loopGen) return true;
    if (workersFetchGen === gen) return true;
    workersFetchGen = gen;
    try {
      const resp = await sharedCtx.api("/api/board/workers", signal ? { signal } : {});
      if (signal?.aborted || gen !== loopGen) return true;
      if (resp.status === 503) return false;
      if (!resp.ok) return true;
      const data = await resp.json();
      if (signal?.aborted || gen !== loopGen) return true;
      settingsMod?.applyServerSnapshot(data);
      workersMod?.render(data.workers, data.coordinator_online);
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
    logMod?.stopPoll();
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
        sharedCtx.api(`/api/board/messages?since=${headSeq}&limit=100`, { signal }),
        sharedCtx.api("/api/board/workers", { signal }),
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
        setOffline(true, formatErrorBody(raw, "Enable MCP Board in Settings (or start sushi with --mcp-port 12346)."));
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
      if (initMsgs.length === 0 && Number.isFinite(initHead) && initHead > headSeq) {
        headSeq = initHead;
      }

      if (workersResp.ok) {
        const wData = await workersResp.json();
        if (gen !== loopGen || signal.aborted) return;
        settingsMod?.applyServerSnapshot(wData);
        workersMod?.render(wData.workers, wData.coordinator_online);
      }
      settingsMod?.fetchSettings();
      setStatus("ok", "Live");
      startWorkerPoll(gen, signal);
      if (logMod?.getActiveWid() && !q("boardLogDrawer")?.hidden) logMod.startPoll({ reset: false });

      while (gen === loopGen && !signal.aborted && isVisible()) {
        const waitStart = Date.now();
        const waitResp = await sharedCtx.api(`/api/board/wait?since=${headSeq}&limit=100&timeout_ms=${WAIT_TIMEOUT_MS}`, { signal });
        if (gen !== loopGen || signal.aborted) return;

        if (waitResp.status === 403 || waitResp.status === 503 || waitResp.status === 401) {
          handleAuthOrOffline(waitResp.status, await waitResp.text());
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
        if (waitMsgs.length > 0) appendMessages(waitMsgs);
        else if (Number.isFinite(serverHead) && serverHead > headSeq) headSeq = serverHead;

        const caughtUp = !Number.isFinite(serverHead) || headSeq >= serverHead || waitMsgs.length === 0;
        if (caughtUp) await refreshWorkers(signal, gen);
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
      if (gen === loopGen) {
        stopWorkerPoll();
        logMod?.stopPoll();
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
      const resp = await sharedCtx.api("/api/board/post", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const raw = await resp.text();
      if (handleAuthOrOffline(resp.status, raw)) return;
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
      if (!offline) input.focus?.();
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
      const resp = await sharedCtx.api("/api/board/clear", { method: "POST" });
      const raw = await resp.text();
      if (resp.status === 403 || resp.status === 503 || resp.status === 401) {
        setClearConfirmOpen(false);
        if (resp.status === 401) setFeedback("");
        handleAuthOrOffline(resp.status, raw);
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
  q("boardDelivery")?.addEventListener("click", () => { if (!offline) setDeliveryMenuOpen(!deliveryMenuOpen); });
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
    const opt = e.target.closest?.('.board-delivery-opt[role="option"]');
    if (!opt?.dataset?.value) return;
    setDeliveryMode(opt.dataset.value, { close: true, focusTrigger: true });
  });
  q("boardDeliveryMenu")?.addEventListener("keydown", (e) => {
    const menu = q("boardDeliveryMenu");
    if (!menu) return;
    const opts = [...menu.querySelectorAll('.board-delivery-opt[role="option"]')];
    if (!opts.length) return;
    const idx = opts.indexOf(document.activeElement);
    if (e.key === "ArrowDown") { e.preventDefault(); opts[(idx + 1 + opts.length) % opts.length]?.focus(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); opts[(idx - 1 + opts.length) % opts.length]?.focus(); }
    else if (e.key === "Home") { e.preventDefault(); opts[0]?.focus(); }
    else if (e.key === "End") { e.preventDefault(); opts[opts.length - 1]?.focus(); }
    else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      const activeOpt = opts[idx >= 0 ? idx : 0];
      if (activeOpt?.dataset?.value) setDeliveryMode(activeOpt.dataset.value, { close: true, focusTrigger: true });
    } else if (e.key === "Escape") { e.preventDefault(); setDeliveryMenuOpen(false, { focusTrigger: true }); }
    else if (e.key === "Tab") setDeliveryMenuOpen(false);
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

  const boardInput = q("boardInput");
  if (boardInput) {
    const isBoardIme = attachImeGuard(boardInput);
    boardInput.addEventListener("keydown", (e) => {
      if (isBoardIme(e)) return;
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendPost();
      }
    });
  }
  q("boardRefresh")?.addEventListener("click", () => { if (isVisible()) startLoop({ reset: true }); });
  q("boardClearCancel")?.addEventListener("click", () => {
    if (clearing) return;
    clearConfirmPane?.close({ reason: "cancel", focusTrigger: true });
  });
  q("boardClearYes")?.addEventListener("click", () => clearBoard());
  q("boardRetry")?.addEventListener("click", () => { if (isVisible()) startLoop({ reset: true }); });
  q("boardOpenSettings")?.addEventListener("click", () => { q("navSettings")?.click(); });
  q("boardInspectorEmptyClose")?.addEventListener("click", () => {
    inspectorCollapsed = true;
    forceEmptyOpen = false;
    syncSplitState();
  });
  q("boardInspectorQuickPick")?.addEventListener("click", () => {
    const candidate = workersMod?.pickDefaultWorker();
    if (!candidate) return;
    const name = String(candidate.name || candidate.worker_id || "worker");
    const wid = String(candidate.worker_id || name);
    logMod?.open(wid, name, typeof candidate.log_path === "string" ? candidate.log_path : "", String(candidate.state || ""), candidate);
  });
  q("boardSplitToggle")?.addEventListener("click", () => {
    const drawer = q("boardLogDrawer");
    const emptyPane = q("boardInspectorEmpty");
    if (drawer && !drawer.hidden) { logMod?.close(); return; }
    if (emptyPane && !emptyPane.hidden) {
      inspectorCollapsed = true;
      forceEmptyOpen = false;
      syncSplitState();
      return;
    }
    inspectorCollapsed = false;
    const candidate = workersMod?.pickDefaultWorker();
    if (candidate) {
      const name = String(candidate.name || candidate.worker_id || "worker");
      const wid = String(candidate.worker_id || name);
      logMod?.open(wid, name, typeof candidate.log_path === "string" ? candidate.log_path : "", String(candidate.state || ""), candidate);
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
    let dragRect = null;
    let dragRaf = null;
    let pendingClientX = null;
    const pctFromClientX = (clientX) => {
      const rect = dragRect || workspace.getBoundingClientRect();
      if (!rect || rect.width <= 0) return splitPct;
      return ((clientX - rect.left) / rect.width) * 100;
    };
    const flushDragFrame = () => {
      dragRaf = null;
      if (!dragging || pendingClientX === null) return;
      const x = pendingClientX;
      pendingClientX = null;
      applySplitPct(pctFromClientX(x), { persist: false });
    };
    const onWindowMove = (e) => {
      if (!dragging) return;
      if (activePointerId !== null && e.pointerId !== undefined && e.pointerId !== activePointerId) return;
      pendingClientX = e.clientX;
      if (typeof requestAnimationFrame === "function") {
        if (dragRaf === null) dragRaf = requestAnimationFrame(flushDragFrame);
      } else {
        flushDragFrame();
      }
    };
    const onWindowUp = (e) => {
      if (!dragging) return;
      if (activePointerId !== null && e.pointerId !== undefined && e.pointerId !== activePointerId) return;
      finishDrag({ persist: true });
    };
    const onWindowBlur = () => finishDrag({ persist: false });
    const onWindowResize = () => { dragRect = null; };
    const finishDrag = ({ persist = true } = {}) => {
      if (!dragging) return;
      if (dragRaf !== null && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(dragRaf);
      }
      dragRaf = null;
      if (pendingClientX !== null) {
        const x = pendingClientX;
        pendingClientX = null;
        applySplitPct(pctFromClientX(x), { persist: false });
      }
      dragging = false;
      dragRect = null;
      const pid = activePointerId;
      activePointerId = null;
      window.removeEventListener("pointermove", onWindowMove);
      window.removeEventListener("pointerup", onWindowUp);
      window.removeEventListener("pointercancel", onWindowUp);
      window.removeEventListener("blur", onWindowBlur);
      window.removeEventListener("resize", onWindowResize);
      if (pid !== null) {
        try {
          if (typeof resizer.hasPointerCapture === "function" && resizer.hasPointerCapture(pid)) {
            resizer.releasePointerCapture(pid);
          }
        } catch {}
      }
      resizer.classList.remove("dragging");
      document.body?.classList?.remove("board-resizing");
      if (persist) applySplitPct(splitPct, { persist: true });
    };
    cancelSplitDrag = () => finishDrag({ persist: false });
    resizer.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || dragging) return;
      e.preventDefault();
      dragging = true;
      activePointerId = e.pointerId ?? null;
      dragRect = workspace.getBoundingClientRect();
      resizer.classList.add("dragging");
      document.body?.classList?.add("board-resizing");
      window.addEventListener("pointermove", onWindowMove);
      window.addEventListener("pointerup", onWindowUp);
      window.addEventListener("pointercancel", onWindowUp);
      window.addEventListener("blur", onWindowBlur);
      window.addEventListener("resize", onWindowResize);
      if (activePointerId !== null) {
        try { resizer.setPointerCapture(activePointerId); } catch {}
      }
      applySplitPct(pctFromClientX(e.clientX), { persist: false });
    });
    resizer.addEventListener("lostpointercapture", () => finishDrag({ persist: true }));
    resizer.addEventListener("dblclick", () => applySplitPct(SPLIT_DEFAULT_PCT, { persist: true }));
    resizer.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); applySplitPct(splitPct - 2, { persist: true }); }
      else if (e.key === "ArrowRight") { e.preventDefault(); applySplitPct(splitPct + 2, { persist: true }); }
      else if (e.key === "Home") { e.preventDefault(); applySplitPct(SPLIT_MIN_PCT, { persist: true }); }
      else if (e.key === "End") { e.preventDefault(); applySplitPct(SPLIT_MAX_PCT, { persist: true }); }
      else if (e.key === "Enter" || e.key === "0") { e.preventDefault(); applySplitPct(SPLIT_DEFAULT_PCT, { persist: true }); }
    });
  })();

  (() => {
    const h = q("boardWorkersResizer");
    if (!h) return;
    let drag = false, pid = null, y0 = 0, h0 = 0, m0 = null;
    const finish = (persist) => {
      if (!drag) return;
      drag = false;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      window.removeEventListener("blur", onBlur);
      if (pid !== null) { try { if (h.hasPointerCapture?.(pid)) h.releasePointerCapture(pid); } catch {} }
      pid = null; m0 = null;
      h.classList.remove("dragging");
      document.body?.classList?.remove("board-resizing-y");
      if (persist) applyWorkersRows(workersRows, { persist: true });
    };
    const onMove = (e) => {
      if (!drag || (pid !== null && e.pointerId !== undefined && e.pointerId !== pid)) return;
      const { headH, rowH } = m0 || workersRowMetrics();
      applyWorkersRows((h0 + (e.clientY - y0) - headH) / rowH, { persist: false });
    };
    const onUp = (e) => { if (drag && (pid === null || e.pointerId === undefined || e.pointerId === pid)) finish(true); };
    const onBlur = () => finish(false);
    cancelWorkersDrag = () => finish(false);
    h.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || drag) return;
      e.preventDefault();
      drag = true; pid = e.pointerId ?? null; y0 = e.clientY; m0 = workersRowMetrics();
      h0 = m0.headH + workersRows * m0.rowH;
      h.classList.add("dragging");
      document.body?.classList?.add("board-resizing-y");
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
      window.addEventListener("blur", onBlur);
      if (pid !== null) { try { h.setPointerCapture(pid); } catch {} }
    });
    h.addEventListener("lostpointercapture", () => finish(true));
    h.addEventListener("dblclick", () => applyWorkersRows(WROWS_DEF, { persist: true }));
    h.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "ArrowUp") { e.preventDefault(); applyWorkersRows(workersRows - 1, { persist: true }); }
      else if (e.key === "ArrowDown") { e.preventDefault(); applyWorkersRows(workersRows + 1, { persist: true }); }
      else if (e.key === "Home") { e.preventDefault(); applyWorkersRows(WROWS_MIN, { persist: true }); }
      else if (e.key === "End") { e.preventDefault(); applyWorkersRows(WROWS_MAX, { persist: true }); }
      else if (e.key === "Enter" || e.key === "0") { e.preventDefault(); applyWorkersRows(WROWS_DEF, { persist: true }); }
    });
  })();

  applyWorkersRows(loadWorkersRows(), { persist: false });
  applySplitPct(loadSplitPct(), { persist: false });
  syncSplitState();

  document.addEventListener("visibilitychange", () => {
    if (!active) return;
    if (document.visibilityState === "visible") startLoop();
    else {
      cancelSplitDrag();
      cancelWorkersDrag();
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
      if (on && isVisible()) {
        startLoop({ reset: headSeq === 0 });
      } else {
        cancelSplitDrag();
        setClearConfirmOpen(false);
        setDeliveryMenuOpen(false);
        UI.CollapsiblePane.closeGroup("board-top-pane");
        stopPolling();
      }
    },
    refresh() {
      if (isVisible()) startLoop({ reset: true });
    },
    openSettings() {
      settingsMod?.open("external");
    },
    syncSettings(snapshot) {
      settingsMod?.syncExternalSettings?.(snapshot);
    },
    openCreate() {
      createMod?.open("external");
    },
    _modules: { settings: settingsMod, create: createMod, workers: workersMod, log: logMod },
  };
})();
