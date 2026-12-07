(() => {
  "use strict";

  const q = (id) => document.getElementById(id);
  const WAIT_TIMEOUT_MS = 25000;
  const WORKER_POLL_MS = 4000;
  const MAX_DOM_MESSAGES = 500;

  let active = false;
  let headSeq = 0;
  let seenSeqs = new Set();
  let waitAbort = null;
  let retryTimer = null;
  let loopGen = 0;
  let sending = false;
  let clearing = false;
  let offline = false;
  let workerTimer = null;
  let workersFetchGen = null;

  const panel = () => q("boardPanel");
  const isVisible = () => active && document.visibilityState === "visible";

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

  function setOffline(isOff, detail, { title = "MCP message board is off", tone = "warn", statusLabel = "Offline" } = {}) {
    offline = isOff;
    if (isOff) {
      stopWorkerPoll();
      setClearConfirmOpen(false);
    }
    const clearBtn = q("boardClear");
    if (clearBtn) clearBtn.disabled = isOff || clearing;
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

  // XSS-safe plain-text renderer with highlighted `@mention` badges matching backend boundary rules.
  function renderMessageText(container, text) {
    const s = String(text ?? "");
    const re = /@([A-Za-z0-9][A-Za-z0-9_-]{0,31})/g;
    let last = 0;
    let m;
    while ((m = re.exec(s)) !== null) {
      const at = m.index;
      const end = at + m[0].length;
      const prevOk = at === 0 || !/[A-Za-z0-9_.]/.test(s[at - 1]);
      const nextOk = end >= s.length || !/[A-Za-z0-9_(-]/.test(s[end]);
      if (!prevOk || !nextOk) continue;
      if (at > last) container.appendChild(document.createTextNode(s.slice(last, at)));
      const pill = el("span", "board-mention" + (m[1].toLowerCase() === "all" ? " all" : ""), m[0]);
      container.appendChild(pill);
      last = end;
    }
    if (last < s.length) container.appendChild(document.createTextNode(s.slice(last)));
  }

  function buildMessageRow(msg) {
    const row = el("article", "board-msg");
    row.dataset.seq = String(msg.seq);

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

    const body = el("div", "board-msg-body");
    renderMessageText(body, msg.text);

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

  function formatChars(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return null;
    if (v < 1000) return String(Math.round(v));
    const k = v / 1000;
    return (k >= 10 ? Math.round(k) : Math.round(k * 10) / 10) + "k";
  }

  function renderWorkers(workers) {
    const strip = q("boardWorkers");
    const countNode = q("boardWorkerCount");
    if (!strip) return;
    const list = Array.isArray(workers) ? workers : [];
    const liveCount = list.filter((w) => w.state !== "exited").length;
    if (countNode) countNode.textContent = list.length ? `${liveCount} active · ${list.length} total` : "0 workers";

    strip.replaceChildren();
    if (!list.length) {
      strip.appendChild(el("span", "board-workers-empty", "No active RPC workers. Mention @name once workers are spawned via MCP."));
      return;
    }

    for (const w of list) {
      const state = String(w.state || "unknown");
      const name = String(w.name || w.worker_id || "worker");
      const wid = String(w.worker_id || name);
      const crashed = state === "exited" && typeof w.exit_code === "number" && w.exit_code !== 0;
      const exitDetail = crashed
        ? (w.exit_code < 0 ? `signal ${Math.abs(w.exit_code)}` : `exit ${w.exit_code}`)
        : "";
      const card = el("div", "board-worker state-" + state);

      const mentionBtn = el("button", "board-worker-pick");
      mentionBtn.type = "button";
      let title = `Click to insert @${name} (${wid}, pid ${w.pid ?? "?"})`;
      if (crashed) {
        title += ` · ${exitDetail}`;
        const stderr = typeof w.stderr_preview === "string" ? w.stderr_preview.trim() : "";
        if (stderr) title += `\n${stderr}`;
      }
      mentionBtn.title = title;
      mentionBtn.addEventListener("click", () => insertMention(name));

      const dot = el("span", "dot " + (state === "running" ? "ok" : state === "idle" ? "warn" : state === "error" ? "err" : ""));
      mentionBtn.appendChild(dot);
      mentionBtn.appendChild(el("span", "board-worker-name", "@" + name));
      const stateLabel = crashed ? `exited · ${exitDetail}` : state;
      mentionBtn.appendChild(el("span", "board-worker-state" + (crashed ? " bad" : ""), stateLabel));

      const stats = el("span", "board-worker-stats num", `${w.turns ?? 0}t · ${w.tool_calls ?? 0}c`);
      if (state === "running") {
        const streaming = formatChars(w.streaming_chars);
        const thinking = formatChars(w.thinking_chars);
        if (streaming) stats.appendChild(el("span", "board-worker-live", ` · ${streaming} ch`));
        else if (thinking) stats.appendChild(el("span", "board-worker-live", ` · ${thinking} think`));
      }
      mentionBtn.appendChild(stats);
      card.appendChild(mentionBtn);

      if (state !== "exited") {
        const abortBtn = el("button", "icon-btn board-worker-abort");
        abortBtn.type = "button";
        abortBtn.title = `Terminate worker ${name} (${wid})`;
        abortBtn.setAttribute("aria-label", `Terminate worker ${name}`);
        abortBtn.appendChild(icon("stop", 12));
        abortBtn.addEventListener("click", () => abortWorker(wid, name));
        card.appendChild(abortBtn);
      }

      strip.appendChild(card);
    }
  }

  async function abortWorker(wid, name) {
    const ok = await confirmAction({
      title: `Terminate worker @${name}?`,
      body: "Sends abort and terminates the worker subprocess.",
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
      if (isVisible()) refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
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
      renderWorkers(data.workers);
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
    if (waitAbort) {
      waitAbort.abort();
      waitAbort = null;
    }
  }

  async function startLoop({ reset = false } = {}) {
    stopPolling();
    if (!isVisible()) return;

    if (reset) headSeq = 0;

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
      const initMsgs = Array.isArray(msgData.messages) ? msgData.messages : [];
      if (!reset && Number.isFinite(initHead) && initHead < headSeq) {
        startLoop({ reset: true });
        return;
      }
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
        renderWorkers(wData.workers);
      }
      setStatus("ok", "Live");
      startWorkerPoll(gen, signal);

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
        const waitMsgs = Array.isArray(waitData.messages) ? waitData.messages : [];
        if (Number.isFinite(serverHead) && serverHead < headSeq) {
          startLoop({ reset: true });
          return;
        }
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

    sending = true;
    if (btn) btn.disabled = true;
    setFeedback("Sending…");
    try {
      const body = { agent: "user", text };
      if (q("boardSilent")?.checked) body.notify = false;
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
      if (res.failed) parts.push(`failed ${res.failed}`);
      setFeedback(parts.join(" · "));
      if (isVisible()) refreshWorkers(waitAbort?.signal, loopGen).catch(() => {});
    } catch (err) {
      setFeedback("Send failed: " + (err?.message || err), true);
    } finally {
      sending = false;
      if (btn) btn.disabled = false;
      input.focus();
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

  document.addEventListener("visibilitychange", () => {
    if (!active) return;
    if (document.visibilityState === "visible") startLoop();
    else stopPolling();
  });
  window.addEventListener("pagehide", () => stopPolling());

  window.sushiBoard = {
    show(view) {
      const on = view === "board";
      active = on;
      const p = panel();
      if (p) p.hidden = !on;
      if (on && document.visibilityState === "visible") {
        startLoop({ reset: headSeq === 0 });
      } else {
        setClearConfirmOpen(false);
        stopPolling();
      }
    },
    refresh() {
      if (isVisible()) startLoop({ reset: true });
    },
  };
})();
