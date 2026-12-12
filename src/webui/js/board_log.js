/* ============================================================================
   Board Live Log Drawer Module (`src/webui/js/board_log.js`)
   Live session viewer (`#boardLogDrawer`) with 24px PixelAvatar, Full Access/Read Only pill,
   model chip, category filter chips (including `compaction` events), live
   streaming cards (tool / thinking / assistant), direct steer composer, and
   Stop / Terminate controls.
   ============================================================================ */
(() => {
  "use strict";

  const mods = (window.SushiBoardModules = window.SushiBoardModules || {});

  const LOG_POLL_FAST_MS = 750;
  const LOG_POLL_IDLE_MS = 2500;
  const LOG_LIMIT = 200;
  const MAX_DOM_LOG_ENTRIES = 500;
  const LOG_CATEGORIES = [
    { id: "all", label: "All" },
    { id: "thinking", label: "Thinking" },
    { id: "tool", label: "Tool" },
    { id: "compaction", label: "Compaction" },
    { id: "board", label: "Board" },
    { id: "assistant", label: "Assistant" },
    { id: "usage", label: "Usage" },
    { id: "lifecycle", label: "Lifecycle" },
  ];
  const LOG_CATEGORY_MAP = new Map(LOG_CATEGORIES.map((c) => [c.id, c]));
  const SERVER_LOG_CATEGORIES = ["thinking", "tool", "board", "assistant", "usage", "lifecycle"];
  const VALID_LOG_CATEGORIES = new Set(["thinking", "tool", "compaction", "board", "assistant", "usage", "lifecycle"]);

  function isCompactionEntry(entry) {
    if (!entry || typeof entry !== "object") return false;
    return String(entry.kind || "").toLowerCase() === "compaction" ||
      String(entry.category || "").toLowerCase() === "compaction";
  }

  // Split streaming markdown into a finalized prefix (complete top-level blocks
  // separated by blank lines outside open code fences) and the active trailing block.
  function splitStableMarkdownPrefix(text) {
    if (!text || text.indexOf("\n\n") === -1) return { stable: "", tail: text || "" };
    let fenceChar = "";
    let fenceLen = 0;
    let lastSafeBreak = 0;
    let sawBlank = false;
    let pos = 0;
    const len = text.length;
    while (pos < len) {
      let nl = text.indexOf("\n", pos);
      const lineEnd = nl === -1 ? len : nl;
      const line = text.slice(pos, lineEnd);
      const nextPos = nl === -1 ? len : nl + 1;
      const trimmed = line.trim();

      if (fenceChar) {
        const closeMatch = line.match(/^\s*(`{3,}|~{3,})\s*$/);
        if (closeMatch && closeMatch[1][0] === fenceChar && closeMatch[1].length >= fenceLen) {
          fenceChar = "";
          fenceLen = 0;
        }
        sawBlank = false;
      } else {
        const openMatch = line.match(/^\s*(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/);
        if (openMatch) {
          if (sawBlank && pos > lastSafeBreak) lastSafeBreak = pos;
          fenceChar = openMatch[1][0];
          fenceLen = openMatch[1].length;
          sawBlank = false;
        } else if (!trimmed) {
          sawBlank = true;
        } else {
          if (sawBlank) {
            const continuesBlock =
              /^(?:\s{2,}|\t)/.test(line) ||
              /^\s*[-*+]\s/.test(line) ||
              /^\s*\d+[.)]\s/.test(line) ||
              trimmed[0] === ">" ||
              trimmed[0] === "|";
            if (!continuesBlock && pos > lastSafeBreak) lastSafeBreak = pos;
          }
          sawBlank = false;
        }
      }
      pos = nextPos;
    }
    return lastSafeBreak > 0
      ? { stable: text.slice(0, lastSafeBreak), tail: text.slice(lastSafeBreak) }
      : { stable: "", tail: text };
  }

  function createLogDrawer(ctx) {
    const UI = ctx.UI;
    const q = ctx.q;

    let logWorker = null;
    let logCategory = "all";
    let logHead = 0;
    let logSeenSeqs = new Set();
    let domEntryCount = 0;
    let filterBtns = null;
    let lastFilterSig = "";
    let logGen = 0;
    let logTimer = null;
    let logAbort = null;
    let logFetchingGen = null;
    let sessionSending = false;
    let stoppingTurn = false;

    const avatarCtrl = UI.PixelAvatar.create({ name: "worker", size: 24 });
    const avatarHost = q("boardLogAvatar");
    if (avatarHost) avatarHost.replaceChildren(avatarCtrl.el);

    const accessPill = UI.StatusPill.create({ label: "Read Only", tone: "ro", mono: true, hidden: true });
    const accessHost = q("boardLogAccessHost");
    if (accessHost) accessHost.replaceChildren(accessPill.el);

    function setLogPathDisplay(logPath) {
      const node = q("boardLogPath");
      if (!node) return;
      const clean = typeof logPath === "string" ? logPath.trim() : "";
      UI.patchText(node, clean);
      UI.patchAttr(node, "title", clean || null);
      UI.patchHidden(node, !clean);
    }

    function updateSessionHeader(data = {}) {
      if (!logWorker) return;
      if (typeof data.name === "string" && data.name) logWorker.name = data.name;
      if (typeof data.state === "string" && data.state) logWorker.state = data.state;
      if (typeof data.log_path === "string" && data.log_path.trim()) logWorker.logPath = data.log_path.trim();
      if (typeof data.access_mode === "string" && data.access_mode) logWorker.access = data.access_mode;
      else if (typeof data.access === "string" && data.access) logWorker.access = data.access;
      if (typeof data.model === "string" && data.model) logWorker.model = data.model;

      const dead = logWorker.state === "exited" || logWorker.state === "done" || logWorker.state === "aborted";
      if (avatarHost) {
        avatarCtrl.update({ name: logWorker.name, dead });
        UI.patchHidden(avatarHost, false);
      }

      if (logWorker.access === "read_only" || logWorker.access === "full_access") {
        const isRo = logWorker.access === "read_only";
        accessPill.update({
          label: isRo ? "Read Only" : "Full Access",
          tone: isRo ? "ro" : "rw",
          title: isRo ? "Read Only" : "Full Access",
          hidden: false,
        });
      } else {
        accessPill.update({ hidden: true });
      }

      const modelChip = q("boardLogModelChip");
      if (modelChip) {
        if (logWorker.model) {
          UI.patchText(modelChip, ctx.shortenModelName(logWorker.model));
          UI.patchAttr(modelChip, "title", logWorker.model);
          UI.patchHidden(modelChip, false);
        } else {
          UI.patchHidden(modelChip, true);
        }
      }

      const titleNode = q("boardLogTitle");
      if (titleNode) {
        const label = `@${logWorker.name}`;
        UI.patchText(titleNode, label);
        UI.patchAttr(titleNode, "title", label);
      }

      const stateNode = q("boardLogState");
      const stateDot = q("boardLogStateDot");
      const stateLabel = q("boardLogStateLabel");
      if (stateNode && stateDot && stateLabel) {
        const st = logWorker.state || "";
        if (st) {
          const nextDotCls = "dot " + (
            st === "running" || st === "working" ? "ok"
              : st === "idle" || st === "paused" || st === "compacting" ? "warn"
                : st === "error" || st === "aborted" ? "err"
                  : ""
          );
          if (stateDot.className !== nextDotCls) stateDot.className = nextDotCls;
          UI.patchText(stateLabel, st);
          UI.patchHidden(stateNode, false);
        } else {
          UI.patchHidden(stateNode, true);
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
          let pt = `${ctx.formatChars(ptok)} ptok`;
          if (Number.isFinite(cached) && cached > 0) {
            const pct = Math.min(100, Math.round((cached / ptok) * 100));
            pt += ` (${pct}% cached)`;
          }
          parts.push(pt);
        }
        if (Number.isFinite(ctok) && ctok > 0) {
          parts.push(`${ctx.formatChars(ctok)} ctok`);
        }
        if (parts.length > 0) {
          UI.patchText(statsNode, parts.join(" · "));
          UI.patchHidden(statsNode, false);
        } else if (data.resetStats) {
          UI.patchText(statsNode, "");
          UI.patchHidden(statsNode, true);
        }
      }

      setLogPathDisplay(logWorker.logPath);

      const stopBtn = q("boardSessionStop");
      if (stopBtn) UI.patchHidden(stopBtn, logWorker.state !== "running" && logWorker.state !== "working");
      const termBtn = q("boardSessionTerminate");
      if (termBtn) UI.patchHidden(termBtn, !logWorker.state || dead);

      const input = q("boardSessionInput");
      if (input) {
        const nextPh = `Message @${logWorker.name}… (Enter to steer/wake)`;
        if (input.placeholder !== nextPh) input.placeholder = nextPh;
        UI.patchAttr(input, "aria-label", `Message @${logWorker.name}`);
      }
    }

    function getFilterButtons() {
      const bar = q("boardLogFilters");
      if (!bar) return null;
      if (!filterBtns || !filterBtns.length || !bar.contains(filterBtns[0])) {
        filterBtns = [...bar.querySelectorAll(".board-log-filter")];
      }
      return filterBtns;
    }

    function renderLogFilters(counts) {
      const btns = getFilterButtons();
      if (!btns) return;
      const map = counts && typeof counts === "object" ? counts : null;
      let total = 0;
      if (map) {
        for (const cat of SERVER_LOG_CATEGORIES) {
          const n = Number(map[cat]);
          if (Number.isFinite(n) && n > 0) total += n;
        }
      }
      let sig = logCategory + "|";
      for (const btn of btns) {
        const cat = btn.dataset.category || "all";
        let count = 0;
        if (map) {
          if (cat === "all") count = total;
          else {
            const n = Number(map[cat]);
            if (Number.isFinite(n) && n > 0) count = n;
          }
        }
        sig += count + ",";
      }
      if (sig === lastFilterSig) return;
      lastFilterSig = sig;
      for (const btn of btns) {
        const cat = btn.dataset.category || "all";
        const meta = LOG_CATEGORY_MAP.get(cat);
        const baseLabel = meta ? meta.label : cat;
        let count = 0;
        if (map) {
          if (cat === "all") count = total;
          else {
            const n = Number(map[cat]);
            if (Number.isFinite(n) && n > 0) count = n;
          }
        }
        UI.patchText(btn, count > 0 ? `${baseLabel} (${count})` : baseLabel);
        const isActive = cat === logCategory;
        btn.classList.toggle("active", isActive);
        UI.patchAttr(btn, "aria-pressed", isActive ? "true" : "false");
      }
    }

    function buildLogEntryRow(entry) {
      const isErr = entry.is_error === true;
      const isComp = isCompactionEntry(entry);
      const rawCat = isComp ? "compaction" : String(entry.category || "other").toLowerCase();
      const safeCat = VALID_LOG_CATEGORIES.has(rawCat) ? rawCat : "other";
      const isInline = safeCat === "usage" || safeCat === "lifecycle" || safeCat === "compaction";
      const row = UI.el("article", {
        class: `board-log-entry entry-${safeCat}` + (isInline ? " entry-inline" : "") + (isErr ? " is-error" : ""),
        dataset: entry.seq !== undefined && entry.seq !== null ? { seq: String(entry.seq) } : null,
      });

      const head = UI.el("div", { class: "board-log-row-head" });
      const ts = UI.el("time", { class: "board-log-ts num", text: ctx.formatTime(entry.ts_ms) });
      if (entry.ts_ms) {
        const d = new Date(Number(entry.ts_ms));
        if (!Number.isNaN(d.getTime())) ts.title = d.toISOString();
      }
      head.appendChild(ts);

      if (entry.turn !== undefined && entry.turn !== null && entry.turn !== "") {
        head.appendChild(UI.el("span", { class: "board-log-turn num", text: "t" + String(entry.turn) }));
      }
      head.appendChild(UI.el("span", { class: "board-log-cat cat-" + safeCat, text: rawCat }));

      if (typeof entry.tool === "string" && entry.tool) {
        head.appendChild(UI.el("span", { class: "board-log-tool mono", text: entry.tool }));
      }
      if (typeof entry.kind === "string" && entry.kind && entry.kind.toLowerCase() !== rawCat) {
        head.appendChild(UI.el("span", { class: "board-log-kind", text: entry.kind }));
      }
      const dur = entry.duration_ms ?? entry.elapsed_ms;
      if (typeof dur === "number" && Number.isFinite(dur)) {
        head.appendChild(UI.el("span", { class: "board-log-dur num", text: `${Math.round(dur)}ms` }));
      }
      if (isErr) {
        head.appendChild(UI.el("span", { class: "board-log-err", text: "error" }));
      } else if (safeCat === "tool" && entry.is_error === false) {
        head.appendChild(UI.el("span", { class: "board-log-ok", text: "ok" }));
      }

      let summaryText = typeof entry.summary === "string" ? entry.summary : "";
      if (safeCat === "compaction" && !summaryText) {
        const before = Number(entry.before_tokens);
        const after = Number(entry.after_tokens);
        const modelUsed = typeof entry.model_used === "string" ? ctx.shortenModelName(entry.model_used) : "";
        const parts = [];
        if (Number.isFinite(before) && Number.isFinite(after)) {
          parts.push(`${ctx.formatCompactTokens(before) || before} → ${ctx.formatCompactTokens(after) || after} tok`);
        }
        if (modelUsed) parts.push(`via ${modelUsed}`);
        summaryText = parts.join(" ");
      }
      const fullText = typeof entry.text === "string" ? entry.text : "";

      if (isInline) {
        if (summaryText) head.appendChild(UI.el("span", { class: "board-log-inline-text", text: summaryText }));
        row.appendChild(head);
        if (fullText && fullText !== summaryText) {
          const details = UI.el("details", { class: "board-log-detail" },
            UI.el("summary", { text: "Details" }),
            UI.el("pre", { class: "mono", text: fullText }),
          );
          row.appendChild(details);
        }
        return row;
      }

      row.appendChild(head);

      if (safeCat === "thinking") {
        const thoughtBody = fullText || summaryText;
        if (thoughtBody) {
          const lenLabel = ctx.formatChars(thoughtBody.length) || String(thoughtBody.length);
          const body = UI.el("div", { class: "board-log-detail-md board-md" });
          ctx.renderBoardMarkdown(body, thoughtBody, { mentions: false });
          row.appendChild(UI.el("details", { class: "board-log-detail" },
            UI.el("summary", { text: `Thought · ${lenLabel} ch` }),
            body,
          ));
        }
        return row;
      }

      if (safeCat === "assistant") {
        const msgBody = fullText || summaryText;
        if (msgBody) {
          const body = UI.el("div", { class: "board-log-assistant-body board-md" });
          ctx.renderBoardMarkdown(body, msgBody, { mentions: false });
          row.appendChild(body);
        }
        return row;
      }

      if (safeCat === "board") {
        // Prefer the full message text: `summary` is a whitespace-collapsed lead-in preview
        // (<=240 bytes server-side, delivery tag + truncated text) that destroys Markdown structure.
        // Render the complete text inline (same Markdown quality as the feed) and keep the summary
        // available in Details only when it adds information beyond the text.
        const bodyText = fullText || summaryText;
        let renderedBody = null;
        if (bodyText) {
          renderedBody = UI.el("div", { class: "board-log-summary board-md" });
          ctx.renderBoardMarkdown(renderedBody, bodyText, { mentions: true });
          row.appendChild(renderedBody);
        }
        if (summaryText && fullText && fullText !== summaryText && fullText !== bodyText) {
          const body = UI.el("div", { class: "board-log-detail-md board-md" });
          ctx.renderBoardMarkdown(body, fullText, { mentions: true });
          row.appendChild(UI.el("details", { class: "board-log-detail" },
            UI.el("summary", { text: "Details" }),
            body,
          ));
        }
        return row;
      }

      if (summaryText) {
        row.appendChild(UI.el("div", { class: "board-log-summary" + (safeCat === "tool" ? " mono" : ""), text: summaryText }));
      }
      if (fullText && fullText !== summaryText) {
        row.appendChild(UI.el("details", { class: "board-log-detail" },
          UI.el("summary", { text: safeCat === "tool" ? "Output" : "Details" }),
          UI.el("pre", { class: "mono", text: fullText }),
        ));
      }
      return row;
    }

    function renderStreamingBoardMarkdown(body, text) {
      const s = String(text ?? "");
      const prevFrozen = body._frozenText || "";
      if (prevFrozen && !s.startsWith(prevFrozen)) {
        body.replaceChildren();
        body._frozenText = "";
        body._tailEl = null;
      }
      if (!body._tailEl || body._tailEl.parentNode !== body) {
        body._tailEl = UI.el("div", { class: "board-live-tail" });
        body.appendChild(body._tailEl);
      }
      const frozenLen = body._frozenText ? body._frozenText.length : 0;
      const remainder = frozenLen > 0 ? s.slice(frozenLen) : s;
      const { stable, tail } = splitStableMarkdownPrefix(remainder);
      if (stable) {
        const tmp = document.createElement("div");
        ctx.renderBoardMarkdown(tmp, stable, { mentions: false });
        const frag = document.createDocumentFragment();
        while (tmp.firstChild) frag.appendChild(tmp.firstChild);
        body.insertBefore(frag, body._tailEl);
        body._frozenText = s.slice(0, frozenLen + stable.length);
      }
      if (tail) {
        ctx.renderBoardMarkdown(body._tailEl, tail, { mentions: false });
      } else {
        body._tailEl.replaceChildren();
      }
    }

    function renderSessionLive(live) {
      const container = q("boardSessionLive");
      if (!container) return false;
      const obj = live && typeof live === "object" ? live : null;
      const activeTool = obj && typeof obj.active_tool === "string" ? obj.active_tool.trim() : "";
      const activeToolArgs = obj && typeof obj.active_tool_args === "string" ? obj.active_tool_args.trim() : "";
      const thinkingText = obj && typeof obj.thinking_text === "string" ? obj.thinking_text : "";
      const assistantText = obj && typeof obj.assistant_text === "string" ? obj.assistant_text : "";
      const hasAny = Boolean(activeTool || thinkingText || assistantText);

      if (!hasAny) {
        if (!container.hidden || container.childNodes.length > 0) {
          for (const md of container.querySelectorAll(".board-live-md")) {
            md._frozenText = "";
            md._tailEl = null;
            md._rawText = "";
          }
          UI.patchHidden(container, true);
          container.replaceChildren();
        }
        return false;
      }

      // Batch all scroll layout reads BEFORE any DOM writes.
      const scrollBox = q("boardSessionBody");
      const bodyNearBottom = scrollBox ? scrollBox.scrollHeight - scrollBox.scrollTop - scrollBox.clientHeight < 64 : false;
      let toolCard = container.querySelector(".live-tool");
      let thinkCard = container.querySelector(".live-thinking");
      let asstCard = container.querySelector(".live-assistant");
      let thinkBody = thinkCard?.querySelector(".board-live-md") || null;
      let asstBody = asstCard?.querySelector(".board-live-md") || null;
      const thinkNearBottom = !thinkBody || thinkBody.scrollHeight - thinkBody.scrollTop - thinkBody.clientHeight < 48;
      const asstNearBottom = !asstBody || asstBody.scrollHeight - asstBody.scrollTop - asstBody.clientHeight < 48;

      UI.patchHidden(container, false);

      if (activeTool) {
        if (!toolCard) {
          toolCard = UI.el("div", { class: "board-live-card live-tool" });
          container.prepend(toolCard);
        }
        const toolSig = activeTool + "\0" + activeToolArgs;
        if (toolCard._sig !== toolSig) {
          toolCard._sig = toolSig;
          const head = UI.el("div", { class: "board-live-head" },
            UI.el("span", { class: "board-live-pulse" }),
            UI.el("span", { text: "Running" }),
            UI.el("span", { class: "board-log-tool mono", text: activeTool }),
            activeToolArgs ? UI.el("span", { class: "board-live-args mono", text: activeToolArgs }) : null,
          );
          toolCard.replaceChildren(head);
        }
      } else if (toolCard) {
        toolCard.remove();
      }

      let thinkUpdated = false;
      if (thinkingText) {
        if (!thinkCard) {
          thinkBody = UI.el("div", { class: "board-live-md board-md" });
          thinkCard = UI.el("div", { class: "board-live-card live-thinking" },
            UI.el("div", { class: "board-live-head" },
              UI.el("span", { class: "board-live-pulse" }),
              UI.el("span", { class: "board-live-label" }),
            ),
            thinkBody,
          );
          if (asstCard && asstCard.parentNode === container) container.insertBefore(thinkCard, asstCard);
          else container.appendChild(thinkCard);
        }
        const tChars = Number(obj.thinking_chars);
        const tCount = Number.isFinite(tChars) && tChars > 0 ? tChars : thinkingText.length;
        const tFmt = ctx.formatChars(tCount) || String(tCount);
        const label = thinkCard.querySelector(".board-live-label");
        if (label) {
          const turnTag = obj.turn !== undefined && obj.turn !== null && obj.turn !== "" ? ` · t${obj.turn}` : "";
          UI.patchText(label, `Thinking… (${tFmt} ch${turnTag})`);
        }
        if (thinkBody && thinkBody._rawText !== thinkingText) {
          thinkBody._rawText = thinkingText;
          renderStreamingBoardMarkdown(thinkBody, thinkingText);
          thinkUpdated = true;
        }
      } else if (thinkCard) {
        if (thinkBody) {
          thinkBody._frozenText = "";
          thinkBody._tailEl = null;
          thinkBody._rawText = "";
        }
        thinkCard.remove();
        thinkBody = null;
      }

      let asstUpdated = false;
      if (assistantText) {
        if (!asstCard) {
          asstBody = UI.el("div", { class: "board-live-md board-md" });
          asstCard = UI.el("div", { class: "board-live-card live-assistant" },
            UI.el("div", { class: "board-live-head" },
              UI.el("span", { class: "board-live-pulse" }),
              UI.el("span", { class: "board-live-label" }),
            ),
            asstBody,
          );
          container.appendChild(asstCard);
        }
        const sChars = Number(obj.streaming_chars);
        const sCount = Number.isFinite(sChars) && sChars > 0 ? sChars : assistantText.length;
        const sFmt = ctx.formatChars(sCount) || String(sCount);
        const label = asstCard.querySelector(".board-live-label");
        if (label) UI.patchText(label, `Streaming… (${sFmt} ch)`);
        if (asstBody && asstBody._rawText !== assistantText) {
          asstBody._rawText = assistantText;
          renderStreamingBoardMarkdown(asstBody, assistantText);
          asstUpdated = true;
        }
      } else if (asstCard) {
        if (asstBody) {
          asstBody._frozenText = "";
          asstBody._tailEl = null;
          asstBody._rawText = "";
        }
        asstCard.remove();
        asstBody = null;
      }

      // Batch all scrollTop writes AFTER all DOM mutations.
      if (thinkUpdated && thinkNearBottom && thinkBody) thinkBody.scrollTop = thinkBody.scrollHeight;
      if (asstUpdated && asstNearBottom && asstBody) asstBody.scrollTop = asstBody.scrollHeight;
      if (scrollBox && bodyNearBottom) scrollBox.scrollTop = scrollBox.scrollHeight;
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
        domEntryCount = 0;
      }

      let added = 0;
      const frag = document.createDocumentFragment();
      for (const entry of entries || []) {
        const seq = Number(entry.seq);
        if (Number.isFinite(seq)) {
          if (seq > logHead) logHead = seq;
          if (logSeenSeqs.has(seq)) continue;
          logSeenSeqs.add(seq);
        }
        frag.appendChild(buildLogEntryRow(entry));
        added += 1;
      }

      if (added > 0) {
        if (domEntryCount === 0) {
          const emptyNode = list.querySelector(".board-log-empty");
          if (emptyNode) emptyNode.remove();
        }
        list.appendChild(frag);
        domEntryCount += added;
      }

      while (domEntryCount > MAX_DOM_LOG_ENTRIES) {
        const first = list.firstElementChild;
        if (!first) { domEntryCount = 0; break; }
        if (first.dataset.seq !== undefined) logSeenSeqs.delete(Number(first.dataset.seq));
        first.remove();
        domEntryCount -= 1;
      }

      const hasEntries = domEntryCount > 0;
      if (!hasEntries && (!hasLive || logCategory !== "all")) {
        list.replaceChildren(UI.el("div", {
          class: "board-log-empty",
          text: logCategory === "all"
            ? "No session events yet for this worker."
            : `No ${logCategory} events yet.`,
        }));
      } else if (hasEntries || hasLive) {
        if (!hasEntries && hasLive && logCategory === "all") {
          const emptyNode = list.querySelector(".board-log-empty");
          if (emptyNode) emptyNode.remove();
        }
        if (scrollBox && (added > 0 || reset) && (nearBottom || reset)) {
          scrollBox.scrollTop = scrollBox.scrollHeight;
        }
      }
    }

    function stopPoll() {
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
      if (!logWorker || !ctx.isVisible() || ctx.isOffline() || gen !== logGen || signal?.aborted) return;
      const d = q("boardLogDrawer");
      if (!d || d.hidden) return;
      clearTimeout(logTimer);
      const delay = logWorker.state === "running" || logWorker.state === "working" ? LOG_POLL_FAST_MS : LOG_POLL_IDLE_MS;
      logTimer = setTimeout(() => {
        logTimer = null;
        if (!logWorker || !ctx.isVisible() || ctx.isOffline() || gen !== logGen || signal?.aborted) return;
        const drawer = q("boardLogDrawer");
        if (!drawer || drawer.hidden) return;
        fetchWorkerLogs({ reset: false, gen, signal });
      }, delay);
    }

    async function fetchWorkerLogs({ reset = false, gen = logGen, signal = logAbort?.signal } = {}) {
      if (!logWorker || gen !== logGen || signal?.aborted || ctx.isOffline() || !ctx.isVisible()) return;
      const drawer = q("boardLogDrawer");
      if (!drawer || drawer.hidden) return;
      if (logFetchingGen === gen) return;
      logFetchingGen = gen;
      const since = reset ? 0 : logHead;
      const wid = logWorker.wid;
      const cat = logCategory;
      // Backend /log accepts the 6 canonical server categories; compaction events live under lifecycle with kind="compaction".
      const apiCat = cat === "compaction" ? "lifecycle" : cat;
      const url = `/api/board/workers/${encodeURIComponent(wid)}/log?category=${encodeURIComponent(apiCat)}&since=${since}&limit=${LOG_LIMIT}`;
      let retryReset = false;
      let stopOn404 = false;
      try {
        const resp = await ctx.api(url, signal ? { signal } : {});
        if (gen !== logGen || signal?.aborted || !logWorker || logWorker.wid !== wid) return;
        if (resp.status === 401 || resp.status === 403 || resp.status === 503) {
          ctx.handleAuthOrOffline(resp.status, await resp.text());
          return;
        }
        if (resp.status === 404) {
          stopOn404 = true;
          stopPoll();
          renderSessionLive(null);
          domEntryCount = 0;
          const list = q("boardLogList");
          if (list) list.replaceChildren(UI.el("div", { class: "board-log-empty", text: "Worker session no longer available (pruned)." }));
          return;
        }
        if (!resp.ok) {
          const errText = ctx.formatErrorBody(await resp.text(), `HTTP ${resp.status}`);
          if (gen !== logGen || signal?.aborted || !logWorker) return;
          const list = q("boardLogList");
          if (list && (reset || domEntryCount === 0)) {
            domEntryCount = 0;
            list.replaceChildren(UI.el("div", { class: "board-log-empty", text: `Failed to load session: ${errText}` }));
          }
          return;
        }
        const data = await resp.json();
        if (gen !== logGen || signal?.aborted || !logWorker || logWorker.wid !== wid) return;

        updateSessionHeader(data);
        renderLogFilters(data.counts);
        const hasLive = renderSessionLive(data.live);

        const rawEntries = Array.isArray(data.entries) ? data.entries : [];
        const serverHead = Number(data.head);
        if (!reset && Number.isFinite(serverHead) && serverHead < logHead) {
          logHead = 0;
          logSeenSeqs.clear();
          retryReset = true;
          return;
        }
        let maxRawSeq = logHead;
        for (const e of rawEntries) {
          const s = Number(e?.seq);
          if (Number.isFinite(s) && s > maxRawSeq) maxRawSeq = s;
        }
        const entries = cat === "compaction" ? rawEntries.filter(isCompactionEntry) : rawEntries;
        appendLogEntries(entries, { reset, hasLive });
        if (maxRawSeq > logHead) logHead = maxRawSeq;
        if (rawEntries.length < LOG_LIMIT && Number.isFinite(serverHead) && serverHead > logHead) {
          logHead = serverHead;
        }
      } catch (err) {
        if ((err?.name === "AbortError" && signal?.aborted) || gen !== logGen) return;
        const list = q("boardLogList");
        if (list && (reset || domEntryCount === 0 || list.children.length === 0)) {
          domEntryCount = 0;
          if (reset) renderSessionLive(null);
          const msg = err?.message ? `Failed to load session: ${err.message}` : "Failed to load session.";
          list.replaceChildren(UI.el("div", { class: "board-log-empty", text: msg }));
        }
      } finally {
        if (logFetchingGen === gen) logFetchingGen = null;
        if (stopOn404) {
          // Pruned worker: keep polling stopped.
        } else if (retryReset) {
          fetchWorkerLogs({ reset: true, gen, signal });
        } else {
          scheduleNextLogPoll(gen, signal);
        }
      }
    }

    function startPoll({ reset = false } = {}) {
      if (!logWorker || !ctx.isVisible() || ctx.isOffline()) return;
      const drawer = q("boardLogDrawer");
      if (!drawer || drawer.hidden) return;
      stopPoll();
      const gen = logGen;
      const ctrl = new AbortController();
      logAbort = ctrl;
      fetchWorkerLogs({ reset, gen, signal: ctrl.signal });
    }

    function open(wid, name, logPath = "", state = "", workerSnap = null) {
      if (!wid) return;
      const drawer = q("boardLogDrawer");
      if (!drawer) return;
      const sameWorker = logWorker && logWorker.wid === wid && !drawer.hidden;
      if (sameWorker) {
        updateSessionHeader({
          name,
          state: state || logWorker.state,
          log_path: logPath || logWorker.logPath,
          access_mode: workerSnap?.access_mode || workerSnap?.access,
          model: workerSnap?.model,
          turns: workerSnap?.turns,
          tool_calls: workerSnap?.tool_calls,
        });
        if (!logTimer && logFetchingGen === null && ctx.isVisible() && !ctx.isOffline()) startPoll({ reset: false });
        return;
      }
      stopPoll();
      logWorker = {
        wid,
        name: name || wid,
        logPath: typeof logPath === "string" ? logPath.trim() : "",
        state: typeof state === "string" ? state : "",
        access: workerSnap?.access_mode || workerSnap?.access || "",
        model: workerSnap?.model || "",
      };
      logCategory = "all";
      logHead = 0;
      logSeenSeqs.clear();
      domEntryCount = 0;
      lastFilterSig = "";

      updateSessionHeader({
        name: logWorker.name,
        state: logWorker.state,
        log_path: logWorker.logPath,
        access_mode: logWorker.access,
        model: logWorker.model,
        turns: workerSnap?.turns,
        tool_calls: workerSnap?.tool_calls,
        resetStats: true,
      });
      renderLogFilters(null);
      const list = q("boardLogList");
      if (list) list.replaceChildren();
      renderSessionLive(null);
      ctx.onLogOpened(wid);
      drawer.hidden = false;
      ctx.syncSplitState();
      ctx.updateWorkerLogActive();
      startPoll({ reset: true });
    }

    function close() {
      stopPoll();
      logWorker = null;
      logHead = 0;
      logSeenSeqs.clear();
      domEntryCount = 0;
      lastFilterSig = "";
      const drawer = q("boardLogDrawer");
      if (drawer) drawer.hidden = true;
      renderSessionLive(null);
      ctx.onLogClosed();
      ctx.syncSplitState();
      ctx.updateWorkerLogActive();
    }

    function selectCategory(cat) {
      if (!logWorker) return;
      const next = cat === "all" || VALID_LOG_CATEGORIES.has(cat) ? cat : "all";
      if (next === logCategory) return;
      logCategory = next;
      lastFilterSig = "";
      const btns = getFilterButtons();
      if (btns) {
        for (const btn of btns) {
          const on = btn.dataset.category === logCategory;
          btn.classList.toggle("active", on);
          UI.patchAttr(btn, "aria-pressed", on ? "true" : "false");
        }
      }
      stopPoll();
      logHead = 0;
      logSeenSeqs.clear();
      domEntryCount = 0;
      const list = q("boardLogList");
      if (list) list.replaceChildren();
      startPoll({ reset: true });
    }

    async function sendSessionMessage() {
      const input = q("boardSessionInput");
      const btn = q("boardSessionSend");
      if (!input || !logWorker || sessionSending || ctx.isOffline()) return;
      const raw = input.value.trim();
      if (!raw) return;

      const targetName = logWorker.name;
      const prefix = `@${targetName}`;
      const text = raw === prefix || raw.startsWith(prefix + " ") ? raw : `${prefix} ${raw}`;

      sessionSending = true;
      if (btn) btn.disabled = true;
      try {
        const resp = await ctx.api("/api/board/post", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ agent: "user", text }),
        });
        const bodyRaw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, bodyRaw)) return;
        if (!resp.ok) {
          ctx.toast(ctx.formatErrorBody(bodyRaw, `Post failed (${resp.status})`), "err");
          return;
        }
        const res = JSON.parse(bodyRaw);
        input.value = "";
        const parts = [`Sent #${res.seq} to @${targetName}`];
        if (res.steered) parts.push(`steered ${res.steered}`);
        if (res.woken) parts.push(`woken ${res.woken}`);
        if (res.queued) parts.push(`queued ${res.queued}`);
        if (res.failed) parts.push(`failed ${res.failed}`);
        ctx.setFeedback(parts.join(" · "));
        ctx.afterWorkerMutation(logWorker.wid);
      } catch (err) {
        ctx.toast("Send failed: " + (err?.message || err), "err");
      } finally {
        sessionSending = false;
        if (btn) btn.disabled = ctx.isOffline();
        if (!ctx.isOffline()) input.focus();
      }
    }

    async function stopWorkerTurn(wid, name) {
      if (!wid || stoppingTurn || ctx.isOffline()) return;
      const stopBtn = q("boardSessionStop");
      stoppingTurn = true;
      if (stopBtn) stopBtn.disabled = true;
      try {
        const resp = await ctx.api("/api/board/workers/abort", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ worker_id: wid, terminate: false }),
        });
        const raw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, raw)) return;
        if (!resp.ok) {
          ctx.toast(ctx.formatErrorBody(raw, `Stop failed (${resp.status})`), "err");
          return;
        }
        ctx.toast(`Stopped current turn for @${name}`, "ok");
        ctx.afterWorkerMutation(wid);
      } catch (err) {
        ctx.toast("Failed to stop worker turn: " + (err?.message || err), "err");
      } finally {
        stoppingTurn = false;
        if (stopBtn) stopBtn.disabled = ctx.isOffline();
      }
    }

    q("boardLogClose")?.addEventListener("click", () => close());
    q("boardSessionStop")?.addEventListener("click", () => {
      if (logWorker) stopWorkerTurn(logWorker.wid, logWorker.name);
    });
    q("boardSessionTerminate")?.addEventListener("click", () => {
      if (logWorker) ctx.abortWorker(logWorker.wid, logWorker.name);
    });
    q("boardLogFilters")?.addEventListener("click", (e) => {
      const btn = e.target.closest(".board-log-filter");
      if (!btn) return;
      const cat = btn.dataset.category;
      if (cat) selectCategory(cat);
    });
    q("boardSessionSend")?.addEventListener("click", () => sendSessionMessage());
    const sessionInput = q("boardSessionInput");
    if (sessionInput) {
      const isIme = typeof ctx.attachImeGuard === "function"
        ? ctx.attachImeGuard(sessionInput)
        : (typeof window.createImeGuard === "function"
          ? window.createImeGuard(sessionInput)
          : (e) => Boolean(e.isComposing || e.keyCode === 229 || e.which === 229));
      sessionInput.addEventListener("keydown", (e) => {
        if (isIme(e)) return;
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          sendSessionMessage();
        }
      });
    }

    return {
      open,
      close,
      startPoll,
      stopPoll,
      selectCategory,
      getActiveWid: () => (logWorker ? logWorker.wid : null),
      syncWorkerMeta(w) {
        if (!logWorker || !w) return;
        if (!logWorker.logPath && typeof w.log_path === "string" && w.log_path.trim()) {
          logWorker.logPath = w.log_path.trim();
          setLogPathDisplay(logWorker.logPath);
        }
        updateSessionHeader(w);
      },
      setOffline(off) {
        if (off) stopPoll();
        const sendBtn = q("boardSessionSend");
        if (sendBtn) sendBtn.disabled = Boolean(off) || sessionSending;
        const stopBtn = q("boardSessionStop");
        if (stopBtn) stopBtn.disabled = Boolean(off) || stoppingTurn;
      },
    };
  }

  mods.createLogDrawer = createLogDrawer;
})();
