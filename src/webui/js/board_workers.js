/* ============================================================================
   Board Workers Module (`src/webui/js/board_workers.js`)
   Table-only 1.10 Workers Fleet view built on `SushiUI.DataTable`,
   `PixelAvatar` (64x64@2x), `StatusPill`, `MeterBar`, and `ActionButton`.
   Supports live inline `max_turns` editing (preserved via `preserveKey`),
   manual context compaction, Pause/Resume, Abort -> Delete, Clear Ended, and
   emergency Abort All, with graceful degradation on older backends.
   ============================================================================ */
(() => {
  "use strict";

  const mods = (window.SushiBoardModules = window.SushiBoardModules || {});
  const MAX_TURNS_TOPUP_LIMIT = 512;
  const STALL_WARN_SEC = 120;

  function isEndedState(state) {
    return state === "exited" || state === "done" || state === "aborted";
  }

  function isActiveState(state) {
    return !isEndedState(state);
  }

  function isMissingEndpoint404(status, raw) {
    if (status !== 404) return false;
    return !/worker not found|not_found_error/i.test(String(raw || ""));
  }

  function activeSecOrNull(sec) {
    if (sec === null || sec === undefined || sec === "") return null;
    const n = Number(sec);
    return Number.isFinite(n) && n >= 0 ? Math.floor(n) : null;
  }

  /**
   * Compact active time: `45s` below a minute, `3m50s` below an hour,
   * `1h 1m` below a day, `1d 2h` up to 98d, then capped `99d`; `—` when unavailable.
   * Seconds tick visibly under an hour (e.g. `59m59s` -> `1h 0m` at 3600s).
   */
  function formatActiveTime(sec) {
    const s = activeSecOrNull(sec);
    if (s === null) return "—";
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m${s % 60}s`;
    const totalMin = Math.floor(s / 60);
    if (totalMin < 24 * 60) {
      return `${Math.floor(totalMin / 60)}h ${totalMin % 60}m`;
    }
    const days = Math.floor(totalMin / (24 * 60));
    if (days >= 99) return "99d";
    return `${days}d ${Math.floor((totalMin % (24 * 60)) / 60)}h`;
  }

  function formatActiveTooltip(sec) {
    const s = activeSecOrNull(sec);
    if (s === null) return "Active time unavailable";
    const totalMin = Math.floor(s / 60);
    const days = Math.floor(totalMin / (24 * 60));
    if (days >= 99) {
      const hours = Math.floor((totalMin % (24 * 60)) / 60);
      return `Active time: ${days}d ${hours}h (capped at 99d)`;
    }
    return `Active time: ${formatActiveTime(s)}`;
  }

  function sanitizeStateSlug(raw) {
    return String(raw || "").toLowerCase().replace(/[^a-z0-9_-]/g, "-") || "unknown";
  }

  function createWorkers(ctx) {
    const UI = ctx.UI;
    const q = ctx.q;

    let lastWorkers = [];
    let workersById = new Map();
    let coordOnline = null;
    let coordMentioned = false;
    let editingBudgetWorkerId = null;
    let editingBudgetDraft = "";
    const pendingBudgetWorkers = new Set();
    const pendingCompactWorkers = new Set();
    const pendingActionWorkers = new Set();
    let abortAllBusy = false;
    let clearEndedBusy = false;

    const rebuildWorkersIndex = (list) => {
      const map = new Map();
      for (const w of list) {
        const key = String(w.worker_id || w.name || "worker");
        if (!map.has(key)) map.set(key, w);
      }
      workersById = map;
    };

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
      let activeCnt = 0;
      let endedCnt = 0;
      for (const w of list) {
        if (isEndedState(String(w.state || ""))) endedCnt += 1;
        else activeCnt += 1;
      }
      return `${activeCnt} active · ${endedCnt} ended`;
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
      if (typeof w.flavor === "string" && w.flavor.trim() === "external") {
        title += `\nExternal worker${typeof w.model === "string" && w.model.trim() ? ` · ${w.model.trim()}` : ""}`;
        if (Number.isFinite(Number(w.ttl_ms)) && Number(w.ttl_ms) > 0) title += `\nHeartbeat TTL: ${Math.round(Number(w.ttl_ms) / 1000)}s`;
      }
      if (ts.budget > 0) {
        title += `\nTurns: ${ts.burst}/${ts.budget}`;
        if (ts.turns !== ts.burst) title += ` (${ts.turns} total)`;
      } else {
        title += `\nTurns: ${ts.turns}`;
      }
      if (activeSecOrNull(w.active_sec) !== null) title += `\n${formatActiveTooltip(w.active_sec)}`;
      if (activeTool) title += `\nTool: ${activeTool}`;
      if (state === "running" || state === "working") {
        const thinkPreview = typeof w.thinking_preview === "string" ? w.thinking_preview.trim() : "";
        if (thinkPreview) title += `\nThinking: …${thinkPreview}`;
      }
      if (hasPtok) {
        let tokLine = `\nTokens: ${ctx.formatCompactTokens(ptok)} in`;
        if (kvPct !== null) tokLine += ` (${kvPct}% cache)`;
        if (Number.isFinite(ctok) && ctok > 0) tokLine += ` · ${ctx.formatCompactTokens(ctok)} out`;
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

    function captureWorkerFocus() {
      const strip = q("boardWorkers");
      const ae = document.activeElement;
      if (!strip || !ae || !strip.contains(ae)) return null;
      if (ae.closest?.(".bw-budget-editor")) return null;
      const owner = ae.closest?.("[data-worker-id]");
      if (!owner || !owner.dataset?.workerId) return null;
      const role = ae.dataset?.focusRole || "pick";
      return { workerId: owner.dataset.workerId, role };
    }

    function restoreWorkerFocus(ref) {
      if (!ref) return;
      const owner = tableCtrl.getRow(ref.workerId);
      if (!owner) return;
      const target = owner.querySelector(`[data-focus-role="${ref.role}"]`) || owner.querySelector("button");
      if (target && typeof target.focus === "function") target.focus({ preventScroll: true });
    }

    function openBudgetEditor(wid, initialBudget) {
      editingBudgetWorkerId = wid;
      editingBudgetDraft = String(initialBudget > 0 ? initialBudget : 96);
      render(lastWorkers, coordOnline);
      const strip = q("boardWorkers");
      const inp = strip
        ? [...strip.querySelectorAll(".bw-budget-input")].find((elNode) => elNode.dataset.editWorkerId === wid)
        : null;
      if (inp) {
        inp.focus();
        inp.select?.();
      }
    }

    function closeBudgetEditor({ restoreFocusWid = null } = {}) {
      editingBudgetWorkerId = null;
      editingBudgetDraft = "";
      render(lastWorkers, coordOnline);
      if (restoreFocusWid) restoreWorkerFocus({ workerId: restoreFocusWid, role: "edit" });
    }

    async function submitBudgetEdit(wid, name, rawValue, inputNode = null, applyBtn = null) {
      if (!wid || ctx.isOffline() || pendingBudgetWorkers.has(wid)) return;
      const trimmed = String(rawValue ?? "").trim();
      const parsed = Number(trimmed);
      if (!trimmed || !Number.isInteger(parsed) || parsed < 1 || parsed > MAX_TURNS_TOPUP_LIMIT) {
        if (inputNode) inputNode.setAttribute("aria-invalid", "true");
        ctx.toast(`max_turns must be an integer between 1 and ${MAX_TURNS_TOPUP_LIMIT}`, "err");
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
      if (!wid || ctx.isOffline() || pendingBudgetWorkers.has(wid)) return false;
      pendingBudgetWorkers.add(wid);
      if (editingBudgetWorkerId !== wid) render(lastWorkers, coordOnline);
      try {
        const resp = await ctx.api("/api/board/workers/max-turns", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ worker: wid, ...payload }),
        });
        const raw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, raw)) return false;
        if (!resp.ok) {
          if (resp.status === 409) ctx.refreshWorkers?.();
          ctx.toast(ctx.formatErrorBody(raw, `Turn budget update failed (${resp.status})`), "err");
          return false;
        }
        const res = JSON.parse(raw);
        const target = workersById.get(wid);
        if (target) {
          if (typeof res.state === "string") target.state = res.state;
          if (typeof res.burst_turns === "number") target.burst_turns = res.burst_turns;
          if (typeof res.turn_budget === "number") target.turn_budget = res.turn_budget;
          if (typeof res.max_turns === "number") target.max_turns = res.max_turns;
          if (typeof res.turns === "number") target.turns = res.turns;
        }
        const nextBudget = res.turn_budget ?? res.max_turns;
        ctx.toast(
          res.resumed
            ? `Updated @${name} budget to ${nextBudget} & resumed`
            : `Updated @${name} turn budget to ${nextBudget}`,
          "ok",
        );
        ctx.afterWorkerMutation(wid);
        return true;
      } catch (err) {
        ctx.toast("Failed to update turn budget: " + (err?.message || err), "err");
        return false;
      } finally {
        pendingBudgetWorkers.delete(wid);
        if (editingBudgetWorkerId !== wid) render(lastWorkers, coordOnline);
      }
    }

    async function compactWorker(wid, name) {
      if (!wid || ctx.isOffline() || pendingCompactWorkers.has(wid)) return;
      pendingCompactWorkers.add(wid);
      render(lastWorkers, coordOnline);
      try {
        const resp = await ctx.api("/api/board/workers/compact", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ worker_id: wid, worker: wid }),
        });
        const raw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, raw)) return;
        if (isMissingEndpoint404(resp.status, raw)) {
          ctx.toast("Context compaction is not supported by this server build", "warn");
          return;
        }
        if (!resp.ok) {
          if (resp.status === 409) ctx.refreshWorkers?.();
          ctx.toast(ctx.formatErrorBody(raw, `Compaction failed (${resp.status})`), "err");
          return;
        }
        ctx.toast(`Queued context compaction for @${name}`, "ok");
        ctx.afterWorkerMutation(wid);
      } catch (err) {
        ctx.toast("Failed to compact worker: " + (err?.message || err), "err");
      } finally {
        pendingCompactWorkers.delete(wid);
        render(lastWorkers, coordOnline);
      }
    }

    async function pauseOrResumeWorker(w, wid, name) {
      if (!wid || ctx.isOffline() || pendingActionWorkers.has(wid)) return;
      const initial = workersById.get(wid) || w;
      const state = String(initial?.state || "");
      pendingActionWorkers.add(wid);
      render(lastWorkers, coordOnline);
      try {
        if (state === "paused") {
          // Resume a paused worker via /resume (graceful fallback to /pause {resume:true} or board wake post
          // only when the endpoint itself is missing on an older build, never on WorkerNotFound 404).
          let resp = await ctx.api("/api/board/workers/resume", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ worker_id: wid, worker: wid }),
          });
          let raw = await resp.text();
          if (isMissingEndpoint404(resp.status, raw)) {
            resp = await ctx.api("/api/board/workers/pause", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ worker_id: wid, worker: wid, resume: true }),
            });
            raw = await resp.text();
          }
          if (isMissingEndpoint404(resp.status, raw)) {
            resp = await ctx.api("/api/board/post", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ agent: "user", text: `@${name} Resume work.` }),
            });
            raw = await resp.text();
          }
          if (ctx.handleAuthOrOffline(resp.status, raw)) return;
          if (!resp.ok) {
            if (resp.status === 409) ctx.refreshWorkers?.();
            ctx.toast(ctx.formatErrorBody(raw, `Resume failed (${resp.status})`), "err");
            return;
          }
          const cur = workersById.get(wid);
          if (cur) cur.state = "running";
          ctx.toast(`Resumed @${name}`, "ok");
          ctx.afterWorkerMutation(wid);
          return;
        }
        // Pause active worker (fall back to non-terminating abort only if /pause route is missing).
        let resp = await ctx.api("/api/board/workers/pause", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ worker_id: wid, worker: wid }),
        });
        let raw = await resp.text();
        if (isMissingEndpoint404(resp.status, raw)) {
          resp = await ctx.api("/api/board/workers/abort", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ worker_id: wid, terminate: false }),
          });
          raw = await resp.text();
        }
        if (ctx.handleAuthOrOffline(resp.status, raw)) return;
        if (!resp.ok) {
          if (resp.status === 409) ctx.refreshWorkers?.();
          ctx.toast(ctx.formatErrorBody(raw, `Pause failed (${resp.status})`), "err");
          return;
        }
        const cur = workersById.get(wid);
        if (cur) cur.state = "paused";
        ctx.toast(`Paused @${name} (context preserved)`, "ok");
        ctx.afterWorkerMutation(wid);
      } catch (err) {
        ctx.toast("Failed to pause worker: " + (err?.message || err), "err");
      } finally {
        pendingActionWorkers.delete(wid);
        render(lastWorkers, coordOnline);
      }
    }

    async function abortWorker(wid, name) {
      if (!wid || ctx.isOffline() || pendingActionWorkers.has(wid)) return;
      const ok = await ctx.confirmAction({
        title: `Abort worker @${name}?`,
        body: "Stops and terminates this worker. You can remove it with Delete afterward.",
        rows: [["Worker", `@${name} (${wid})`]],
        confirm: "Abort",
      });
      if (!ok || ctx.isOffline() || pendingActionWorkers.has(wid)) return;
      pendingActionWorkers.add(wid);
      render(lastWorkers, coordOnline);
      try {
        const resp = await ctx.api("/api/board/workers/abort", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ worker_id: wid, terminate: true }),
        });
        const raw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, raw)) return;
        if (!resp.ok) {
          if (resp.status === 409) ctx.refreshWorkers?.();
          ctx.toast(ctx.formatErrorBody(raw, `Abort failed (${resp.status})`), "err");
          return;
        }
        const target = workersById.get(wid);
        if (target) target.state = "aborted";
        ctx.toast(`Aborted @${name}`, "ok");
        ctx.afterWorkerMutation(wid);
      } catch (err) {
        ctx.toast("Failed to abort worker: " + (err?.message || err), "err");
      } finally {
        pendingActionWorkers.delete(wid);
        render(lastWorkers, coordOnline);
      }
    }

    async function deleteWorker(wid, name) {
      if (!wid || ctx.isOffline() || pendingActionWorkers.has(wid)) return;
      pendingActionWorkers.add(wid);
      render(lastWorkers, coordOnline);
      try {
        const resp = await ctx.api("/api/board/workers/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ wid, worker_id: wid }),
        });
        const raw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, raw)) return;
        if (isMissingEndpoint404(resp.status, raw)) {
          ctx.toast("Deleting ended workers is not supported by this server build", "warn");
          return;
        }
        if (!resp.ok) {
          if (resp.status === 409) ctx.refreshWorkers?.();
          ctx.toast(ctx.formatErrorBody(raw, `Delete failed (${resp.status})`), "err");
          return;
        }
        lastWorkers = lastWorkers.filter((w) => String(w.worker_id || w.name || "") !== wid);
        rebuildWorkersIndex(lastWorkers);
        if (ctx.getActiveLogWid() === wid) ctx.closeLogDrawer();
        ctx.toast(`Removed @${name}`, "ok");
        render(lastWorkers, coordOnline);
        ctx.afterWorkerMutation(null);
      } catch (err) {
        ctx.toast("Failed to delete worker: " + (err?.message || err), "err");
      } finally {
        pendingActionWorkers.delete(wid);
        render(lastWorkers, coordOnline);
      }
    }

    async function clearEndedWorkers() {
      if (ctx.isOffline() || clearEndedBusy) return;
      const endedCnt = lastWorkers.filter((w) => isEndedState(String(w.state || ""))).length;
      if (endedCnt === 0) return;
      clearEndedBusy = true;
      const btn = q("boardClearEnded");
      if (btn) btn.disabled = true;
      try {
        const resp = await ctx.api("/api/board/workers/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ target: "ended" }),
        });
        const raw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, raw)) return;
        if (isMissingEndpoint404(resp.status, raw)) {
          ctx.toast("Bulk clearing ended workers is not supported by this server build", "warn");
          return;
        }
        if (!resp.ok) {
          ctx.toast(ctx.formatErrorBody(raw, `Clear ended failed (${resp.status})`), "err");
          return;
        }
        const activeLogWid = ctx.getActiveLogWid();
        lastWorkers = lastWorkers.filter((w) => isActiveState(String(w.state || "")));
        rebuildWorkersIndex(lastWorkers);
        if (activeLogWid && !workersById.has(activeLogWid)) {
          ctx.closeLogDrawer();
        }
        ctx.toast(`Cleared ${endedCnt} ended ${endedCnt === 1 ? "worker" : "workers"}`, "ok");
        render(lastWorkers, coordOnline);
        ctx.afterWorkerMutation(null);
      } catch (err) {
        ctx.toast("Failed to clear ended workers: " + (err?.message || err), "err");
      } finally {
        clearEndedBusy = false;
        if (btn) btn.disabled = ctx.isOffline();
      }
    }

    async function abortAllWorkers() {
      if (ctx.isOffline() || abortAllBusy) return;
      const initialActive = lastWorkers.filter((w) => isActiveState(String(w.state || "")));
      if (!initialActive.length) return;
      const ok = await ctx.confirmAction({
        title: `Abort all ${initialActive.length} active workers?`,
        body: "Sends an emergency abort to every running, paused, or idle worker on this board.",
        rows: [["Active workers", String(initialActive.length)]],
        confirm: "Abort all",
      });
      if (!ok || ctx.isOffline() || abortAllBusy) return;
      const activeIds = lastWorkers
        .filter((w) => isActiveState(String(w.state || "")))
        .map((w) => String(w.worker_id || w.name || ""));
      if (!activeIds.length) return;
      abortAllBusy = true;
      const btn = q("boardAbortAll");
      if (btn) {
        btn.disabled = true;
        btn.setAttribute("aria-busy", "true");
      }
      try {
        const resp = await ctx.api("/api/board/workers/abort-all", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        });
        const raw = await resp.text();
        if (isMissingEndpoint404(resp.status, raw)) {
          // Graceful fallback: abort each active worker individually.
          await Promise.all(activeIds.map((wid) => ctx.api("/api/board/workers/abort", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ worker_id: wid, terminate: true }),
          }).catch(() => null)));
        } else {
          if (ctx.handleAuthOrOffline(resp.status, raw)) return;
          if (!resp.ok) {
            ctx.toast(ctx.formatErrorBody(raw, `Abort all failed (${resp.status})`), "err");
            return;
          }
        }
        for (const wid of activeIds) {
          const cur = workersById.get(wid);
          if (cur) cur.state = "aborted";
        }
        ctx.toast(`Aborted ${activeIds.length} active ${activeIds.length === 1 ? "worker" : "workers"}`, "ok");
        render(lastWorkers, coordOnline);
        ctx.afterWorkerMutation(null);
      } catch (err) {
        ctx.toast("Failed to abort all workers: " + (err?.message || err), "err");
      } finally {
        abortAllBusy = false;
        if (btn) {
          btn.disabled = ctx.isOffline();
          btn.removeAttribute("aria-busy");
        }
      }
    }

    function buildTurnsCellContent(wid, name, state, ts) {
      const dead = isEndedState(state);
      const cell = UI.el("div", { class: "bw-turns-cell" });
      const top = UI.el("div", { class: "bw-turns-top" });
      const readout = UI.el("div", { class: "bw-turns-readout" });
      const isEditing = editingBudgetWorkerId === wid && !dead;
      const isPending = pendingBudgetWorkers.has(wid);

      const turnTipParts = [];
      if (ts.budget > 0) turnTipParts.push(`Burst turns: ${ts.burst} / ${ts.budget}`);
      if (ts.turns !== ts.burst) turnTipParts.push(`Cumulative lifetime turns: ${ts.turns}`);
      if (ts.maxTurns > 0 && ts.maxTurns !== ts.budget) turnTipParts.push(`Configured max_turns: ${ts.maxTurns}`);
      if (!dead) turnTipParts.push("Click to edit max_turns (1–512)");
      const turnTip = turnTipParts.join("\n");

      if (isEditing) {
        readout.appendChild(UI.el("span", { class: "bw-turns-burst num", text: `${ts.burst} /` }));
        const editor = UI.el("span", { class: "bw-budget-editor" });
        const inp = UI.el("input", {
          class: "bw-budget-input num",
          type: "number",
          min: "1",
          max: String(MAX_TURNS_TOPUP_LIMIT),
          step: "1",
          value: editingBudgetDraft,
          dataset: { editWorkerId: wid },
          "aria-label": `Set max_turns for @${name}`,
        });
        inp.addEventListener("input", () => {
          editingBudgetDraft = inp.value;
          inp.removeAttribute("aria-invalid");
        });
        editor.appendChild(inp);

        const applyBtn = UI.el("button", {
          type: "button",
          class: "bw-topup-btn is-apply",
          text: "✓",
          title: "Apply max_turns (Enter)",
          "aria-label": `Apply max_turns for @${name}`,
          disabled: isPending,
          onmousedown: (e) => e.preventDefault(),
          onclick: () => submitBudgetEdit(wid, name, inp.value, inp, applyBtn),
        });
        editor.appendChild(applyBtn);

        const isBudgetIme = typeof ctx.attachImeGuard === "function"
          ? ctx.attachImeGuard(inp)
          : (typeof window.createImeGuard === "function"
            ? window.createImeGuard(inp)
            : (e) => Boolean(e.isComposing || e.keyCode === 229 || e.which === 229));
        inp.addEventListener("keydown", (e) => {
          if (isBudgetIme(e)) return;
          if (e.key === "Enter") {
            e.preventDefault();
            submitBudgetEdit(wid, name, inp.value, inp, applyBtn);
          } else if (e.key === "Escape") {
            e.preventDefault();
            closeBudgetEditor({ restoreFocusWid: wid });
          }
        });

        const cancelBtn = UI.el("button", {
          type: "button",
          class: "bw-topup-btn",
          text: "✕",
          title: "Cancel edit (Escape)",
          "aria-label": "Cancel max_turns edit",
          onmousedown: (e) => e.preventDefault(),
          onclick: () => closeBudgetEditor({ restoreFocusWid: wid }),
        });
        editor.appendChild(cancelBtn);
        readout.appendChild(editor);
      } else if (!dead) {
        const label = ts.budget > 0 ? `${ts.burst} / ${ts.budget}` : `${ts.turns}`;
        const editIc = UI.icon("pencil", 11);
        editIc.classList.add("bw-edit-ic");
        const editBtn = UI.el("button", {
          type: "button",
          class: "bw-turns-edit-btn num" + (ts.capped ? " is-cap" : ts.warn ? " is-warn" : ""),
          dataset: { focusRole: "edit" },
          title: turnTip,
          "aria-label": `Edit max_turns for @${name} (currently ${label})`,
          onclick: () => openBudgetEditor(wid, ts.budget || ts.maxTurns || 96),
        }, UI.el("span", { text: label }), editIc);
        readout.appendChild(editBtn);
      } else {
        readout.appendChild(UI.el("span", {
          class: "bw-turns-static num" + (ts.capped ? " is-cap" : ts.warn ? " is-warn" : ""),
          text: ts.budget > 0 ? `${ts.burst} / ${ts.budget}` : `${ts.turns}`,
          title: turnTip || null,
        }));
      }

      top.appendChild(readout);

      if (!dead && !isEditing) {
        const grp = UI.el("div", { class: "bw-topup-group" });
        if (state === "idle" || state === "paused") {
          grp.appendChild(UI.el("button", {
            type: "button",
            class: "bw-topup-btn is-resume num",
            text: "+64 & Resume",
            dataset: { focusRole: "topup-resume", action: "topup-resume" },
            disabled: isPending,
            title: `Add 64 turns and wake @${name} to continue`,
            onclick: () => updateWorkerTurnBudget(wid, name, { delta: 64, resume: true }),
          }));
          grp.appendChild(UI.el("button", {
            type: "button",
            class: "bw-topup-btn num",
            text: "+32",
            dataset: { focusRole: "topup-32", action: "topup-32" },
            disabled: isPending,
            title: `Add 32 turns to @${name} budget without waking`,
            onclick: () => updateWorkerTurnBudget(wid, name, { delta: 32, resume: false }),
          }));
        } else {
          grp.appendChild(UI.el("button", {
            type: "button",
            class: "bw-topup-btn num",
            text: "+32",
            dataset: { focusRole: "topup-32", action: "topup-32" },
            disabled: isPending,
            title: `Add 32 turns to @${name} live (non-interrupting)`,
            onclick: () => updateWorkerTurnBudget(wid, name, { delta: 32 }),
          }));
        }
        top.appendChild(grp);
      }

      cell.appendChild(top);
      const turnMeter = UI.MeterBar.create({
        label: `${name} turns used`,
        value: ts.burst,
        max: ts.budget > 0 ? ts.budget : Math.max(1, ts.turns),
        thresholds: { warn: 80, err: 100 },
        height: 3,
      });
      cell.appendChild(turnMeter.el);
      return cell;
    }

    function initRowUi(tr) {
      const colOf = (k) => tr._cols?.[k] || tr.querySelector(`td[data-col="${k}"]`);
      const cols = {
        worker: colOf("worker"),
        model: colOf("model"),
        activity: colOf("activity"),
        context: colOf("context"),
        turns: colOf("turns"),
        active: colOf("active"),
        actions: colOf("actions"),
      };

      // 1. Worker cell persistent controllers
      const avatar = UI.PixelAvatar.create({ name: "worker", size: 22, dead: false });
      const pickNameSpan = UI.el("span", { class: "bw-worker-btn-name mono" });
      const pickBtn = UI.el("button", {
        type: "button",
        class: "bw-worker-btn",
        dataset: { focusRole: "pick" },
        onclick: () => {
          const w = tr._worker;
          if (!w) return;
          ctx.openLogDrawer(tr._wid, tr._name, typeof w.log_path === "string" ? w.log_path : "", String(w.state || "unknown"), w);
        },
      }, pickNameSpan);
      const accessPill = UI.StatusPill.create({ label: "Read Only", tone: "ro", mono: true });
      const topRow = UI.el("div", { class: "bw-worker-top" }, pickBtn);
      const stallPill = UI.StatusPill.create({ label: "", tone: "warn", mono: true });
      const extPill = UI.StatusPill.create({ label: "EXT", tone: "info", mono: true });
      const workerCell = UI.el("div", { class: "bw-worker-cell" },
        avatar.el,
        UI.el("div", { class: "bw-worker-meta" }, topRow),
      );
      if (cols.worker) cols.worker.replaceChildren(workerCell);

      // 2. Model cell
      const modelSpan = UI.el("span", { class: "bw-model-name mono" });
      if (cols.model) cols.model.replaceChildren(modelSpan);

      // 3. Activity cell
      const stPill = UI.StatusPill.create({ label: "", tone: "neutral", dot: "off", mono: true });
      stPill.el.classList.add("bw-state-pill");
      const toolChip = UI.el("span", { class: "bw-tool-chip mono" });
      const snippet = UI.el("span", { class: "bw-snippet" });
      const actCell = UI.el("div", { class: "bw-activity-cell" }, stPill.el);
      if (cols.activity) cols.activity.replaceChildren(actCell);

      // 4. Context cell
      const compactionsPill = UI.StatusPill.create({ label: "", tone: "neutral", mono: true });
      const compactBtn = UI.ActionButton.create({
        label: "Compact",
        size: "xs",
        action: "compact",
        onClick: () => compactWorker(tr._wid, tr._name),
      });
      compactBtn.el.dataset.focusRole = "compact";
      const rightSlot = UI.el("span", { class: "bw-ctx-actions" });
      const capLeftText = document.createTextNode("");
      const capPctEl = UI.el("span", { class: "ui-meter-pct" });
      const capLeft = UI.el("span", { class: "mono num" }, capLeftText, capPctEl);
      const ctxMeter = UI.MeterBar.create({
        label: "Context usage",
        value: 0,
        max: 1,
        thresholds: { warn: 75, err: 90 },
        height: 4,
        captionLeft: capLeft,
        captionRight: rightSlot,
      });
      const tokLeft = UI.el("span", { class: "bw-tokens-cell num" });
      const tokWrap = UI.el("div", { class: "ui-meter-head" }, tokLeft);

      // 6. Actions cell
      const mentionBtn = UI.el("button", {
        type: "button",
        class: "bw-act-btn",
        text: "@",
        dataset: { focusRole: "mention", action: "mention" },
        onclick: () => ctx.insertMention(tr._name),
      });
      const pauseBtn = UI.el("button", {
        type: "button",
        class: "bw-act-btn",
        dataset: { focusRole: "pause", action: "pause" },
        onclick: () => pauseOrResumeWorker(tr._worker, tr._wid, tr._name),
      });
      const abortBtn = UI.el("button", {
        type: "button",
        class: "bw-act-btn stop",
        text: "Abort",
        dataset: { focusRole: "abort", action: "abort" },
        onclick: () => abortWorker(tr._wid, tr._name),
      });
      const deleteBtn = UI.el("button", {
        type: "button",
        class: "bw-act-btn stop",
        text: "Delete",
        dataset: { focusRole: "delete", action: "delete" },
        onclick: () => deleteWorker(tr._wid, tr._name),
      });
      const actionsWrap = UI.el("div", { class: "bw-actions-cell" });
      if (cols.actions) cols.actions.replaceChildren(actionsWrap);

      const ui = {
        cols,
        avatar, pickBtn, pickNameSpan, accessPill, topRow, stallPill, extPill, workerCell,
        modelSpan,
        actCell, stPill, toolChip, snippet, lastStateSlug: "",
        compactionsPill, compactBtn, rightSlot, capLeftText, capPctEl, ctxMeter, tokLeft, tokWrap, ctxMode: "",
        turnsSig: "",
        activeSpan: null,
        actionsWrap, mentionBtn, pauseBtn, abortBtn, deleteBtn, actionsDead: null,
      };
      tr._ui = ui;
      return ui;
    }

    function renderWorkerRow(w, tr, { isPreserved }) {
      const state = String(w.state || "unknown");
      const stateSlug = sanitizeStateSlug(state);
      const dead = isEndedState(state);
      const name = String(w.name || w.worker_id || "worker");
      ctx.registerKnownAgent(name);
      const wid = String(w.worker_id || name);
      const ts = getWorkerTurnStats(w);
      const crashed = state === "exited" && typeof w.exit_code === "number" && w.exit_code !== 0;
      const exitDetail = crashed
        ? (w.exit_code < 0 ? `signal ${Math.abs(w.exit_code)}` : `exit ${w.exit_code}`)
        : "";
      const lastError = typeof w.last_error === "string" ? w.last_error.trim() : "";
      const activeTool = (state === "running" || state === "working") && typeof w.active_tool === "string" ? w.active_tool.trim() : "";
      const activeLogWid = ctx.getActiveLogWid();
      const isLogActive = Boolean(activeLogWid && activeLogWid === wid);

      if (isLogActive) {
        ctx.syncLogWorkerMeta(w);
      }

      tr._worker = w;
      tr._wid = wid;
      tr._name = name;

      const accessRaw = w.access_mode || w.access || "";
      const cwdRel = typeof w.cwd_rel === "string" && w.cwd_rel.trim() ? w.cwd_rel.trim() : "";
      const cwdFull = typeof w.cwd === "string" && w.cwd.trim() ? w.cwd.trim() : "";
      const worktreePath = typeof w.worktree_path === "string" && w.worktree_path.trim()
        ? w.worktree_path.trim()
        : (typeof w.worktree === "string" && w.worktree.trim() ? w.worktree.trim() : "");
      const cwdText = cwdRel || cwdFull || ".";
      const cwdTip = [
        `cwd: ${cwdFull || cwdRel || "."}`,
        worktreePath ? `worktree: ${worktreePath}` : "",
      ].filter(Boolean).join("\n");
      const stallSec = Number(w.stall_sec);
      const stallMins = !dead && Number.isFinite(stallSec) && stallSec > STALL_WARN_SEC ? Math.floor(stallSec / 60) : -1;
      const modelFull = typeof w.model === "string" && w.model.trim() ? w.model.trim() : "";
      const modelDisplay = modelFull
        ? ctx.shortenModelName(modelFull)
        : (typeof w.flavor === "string" && w.flavor.trim() ? w.flavor.trim() : "—");
      const compactingState = w.compacting === true || state === "compacting";
      const compactingBusy = compactingState || pendingCompactWorkers.has(wid);
      const thinkPrev = (state === "running" || state === "working") && typeof w.thinking_preview === "string"
        ? w.thinking_preview.replace(/\s+/g, " ").trim()
        : "";
      const streamCh = (state === "running" || state === "working") ? (ctx.formatChars(w.streaming_chars) || "") : "";
      const thinkCh = (state === "running" || state === "working") ? (ctx.formatChars(w.thinking_chars) || "") : "";
      const ptok = Number(w.prompt_tokens);
      const ctok = Number(w.completion_tokens);
      const cached = Number(w.cached_tokens);
      const maxCtx = Number(w.max_context_tokens || w.max_ctx || 0);
      const compactions = Number.isFinite(Number(w.compactions)) ? Number(w.compactions) : 0;
      const isEditing = editingBudgetWorkerId === wid && !dead;
      const pendingBudget = pendingBudgetWorkers.has(wid);
      const pendingAction = pendingActionWorkers.has(wid);
      const off = ctx.isOffline();

      const isExternal = typeof w.flavor === "string" && w.flavor.trim() === "external";
      const activeText = formatActiveTime(w.active_sec);
      const rowSig = [
        wid, name, state, dead ? 1 : 0, crashed ? 1 : 0, exitDetail, lastError, activeTool,
        isLogActive ? 1 : 0, isPreserved ? 1 : 0, accessRaw, cwdText, cwdTip, stallMins, w.pid || "",
        modelFull, modelDisplay, compactingState ? 1 : 0, compactingBusy ? 1 : 0,
        thinkPrev, streamCh, thinkCh,
        Number.isFinite(ptok) ? ptok : "", Number.isFinite(ctok) ? ctok : "", Number.isFinite(cached) ? cached : "",
        maxCtx, w.context_tokens ?? "", w.ctx_pct ?? "", compactions, w.last_compact_model || "",
        ts.turns, ts.burst, ts.budget, ts.maxTurns, activeText,
        isEditing ? 1 : 0, isEditing && !isPreserved ? editingBudgetDraft : "",
        pendingBudget ? 1 : 0, pendingAction ? 1 : 0, off ? 1 : 0,
        w.stderr_preview || "", (typeof w.flavor === "string" ? w.flavor : ""), w.ttl_ms ?? "",
      ].join("\0");
      if (tr._sig === rowSig) return;
      tr._sig = rowSig;

      const ui = tr._ui || initRowUi(tr);

      tr.dataset.workerId = wid;
      UI.patchData(tr, "dead", String(dead));
      const nextRowCls = "bw-row state-" + stateSlug + (lastError ? " has-error" : "") + (isLogActive ? " log-active" : "");
      if (tr.className !== nextRowCls) tr.className = nextRowCls;

      // 1. Worker cell: single crisp line — 22px PixelAvatar + @name + Full Access/Read Only pill
      //    (+ inline stall badge >120s). cwd/worktree live in the hover tooltip only.
      if (ui.cols.worker) {
        ui.avatar.update({ name, size: 22, dead, title: `Pixel avatar · @${name}` });
        UI.patchText(ui.pickNameSpan, "@" + name);
        const workerTip = buildWorkerTooltip(w, wid, name, state, ts, activeTool, lastError, crashed, exitDetail);
        UI.patchAttr(ui.pickBtn, "title", cwdTip ? `${workerTip}\n${cwdTip}` : workerTip);
        UI.patchData(ui.workerCell, "cwd", cwdText);
        UI.patchAttr(ui.workerCell, "title", cwdTip || null);

        if (accessRaw === "read_only" || accessRaw === "full_access") {
          const isRo = accessRaw === "read_only";
          ui.accessPill.update({
            label: isRo ? "Read Only" : "Full Access",
            tone: isRo ? "ro" : "rw",
            title: isRo
              ? "Read Only: read_file, grep, board"
              : "Full Access: read_file, edit_file, bash, grep, board",
          });
          if (ui.accessPill.el.parentNode !== ui.topRow) ui.topRow.appendChild(ui.accessPill.el);
        } else if (ui.accessPill.el.parentNode === ui.topRow) {
          ui.accessPill.el.remove();
        }

        if (stallMins >= 0) {
          ui.stallPill.update({
            label: `stalled ${stallMins}m`,
            tone: "warn",
            title: `No progress for ${Math.round(stallSec)}s`,
          });
          if (ui.stallPill.el.parentNode !== ui.topRow) ui.topRow.appendChild(ui.stallPill.el);
        } else if (ui.stallPill.el.parentNode === ui.topRow) {
          ui.stallPill.el.remove();
        }

        // External (out-of-process) workers: subtle EXT tag next to the name.
        if (isExternal) {
          ui.extPill.update({ label: "EXT", tone: "info", title: "External worker: registered out-of-process, reports via heartbeat" });
          if (ui.extPill.el.parentNode !== ui.topRow) ui.topRow.appendChild(ui.extPill.el);
        } else if (ui.extPill.el.parentNode === ui.topRow) {
          ui.extPill.el.remove();
        }
      }

      // 2. Model cell
      if (ui.cols.model) {
        UI.patchText(ui.modelSpan, modelDisplay);
        UI.patchAttr(ui.modelSpan, "title", modelFull || modelDisplay);
      }

      // 3. State & Activity cell
      if (ui.cols.activity) {
        const displayState = compactingState ? "compacting" : state;
        const displayStateSlug = sanitizeStateSlug(displayState);
        const stateLabel = crashed ? `exited · ${exitDetail}` : (compactingState ? "compacting…" : state);
        const pillTone = displayState === "running" || displayState === "working"
          ? "ok"
          : displayState === "compacting" || displayState === "paused" || displayState === "idle"
            ? "warn"
            : displayState === "error" || displayState === "aborted"
              ? "err"
              : "neutral";
        const pillDot = displayState === "running" || displayState === "working"
          ? "ok"
          : displayState === "compacting"
            ? "busy"
            : displayState === "paused" || displayState === "idle"
              ? "warn"
              : displayState === "error" || displayState === "aborted"
                ? "err"
                : "off";
        ui.stPill.update({ label: stateLabel, tone: pillTone, dot: pillDot });
        if (ui.lastStateSlug !== displayStateSlug) {
          if (ui.lastStateSlug) ui.stPill.el.classList.remove("state-" + ui.lastStateSlug);
          ui.stPill.el.classList.add("state-" + displayStateSlug);
          ui.lastStateSlug = displayStateSlug;
        }

        let snippetText = "";
        let snippetCls = "bw-snippet";
        let snippetTitle = null;
        if (state === "running" || state === "working") {
          if (thinkPrev) {
            snippetText = thinkPrev;
            snippetTitle = thinkPrev;
          } else if (streamCh) {
            snippetText = `streaming ${streamCh} ch`;
          } else if (thinkCh) {
            snippetText = `thinking ${thinkCh} ch`;
          } else if (!activeTool) {
            snippetText = "working…";
            snippetCls = "bw-snippet is-muted";
          }
        } else if (lastError) {
          snippetText = lastError.replace(/\s+/g, " ").trim();
          snippetCls = "bw-snippet is-err";
          snippetTitle = lastError;
        } else if (state === "paused") {
          snippetText = "paused (history kept)";
          snippetCls = "bw-snippet is-warn";
        } else if (state === "idle" && ts.capped) {
          snippetText = "turn budget reached";
          snippetCls = "bw-snippet is-warn";
        } else if (state === "idle") {
          snippetText = "ready";
          snippetCls = "bw-snippet is-muted";
        } else {
          snippetText = "—";
          snippetCls = "bw-snippet is-muted";
        }

        if (activeTool) {
          UI.patchText(ui.toolChip, activeTool);
          UI.patchAttr(ui.toolChip, "title", activeTool);
          if (ui.toolChip.parentNode !== ui.actCell) {
            ui.actCell.insertBefore(ui.toolChip, ui.snippet.parentNode === ui.actCell ? ui.snippet : null);
          }
        } else if (ui.toolChip.parentNode === ui.actCell) {
          ui.toolChip.remove();
        }

        if (snippetText) {
          if (ui.snippet.className !== snippetCls) ui.snippet.className = snippetCls;
          UI.patchText(ui.snippet, snippetText);
          UI.patchAttr(ui.snippet, "title", snippetTitle);
          if (ui.snippet.parentNode !== ui.actCell) ui.actCell.appendChild(ui.snippet);
        } else if (ui.snippet.parentNode === ui.actCell) {
          ui.snippet.remove();
        }
      }

      // 4. Context cell (MeterBar 42k / 128k · 33% + C:N + inline Compact button)
      if (ui.cols.context) {
        const hasPtok = Number.isFinite(ptok) && ptok > 0;
        const hasCtok = Number.isFinite(ctok) && ctok > 0;

        if (compactions > 0) {
          const tip = w.last_compact_model
            ? `Compactions completed: ${compactions} (last via ${w.last_compact_model})`
            : `Compactions completed: ${compactions}`;
          ui.compactionsPill.update({ label: `C:${compactions}`, tone: "neutral", title: tip });
          if (ui.compactionsPill.el.parentNode !== ui.rightSlot) {
            ui.rightSlot.insertBefore(ui.compactionsPill.el, ui.rightSlot.firstChild);
          }
        } else if (ui.compactionsPill.el.parentNode === ui.rightSlot) {
          ui.compactionsPill.el.remove();
        }

        if (!dead && !isExternal) {
          if (typeof ui.compactBtn.setBusy === "function") {
            ui.compactBtn.setLabel("Compact");
            ui.compactBtn.setBusy(compactingBusy, compactingBusy ? "Compacting…" : "");
            ui.compactBtn.setDisabled(compactingBusy || off);
          } else {
            ui.compactBtn.setLabel(compactingBusy ? "Compacting…" : "Compact");
            ui.compactBtn.setDisabled(compactingBusy || off);
            UI.patchAttr(ui.compactBtn.el, "aria-busy", compactingBusy ? "true" : null);
            UI.patchData(ui.compactBtn.el, "busy", String(Boolean(compactingBusy)));
          }
          ui.compactBtn.setTitle(`Compact context for @${name}`);
          if (ui.compactBtn.el.parentNode !== ui.rightSlot) ui.rightSlot.appendChild(ui.compactBtn.el);
        } else if (ui.compactBtn.el.parentNode === ui.rightSlot) {
          ui.compactBtn.el.remove();
        }

        if (maxCtx > 0) {
          const hasCtxTok = w.context_tokens !== undefined && w.context_tokens !== null && w.context_tokens !== "" && Number.isFinite(Number(w.context_tokens));
          const hasCtxPct = w.ctx_pct !== undefined && w.ctx_pct !== null && w.ctx_pct !== "" && Number.isFinite(Number(w.ctx_pct));
          const ctxPctClamped = hasCtxPct ? Math.min(100, Math.max(0, Math.round(Number(w.ctx_pct)))) : null;
          const used = hasCtxTok
            ? Math.max(0, Number(w.context_tokens))
            : (ctxPctClamped !== null ? Math.round((ctxPctClamped / 100) * maxCtx) : (hasPtok ? ptok : 0));
          const pct = ctxPctClamped !== null
            ? ctxPctClamped
            : Math.min(100, Math.max(0, Math.round((used / maxCtx) * 100)));
          const derivedPct = Math.min(100, Math.max(0, Math.round((used / maxCtx) * 100)));
          const meterUsePct = ctxPctClamped !== null && derivedPct !== pct;
          const leftPrefix = `${ctx.formatCompactTokens(used) || "0"} / ${ctx.formatCompactTokens(maxCtx) || "0"} · `;
          if (ui.capLeftText.nodeValue !== leftPrefix) ui.capLeftText.nodeValue = leftPrefix;
          UI.patchText(ui.capPctEl, `${pct}%`);
          if (ui.ctxMode !== "meter") {
            ui.ctxMode = "meter";
            ui.ctxMeter.update({ captionRight: ui.rightSlot });
            ui.cols.context.replaceChildren(ui.ctxMeter.el);
          }
          ui.ctxMeter.update({
            label: `${name} context usage`,
            value: meterUsePct ? pct : used,
            max: meterUsePct ? 100 : maxCtx,
          });
        } else {
          // Graceful degradation when server does not report max_context_tokens.
          const kvPct = hasPtok && Number.isFinite(cached) && cached > 0
            ? Math.min(100, Math.round((cached / ptok) * 100))
            : null;
          if (ui.ctxMode !== "tokens") {
            ui.ctxMode = "tokens";
            ui.tokWrap.replaceChildren(ui.tokLeft, ui.rightSlot);
            ui.cols.context.replaceChildren(ui.tokWrap);
          }
          ui.tokLeft.classList.toggle("muted", !(hasPtok || hasCtok));
          if (hasPtok || hasCtok) {
            const kids = [document.createTextNode(hasPtok ? ctx.formatCompactTokens(ptok) : "0")];
            if (kvPct !== null) {
              kids.push(UI.el("span", { class: "bw-sep", text: "·" }), UI.el("span", { class: "bw-kv", text: `${kvPct}%` }));
            }
            kids.push(UI.el("span", { class: "bw-sep", text: "·" }), document.createTextNode(hasCtok ? ctx.formatCompactTokens(ctok) : "0"));
            ui.tokLeft.replaceChildren(...kids);
          } else {
            ui.tokLeft.textContent = "—";
          }
        }
      }

      // 5. Turns / Budget cell (preserved during inline editing!)
      const turnsTd = ui.cols.turns;
      if (turnsTd) {
        const turnsSig = `${wid}|${name}|${state}|${ts.turns}|${ts.burst}|${ts.budget}|${ts.maxTurns}|${isEditing ? 1 : 0}|${pendingBudget ? 1 : 0}`;
        if (isPreserved && turnsTd.querySelector(".bw-budget-input")) {
          const burstNode = turnsTd.querySelector(".bw-turns-burst");
          if (burstNode) UI.patchText(burstNode, `${ts.burst} /`);
          const applyNode = turnsTd.querySelector(".bw-topup-btn.is-apply");
          if (applyNode) applyNode.disabled = pendingBudget;
          ui.turnsSig = turnsSig;
        } else if (ui.turnsSig !== turnsSig) {
          ui.turnsSig = turnsSig;
          turnsTd.replaceChildren(buildTurnsCellContent(wid, name, state, ts));
        }
      }

      // 5b. Active time cell (keyed by formatted text: ticks each second below 1h, each minute above)
      if (ui.cols.active) {
        if (!ui.activeSpan) {
          ui.activeSpan = UI.el("span", { class: "bw-active num" });
          ui.cols.active.replaceChildren(ui.activeSpan);
        }
        UI.patchText(ui.activeSpan, activeText);
        const nextCls = "bw-active num" + (activeText === "—" || dead ? " is-muted" : "");
        if (ui.activeSpan.className !== nextCls) ui.activeSpan.className = nextCls;
        UI.patchAttr(ui.activeSpan, "title", formatActiveTooltip(w.active_sec));
      }

      // 6. Actions cell (@ + Pause/Resume + Abort -> Delete once ended)
      if (ui.cols.actions) {
        const busy = pendingAction || off;
        UI.patchAttr(ui.mentionBtn, "title", `Insert @${name} into board composer`);
        UI.patchAttr(ui.mentionBtn, "aria-label", `Insert @${name} into board composer`);

        if (ui.actionsDead !== dead) {
          ui.actionsDead = dead;
          if (!dead) ui.actionsWrap.replaceChildren(ui.mentionBtn, ui.pauseBtn, ui.abortBtn);
          else ui.actionsWrap.replaceChildren(ui.mentionBtn, ui.deleteBtn);
        }

        if (!dead) {
          const isPaused = state === "paused";
          const nextPauseCls = "bw-act-btn" + (state === "running" || state === "working" ? " stop" : "");
          if (ui.pauseBtn.className !== nextPauseCls) ui.pauseBtn.className = nextPauseCls;
          UI.patchText(ui.pauseBtn, isPaused ? "Resume" : "Pause");
          ui.pauseBtn.disabled = busy;
          UI.patchData(ui.pauseBtn, "action", isPaused ? "resume" : "pause");
          UI.patchAttr(ui.pauseBtn, "title", isPaused
            ? `Resume @${name} with preserved context`
            : `Pause @${name} (preserves conversation history)`);
          UI.patchAttr(ui.pauseBtn, "aria-label", `${isPaused ? "Resume" : "Pause"} @${name}`);

          ui.abortBtn.disabled = busy;
          UI.patchAttr(ui.abortBtn, "title", `Abort and terminate @${name}`);
          UI.patchAttr(ui.abortBtn, "aria-label", `Abort @${name}`);
        } else {
          ui.deleteBtn.disabled = busy;
          UI.patchAttr(ui.deleteBtn, "title", `Remove ended worker @${name} from the table`);
          UI.patchAttr(ui.deleteBtn, "aria-label", `Delete @${name}`);
        }
      }
    }

    const tableCtrl = UI.DataTable.create({
      id: "boardWorkersTable",
      ariaLabel: "Workers",
      className: "bw-table",
      tbodyClass: "bw-tbody",
      emptyText: "No workers yet. Click + Create Worker above or spawn workers via MCP.",
      columns: [
        { key: "worker", label: "Worker" },
        { key: "model", label: "Model" },
        { key: "activity", label: "State & Activity", className: "bw-activity-td" },
        { key: "context", label: "Context", className: "bw-ctx-td" },
        { key: "turns", label: "Turns / Budget" },
        { key: "active", label: "Active", className: "bw-active-td", align: "right" },
        { key: "actions", label: "Actions", align: "right" },
      ],
      rowKey: (w) => String(w.worker_id || w.name || "worker"),
      renderRow: renderWorkerRow,
    });

    const stripHost = q("boardWorkers");
    if (stripHost) stripHost.replaceChildren(tableCtrl.el);

    function render(workers, coordinatorOnline = undefined) {
      const countNode = q("boardWorkerCount");
      const list = Array.isArray(workers) ? workers : [];
      lastWorkers = list;
      rebuildWorkersIndex(list);
      if (countNode) countNode.textContent = formatFleetSummary(list);

      if (typeof coordinatorOnline === "boolean") {
        coordOnline = coordinatorOnline;
      } else if (coordinatorOnline === null && arguments.length >= 2) {
        coordOnline = null;
      }
      updateCoordinatorBadge();

      const activeCnt = list.filter((w) => isActiveState(String(w.state || ""))).length;
      const endedCnt = list.length - activeCnt;

      const clearEndedBtn = q("boardClearEnded");
      if (clearEndedBtn) {
        clearEndedBtn.textContent = `Clear Ended (${endedCnt})`;
        clearEndedBtn.hidden = endedCnt === 0;
        clearEndedBtn.disabled = ctx.isOffline() || clearEndedBusy;
      }
      const abortAllBtn = q("boardAbortAll");
      if (abortAllBtn) {
        abortAllBtn.hidden = activeCnt === 0;
        abortAllBtn.disabled = ctx.isOffline() || abortAllBusy;
      }

      if (editingBudgetWorkerId) {
        const editTarget = workersById.get(editingBudgetWorkerId);
        const stillLive = Boolean(editTarget && isActiveState(String(editTarget.state || "")));
        if (!stillLive) {
          editingBudgetWorkerId = null;
          editingBudgetDraft = "";
        }
      }

      const focusRef = captureWorkerFocus();
      tableCtrl.setRows(list, {
        selectedKey: ctx.getActiveLogWid(),
        preserveKey: editingBudgetWorkerId,
      });
      restoreWorkerFocus(focusRef);
      ctx.syncSplitState();
    }

    function updateActiveRow() {
      const activeWid = ctx.getActiveLogWid();
      if (typeof tableCtrl.setSelectedKey === "function") {
        tableCtrl.setSelectedKey(activeWid);
      } else {
        UI.patchData(tableCtrl.el, "selectedKey", activeWid || "");
      }
      for (const row of tableCtrl.tbody.children) {
        if (!row.classList?.contains("bw-row")) continue;
        const on = Boolean(activeWid && row.dataset.workerId === activeWid);
        const wasOn = row.classList.contains("log-active");
        row.classList.toggle("log-active", on);
        UI.patchData(row, "selected", String(on));
        if (wasOn !== on) row._sig = "";
      }
    }

    function pickDefaultWorker() {
      if (!lastWorkers.length) return null;
      const lastId = ctx.getLastWorkerId();
      if (lastId) {
        const prev = workersById.get(lastId);
        if (prev) return prev;
      }
      return (
        lastWorkers.find((w) => {
          const s = String(w.state || "");
          return s === "running" || s === "working";
        }) ||
        lastWorkers.find((w) => isActiveState(String(w.state || ""))) ||
        lastWorkers[0]
      );
    }

    q("boardCoordBadge")?.addEventListener("click", () => ctx.insertMention("coordinator"));
    q("boardClearEnded")?.addEventListener("click", () => clearEndedWorkers());
    q("boardAbortAll")?.addEventListener("click", () => abortAllWorkers());

    return {
      table: tableCtrl,
      render,
      updateActiveRow,
      pickDefaultWorker,
      getList: () => lastWorkers,
      markCoordinatorMentioned() {
        if (!coordMentioned) {
          coordMentioned = true;
          updateCoordinatorBadge();
        }
      },
      resetCoordinatorMentioned() {
        coordMentioned = false;
        updateCoordinatorBadge();
      },
      setOffline(off) {
        if (off) {
          editingBudgetWorkerId = null;
          editingBudgetDraft = "";
        }
        const abortAllBtn = q("boardAbortAll");
        if (abortAllBtn) abortAllBtn.disabled = Boolean(off) || abortAllBusy;
        const clearEndedBtn = q("boardClearEnded");
        if (clearEndedBtn) clearEndedBtn.disabled = Boolean(off) || clearEndedBusy;
      },
      abortWorker,
      compactWorker,
      pauseOrResumeWorker,
      deleteWorker,
      clearEndedWorkers,
      abortAllWorkers,
    };
  }

  mods.createWorkers = createWorkers;
  mods.formatActiveTime = formatActiveTime;
  mods.formatActiveTooltip = formatActiveTooltip;
})();
