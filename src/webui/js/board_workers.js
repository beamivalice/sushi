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

  function createWorkers(ctx) {
    const UI = ctx.UI;
    const q = ctx.q;

    let lastWorkers = [];
    let coordOnline = null;
    let coordMentioned = false;
    let editingBudgetWorkerId = null;
    let editingBudgetDraft = "";
    const pendingBudgetWorkers = new Set();
    const pendingCompactWorkers = new Set();
    const pendingActionWorkers = new Set();
    let abortAllBusy = false;
    let clearEndedBusy = false;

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
      if (ts.budget > 0) {
        title += `\nTurns: ${ts.burst}/${ts.budget}`;
        if (ts.turns !== ts.burst) title += ` (${ts.turns} total)`;
      } else {
        title += `\nTurns: ${ts.turns}`;
      }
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
      const strip = q("boardWorkers");
      if (!strip) return;
      const owner = [...strip.querySelectorAll("[data-worker-id]")].find((c) => c.dataset.workerId === ref.workerId);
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
          ctx.toast(ctx.formatErrorBody(raw, `Turn budget update failed (${resp.status})`), "err");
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
      const state = String(w.state || "");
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
            ctx.toast(ctx.formatErrorBody(raw, `Resume failed (${resp.status})`), "err");
            return;
          }
          w.state = "running";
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
          ctx.toast(ctx.formatErrorBody(raw, `Pause failed (${resp.status})`), "err");
          return;
        }
        w.state = "paused";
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
      if (!ok) return;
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
          ctx.toast(ctx.formatErrorBody(raw, `Abort failed (${resp.status})`), "err");
          return;
        }
        const target = lastWorkers.find((x) => String(x.worker_id || x.name || "") === wid);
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
          ctx.toast(ctx.formatErrorBody(raw, `Delete failed (${resp.status})`), "err");
          return;
        }
        lastWorkers = lastWorkers.filter((w) => String(w.worker_id || w.name || "") !== wid);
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
        if (activeLogWid && !lastWorkers.some((w) => String(w.worker_id || w.name || "") === activeLogWid)) {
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
      const activeList = lastWorkers.filter((w) => isActiveState(String(w.state || "")));
      if (!activeList.length) return;
      const ok = await ctx.confirmAction({
        title: `Abort all ${activeList.length} active workers?`,
        body: "Sends an emergency abort to every running, paused, or idle worker on this board.",
        rows: [["Active workers", String(activeList.length)]],
        confirm: "Abort All",
      });
      if (!ok) return;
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
          await Promise.all(activeList.map((w) => {
            const wid = String(w.worker_id || w.name || "");
            return ctx.api("/api/board/workers/abort", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ worker_id: wid, terminate: true }),
            }).catch(() => null);
          }));
        } else {
          if (ctx.handleAuthOrOffline(resp.status, raw)) return;
          if (!resp.ok) {
            ctx.toast(ctx.formatErrorBody(raw, `Abort All failed (${resp.status})`), "err");
            return;
          }
        }
        for (const w of activeList) w.state = "aborted";
        ctx.toast(`Aborted ${activeList.length} active ${activeList.length === 1 ? "worker" : "workers"}`, "ok");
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

        inp.addEventListener("keydown", (e) => {
          if (e.key === "Enter" && !e.isComposing) {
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
        height: 4,
      });
      cell.appendChild(turnMeter.el);
      return cell;
    }

    function renderWorkerRow(w, tr, { isPreserved }) {
      const state = String(w.state || "unknown");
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

      if (isLogActive && typeof w.log_path === "string" && w.log_path.trim()) {
        ctx.syncLogWorkerMeta(w);
      }

      tr.dataset.workerId = wid;
      UI.patchData(tr, "dead", String(dead));
      tr.className = "bw-row state-" + state + (lastError ? " has-error" : "") + (isLogActive ? " log-active" : "");

      // 1. Worker cell: 32px (64x64@2x) PixelAvatar + @name + RO/RW pill + cwd + stall badge (>120s)
      const workerTd = tr.querySelector('td[data-col="worker"]');
      if (workerTd) {
        const avatar = UI.PixelAvatar.create({ name, size: 32, dead, title: `Pixel avatar · @${name}` });
        const pickBtn = UI.el("button", {
          type: "button",
          class: "bw-worker-btn",
          dataset: { focusRole: "pick" },
          title: buildWorkerTooltip(w, wid, name, state, ts, activeTool, lastError, crashed, exitDetail),
          onclick: () => ctx.openLogDrawer(wid, name, typeof w.log_path === "string" ? w.log_path : "", state, w),
        }, UI.el("span", { class: "bw-worker-btn-name mono", text: "@" + name }));

        const topRow = UI.el("div", { class: "bw-worker-top" }, pickBtn);
        const accessRaw = w.access_mode || w.access || "";
        if (accessRaw === "read_only" || accessRaw === "full_access") {
          const isRo = accessRaw === "read_only";
          topRow.appendChild(UI.StatusPill.create({
            label: isRo ? "RO" : "RW",
            tone: isRo ? "ro" : "rw",
            mono: true,
            title: isRo
              ? "Read-only: read_file, grep, board"
              : "Full-access: read_file, edit_file, bash, grep, board",
          }).el);
        }

        const subRow = UI.el("div", { class: "bw-worker-sub" });
        const cwdText = typeof w.cwd_rel === "string" && w.cwd_rel.trim()
          ? w.cwd_rel.trim()
          : (typeof w.cwd === "string" && w.cwd.trim() ? w.cwd.trim() : ".");
        subRow.appendChild(UI.el("span", { class: "bw-cwd mono", text: cwdText, title: cwdText }));
        const stallSec = Number(w.stall_sec);
        if (!dead && Number.isFinite(stallSec) && stallSec > STALL_WARN_SEC) {
          const mins = Math.floor(stallSec / 60);
          subRow.appendChild(UI.StatusPill.create({
            label: `stalled ${mins}m`,
            tone: "warn",
            mono: true,
            title: `No progress for ${Math.round(stallSec)}s`,
          }).el);
        }

        workerTd.replaceChildren(UI.el("div", { class: "bw-worker-cell" },
          avatar.el,
          UI.el("div", { class: "bw-worker-meta" }, topRow, subRow),
        ));
      }

      // 2. Model cell
      const modelTd = tr.querySelector('td[data-col="model"]');
      if (modelTd) {
        const modelFull = typeof w.model === "string" && w.model.trim() ? w.model.trim() : "";
        const modelDisplay = modelFull
          ? ctx.shortenModelName(modelFull)
          : (typeof w.flavor === "string" && w.flavor.trim() ? w.flavor.trim() : "—");
        modelTd.replaceChildren(UI.el("span", {
          class: "bw-model-name mono",
          text: modelDisplay,
          title: modelFull || modelDisplay,
        }));
      }

      // 3. State & Activity cell
      const actTd = tr.querySelector('td[data-col="activity"]');
      if (actTd) {
        const cell = UI.el("div", { class: "bw-activity-cell" });
        const compacting = w.compacting === true || state === "compacting";
        const displayState = compacting ? "compacting" : state;
        const stateLabel = crashed ? `exited · ${exitDetail}` : (compacting ? "compacting…" : state);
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
        const stPill = UI.StatusPill.create({ label: stateLabel, tone: pillTone, dot: pillDot, mono: true });
        stPill.el.classList.add("bw-state-pill", "state-" + displayState);
        cell.appendChild(stPill.el);

        if (state === "running" || state === "working") {
          if (activeTool) {
            cell.appendChild(UI.el("span", { class: "bw-tool-chip mono", text: activeTool, title: activeTool }));
          }
          const thinkPrev = typeof w.thinking_preview === "string" ? w.thinking_preview.replace(/\s+/g, " ").trim() : "";
          const streamCh = ctx.formatChars(w.streaming_chars);
          const thinkCh = ctx.formatChars(w.thinking_chars);
          if (thinkPrev) {
            cell.appendChild(UI.el("span", { class: "bw-snippet", text: thinkPrev, title: thinkPrev }));
          } else if (streamCh) {
            cell.appendChild(UI.el("span", { class: "bw-snippet", text: `streaming ${streamCh} ch` }));
          } else if (thinkCh) {
            cell.appendChild(UI.el("span", { class: "bw-snippet", text: `thinking ${thinkCh} ch` }));
          } else if (!activeTool) {
            cell.appendChild(UI.el("span", { class: "bw-snippet is-muted", text: "working…" }));
          }
        } else if (lastError) {
          const cleanErr = lastError.replace(/\s+/g, " ").trim();
          cell.appendChild(UI.el("span", { class: "bw-snippet is-err", text: cleanErr, title: lastError }));
        } else if (state === "paused") {
          cell.appendChild(UI.el("span", { class: "bw-snippet is-warn", text: "paused (history kept)" }));
        } else if (state === "idle" && ts.capped) {
          cell.appendChild(UI.el("span", { class: "bw-snippet is-warn", text: "turn budget reached" }));
        } else if (state === "idle") {
          cell.appendChild(UI.el("span", { class: "bw-snippet is-muted", text: "ready" }));
        } else {
          cell.appendChild(UI.el("span", { class: "bw-snippet is-muted", text: "—" }));
        }
        actTd.replaceChildren(cell);
      }

      // 4. Context cell (MeterBar 42k / 128k · 33% + C:N + inline Compact button)
      const ctxTd = tr.querySelector('td[data-col="context"]');
      if (ctxTd) {
        const ptok = Number(w.prompt_tokens);
        const ctok = Number(w.completion_tokens);
        const cached = Number(w.cached_tokens);
        const maxCtx = Number(w.max_context_tokens || w.max_ctx || 0);
        const hasPtok = Number.isFinite(ptok) && ptok > 0;
        const hasCtok = Number.isFinite(ctok) && ctok > 0;
        const compactions = Number.isFinite(Number(w.compactions)) ? Number(w.compactions) : 0;
        const compacting = w.compacting === true || state === "compacting" || pendingCompactWorkers.has(wid);

        const rightSlot = UI.el("span", { class: "bw-ctx-actions" });
        if (compactions > 0) {
          const tip = w.last_compact_model
            ? `Compactions completed: ${compactions} (last via ${w.last_compact_model})`
            : `Compactions completed: ${compactions}`;
          rightSlot.appendChild(UI.StatusPill.create({
            label: `C:${compactions}`,
            tone: "neutral",
            mono: true,
            title: tip,
          }).el);
        }
        if (!dead) {
          const compactBtn = UI.ActionButton.create({
            label: compacting ? "Compacting…" : "Compact",
            size: "xs",
            action: "compact",
            disabled: compacting || ctx.isOffline(),
            title: `Compact context for @${name}`,
            onClick: () => compactWorker(wid, name),
          });
          compactBtn.el.dataset.focusRole = "compact";
          rightSlot.appendChild(compactBtn.el);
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
          const capLeft = UI.el("span", { class: "mono num" },
            `${ctx.formatCompactTokens(used) || "0"} / ${ctx.formatCompactTokens(maxCtx) || "0"} · `,
            UI.el("span", { class: "ui-meter-pct", text: `${pct}%` }),
          );
          const meter = UI.MeterBar.create({
            label: `${name} context usage`,
            value: meterUsePct ? pct : used,
            max: meterUsePct ? 100 : maxCtx,
            thresholds: { warn: 75, err: 90 },
            height: 6,
            captionLeft: capLeft,
            captionRight: rightSlot,
          });
          ctxTd.replaceChildren(meter.el);
        } else {
          // Graceful degradation when server does not report max_context_tokens.
          const kvPct = hasPtok && Number.isFinite(cached) && cached > 0
            ? Math.min(100, Math.round((cached / ptok) * 100))
            : null;
          const tokWrap = UI.el("div", { class: "ui-meter-head" });
          const left = UI.el("span", { class: "bw-tokens-cell num" });
          if (hasPtok || hasCtok) {
            left.appendChild(document.createTextNode(hasPtok ? ctx.formatCompactTokens(ptok) : "0"));
            if (kvPct !== null) {
              left.appendChild(UI.el("span", { class: "bw-sep", text: "·" }));
              left.appendChild(UI.el("span", { class: "bw-kv", text: `${kvPct}%` }));
            }
            left.appendChild(UI.el("span", { class: "bw-sep", text: "·" }));
            left.appendChild(document.createTextNode(hasCtok ? ctx.formatCompactTokens(ctok) : "0"));
          } else {
            left.textContent = "—";
            left.classList.add("muted");
          }
          tokWrap.append(left, rightSlot);
          ctxTd.replaceChildren(tokWrap);
        }
      }

      // 5. Turns / Budget cell (preserved during inline editing!)
      const turnsTd = tr.querySelector('td[data-col="turns"]');
      if (turnsTd) {
        if (isPreserved && turnsTd.querySelector(".bw-budget-input")) {
          const burstNode = turnsTd.querySelector(".bw-turns-burst");
          if (burstNode) burstNode.textContent = `${ts.burst} /`;
          const applyNode = turnsTd.querySelector(".bw-topup-btn.is-apply");
          if (applyNode) applyNode.disabled = pendingBudgetWorkers.has(wid);
        } else {
          turnsTd.replaceChildren(buildTurnsCellContent(wid, name, state, ts));
        }
      }

      // 6. Actions cell (@ + Pause/Resume + Abort -> Delete once ended)
      const actionsTd = tr.querySelector('td[data-col="actions"]');
      if (actionsTd) {
        const wrap = UI.el("div", { class: "bw-actions-cell" });
        const busy = pendingActionWorkers.has(wid) || ctx.isOffline();

        wrap.appendChild(UI.el("button", {
          type: "button",
          class: "bw-act-btn",
          text: "@",
          dataset: { focusRole: "mention", action: "mention" },
          title: `Insert @${name} into board composer`,
          "aria-label": `Insert @${name} into board composer`,
          onclick: () => ctx.insertMention(name),
        }));

        if (!dead) {
          const isPaused = state === "paused";
          wrap.appendChild(UI.el("button", {
            type: "button",
            class: "bw-act-btn" + (state === "running" || state === "working" ? " stop" : ""),
            text: isPaused ? "Resume" : "Pause",
            disabled: busy,
            dataset: { focusRole: "pause", action: isPaused ? "resume" : "pause" },
            title: isPaused
              ? `Resume @${name} with preserved context`
              : `Pause @${name} (preserves conversation history)`,
            "aria-label": `${isPaused ? "Resume" : "Pause"} @${name}`,
            onclick: () => pauseOrResumeWorker(w, wid, name),
          }));

          wrap.appendChild(UI.el("button", {
            type: "button",
            class: "bw-act-btn stop",
            text: "Abort",
            disabled: busy,
            dataset: { focusRole: "abort", action: "abort" },
            title: `Abort and terminate @${name}`,
            "aria-label": `Abort @${name}`,
            onclick: () => abortWorker(wid, name),
          }));
        } else {
          wrap.appendChild(UI.el("button", {
            type: "button",
            class: "bw-act-btn stop",
            text: "Delete",
            disabled: busy,
            dataset: { focusRole: "delete", action: "delete" },
            title: `Remove ended worker @${name} from the table`,
            "aria-label": `Delete @${name}`,
            onclick: () => deleteWorker(wid, name),
          }));
        }

        actionsTd.replaceChildren(wrap);
      }
    }

    const tableCtrl = UI.DataTable.create({
      id: "boardWorkersTable",
      ariaLabel: "Workers",
      className: "bw-table",
      tbodyClass: "bw-tbody",
      emptyText: "No workers yet. Click + Create above or spawn workers via MCP.",
      columns: [
        { key: "worker", label: "Worker" },
        { key: "model", label: "Model" },
        { key: "activity", label: "State & Activity", className: "bw-activity-td" },
        { key: "context", label: "Context", className: "bw-ctx-td" },
        { key: "turns", label: "Turns / Budget" },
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
        const stillLive = list.some(
          (w) => String(w.worker_id || w.name || "") === editingBudgetWorkerId && isActiveState(String(w.state || "")),
        );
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
      for (const row of tableCtrl.tbody.querySelectorAll("tr.bw-row")) {
        const on = Boolean(activeWid && row.dataset.workerId === activeWid);
        row.classList.toggle("log-active", on);
        UI.patchData(row, "selected", String(on));
      }
    }

    function pickDefaultWorker() {
      if (!lastWorkers.length) return null;
      const lastId = ctx.getLastWorkerId();
      if (lastId) {
        const prev = lastWorkers.find((w) => String(w.worker_id || w.name || "") === lastId);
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
})();
