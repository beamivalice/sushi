(() => {
  "use strict";

  const mods = (window.SushiBoardModules = window.SushiBoardModules || {});

  function createSettings(ctx) {
    const UI = ctx.UI;
    const q = ctx.q;

    const state = {
      fastModel: "",
      fastModelLocked: false,
      fastInfo: { configured: "", active: "", mode: "default_primary" },
      defaultCompactPct: 90,
      defaultMaxTurns: 96,
      thinkingWatchdogChars: null,
      defaultAccess: "read_only",
      workspaceRoot: "",
      workspaceRootFile: "",
      workspaceRootFlag: "",
      workspaceRootDefault: "~/.sushi/workspace",
      workspaceRootLocked: false,
      workspaceRootSupported: false,
      wsDirty: false,
      dirty: false,
      saving: false,
    };

    function validateWorkspaceRoot(raw) {
      const text = String(raw ?? "").trim();
      if (text === "") return { ok: true, value: null, error: "" };
      if (/[\x00-\x1f\x7f]/.test(text)) return { ok: false, value: null, error: "Path must not contain control characters." };
      if (!(text.startsWith("/") || text === "~" || text.startsWith("~/"))) return { ok: false, value: null, error: "Enter an absolute path starting with /, ~, or ~/ (or leave blank for ~/.sushi/workspace)." };
      if (text.split("/").includes("..")) return { ok: false, value: null, error: "Path must not contain '..' segments." };
      return { ok: true, value: text, error: "" };
    }
    const parseWatchdog = (v) => (v === null ? null : typeof v !== "boolean" && /^\d+$/.test(String(v).trim()) && Number(v) <= 524288 ? Number(v) : undefined);

    const fastModelPill = UI.StatusPill.create({
      id: "boardFastModelChip",
      tag: "button",
      label: "Fast: Primary · default",
      tone: "neutral",
      mono: true,
      title: "Click to open inline Board & Agentic Settings",
      onClick: () => {
        if (!ctx.isOffline()) paneCtrl?.toggle("fast-chip");
      },
    });
    const fastHost = q("boardFastModelHost");
    if (fastHost) fastHost.replaceChildren(fastModelPill.el);

    const sFastModel = UI.el("select", { id: "boardSettingFastModel", "aria-label": "Fast model for context compaction" });
    function numberField(suffix, name, label, hint, min, max, value, placeholder = hint) {
      const id = "boardSetting" + suffix;
      const control = UI.el("input", { id, type: "number", class: "mono", min, max, step: "1", value, placeholder });
      return [control, UI.FieldRow.create({ name, label, forId: id, className: "board-col-2", hint, control })];
    }
    const [sCompactPct, compactRow] = numberField("CompactPct", "default_compact_pct", "Auto-Compact @ %", "0 = off, or 50–98", "0", "98", "90");
    const [sMaxTurns, turnsRow] = numberField("MaxTurns", "default_max_turns", "Default Max Turns", "1–256", "1", "256", "96");
    const [sWatchdog, watchdogRow] = numberField("ThinkingWatchdogChars", "thinking_watchdog_chars", "Thinking watchdog (chars)", "Default 64000 (nudge at 50%, cancel at 100%, 0 = off)", "0", "524288", "", "64000 (0 = off)");
    const sDefaultAccess = UI.el("select", { id: "boardSettingDefaultAccess", "aria-label": "Default worker access mode" },
      UI.el("option", { value: "read_only", text: "Read Only" }),
      UI.el("option", { value: "full_access", text: "Full Access" }),
    );
    const sWorkspaceRoot = UI.el("input", {
      id: "boardSettingWorkspaceRoot",
      type: "text",
      class: "mono",
      autocomplete: "off",
      spellcheck: "false",
      placeholder: "~/.sushi/workspace",
      "aria-label": "Default workspace directory",
    });
    const sWorkspaceReset = UI.el("button", {
      id: "boardSettingWorkspaceReset",
      type: "button",
      class: "btn sm",
      text: "Reset",
      title: "Reset to default (~/.sushi/workspace)",
      hidden: true,
    });
    const wsBadgeHost = UI.el("span", { class: "badges" });

    const fastRow = UI.FieldRow.create({
      name: "fast_model",
      label: "Fast Model (Context Compaction)",
      forId: "boardSettingFastModel",
      className: "board-col-3",
      control: sFastModel,
    });
    const accessRow = UI.FieldRow.create({
      name: "default_access",
      label: "Default Access",
      forId: "boardSettingDefaultAccess",
      className: "board-col-3",
      control: sDefaultAccess,
    });
    const workspaceRow = UI.FieldRow.create({
      name: "workspace_root",
      label: "Default Workspace Directory",
      forId: "boardSettingWorkspaceRoot",
      className: "board-col-12",
      badges: wsBadgeHost,
      control: sWorkspaceRoot,
      inlineAction: sWorkspaceReset,
    });

    const grid = q("boardSettingsGrid");
    if (grid) grid.replaceChildren(fastRow.el, compactRow.el, turnsRow.el, watchdogRow.el, accessRow.el, workspaceRow.el);

    let wsBadgeSig = "";
    function syncWorkspaceRowUi({ validate = false } = {}) {
      workspaceRow.el.hidden = !state.workspaceRootSupported;
      if (!state.workspaceRootSupported) {
        sWorkspaceReset.hidden = true;
        sWorkspaceReset.disabled = true;
        workspaceRow.setDirty(false);
        workspaceRow.setError("");
        workspaceRow.setWarn("");
        return;
      }
      const locked = Boolean(state.workspaceRootLocked);
      const text = sWorkspaceRoot.value.trim();
      const wsDirty = !locked && text !== state.workspaceRootFile;
      const defPath = state.workspaceRootDefault || "~/.sushi/workspace";
      const nextSig = `${locked}|${Boolean(state.workspaceRootFile)}`;
      if (wsBadgeSig !== nextSig) {
        wsBadgeSig = nextSig;
        const pills = locked
          ? [UI.StatusPill.create({ label: "Locked by --mcp-root", tone: "warn" }).el]
          : [
              ...(state.workspaceRootFile ? [UI.StatusPill.create({ label: "Saved", tone: "info" }).el] : []),
              UI.StatusPill.create({ label: "Next start", tone: "neutral" }).el,
            ];
        wsBadgeHost.replaceChildren(...pills);
      }
      if (sWorkspaceRoot.placeholder !== defPath) sWorkspaceRoot.placeholder = defPath;
      workspaceRow.setLocked(locked);
      workspaceRow.setDirty(wsDirty);
      sWorkspaceReset.hidden = locked || text === "";
      sWorkspaceReset.disabled = locked || state.saving || text === "";
      workspaceRow.setHint(locked
        ? "Locked by --mcp-root launch flag"
        : `Absolute path or ~/... directory. Leave blank for ${defPath}.`);
      const effectiveNext = state.workspaceRootFile || (defPath.startsWith("/") ? defPath : "");
      const differsFromActive = Boolean(effectiveNext && state.workspaceRoot && effectiveNext !== state.workspaceRoot);
      workspaceRow.setWarn(locked
        ? ""
        : wsDirty
          ? "Applies at next start — active root stays unchanged until sushi restarts."
          : differsFromActive
            ? (state.workspaceRootFile
              ? "Saved for next start — active root changes after restarting sushi."
              : "Default path applies at next start — active root changes after restarting sushi.")
            : "");
      if (validate) {
        if (wsDirty && text) {
          const check = validateWorkspaceRoot(text);
          workspaceRow.setError(check.ok ? "" : check.error);
        } else {
          workspaceRow.setError("");
        }
      }
    }

    const recomputeDirty = () => {
      state.wsDirty =
        state.workspaceRootSupported &&
        !state.workspaceRootLocked &&
        sWorkspaceRoot.value.trim() !== state.workspaceRootFile;
      state.dirty =
        sFastModel.value !== state.fastModel ||
        sCompactPct.value.trim() !== String(state.defaultCompactPct) ||
        Boolean(sWatchdog.validity?.badInput) ||
        sWatchdog.value.trim() !== String(state.thinkingWatchdogChars ?? "") ||
        sMaxTurns.value.trim() !== String(state.defaultMaxTurns) ||
        sDefaultAccess.value !== state.defaultAccess ||
        state.wsDirty;
    };
    sFastModel.addEventListener("change", recomputeDirty);
    sCompactPct.addEventListener("input", recomputeDirty);
    sWatchdog.addEventListener("input", recomputeDirty);
    sMaxTurns.addEventListener("input", recomputeDirty);
    sDefaultAccess.addEventListener("change", recomputeDirty);
    sWorkspaceRoot.addEventListener("input", () => {
      recomputeDirty();
      syncWorkspaceRowUi({ validate: true });
    });
    sWorkspaceReset.addEventListener("click", () => {
      if (state.workspaceRootLocked || state.saving) return;
      sWorkspaceRoot.value = "";
      recomputeDirty();
      syncWorkspaceRowUi({ validate: true });
      sWorkspaceRoot.focus?.();
    });

    const errBanner = UI.Banner.bind(q("boardSettingsError"));

    let settingsFetchSeq = 0;
    let settingsAppliedSeq = 0;

    function rebuildFastModelOptions() {
      const prev = state.dirty ? sFastModel.value : state.fastModel;
      const seen = new Set([""]);
      const opts = [UI.el("option", { value: "", text: "Auto (use worker's loaded model)" })];
      const list = ctx.getModels();
      for (const m of list) {
        if (!m?.id || seen.has(m.id)) continue;
        seen.add(m.id);
        const tag = m.state === "ready" || m.loaded ? " · loaded" : "";
        opts.push(UI.el("option", { value: m.id, text: `${m.id}${tag}` }));
      }
      if (state.fastModel && !seen.has(state.fastModel)) {
        seen.add(state.fastModel);
        opts.push(UI.el("option", { value: state.fastModel, text: state.fastModel }));
      }
      sFastModel.replaceChildren(...opts);
      sFastModel.value = seen.has(prev) ? prev : state.fastModel;
    }

    function renderFastModelChip() {
      const summary = q("boardCompactSummary");
      if (summary) summary.textContent = state.defaultCompactPct > 0 ? `${state.defaultCompactPct}%` : "off";

      const info = state.fastInfo || {};
      const mode = String(info.mode || (state.fastModel ? "explicit_loaded" : "default_primary"));
      const configured = String(info.configured || state.fastModel || "");
      const active = String(info.active || configured || "");
      const shortActive = active ? ctx.shortenModelName(active) : "Primary";
      const note = q("boardFastHeadroomNote");

      if (mode === "explicit_loaded") {
        fastModelPill.update({
          label: `Fast: ${shortActive} · loaded`,
          tone: "ok",
          title: `Compaction model: ${active} (already loaded). Click for Board Settings.`,
        });
        if (note) note.textContent = `Fast Model ${active} is loaded and ready for compaction.`;
      } else if (mode === "explicit_autoloaded") {
        fastModelPill.update({
          label: `Fast: ${shortActive} · auto-load`,
          tone: "ok",
          title: `Compaction model: ${active} (fits beside loaded models without eviction). Click for Board Settings.`,
        });
        if (note) note.textContent = `Fast Model ${active} fits within memory headroom and will lazy-load on compaction.`;
      } else if (mode === "fallback_no_headroom") {
        fastModelPill.update({
          label: "Fast: Primary · low headroom",
          tone: "warn",
          title: `Configured Fast Model (${configured || "unset"}) does not fit beside loaded models; automatically falling back to worker's loaded model.`,
        });
        if (note) note.textContent = `Insufficient headroom to co-load ${configured || "configured Fast Model"}; falling back to primary model without evicting.`;
      } else if (mode === "fallback_not_found") {
        fastModelPill.update({
          label: "Fast: Primary · not found",
          tone: "warn",
          title: `Configured Fast Model (${configured || "unset"}) was not found; falling back to worker's loaded model.`,
        });
        if (note) note.textContent = `Configured Fast Model (${configured}) was not found on disk; falling back to primary model.`;
      } else {
        fastModelPill.update({
          label: "Fast: Primary · default",
          tone: "neutral",
          title: "Using each worker's loaded model for compaction. Click to configure a dedicated Fast Model.",
        });
        if (note) note.textContent = "Fast Model is used for context compaction and automatically falls back to the worker's loaded model when memory headroom is tight.";
      }
    }

    function renderRootReadout() {
      const node = q("boardRootReadout");
      if (!node) return;
      const root = state.workspaceRoot;
      node.textContent = root || "Workspace root not configured";
      node.title = root || `Uses ${state.workspaceRootDefault || "~/.sushi/workspace"} by default unless a custom directory or --mcp-root is set`;
    }

    function syncFormFromState() {
      rebuildFastModelOptions();
      sFastModel.value = state.fastModel;
      sFastModel.disabled = Boolean(state.fastModelLocked);
      fastRow.setLocked(Boolean(state.fastModelLocked));
      fastRow.setHint(state.fastModelLocked ? "Locked by --fast-model launch flag" : "");
      sCompactPct.value = String(state.defaultCompactPct);
      sWatchdog.value = String(state.thinkingWatchdogChars ?? "");
      sMaxTurns.value = String(state.defaultMaxTurns);
      sDefaultAccess.value = state.defaultAccess;
      sWorkspaceRoot.value = state.workspaceRootLocked
        ? (state.workspaceRootFlag || state.workspaceRootFile || state.workspaceRoot || "")
        : state.workspaceRootFile;
      compactRow.setError("");
      turnsRow.setError("");
      watchdogRow.setError("");
      workspaceRow.setError("");
      errBanner?.clear();
      state.wsDirty = false;
      state.dirty = false;
      syncWorkspaceRowUi();
      renderRootReadout();
    }

    const paneCtrl = UI.CollapsiblePane.bind(q("boardSettingsPane"), q("boardSettingsBtn"), {
      id: "boardSettingsPane",
      group: "board-top-pane",
      closeTriggers: [q("boardSettingsClose"), q("boardSettingsCancel")],
      onToggle: (open) => {
        if (open) syncFormFromState();
      },
    });

    function applyServerSnapshot(data = {}) {
      if (!data || typeof data !== "object") return;
      const prevWsDirty = state.wsDirty;
      if (typeof data.workspace_root === "string" && data.workspace_root.trim()) {
        state.workspaceRoot = data.workspace_root.trim();
      } else if (typeof data.mcp_root === "string" && data.mcp_root.trim()) {
        state.workspaceRoot = data.mcp_root.trim();
      }
      if (data.fast_model && typeof data.fast_model === "object") {
        const fm = data.fast_model;
        state.fastInfo = {
          configured: typeof fm.configured === "string" ? fm.configured : "",
          active: typeof fm.active === "string" ? fm.active : "",
          mode: typeof fm.mode === "string" ? fm.mode : "default_primary",
        };
        if (typeof fm.configured === "string") state.fastModel = fm.configured;
      }
      const bs = data.board_settings || data.board || data.server?.board;
      if (bs && typeof bs === "object") {
        if (typeof bs.mcp_root === "string" && bs.mcp_root.trim()) {
          state.workspaceRoot = bs.mcp_root.trim();
        }
        const unwrap = (v) => {
          if (v && typeof v === "object") {
            if ("value" in v) return v.value;
            if (v.locked && "flag" in v && v.flag != null) return v.flag;
            if ("file" in v) return v.file ?? v.default;
          }
          return v;
        };
        const fmObj = bs.fast_model && typeof bs.fast_model === "object" ? bs.fast_model : null;
        if (fmObj && typeof fmObj.locked === "boolean") state.fastModelLocked = fmObj.locked;
        const fmVal = unwrap(bs.fast_model);
        if (typeof fmVal === "string") state.fastModel = fmVal;
        else if (fmVal === null) state.fastModel = "";
        const cpVal = Number(unwrap(bs.default_compact_pct));
        if (Number.isFinite(cpVal) && (cpVal === 0 || (cpVal >= 50 && cpVal <= 98))) state.defaultCompactPct = cpVal;
        const wd = bs.thinking_watchdog_chars;
        if (wd !== undefined) {
          const wv = parseWatchdog(wd && typeof wd === "object" && "file" in wd ? wd.file : unwrap(wd));
          if (wv !== undefined) state.thinkingWatchdogChars = wv;
        }
        const mtVal = Number(unwrap(bs.default_max_turns));
        if (Number.isFinite(mtVal) && mtVal >= 1 && mtVal <= 256) state.defaultMaxTurns = mtVal;
        const accVal = unwrap(bs.default_access);
        if (accVal === "read_only" || accVal === "full_access") state.defaultAccess = accVal;
        const wsObj = bs.workspace_root && typeof bs.workspace_root === "object" ? bs.workspace_root : null;
        if (wsObj) {
          state.workspaceRootSupported = true;
          if (typeof wsObj.locked === "boolean") state.workspaceRootLocked = wsObj.locked;
          state.workspaceRootFile = typeof wsObj.file === "string" ? wsObj.file : "";
          state.workspaceRootFlag = typeof wsObj.flag === "string" ? wsObj.flag : "";
          if (typeof wsObj.default === "string" && wsObj.default.trim()) state.workspaceRootDefault = wsObj.default.trim();
        } else if (data.server && typeof data.server === "object") {
          state.workspaceRootSupported = false;
          state.workspaceRootLocked = false;
          state.workspaceRootFile = "";
          state.workspaceRootFlag = "";
        }
      }
      renderFastModelChip();
      renderRootReadout();
      if (paneCtrl?.isOpen()) {
        if (!state.dirty) {
          syncFormFromState();
        } else if (!prevWsDirty) {
          sWorkspaceRoot.value = state.workspaceRootLocked
            ? (state.workspaceRootFlag || state.workspaceRootFile || state.workspaceRoot || "")
            : state.workspaceRootFile;
          workspaceRow.setError("");
          syncWorkspaceRowUi();
          recomputeDirty();
        }
      } else {
        syncWorkspaceRowUi();
      }
    }

    function syncExternalSettings(snapshot) {
      if (!snapshot || typeof snapshot !== "object") return;
      settingsAppliedSeq = ++settingsFetchSeq;
      applyServerSnapshot(snapshot);
    }

    async function fetchSettings() {
      const mine = ++settingsFetchSeq;
      try {
        const [propsResp, setResp] = await Promise.all([
          ctx.api("/props", { silentAuth: true }).catch(() => null),
          ctx.api("/v1/settings", { silentAuth: true }).catch(() => null),
        ]);
        if (mine < settingsAppliedSeq) return;
        let p = null;
        let s = null;
        if (propsResp?.ok) {
          p = await propsResp.json().catch(() => null);
          if (mine < settingsAppliedSeq) return;
        }
        if (setResp?.ok) {
          s = await setResp.json().catch(() => null);
          if (mine < settingsAppliedSeq) return;
        }
        settingsAppliedSeq = mine;
        if (p) applyServerSnapshot(p);
        if (s) {
          applyServerSnapshot(s);
          window.sushiAdmin?.syncSettings?.(s);
        }
      } catch {}
    }

    async function saveSettings(e) {
      e.preventDefault();
      if (state.saving || ctx.isOffline()) return;

      const compactRaw = sCompactPct.value.trim();
      const compactVal = compactRaw === "" ? NaN : Number(compactRaw);
      const badCompact = Boolean(sCompactPct.validity?.badInput) || !Number.isInteger(compactVal) || (compactVal !== 0 && (compactVal < 50 || compactVal > 98));
      compactRow.setError(badCompact ? "Enter 0 (off) or 50–98." : "");

      const wdRaw = sWatchdog.value.trim();
      const watchdogVal = wdRaw === "" ? null : parseWatchdog(wdRaw);
      const badWatchdog = Boolean(sWatchdog.validity?.badInput) || watchdogVal === undefined;
      watchdogRow.setError(badWatchdog ? "Enter a whole number from 0 to 524288." : "");

      const turnsRaw = sMaxTurns.value.trim();
      const turnsVal = turnsRaw === "" ? NaN : Number(turnsRaw);
      const badTurns = Boolean(sMaxTurns.validity?.badInput) || !Number.isInteger(turnsVal) || turnsVal < 1 || turnsVal > 256;
      turnsRow.setError(badTurns ? "Enter a whole number from 1 to 256." : "");

      const wsCheck = (!state.workspaceRootSupported || state.workspaceRootLocked)
        ? { ok: true, value: null, error: "" }
        : validateWorkspaceRoot(sWorkspaceRoot.value);
      workspaceRow.setError(wsCheck.ok ? "" : wsCheck.error);

      if (badWatchdog || badCompact || badTurns || !wsCheck.ok) return;

      const nextFast = sFastModel.value.trim();
      const nextAccess = sDefaultAccess.value === "full_access" ? "full_access" : "read_only";
      const nextWorkspaceRoot = sWorkspaceRoot.value.trim();
      const wsChanged = state.workspaceRootSupported && !state.workspaceRootLocked && nextWorkspaceRoot !== state.workspaceRootFile;
      const saveBtn = q("boardSettingsSave");

      state.saving = true;
      sWorkspaceReset.disabled = true;
      errBanner?.clear();
      if (saveBtn) {
        saveBtn.disabled = true;
        saveBtn.setAttribute("aria-busy", "true");
      }

      try {
        const boardPayload = {
          default_compact_pct: compactVal,
          default_max_turns: turnsVal,
          thinking_watchdog_chars: watchdogVal,
          default_access: nextAccess,
        };
        if (!state.fastModelLocked) boardPayload.fast_model = nextFast || null;
        if (wsChanged) boardPayload.workspace_root = wsCheck.value;
        const resp = await ctx.api("/v1/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            server: {
              board: boardPayload,
            },
          }),
        });
        const raw = await resp.text();
        const isPre110Settings = resp.status === 404 || (resp.status === 400 && /unknown_setting|unknown.*board/i.test(raw));
        const commitSaved = () => {
          settingsAppliedSeq = ++settingsFetchSeq;
          if (!state.fastModelLocked) state.fastModel = nextFast;
          state.defaultCompactPct = compactVal;
          state.defaultMaxTurns = turnsVal;
          state.thinkingWatchdogChars = watchdogVal;
          state.defaultAccess = nextAccess;
          if (wsChanged) state.workspaceRootFile = nextWorkspaceRoot;
          state.wsDirty = false;
          state.dirty = false;
        };
        if (isPre110Settings) {
          commitSaved();
          if (!state.fastModelLocked) {
            state.fastInfo = nextFast
              ? { configured: nextFast, active: nextFast, mode: "explicit_loaded" }
              : { configured: "", active: "", mode: "default_primary" };
          }
          syncWorkspaceRowUi();
          renderFastModelChip();
          errBanner?.show(ctx.formatErrorBody(raw, "Applied for this session (server does not persist board defaults yet)."), { tone: "warn" });
          return;
        }
        if (!resp.ok) {
          const msg = ctx.formatErrorBody(raw, `Failed to save board settings (${resp.status})`);
          errBanner?.show(msg, { tone: "err" });
          if (wsChanged && /workspace_root|--mcp-root|directory/i.test(msg)) workspaceRow.setError(msg);
          return;
        }
        commitSaved();
        try {
          const parsed = JSON.parse(raw);
          applyServerSnapshot(parsed);
        } catch {}
        if (wsChanged) {
          window.sushiAdmin?.syncSettings?.({ board_patch: { workspace_root: wsCheck.value } });
        }
        if (!state.fastModelLocked) {
          if (!nextFast) {
            state.fastInfo = { configured: "", active: "", mode: "default_primary" };
          } else if (state.fastInfo.configured !== nextFast) {
            const loaded = ctx.getModels().some((m) => m.id === nextFast && (m.state === "ready" || m.loaded));
            state.fastInfo = { configured: nextFast, active: nextFast, mode: loaded ? "explicit_loaded" : "explicit_autoloaded" };
          }
        }
        syncWorkspaceRowUi();
        renderFastModelChip();
        paneCtrl?.close({ focusTrigger: true });
        ctx.toast(wsChanged ? "Board settings saved — workspace directory applies at next start" : "Board settings saved", "ok");
        fetchSettings();
        ctx.refreshWorkers?.();
      } catch (err) {
        errBanner?.show(`Failed to save board settings: ${err?.message || err}`, { tone: "err" });
      } finally {
        state.saving = false;
        syncWorkspaceRowUi();
        if (saveBtn) {
          saveBtn.disabled = ctx.isOffline();
          saveBtn.removeAttribute("aria-busy");
        }
      }
    }

    q("boardSettingsCancel")?.addEventListener("click", () => {
      syncFormFromState();
    });
    q("boardSettingsForm")?.addEventListener("submit", saveSettings);
    syncWorkspaceRowUi();
    renderFastModelChip();
    renderRootReadout();

    return {
      pane: paneCtrl,
      fastModelPill,
      open: (reason = "api") => paneCtrl?.open({ reason }),
      close: (opts) => paneCtrl?.close(opts),
      isOpen: () => Boolean(paneCtrl?.isOpen()),
      setOffline(off) {
        const btn = q("boardSettingsBtn");
        if (btn) btn.disabled = Boolean(off);
        fastModelPill.el.disabled = Boolean(off);
        if (off) paneCtrl?.close({ reason: "offline", focusTrigger: false });
      },
      onModelsChanged() {
        rebuildFastModelOptions();
      },
      applyServerSnapshot,
      syncExternalSettings,
      fetchSettings,
      getDefaults() {
        return {
          fastModel: state.fastModel,
          defaultCompactPct: state.defaultCompactPct,
          defaultMaxTurns: state.defaultMaxTurns,
          thinkingWatchdogChars: state.thinkingWatchdogChars,
          defaultAccess: state.defaultAccess,
          workspaceRoot: state.workspaceRoot,
          workspaceRootFile: state.workspaceRootFile,
          workspaceRootDefault: state.workspaceRootDefault,
          workspaceRootLocked: state.workspaceRootLocked,
          workspaceRootSupported: state.workspaceRootSupported,
        };
      },
    };
  }

  mods.createSettings = createSettings;
})();
