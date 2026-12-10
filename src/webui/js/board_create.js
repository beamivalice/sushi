/* ============================================================================
   Board Create Worker Module (`src/webui/js/board_create.js`)
   Inline collapsible `Create Worker` pane:
     - Loaded Model select (from `modelStore`)
     - Access Read Only/Full Access SegmentedControl (server-enforced)
     - 3 project-agnostic role preset chips (Coder Full Access, Reviewer Read Only, Researcher Read Only)
     - Auto-generated worker name (`GET /api/board/namer/suggest` + local fallback)
       + dice/reroll button + live 32px (64x64@2x) PixelAvatar preview
     - Initial task prompt textarea
     - Always-visible tuning row (relative cwd, Full Access-only git worktree,
       max_turns, compact_at, thinking effort)
   ============================================================================ */
(() => {
  "use strict";

  const mods = (window.SushiBoardModules = window.SushiBoardModules || {});

  // Fallback curated dictionary (project-agnostic; used only if /api/board/namer/suggest returns 404).
  const FALLBACK_ADJ = [
    "amber", "brisk", "cobalt", "deft", "eager", "fleet", "golden", "honey",
    "indigo", "jade", "keen", "lunar", "maple", "nimble", "obsidian", "plucky",
    "quartz", "rapid", "silver", "tidal", "ultra", "velvet", "wild", "zephyr",
  ];
  const FALLBACK_NOUN = [
    "albatross", "badger", "bee", "cedar", "dolphin", "eagle", "falcon", "gecko",
    "hawk", "ibis", "jaguar", "kestrel", "lynx", "marmot", "narwhal", "otter",
    "panda", "quail", "raven", "salmon", "tiger", "urchin", "viper", "wren",
  ];

  // 100% project-agnostic role presets (no repo, language, or build-tool assumptions).
  const ROLE_PRESETS = [
    {
      id: "coder",
      label: "Coder (Full Access)",
      access: "full_access",
      prompt: "Implement the assigned changes, run the project's lint and test suite, and post a concise summary with verification results to @coordinator.",
    },
    {
      id: "reviewer",
      label: "Reviewer (Read Only)",
      access: "read_only",
      prompt: "Audit the target changes read-only for bugs, regressions, security issues, and edge cases; post file:line findings with APPROVE or REQUEST_CHANGES to @coordinator.",
    },
    {
      id: "researcher",
      label: "Researcher (Read Only)",
      access: "read_only",
      prompt: "Explore the target area read-only, map key files and data flow, and report concrete file:line findings to @coordinator.",
    },
  ];

  function createSpawnPane(ctx) {
    const UI = ctx.UI;
    const q = ctx.q;

    let localSeq = 1;
    let activePreset = "";
    let spawning = false;
    let nameUserEdited = false;
    let suggestSeq = 0;
    let suggestAbort = null;

    const localSuggestName = () => {
      const adj = FALLBACK_ADJ[Math.floor(Math.random() * FALLBACK_ADJ.length)];
      const noun = FALLBACK_NOUN[Math.floor(Math.random() * FALLBACK_NOUN.length)];
      return `${adj}-${noun}-${localSeq++}`;
    };

    const fName = UI.el("input", {
      id: "boardCreateName",
      type: "text",
      class: "mono",
      required: true,
      maxlength: "32",
      autocomplete: "off",
      placeholder: "amber-falcon-1",
      "aria-label": "Worker name",
    });
    const avatarPreview = UI.PixelAvatar.create({ name: "amber-falcon-1", size: 32, title: "Deterministic 64×64@2x pixel avatar" });
    const btnReroll = UI.ActionButton.create({
      id: "boardCreateReroll",
      label: "↻",
      size: "sm",
      action: "reroll-name",
      title: "Suggest another worker name",
      ariaLabel: "Suggest another worker name",
      onClick: () => {
        nameUserEdited = false;
        suggestName({ force: true });
      },
    });
    fName.addEventListener("input", () => {
      nameUserEdited = true;
      if (suggestAbort) {
        suggestAbort.abort();
        suggestAbort = null;
      }
      avatarPreview.update({ name: fName.value.trim() || "worker" });
      nameRow.setError("");
    });

    const fModel = UI.el("select", { id: "boardCreateModel", "aria-label": "Loaded model" });

    const accessSeg = UI.SegmentedControl.create({
      id: "boardCreateAccess",
      label: "Access Mode",
      mode: "radiogroup",
      full: true,
      value: "read_only",
      options: [
        { value: "read_only", label: "Read Only", title: "Read Only tools: read_file, grep, board" },
        { value: "full_access", label: "Full Access", title: "Full Access tools: read_file, edit_file, bash, grep, board" },
      ],
      onChange: (mode) => syncWorktreeVisibility(mode),
    });

    const fPrompt = UI.el("textarea", {
      id: "boardCreatePrompt",
      rows: "2",
      required: true,
      placeholder: "Describe what this worker owns and what done looks like…",
      "aria-label": "Task prompt",
    });
    fPrompt.addEventListener("input", () => promptRow.setError(""));

    const nameRow = UI.FieldRow.create({
      name: "name",
      label: "Worker Name & Pixel Avatar",
      forId: "boardCreateName",
      className: "board-col-4",
      control: UI.el("div", { class: "board-name-ctl" }, avatarPreview.el, fName),
      inlineAction: btnReroll.el,
    });
    const modelRow = UI.FieldRow.create({
      name: "model",
      label: "Loaded Model",
      forId: "boardCreateModel",
      className: "board-col-4",
      control: fModel,
    });
    const accessRow = UI.FieldRow.create({
      name: "access",
      label: "Access Mode (Server-Enforced)",
      className: "board-col-4",
      control: accessSeg.el,
    });
    const promptRow = UI.FieldRow.create({
      name: "prompt",
      label: "Task Prompt",
      forId: "boardCreatePrompt",
      className: "board-col-12",
      control: fPrompt,
    });

    const mainGrid = q("boardCreateGrid");
    if (mainGrid) mainGrid.replaceChildren(nameRow.el, modelRow.el, accessRow.el, promptRow.el);

    // Always-visible tuning controls (no hidden <details> wrapper)
    const fCwd = UI.el("input", {
      id: "boardCreateCwd",
      type: "text",
      class: "mono",
      placeholder: "src/",
      autocomplete: "off",
      "aria-label": "Relative working directory",
    });
    const fMaxTurns = UI.el("input", {
      id: "boardCreateMaxTurns",
      type: "number",
      class: "mono",
      min: "1",
      max: "256",
      step: "1",
      value: "96",
    });
    const fCompactAt = UI.el("input", {
      id: "boardCreateCompactAt",
      type: "number",
      class: "mono",
      min: "0",
      max: "98",
      step: "1",
      value: "90",
    });
    const fThinking = UI.el("select", { id: "boardCreateThinking", "aria-label": "Thinking effort" },
      UI.el("option", { value: "", text: "Model default" }),
      UI.el("option", { value: "off", text: "off" }),
      UI.el("option", { value: "low", text: "low" }),
      UI.el("option", { value: "medium", text: "medium" }),
      UI.el("option", { value: "high", text: "high" }),
      UI.el("option", { value: "xhigh", text: "xhigh" }),
    );

    const cwdRow = UI.FieldRow.create({
      name: "cwd",
      label: "Working Subdir",
      forId: "boardCreateCwd",
      className: "board-col-4",
      hint: "Relative to workspace root (leave blank for root)",
      control: fCwd,
    });
    const turnsRow = UI.FieldRow.create({
      name: "max_turns",
      label: "Max Turns",
      forId: "boardCreateMaxTurns",
      className: "board-col-3",
      hint: "1–256",
      control: fMaxTurns,
    });
    const compactRow = UI.FieldRow.create({
      name: "compact_at",
      label: "Compact @ %",
      forId: "boardCreateCompactAt",
      className: "board-col-2",
      hint: "0 = off, 50–98",
      control: fCompactAt,
    });
    const thinkRow = UI.FieldRow.create({
      name: "thinking",
      label: "Thinking Effort",
      forId: "boardCreateThinking",
      className: "board-col-3",
      control: fThinking,
    });

    const advGrid = q("boardCreateAdvGrid");
    if (advGrid) advGrid.replaceChildren(cwdRow.el, turnsRow.el, compactRow.el, thinkRow.el);

    const errBanner = UI.Banner.bind(q("boardCreateError"));

    function syncWorktreeVisibility(mode) {
      const row = q("boardCreateWorktreeRow");
      const box = q("boardCreateWorktree");
      const isRw = mode === "full_access";
      UI.patchHidden(row, !isRw);
      if (!isRw && box) box.checked = false;
    }

    // Role preset chips
    const presetHost = q("boardPresetChips");
    const presetBtns = new Map();
    if (presetHost) {
      presetHost.replaceChildren(...ROLE_PRESETS.map((preset) => {
        const b = UI.ActionButton.create({
          label: preset.label,
          size: "xs",
          action: `preset-${preset.id}`,
          pressed: false,
          onClick: () => {
            activePreset = preset.id;
            accessSeg.setValue(preset.access);
            syncWorktreeVisibility(preset.access);
            fPrompt.value = preset.prompt;
            promptRow.setError("");
            for (const [id, ctrl] of presetBtns) ctrl.setPressed(id === preset.id);
          },
        });
        presetBtns.set(preset.id, b);
        return b.el;
      }));
    }

    function getLoadedModels() {
      return ctx.getModels().filter((m) => m && (m.state === "ready" || m.loaded === true));
    }

    function syncModels() {
      const loaded = getLoadedModels();
      const prev = fModel.value;
      const opts = loaded.map((m) => {
        const ctxLen = Number(m.max_model_len || m.context_length || m.meta?.context_length || 0);
        const ctxTag = ctxLen > 0 ? ` (${Math.round(ctxLen / 1024)}k)` : "";
        return UI.el("option", { value: m.id, text: `${m.id}${ctxTag}` });
      });
      if (opts.length) {
        fModel.replaceChildren(...opts);
        fModel.disabled = false;
        if (prev && loaded.some((m) => m.id === prev)) fModel.value = prev;
      } else {
        fModel.replaceChildren(UI.el("option", { value: "", text: "No loaded models" }));
        fModel.disabled = true;
      }
      syncCreateTriggerState();
    }

    function syncCreateTriggerState() {
      const btn = q("boardCreateBtn");
      if (!btn) return;
      const off = ctx.isOffline();
      const answered = ctx.isModelsAnswered();
      const loaded = getLoadedModels();
      const noModels = answered && loaded.length === 0;
      btn.disabled = off || noModels;
      if (off) btn.title = "MCP message board is offline";
      else if (noModels) btn.title = "Load a model first to create a worker";
      else btn.title = "Create a new worker on this board";
      if ((off || noModels) && paneCtrl?.isOpen()) {
        paneCtrl.close({ reason: off ? "offline" : "no-models", focusTrigger: false });
      }
    }

    async function suggestName({ force = false } = {}) {
      if (force) nameUserEdited = false;
      if (!force && nameUserEdited) return;
      if (suggestAbort) {
        suggestAbort.abort();
        suggestAbort = null;
      }
      const mine = ++suggestSeq;
      const ctrl = typeof AbortController === "function" ? new AbortController() : null;
      suggestAbort = ctrl;
      try {
        const resp = await ctx.api(
          "/api/board/namer/suggest",
          ctrl ? { silentAuth: true, signal: ctrl.signal } : { silentAuth: true },
        ).catch(() => null);
        if (mine !== suggestSeq || ctrl?.signal?.aborted || nameUserEdited) return;
        if (resp?.ok) {
          const data = await resp.json().catch(() => null);
          if (mine !== suggestSeq || ctrl?.signal?.aborted || nameUserEdited) return;
          if (typeof data?.name === "string" && data.name.trim()) {
            fName.value = data.name.trim();
            avatarPreview.update({ name: fName.value });
            return;
          }
        }
        if (mine !== suggestSeq || ctrl?.signal?.aborted || nameUserEdited) return;
        fName.value = localSuggestName();
        avatarPreview.update({ name: fName.value });
      } finally {
        if (suggestAbort === ctrl) suggestAbort = null;
      }
    }

    const paneCtrl = UI.CollapsiblePane.bind(q("boardCreatePane"), q("boardCreateBtn"), {
      id: "boardCreatePane",
      group: "board-top-pane",
      closeTriggers: [q("boardCreateClose"), q("boardCreateCancel")],
      onToggle: (open) => {
        if (!open) {
          suggestSeq += 1;
          if (suggestAbort) {
            suggestAbort.abort();
            suggestAbort = null;
          }
          return;
        }
        syncModels();
        const defs = ctx.getBoardDefaults();
        fCompactAt.value = String(defs.defaultCompactPct ?? 90);
        fMaxTurns.value = String(defs.defaultMaxTurns ?? 96);
        const defAcc = defs.defaultAccess === "full_access" ? "full_access" : "read_only";
        accessSeg.setValue(defAcc, { silent: true });
        syncWorktreeVisibility(defAcc);
        activePreset = "";
        for (const ctrl of presetBtns.values()) ctrl.setPressed(false);
        nameRow.setError("");
        promptRow.setError("");
        cwdRow.setError("");
        turnsRow.setError("");
        compactRow.setError("");
        errBanner?.clear();
        if (!nameUserEdited && !fName.value.trim()) {
          fName.value = localSuggestName();
          avatarPreview.update({ name: fName.value });
          suggestName();
        }
      },
    });

    async function handleSubmit(e) {
      e.preventDefault();
      if (spawning || ctx.isOffline()) return;

      const name = fName.value.trim();
      const badName = !name || !/^[a-z0-9][a-z0-9_-]{0,31}$/.test(name);
      nameRow.setError(badName ? "Use 1–32 lowercase letters, digits, - or _." : "");

      const prompt = fPrompt.value.trim();
      promptRow.setError(prompt ? "" : "Initial task prompt is required.");

      const cwd = fCwd.value.trim();
      const badCwd = cwd !== "" && (cwd.startsWith("/") || cwd.split("/").includes(".."));
      cwdRow.setError(badCwd ? "Must be a relative path inside the workspace root." : "");

      const maxTurns = Number(fMaxTurns.value.trim());
      const badTurns = !Number.isInteger(maxTurns) || maxTurns < 1 || maxTurns > 256;
      turnsRow.setError(badTurns ? "Enter a whole number from 1 to 256." : "");

      const compactAt = Number(fCompactAt.value.trim());
      const badCompact = !Number.isInteger(compactAt) || (compactAt !== 0 && (compactAt < 50 || compactAt > 98));
      compactRow.setError(badCompact ? "Enter 0 (off) or 50–98." : "");

      if (badName || !prompt || badCwd || badTurns || badCompact) return;

      const access = accessSeg.getValue() === "full_access" ? "full_access" : "read_only";
      const worktree = access === "full_access" && Boolean(q("boardCreateWorktree")?.checked);
      const model = fModel.value.trim();
      const thinking = fThinking.value.trim();
      const payload = {
        name,
        prompt,
        access,
        max_turns: maxTurns,
        compact_threshold_pct: compactAt,
      };
      if (model) payload.model = model;
      if (cwd) payload.cwd = cwd;
      if (worktree) payload.worktree = true;
      if (thinking) payload.thinking = thinking;
      if (activePreset) payload.preset = activePreset;

      const submitBtn = q("boardCreateSubmit");
      spawning = true;
      errBanner?.clear();
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.setAttribute("aria-busy", "true");
      }

      try {
        const resp = await ctx.api("/api/board/workers/spawn", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const raw = await resp.text();
        if (ctx.handleAuthOrOffline(resp.status, raw)) return;
        if (resp.status === 404) {
          errBanner?.show("This server build does not support creating workers from the UI yet (/api/board/workers/spawn returned 404).", { tone: "warn" });
          return;
        }
        if (!resp.ok) {
          errBanner?.show(ctx.formatErrorBody(raw, `Create Worker failed (${resp.status})`), { tone: "err" });
          return;
        }
        let spawnedName = name;
        try {
          const res = JSON.parse(raw);
          if (typeof res?.name === "string" && res.name) spawnedName = res.name;
        } catch {}
        fPrompt.value = "";
        fName.value = "";
        nameUserEdited = false;
        paneCtrl?.close({ focusTrigger: true });
        ctx.toast(`Created @${spawnedName}`, "ok");
        ctx.refreshWorkers?.();
      } catch (err) {
        errBanner?.show(`Failed to create worker: ${err?.message || err}`, { tone: "err" });
      } finally {
        spawning = false;
        if (submitBtn) {
          submitBtn.disabled = ctx.isOffline();
          submitBtn.removeAttribute("aria-busy");
        }
      }
    }

    q("boardCreateForm")?.addEventListener("submit", handleSubmit);
    syncModels();

    return {
      pane: paneCtrl,
      accessSeg,
      avatarPreview,
      open: (reason = "api") => paneCtrl?.open({ reason }),
      close: (opts) => paneCtrl?.close(opts),
      isOpen: () => Boolean(paneCtrl?.isOpen()),
      setOffline() {
        syncCreateTriggerState();
      },
      onModelsChanged() {
        syncModels();
      },
      suggestName,
      presets: ROLE_PRESETS,
    };
  }

  mods.createSpawnPane = createSpawnPane;
})();
