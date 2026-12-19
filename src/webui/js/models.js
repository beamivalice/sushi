(() => {
  "use strict";

  const GiB = 1024 ** 3;
  const CONTEXT_FLOOR = { ctx_size: 256 };
  const LOOP_KEYS = ["loop", "loop_depth", "loop_cd_omega", "loop_cd_ref", "loop_exit_cos"];
  const LOOP_KEY_SET = new Set(LOOP_KEYS);

  const DOMAINS = [
    {
      id: "context",
      legacyGroup: "context",
      title: "Context & KV cache",
      quick: ["ctx_size", "kv_quant", "max_kv_tokens", "max_concurrent"],
      tuning: ["yarn_factor", "prefill_chunk_max", "prefill_chunk_min"],
    },
    {
      id: "generation",
      legacyGroup: null,
      title: "Generation & Thinking",
      quick: ["mtp", "max_tokens", "temperature", "top_p", "top_k"],
      tuning: ["preserve_thinking"],
    },
    {
      id: "memory",
      legacyGroup: null,
      title: "Memory & SSD Streaming",
      quick: ["memory_budget_gb", "expert_cache_bias"],
      tuning: ["engram_cache_rows", "engram_resident_scales", "ssd_prefetch", "ssd_budget_gb"],
    },
    {
      id: "prompt-cache",
      legacyGroup: null,
      title: "Prompt cache",
      quick: ["prefix_cache_disk_gb", "prefix_cache_mem_gb"],
      tuning: [],
    },
    {
      id: "loop",
      legacyGroup: "loop",
      title: "Looped reasoning",
      quick: ["loop", "loop_depth"],
      tuning: ["loop_cd_omega", "loop_cd_ref", "loop_exit_cos"],
    },
    {
      id: "runtime",
      legacyGroup: null,
      title: "Capabilities & Engine",
      quick: ["vision", "ds41_cooler", "qwen_cooler"],
      tuning: [],
    },
  ];

  const ALL_DOMAIN_KEYS = DOMAINS.flatMap((d) => [...d.quick, ...d.tuning]);
  const DOMAIN_OF_KEY = Object.create(null);
  const KEY_IS_TUNING = Object.create(null);
  for (const d of DOMAINS) {
    for (const k of d.quick) {
      DOMAIN_OF_KEY[k] = d.id;
      KEY_IS_TUNING[k] = false;
    }
    for (const k of d.tuning) {
      DOMAIN_OF_KEY[k] = d.id;
      KEY_IS_TUNING[k] = true;
    }
  }

  function formatBytesCompact(n) {
    const num = Number(n) || 0;
    const g = num / GiB;
    if (g >= 1023.5 / 1024) return `${g.toFixed(g >= 99.95 ? 0 : g >= 9.995 ? 1 : 2)} GiB`;
    const m = num / (1024 ** 2);
    if (m >= 1023.5 / 1024) return `${m.toFixed(m >= 99.95 ? 0 : m >= 9.995 ? 1 : 2)} MiB`;
    return `${Math.round(num / 1024)} KiB`;
  }

  function formatTokensCompact(n) {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return "";
    if (v >= 999950) {
      const m = Math.round((v / 1e6) * 10) / 10;
      return `${m % 1 === 0 ? m.toFixed(0) : m.toFixed(1)}M`;
    }
    if (v >= 10000) {
      const k = Math.round((v / 1e3) * 10) / 10;
      return `${k % 1 === 0 ? k.toFixed(0) : k.toFixed(1)}k`;
    }
    return Math.round(v).toLocaleString("en-US");
  }

  // Matches `src/cli_flags.zig` launch-lock flag spellings ("off", "on", "--no-*", "--loop", "--loop off",
  // "--loop <dir>", "--loop-depth N", "--ds41-mlx-engine", "--qwen-mlx-engine").
  function isOffFlag(flag) {
    const s = String(flag ?? "").trim().toLowerCase();
    return s === "off"
      || s === "false"
      || s === "0"
      || s === "--loop off"
      || s === "--loop-depth 1"
      || s === "--ds41-mlx-engine"
      || s === "--qwen-mlx-engine"
      || /^--no-/.test(s);
  }

  function isCrossLockedSsdFlag(flag) {
    return /^--memory-budget-gb(?:\s|$)/.test(String(flag ?? "").trim());
  }

  function isCrossLockedMemoryFlag(flag) {
    return /^--ssd-budget-gb(?:\s|$)/.test(String(flag ?? "").trim());
  }

  // Resolve a boolean setting's effective On/Off state, properly decoding `cli_flags.zig` lock strings.
  function effectiveBool(m, key, draftTexts, defaultVal = false) {
    const s = m?.settings?.[key];
    if (s?.locked) return s.flag != null ? !isOffFlag(s.flag) : Boolean(defaultVal);
    if (draftTexts && key in draftTexts) {
      const t = String(draftTexts[key]).trim().toLowerCase();
      if (t === "true" || t === "on") return true;
      if (t === "false" || t === "off") return false;
      return Boolean(defaultVal);
    }
    if (s?.file != null) return Boolean(s.file);
    return Boolean(defaultVal);
  }

  // Format a disk/RAM cache value for domain summaries without duplicating units when `cli_flags.zig`
  // pins a formatted size string like `"20 GB"` or `"off"`.
  function formatCacheCapSummary(raw, unit = "GiB") {
    const s = String(raw ?? "").trim();
    if (!s) return "";
    if (/^off$/i.test(s) || s === "0") return "Off";
    if (/\b(?:[kmgt]i?b|b)\b/i.test(s)) return s;
    return `${s} ${unit}`;
  }

  // Filter `model_keys` for one model: applies architecture gating, loop availability,
  // deprecated `ssd_budget_gb` suppression (visible ONLY when already saved, invalid, or
  // directly locked by `--ssd-budget-gb` — never on modern `--memory-budget-gb` cross-locks),
  // and per-model min/max limit clamping.
  function filterVisibleSpecs(modelKeys, m, { loopControlsVisible = false, loopMeta = null, advMode = false } = {}) {
    const keySet = new Set(m?.keys ?? []);
    const settings = m?.settings ?? {};
    const limits = m?.limits;
    const out = [];
    for (const spec of modelKeys ?? []) {
      const name = spec.name;
      const s = settings[name];
      let visible;
      if (name === "ssd_budget_gb") {
        // Deprecated in Sushi 2.0: surface only when already saved, invalid, or directly pinned via --ssd-budget-gb.
        visible = Boolean(s?.file != null || s?.invalid != null || (s?.flag != null && !isCrossLockedSsdFlag(s.flag)));
      } else if (name === "loop_exit_cos") {
        visible = Boolean(
          loopControlsVisible && (loopMeta?.exit_supported || keySet.has("loop_exit_cos") || s?.file != null || s?.flag != null)
        );
      } else if (LOOP_KEY_SET.has(name)) {
        visible = Boolean(loopControlsVisible);
      } else {
        visible = Boolean(
          s?.file != null || s?.flag != null || s?.invalid != null || keySet.has(name) || (advMode && limits?.[name]?.disabled)
        );
      }
      if (!visible) continue;
      const max = limits?.[name]?.max;
      const min = Math.max(spec.min ?? 0, CONTEXT_FLOOR[name] ?? 0);
      if ((max != null && max < spec.max) || (spec.min != null && min > spec.min)) {
        out.push({ ...spec, min, max: Math.min(max ?? Infinity, spec.max) });
      } else {
        out.push(spec);
      }
    }
    return out;
  }

  function effectiveRaw(m, key, draftTexts) {
    const s = m?.settings?.[key];
    if (s?.locked && s.flag != null) return String(s.flag);
    if (draftTexts && key in draftTexts) return String(draftTexts[key]);
    if (s?.file != null) return String(s.file);
    return "";
  }

  function isKeyCustomized(m, key) {
    const s = m?.settings?.[key];
    return Boolean(s && !s.locked && s.file != null);
  }

  // Per `src/settings_api.zig:applyModelCacheBudget`, a loaded model can live-resize its running SSD tier
  // only when `prefix_cache_disk_gb` is not flag-locked and the model did not load with disk cache off (`0`).
  function canLiveResizeDiskCache(m) {
    if (m?.state !== "ready") return false;
    if (m.settings?.prefix_cache_disk_gb?.locked) return false;
    if (m.loaded_with && m.loaded_with.prefix_cache_disk_gb === 0) return false;
    return true;
  }

  // Whether a key applies live on save (`now`) vs on next model load (`next-load`).
  function keyApplyMode(m, key, effectiveText) {
    if (m?.state !== "ready") return "next-load";
    if (m.settings?.[key]?.locked) return "next-load";
    if (key === "preserve_thinking" || key === "max_tokens" || key === "max_kv_tokens" || key === "temperature" || key === "top_p" || key === "top_k") return "now";
    if (key === "prefix_cache_mem_gb") return "now";
    if (key === "prefix_cache_disk_gb" && canLiveResizeDiskCache(m)) {
      const t = String(effectiveText ?? "").trim();
      if (/^\d+$/.test(t) && Number(t) > 0) return "now";
    }
    if (key === "expert_cache_bias") {
      const loaded = m.loaded_with?.expert_cache_bias;
      const loadedActive = loaded != null && loaded !== "off" && Number(loaded) !== 0;
      const t = String(effectiveText ?? "").trim();
      const nextActive = t !== "" && t !== "off" && Number(t) !== 0;
      const loadedDisk = m.loaded_with?.prefix_cache_disk_gb;
      const loadedMem = m.loaded_with?.prefix_cache_mem_gb;
      const noPrefixCache = loadedDisk === 0 && loadedMem === 0;
      const normBias = (v) => (v == null || v === "" ? "" : String(v).trim() === "auto" ? "medium" : String(v).trim());
      const sameValue = normBias(loaded) === normBias(t);
      if (loadedActive && nextActive && (noPrefixCache || sameValue)) return "now";
    }
    if (key === "ssd_prefetch") {
      const t = String(effectiveText ?? "").trim();
      const loaded = Number(m.loaded_with?.ssd_prefetch ?? m.defaults?.ssd_prefetch ?? 0);
      if (t === "0" || (loaded > 0 && /^\d+$/.test(t) && Number(t) > 0)) return "now";
    }
    return "next-load";
  }

  // Smart Savebar impact classification: distinguishes invalid, live hot-swap, reload needed, and next load.
  function computeSaveImpact(m, dirtyKeys, invalidKeys, texts = {}) {
    const dirty = Array.isArray(dirtyKeys) ? dirtyKeys : [];
    const invalid = Array.isArray(invalidKeys) ? invalidKeys : [];
    if (invalid.length > 0) {
      return {
        mode: "invalid",
        label: `${invalid.length} invalid`,
        tone: "err",
        reloadNeeded: false,
        canSaveAndReload: false,
      };
    }
    if (!dirty.length) {
      return { mode: "clean", label: "", tone: "neutral", reloadNeeded: false, canSaveAndReload: false };
    }
    const loaded = m?.state === "ready";
    if (!loaded) {
      return {
        mode: "next-load",
        label: "Applies on next load",
        tone: "info",
        reloadNeeded: false,
        canSaveAndReload: false,
      };
    }
    const allLive = dirty.every((k) => keyApplyMode(m, k, texts[k]) === "now");
    if (allLive) {
      return {
        mode: "live",
        label: "Applies immediately",
        tone: "ok",
        reloadNeeded: false,
        canSaveAndReload: false,
      };
    }
    return {
      mode: "reload",
      label: "Reload needed after save",
      tone: "warn",
      reloadNeeded: true,
      canSaveAndReload: true,
    };
  }

  // Live SSD KV-offload spill estimate for one model given current draft/saved settings and server kv_offload state.
  // Returns null when server kv_offload is off or the model has no offloadable KV geometry.
  function estimateKvOffloadSsd(m, draftTexts = {}, serverSettings = null) {
    const kvo = m?.kv_offload;
    if (!kvo || !kvo.supported || !kvo.bytes_per_token) return null;
    const srv = serverSettings?.kv_offload;
    const mode = srv?.locked ? String(srv.flag ?? "") : String(srv?.file ?? srv?.default ?? "off");
    if (mode !== "on") return null;
    const eff = (k) => effectiveRaw(m, k, draftTexts);
    const explicitCtx = Number(eff("ctx_size"));
    const ctxVal = explicitCtx || Number(m.context_length) || Number(m.rope?.window) || Number(m.limits?.ctx_size?.max) || 0;
    if (ctxVal <= 0) return null;
    const kvRaw = eff("kv_quant") || (m.defaults?.kv_quant != null ? String(m.defaults.kv_quant) : "8");
    const kvKey = (kvRaw === "off" || kvRaw === "0" || kvRaw === "16") ? "16" : (kvo.bytes_per_token[kvRaw] != null ? kvRaw : "8");
    const baseBpt = Number(kvo.bytes_per_token[kvKey]) || 0;
    if (baseBpt <= 0) return null;
    const mtpBpt = Number(kvo.mtp_bytes_per_token) || 0;
    const mtpOn = mtpBpt > 0 && effectiveBool(m, "mtp", draftTexts, m.defaults?.mtp !== false);
    const bpt = baseBpt + (mtpOn ? mtpBpt : 0);
    const conc = Math.max(1, Number(serverSettings?.max_concurrent?.locked ? serverSettings.max_concurrent.flag : eff("max_concurrent")) || Number(m.defaults?.max_concurrent) || Number(serverSettings?.max_concurrent?.file ?? serverSettings?.max_concurrent?.default ?? 1) || 1);
    const slabBytes = Number(kvo.slab_bytes) || 0;
    const availBytes = srv?.avail_bytes != null ? Number(srv.avail_bytes) : null;
    const maxBudget = availBytes != null ? Math.max(availBytes, slabBytes) : null;
    const maxCtx = maxBudget != null
      ? Math.max(0, Math.floor((Math.floor(maxBudget / conc) - 4096) / bpt))
      : null;
    const autoCapped = !explicitCtx && maxCtx >= CONTEXT_FLOOR.ctx_size && ctxVal > maxCtx;
    const contextTokens = autoCapped ? maxCtx : ctxVal;
    const perReqBytes = 4096 + contextTokens * bpt;
    const totalBytes = conc * perReqBytes;
    const liveSpillBytes = totalBytes <= slabBytes ? 0 : totalBytes;
    const fits = availBytes == null || liveSpillBytes <= availBytes;
    return {
      active: true,
      contextTokens,
      autoCapped,
      maxConcurrent: conc,
      bytesPerToken: bpt,
      perReqBytes,
      totalBytes,
      slabBytes,
      liveSpillBytes,
      availBytes,
      fits,
      maxCtx,
    };
  }

  function domainSummary(domainId, m, ctx) {
    const draft = ctx.draftTexts || {};
    const eff = (k) => effectiveRaw(m, k, draft);
    if (domainId === "context") {
      const ssd = estimateKvOffloadSsd(m, draft, ctx.serverSettings);
      const ctxVal = ssd?.contextTokens || Number(eff("ctx_size")) || Number(m.context_length) || 0;
      const kvRaw = eff("kv_quant") || (m.defaults?.kv_quant != null ? String(m.defaults.kv_quant) : "8");
      const kvLabel = kvRaw === "off" || kvRaw === "16" ? "16-bit KV" : `${kvRaw}-bit KV`;
      const concVal = ssd?.maxConcurrent || eff("max_concurrent")
        || (m.defaults?.max_concurrent != null ? String(m.defaults.max_concurrent) : "")
        || String(ctx.serverSettings?.max_concurrent?.file ?? ctx.serverSettings?.max_concurrent?.default ?? 1);
      const yarnVal = eff("yarn_factor");
      const parts = [
        ctxVal > 0 ? `${formatTokensCompact(ctxVal)} ctx` : "Auto ctx",
        kvLabel,
        `${concVal} concurrent`,
      ];
      if (yarnVal === "2" || yarnVal === "4") parts.push(`YaRN ×${yarnVal}`);
      if (ssd) {
        if (ssd.autoCapped) parts.push("Auto-capped for SSD space");
        if (ssd.liveSpillBytes === 0) {
          parts.push("SSD KV: 0 B spill (fits RAM pool)");
        } else if (!ssd.fits && ssd.availBytes != null) {
          parts.push(`SSD KV: needs ${formatBytesCompact(ssd.liveSpillBytes)} (> ${formatBytesCompact(ssd.availBytes)} free)`);
        } else {
          parts.push(`SSD KV: up to ${formatBytesCompact(ssd.liveSpillBytes)}`);
        }
      }
      return parts.join(" · ");
    }
    if (domainId === "generation") {
      const parts = [];
      if (ctx.effortInfo) {
        const defWord = m.default_reasoning_effort ?? m.reasoning_efforts?.[0];
        if (defWord) parts.push(`Effort: ${defWord}`);
      }
      const hasMtp = ctx.specMap.has("mtp");
      if (hasMtp) {
        const mtpOn = effectiveBool(m, "mtp", draft, m.defaults?.mtp !== false);
        parts.push(`Speculative: ${mtpOn ? "On" : "Off"}`);
      }
      const maxTok = Number(eff("max_tokens")) || Number(m.defaults?.max_tokens) || 0;
      if (maxTok > 0) parts.push(`Max: ${formatTokensCompact(maxTok)}`);
      return parts.length ? parts.join(" · ") : "Generation defaults";
    }
    if (domainId === "memory") {
      const memRaw = eff("memory_budget_gb");
      const memCross = m.settings?.memory_budget_gb?.locked && isCrossLockedMemoryFlag(memRaw);
      const bud = memCross ? "" : memRaw;
      const ssdRaw = eff("ssd_budget_gb");
      const legacy = (m.settings?.ssd_budget_gb?.locked && isCrossLockedSsdFlag(ssdRaw)) ? "" : ssdRaw;
      const bias = eff("expert_cache_bias") || "off";
      const parts = [];
      if (bud) parts.push(`Streaming · ${formatCacheCapSummary(bud, "GiB")} RAM budget`);
      else if (legacy) parts.push(`Legacy SSD budget: ${formatCacheCapSummary(legacy, "GiB")}`);
      else if (m.streaming_required) parts.push("Streaming required · auto budget");
      else parts.push("Resident in RAM · optional SSD streaming");
      if (ctx.specMap.has("expert_cache_bias")) parts.push(`Bias: ${bias}`);
      return parts.join(" · ");
    }
    if (domainId === "prompt-cache") {
      const diskFmt = formatCacheCapSummary(eff("prefix_cache_disk_gb"), "GiB");
      const ramFmt = formatCacheCapSummary(eff("prefix_cache_mem_gb"), "GiB");
      const srvDisk = ctx.serverSettings?.prefix_cache_disk_gb;
      const srvDiskGb = srvDisk?.ask_bytes ? +(srvDisk.ask_bytes / GiB).toFixed(1) : null;
      const ssdPart = m.state === "ready" && ctx.cacheNs
        ? `${formatBytesCompact(ctx.cacheNs.bytes)} used (${ctx.cacheNs.entries} ${ctx.cacheNs.entries === 1 ? "entry" : "entries"})`
        : diskFmt
          ? `SSD: ${diskFmt}`
          : srvDiskGb
            ? `SSD: Default (${srvDiskGb} GiB)`
            : "SSD: Default";
      const ramPart = ramFmt ? `RAM: ${ramFmt}` : "RAM: Default";
      return `${ssdPart} · ${ramPart}`;
    }
    if (domainId === "loop") {
      const l = ctx.loopMeta;
      if (!l) return "Looped reasoning";
      if (!l.baked_available && !l.active) {
        return l.download_bytes > 0
          ? `Adapter not installed (${formatBytesCompact(l.download_bytes)} download)`
          : "No /loop adapter detected";
      }
      const loopOn = effectiveBool(m, "loop", draft, Boolean(l.active));
      const depth = eff("loop_depth") || l.default_depth || l.trained_passes || l.depth || 3;
      const omega = eff("loop_cd_omega") || l.default_cd_omega || 0;
      if (l.update_available) {
        return `${loopOn ? `Active · T=${depth}` : "Adapter ready"} · Update ${l.latest_version || "available"}`;
      }
      return loopOn ? `Active · T=${depth} · ω=${omega}` : `Adapter ready${l.installed_version ? ` (${l.installed_version})` : ""} · Off`;
    }
    if (domainId === "runtime") {
      const parts = [];
      if (ctx.specMap.has("vision")) {
        const on = effectiveBool(m, "vision", draft, m.defaults?.vision !== false);
        parts.push(`Vision: ${on ? "On" : "Off"}`);
      }
      const coolerKey = ctx.specMap.has("ds41_cooler") ? "ds41_cooler" : ctx.specMap.has("qwen_cooler") ? "qwen_cooler" : null;
      if (coolerKey) {
        const on = effectiveBool(m, coolerKey, draft, true);
        parts.push(`Engine: ${on ? "Sushi Cooler" : "MLX fallback"}`);
      }
      return parts.join(" · ") || "Capabilities";
    }
    return "";
  }

  // Partition a model's visible specs into the 3–6 applicable domain descriptors.
  function partitionDomains(m, specs, ctx = {}) {
    const specMap = new Map((specs ?? []).map((s) => [s.name, s]));
    const dirtySet = new Set(ctx.dirtyKeys ?? []);
    const invalidSet = new Set(ctx.invalidKeys ?? []);
    const refusedSet = new Set(ctx.refusedKeys ?? []);
    const loopVis = Boolean(ctx.loopVisible);
    const loopMeta = ctx.loopMeta || null;
    const streams = Boolean(ctx.streamsExperts);
    const summaryCtx = { ...ctx, specMap };
    const out = [];

    for (const def of DOMAINS) {
      const quickSpecs = [];
      for (const k of def.quick) { const sp = specMap.get(k); if (sp) quickSpecs.push(sp); }
      const tuningSpecs = [];
      for (const k of def.tuning) { const sp = specMap.get(k); if (sp) tuningSpecs.push(sp); }
      const allSpecs = quickSpecs.length && tuningSpecs.length
        ? [...quickSpecs, ...tuningSpecs]
        : quickSpecs.length ? quickSpecs.slice() : tuningSpecs.slice();

      // Visibility gate per domain
      if (def.id === "context" && !allSpecs.length) continue;
      if (def.id === "generation" && !allSpecs.length && !ctx.effortInfo) continue;
      if (def.id === "memory" && !allSpecs.length) continue;
      if (def.id === "prompt-cache" && !allSpecs.length && m.state !== "ready") continue;
      if (def.id === "loop" && !loopVis) continue;
      if (def.id === "runtime" && !allSpecs.length) continue;

      let customizedCount = 0;
      let dirtyCount = 0;
      let lockedCount = 0;
      let invalidCount = 0;
      let refusedCount = 0;
      let filterMatchCount = 0;
      const settings = m.settings;
      for (const s of allSpecs) {
        const name = s.name;
        const cust = isKeyCustomized(m, name);
        const dirty = dirtySet.has(name);
        const locked = Boolean(settings?.[name]?.locked);
        const invalid = invalidSet.has(name);
        const refused = refusedSet.has(name);
        if (cust) customizedCount += 1;
        if (dirty) dirtyCount += 1;
        if (locked) lockedCount += 1;
        if (invalid) invalidCount += 1;
        if (refused) refusedCount += 1;
        if (cust || locked || dirty || invalid || refused) filterMatchCount += 1;
      }

      let defaultOpen = false;
      if (def.id === "context" || def.id === "generation") {
        defaultOpen = true;
      } else if (def.id === "memory") {
        defaultOpen = Boolean(streams || customizedCount > 0 || dirtyCount > 0 || invalidCount > 0 || refusedCount > 0 || lockedCount > 0);
      } else if (def.id === "prompt-cache") {
        defaultOpen = Boolean(m.state === "ready" || customizedCount > 0 || dirtyCount > 0 || invalidCount > 0 || refusedCount > 0 || lockedCount > 0);
      } else if (def.id === "loop") {
        const activeDl = loopMeta && (loopMeta.download_state === "downloading" || loopMeta.download_state === "verifying");
        const loopOn = effectiveBool(m, "loop", ctx.draftTexts, Boolean(loopMeta?.active));
        defaultOpen = Boolean(
          loopOn || loopMeta?.update_available || activeDl || !loopMeta?.baked_available || customizedCount > 0 || dirtyCount > 0 || invalidCount > 0 || refusedCount > 0 || lockedCount > 0
        );
      } else if (def.id === "runtime") {
        const hasCooler = specMap.has("ds41_cooler") || specMap.has("qwen_cooler");
        defaultOpen = Boolean(hasCooler || customizedCount > 0 || dirtyCount > 0 || invalidCount > 0 || refusedCount > 0 || lockedCount > 0);
      }

      const liveTag = def.id === "prompt-cache" && canLiveResizeDiskCache(m) ? "SSD live resize" : null;
      const memRaw = effectiveRaw(m, "memory_budget_gb", ctx.draftTexts);
      const memBudgetActive = Boolean(memRaw && !(m.settings?.memory_budget_gb?.locked && isCrossLockedMemoryFlag(memRaw)));
      const ssdRaw = effectiveRaw(m, "ssd_budget_gb", ctx.draftTexts);
      const ssdBudgetActive = Boolean(ssdRaw && !(m.settings?.ssd_budget_gb?.locked && isCrossLockedSsdFlag(ssdRaw)));
      const streamingTag = def.id === "memory"
        ? (memBudgetActive || ssdBudgetActive
          ? "Streaming via budget"
          : m.streaming_required
            ? "Streaming required"
            : "Resident")
        : null;

      out.push({
        id: def.id,
        legacyGroup: def.legacyGroup,
        title: def.title,
        quickSpecs,
        tuningSpecs,
        allSpecs,
        customizedCount,
        dirtyCount,
        lockedCount,
        invalidCount,
        refusedCount,
        filterMatchCount,
        defaultOpen,
        summary: domainSummary(def.id, m, summaryCtx),
        liveTag,
        streamingTag,
        hasThinkBar: def.id === "generation",
        hasCacheBox: def.id === "prompt-cache",
        hasLoopPanel: def.id === "loop",
      });
    }
    return out;
  }

  // Hero memory & context meter values.
  function computeHeroMeters(m, gpuLimit, draftTexts = {}) {
    const ready = m?.state === "ready";
    const memVal = ready && m.bytes_resident > 0 ? m.bytes_resident : (Number(m?.bytes_on_disk) || 0);
    const gpuCeiling = gpuLimit?.in_use_mb > 0
      ? gpuLimit.in_use_mb * 1024 * 1024
      : (gpuLimit?.total_ram_bytes > 0 ? gpuLimit.total_ram_bytes : 0);
    const memMax = gpuCeiling > 0 ? gpuCeiling : Math.max(memVal, 1);
    const memPct = memMax > 0 ? Math.min(100, Math.round((memVal / memMax) * 100)) : 0;
    const memCaptionLeft = ready && m.bytes_resident > 0
      ? (gpuCeiling > 0 ? `Resident: ${formatBytesCompact(memVal)} / ${formatBytesCompact(gpuCeiling)} GPU limit` : `Resident: ${formatBytesCompact(memVal)}`)
      : memVal > 0
        ? (gpuCeiling > 0 ? `Weights: ${formatBytesCompact(memVal)} / ${formatBytesCompact(gpuCeiling)} GPU limit` : `Weights: ${formatBytesCompact(memVal)}`)
        : "Memory: unknown";
    const memCaptionRight = gpuCeiling > 0 && memVal > 0 ? `${memPct}%` : "";

    const yarnRaw = Number(effectiveRaw(m, "yarn_factor", draftTexts));
    const rope = m?.rope;
    let maxWin = Number(m?.limits?.ctx_size?.max) || Number(m?.context_length) || 0;
    let ropeTag = "Native RoPE";
    if (rope) {
      if (yarnRaw === 1) {
        maxWin = Number(rope.native) || maxWin;
        ropeTag = "Native RoPE";
      } else if (yarnRaw > 1) {
        maxWin = (Number(rope.native) || 0) * yarnRaw || maxWin;
        ropeTag = `YaRN ×${yarnRaw}`;
      } else {
        maxWin = Number(rope.window) || maxWin;
        ropeTag = rope.method === "yarn" && rope.factor > 1 ? `YaRN ×${rope.factor}` : "Native RoPE";
      }
    }
    const ctxVal = Number(effectiveRaw(m, "ctx_size", draftTexts)) || Number(m?.context_length) || 0;
    const ctxMax = Math.max(maxWin, ctxVal, 1);
    const ctxCaptionLeft = ctxVal > 0
      ? (maxWin > 0 && maxWin !== ctxVal
        ? `Context: ${formatTokensCompact(ctxVal)} / ${formatTokensCompact(maxWin)} window`
        : `Context: ${formatTokensCompact(ctxVal)} window`)
      : "Context: auto";

    return {
      memory: {
        visible: memVal > 0,
        value: memVal,
        max: memMax,
        pct: memPct,
        thresholds: { warn: 75, err: 90 },
        captionLeft: memCaptionLeft,
        captionRight: memCaptionRight,
      },
      context: {
        visible: ctxVal > 0 || maxWin > 0,
        value: Math.min(ctxVal || maxWin, ctxMax),
        max: ctxMax,
        tone: "info",
        captionLeft: ctxCaptionLeft,
        captionRight: rope ? ropeTag : (ctxVal > 0 ? "Max context" : ""),
      },
    };
  }

  // Semantic Banner tone for pre-load residency preview (`adminLoadPreviewNote`).
  function previewTone(preview, note) {
    if (preview && typeof preview === "object") {
      if (preview.fits === false) return "err";
      const unloads = (preview.unload ?? []).filter((x) => x && x.id);
      const flushes = (preview.cede ?? []).some((x) => x && (x.flushes_parked || Number(x.parked_bytes) > 0));
      if (unloads.length > 0 || flushes) return "warn";
      return "info";
    }
    if (note && /May unload|Will unload|Cannot load/.test(note)) return "warn";
    return "info";
  }

  // Filter installed models by search text + state pill (`all` | `ready` | `updates`).
  function filterInstalledModels(rows, { query = "", filter = "all", isLoaded = (m) => m.state === "ready", hasUpdate = (m) => Boolean(m.meta?.pack_update || m.loop?.update_available) } = {}) {
    const q = String(query || "").trim().toLowerCase();
    return (rows ?? []).filter((m) => {
      if (q && !String(m.id || "").toLowerCase().includes(q)) return false;
      if (filter === "ready") return isLoaded(m);
      if (filter === "updates") return hasUpdate(m);
      return true;
    });
  }

  // Catalog fit tag & filtering (`all` | `fits` | `installed` | `updates`).
  function packFitTag(p) {
    if (p?.recommended) return "recommended";
    if (p?.fits === false) return "oversized";
    return "fits";
  }

  function filterCatalogPacks(packs, filter = "all") {
    const list = Array.isArray(packs) ? packs : [];
    if (filter === "fits") return list.filter((p) => p.fits !== false);
    if (filter === "installed") return list.filter((p) => Boolean(p.installed));
    if (filter === "updates") return list.filter((p) => Boolean(p.update));
    return list;
  }

  const SushiModels = {
    DOMAINS,
    ALL_DOMAIN_KEYS,
    DOMAIN_OF_KEY,
    KEY_IS_TUNING,
    CONTEXT_FLOOR,
    LOOP_KEYS,
    isOffFlag,
    isCrossLockedSsdFlag,
    isCrossLockedMemoryFlag,
    effectiveBool,
    formatCacheCapSummary,
    canLiveResizeDiskCache,
    filterVisibleSpecs,
    effectiveRaw,
    isKeyCustomized,
    keyApplyMode,
    computeSaveImpact,
    partitionDomains,
    estimateKvOffloadSsd,
    computeHeroMeters,
    previewTone,
    filterInstalledModels,
    packFitTag,
    filterCatalogPacks,
  };

  if (typeof window !== "undefined") window.SushiModels = SushiModels;
  if (typeof globalThis !== "undefined") globalThis.SushiModels = SushiModels;
  if (typeof module !== "undefined" && module.exports) module.exports = SushiModels;
})();
