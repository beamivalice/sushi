/* Thinking effort tables (GET/POST /v1/settings `effort`): one per family, edited on the Settings page. */
const EFFORT_WORDS = ["off", "low", "medium", "high", "xhigh", "max"];
const EFFORT_FAMILY_LABEL = { qwen4_exp: "Qwen3.8FN", qwen4_moe: "Qwen4", deepseek_v41: "DeepSeek", mistral5: "Mistral 5", hy_v4_flash: "Hy4.1 Flash" };
// A word the family has no level for (Qwen3.8FN high/max, Qwen4 medium/max) that still uses a near one: accepted, served
// as that word with a notice. Picking a value or a cap serves the word as itself; unticking refuses it.
function effortIsFold(row, d) {
  return !!row.builtin.fold_to && d.offered && !d.own && d.sends === "" && d.cap === "";
}
// The text the family's chat template renders for a value it receives.
function effortTemplateText(family, sends) {
  if (family === "deepseek_v41") return `Reasoning Effort: ${sends} (range 1-100, the higher the value, the more thorough the reasoning)`;
  if (family === "qwen4_moe") return `Reasoning effort is set to ${sends}.`;
  if (family === "mistral5") return `[MODEL_SETTINGS]{"reasoning_effort":"${sends}"}[/MODEL_SETTINGS]`;
  if (family === "hy_v4_flash") return `<｜reasoning_mode:opensource｜>reasoning_effort:${sends}`;
  if (sends === "low") return "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
  if (sends === "xhigh") return "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
  return `reasoning_effort = ${sends} (the template adds no instruction line)`;
}
const effortUses = (family, word, target) => `${EFFORT_FAMILY_LABEL[family]} has no ${word} level, so ${word} uses ${target}`;
// Whether a row's draft differs from the family's defaults.
function effortRowChanged(row, d) {
  if (row.builtin.fold_to) {
    if (!d.offered || !effortIsFold(row, d)) return true;
  } else if (d.offered !== row.builtin.offered) {
    return true;
  }
  return row.word !== "off" && (d.sends !== "" || d.cap !== "");
}
// A row's draft: { offered: bool, own: bool, sends: text ("" = default), cap: text ("" = default, "none" = no cap) }.
function effortDraftOf(row) {
  const f = row.file || {};
  return { offered: row.value.offered || !!row.value.fold_to, own: f.offered === true, sends: "sends" in f && f.sends != null ? String(f.sends) : "", cap: "cap" in f ? (f.cap == null ? "none" : String(f.cap)) : "" };
}
function effortRowValue(row, d) {
  const sends = d.sends === "" ? row.builtin.sends : row.value.sends_kind === "scale" || /^\d+$/.test(d.sends) ? Number(d.sends) : d.sends;
  const cap = d.cap === "" ? row.builtin.cap : d.cap === "none" ? null : Number(d.cap);
  return { offered: d.offered, sends, cap };
}
// What is wrong with a row's draft, or null. `fam` is the family's GET entry.
function effortRowProblem(fam, word, d, defaultWord, rowObj = null) {
  const row = rowObj || fam.rows.find((r) => r.word === word);
  if (word !== "off" && d.sends !== "") {
    if (fam.sends.kind === "scale") {
      const n = Number(d.sends);
      if (!/^\d+$/.test(d.sends.trim()) || n < fam.sends.min || n > fam.sends.max) return `Sends: enter a whole number from ${fam.sends.min} to ${fam.sends.max}.`;
    } else if (!fam.sends.choices.includes(d.sends)) return `Sends: ${EFFORT_FAMILY_LABEL[fam.family]} takes ${fam.sends.choices.join(", ")}.`;
  } else if (word !== "off" && d.offered && row && row.builtin.sends == null && !row.builtin.fold_to) {
    return fam.sends.kind === "scale"
      ? `Sends: enter a whole number from ${fam.sends.min} to ${fam.sends.max}.`
      : `Sends: choose a value (${fam.sends.choices.join(", ")}).`;
  }
  if (word !== "off" && d.cap !== "" && d.cap !== "none") {
    const t = d.cap.trim(), n = Number(t);
    if (!/^\d+$/.test(t) || n < 1 || n > 2147483647) return "Cap: enter a whole number of tokens, 1 or more, or none.";
  }
  if (word === "off" && d.offered && !fam.off_offerable) return "Offered: this template has no thinking-off switch.";
  // Under --think the word it serves must stay offered too, or the flag would stop binding.
  if ((word === defaultWord || (fam.default.locked && word === fam.default.value)) && (!d.offered || effortIsFold(row, d))) return "The default word must be offered as itself.";
  return null;
}
// The preview of one row: what a request naming `word` gets. `drafts` maps every word to its draft.
function effortPreview(fam, word, drafts) {
  const rows = Object.fromEntries(fam.rows.map((r) => [r.word, r]));
  const own = new Set(EFFORT_WORDS.filter((w) => drafts[w].offered && !effortIsFold(rows[w], drafts[w])));
  let served = word, lead = "";
  if (!drafts[word].offered) return { head: `${word} is not offered: a request for it is refused.`, text: "" };
  if (!own.has(word)) {
    served = rows[word].builtin.fold_to;
    if (!own.has(served)) return { head: `${effortUses(fam.family, word, served)}, which is not offered: a request for ${word} is refused.`, text: "" };
    lead = `${effortUses(fam.family, word, served)}; the reply carries an effort_notice. `;
  }
  if (served === "off") return { head: "off: thinking is off; the template closes the thought before the reply.", text: "" };
  const v = effortRowValue(rows[served], drafts[served]);
  if (v.sends == null) return { head: `${lead}${served} needs a Sends value before it can be offered.`, text: "" };
  const capText = v.cap != null ? `cap ${v.cap}, then the thought is closed` : "no cap";
  return { head: `${lead}${served} sends ${fam.sends.kind === "scale" ? v.sends : `"${v.sends}"`}; ${capText}.`, text: effortTemplateText(fam.family, v.sends) };
}
// A model's one-line thinking summary from its /v1/models row; null when the server lists no efforts for it.
function effortSummary(m) {
  const words = m?.reasoning_efforts;
  if (!Array.isArray(words) || !words.length) return null;
  const rawFamily = m.meta?.architecture;
  const family = rawFamily === "mistral_large5" ? "mistral5" : rawFamily;
  if (!(family in EFFORT_FAMILY_LABEL)) return null;
  const caps = Object.entries(m.reasoning_effort_budgets ?? {}).map(([w, n]) => `${w} ${n}`);
  const parts = [`Thinking: ${m.default_reasoning_effort ?? words[0]} by default`, caps.length ? `${caps.join(" / ")} tokens` : "no token caps"];
  return { text: parts.join(" · "), family };
}
// The POST body that makes the file hold `drafts`: every row and the default word, null where it is the default.
function effortPostBody(fam, drafts, defaultWord) {
  const body = { default: defaultWord === fam.default.builtin ? null : defaultWord };
  for (const row of fam.rows) {
    const d = drafts[row.word], out = {};
    if (row.builtin.fold_to) { if (!d.offered) out.offered = false; else if (!effortIsFold(row, d)) out.offered = true; }
    else if (d.offered !== row.builtin.offered) out.offered = d.offered;
    if (row.word !== "off" && d.sends !== "") out.sends = fam.sends.kind === "scale" ? Number(d.sends) : d.sends;
    if (row.word !== "off" && d.cap !== "") out.cap = d.cap === "none" ? null : Number(d.cap);
    body[row.word] = Object.keys(out).length ? out : null;
  }
  return { effort: { [fam.family]: body } };
}

function adminBytes(n) {
  n = Number(n) || 0;
  const g = n / 1024 ** 3;
  if (g >= 1023.5 / 1024) return `${g.toFixed(g >= 99.95 ? 0 : g >= 9.995 ? 1 : 2)} GiB`;
  const m = n / 1024 ** 2;
  if (m >= 1023.5 / 1024) return `${m.toFixed(m >= 99.95 ? 0 : m >= 9.995 ? 1 : 2)} MiB`;
  return `${Math.round(n / 1024)} KiB`;
}

// A pack's size line: what memory takes, then the whole pack when it is over 5% more (tables read from the SSD); a pack
// that streams from the SSD makes no memory claim, only its total.
function adminSizeLine(memory, total, streams) {
  if (streams) return total ? `${adminBytes(total)} total` : "";
  if (!memory) return total ? `${adminBytes(total)} total` : "";
  return total > memory * 1.05 ? `${adminBytes(memory)} in memory · ${adminBytes(total)} total` : `${adminBytes(memory)} in memory`;
}

// Secondary logical-size note for deduplicated content-addressed caches: shown only when logical exceeds physical
// and their formatted strings differ, so non-deduplicated caches stay single-line.
function adminCacheLogicalNote(bytes, logicalBytes) {
  const phys = Number(bytes) || 0, log = Number(logicalBytes) || 0;
  if (log <= phys) return "";
  const physStr = adminBytes(phys), logStr = adminBytes(log);
  return logStr !== physStr ? `${logStr} logical` : "";
}

// Pre-load residency summary from `/v1/models/load-preview` (unloads, donor cedes, co-residence, or pinned blockers).
// Falls back to the coarse ready-list hint when the server has not returned a preview row.
function adminLoadPreviewNote(preview, otherReadyIds) {
  const others = otherReadyIds ?? [];
  if (!preview || typeof preview !== "object") {
    return others.length ? `May unload ${others.join(", ")} to make room` : "";
  }
  if (preview.already_loaded) return "";
  if (preview.in_transition) return preview.state === "loading" ? "Already loading" : "Unloading in progress";
  if (!preview.fits) {
    if (preview.reason === "insufficient_disk_space" && preview.kv_offload_ssd) {
      const s = preview.kv_offload_ssd;
      const need = adminBytes(s.live_spill_bytes);
      const avail = s.avail_bytes != null ? adminBytes(s.avail_bytes) : "0 B";
      const maxCtx = s.max_fitting_context > 0 ? ` (max fitting ctx: ${adminTokens(s.max_fitting_context)})` : "";
      return `Cannot load now: SSD KV offload needs ${need} for ${s.max_concurrent}×${adminTokens(s.context_tokens)} ctx, only ${avail} available after 4 GiB reserve${maxCtx}`;
    }
    const pinned = (preview.pinned ?? []).filter(Boolean);
    const why = preview.reason === "count_cap" ? "active model limit reached" : "not enough resident memory";
    return pinned.length ? `Cannot load now: ${why} (in use: ${pinned.join(", ")})` : `Cannot load now: ${why}`;
  }
  const unloads = (preview.unload ?? []).map((x) => x && x.id).filter(Boolean);
  const cedes = (preview.cede ?? []).filter((x) => x && x.id && Number(x.bytes) > 0);
  const parts = [];
  if (unloads.length) parts.push(`Will unload ${unloads.join(", ")}`);
  if (cedes.length) {
    const totalCede = cedes.reduce((s, x) => s + (Number(x.bytes) || 0), 0);
    const parked = cedes.some((x) => x.flushes_parked || Number(x.parked_bytes) > 0);
    const names = cedes.map((x) => x.id).join(", ");
    parts.push(`${names} will cede ${adminBytes(totalCede)}${parked ? " (flushing cached prompts)" : ""}`);
  }
  if (preview.kv_offload_ssd?.auto_capped) {
    parts.push(`Context auto-capped at ${adminTokens(preview.kv_offload_ssd.context_tokens)} tokens for SSD space`);
  }
  if (preview.kv_offload_ssd && Number(preview.kv_offload_ssd.live_spill_bytes) > 0) {
    const s = preview.kv_offload_ssd;
    const avail = s.avail_bytes != null ? ` / ${adminBytes(s.avail_bytes)} free` : "";
    parts.push(`SSD KV offload: up to ${adminBytes(s.live_spill_bytes)} (${s.max_concurrent}×${adminTokens(s.context_tokens)} ctx${avail})`);
  }
  if (parts.length) return parts.join(" · ");
  return others.length ? `Co-resides alongside ${others.join(", ")} (no unload needed)` : "";
}

function adminTokens(n) {
  return Number(n) > 0 ? fmtTokens(n) : "";
}
function adminAgo(unixSec, nowMs) {
  if (!unixSec) return "-";
  const s = Math.max(0, Math.round(nowMs / 1000 - unixSec));
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
// Keys stored as 0..1 cosine fractions in model-settings.json / API, displayed and edited as 95.0–100.0% (step 0.1%) in the Web UI.
const PCT_KEYS = { loop_exit_cos: true };
function adminUiSpec(spec) {
  if (!PCT_KEYS[spec.name]) return spec;
  return { ...spec, min: Math.round(spec.min * 1000) / 10, max: Math.round(spec.max * 1000) / 10, max_decimals: 1 };
}
// A control's text as the JSON value the API takes. Empty means "use the default" (null removes the key).
function adminRamLabel(name, bytes) {
  if (bytes == null) return name;
  const gb = bytes / 1e9;
  return name + " (" + (bytes === 0 ? "0" : gb < 0.05 ? "<0.1" : gb.toFixed(gb >= 0.5 && gb < 1 ? 2 : 1)) + " GB)";
}
function adminControlValue(spec, text, badInput) {
  if (badInput) return { ok: false };
  text = String(text).trim();
  if (text === "") return { ok: true, value: null };
  if (spec.name === "engram_cache_rows" && text === "0") text = "off";
  if (PCT_KEYS[spec.name]) {
    const ui = adminUiSpec(spec);
    if (!/^\d+(\.\d)?$/.test(text)) return { ok: false };
    const pct = Number(text);
    if (!Number.isFinite(pct) || pct < ui.min || pct > ui.max) return { ok: false };
    return { ok: true, value: Math.round(pct * 10) / 1000 };
  }
  if (spec.type === "bool") return text === "true" || text === "false" ? { ok: true, value: text === "true" } : { ok: false };
  if (spec.type === "choice") {
    if (!spec.choices || spec.choices.includes(text)) return { ok: true, value: text };
    if (spec.allow_int) {
      if (/^[+-]?\d+$/.test(text)) {
        const x = Number(text);
        if (Number.isFinite(x) && x >= spec.min && x <= spec.max) return { ok: true, value: x === 0 ? 0 : x };
      }
      return { ok: false };
    }
    if (spec.min != null && spec.max != null && /^[+-]?(\d+\.?\d*|\.\d+)$/.test(text)) {
      const x = Number(text);
      if (Number.isFinite(x) && x >= spec.min && x <= spec.max) return { ok: true, value: x };
    }
    return { ok: false };
  }
  // Plain digits only: Number() also takes 1e3, 0x10 and Infinity.
  if (spec.max_decimals === 1) {
    if (!/^\d+(\.\d)?$/.test(text)) return { ok: false };
  } else if (!(spec.type === "int" ? /^[+-]?\d+$/ : /^[+-]?(\d+\.?\d*|\.\d+)$/).test(text)) return { ok: false };
  const x = Number(text);
  const belowMin = spec.min_exclusive
    ? (x <= spec.min || Math.fround(x) <= Math.fround(spec.min))
    : x < spec.min;
  if (!Number.isFinite(x) || belowMin || x > spec.max) return { ok: false };
  return { ok: true, value: x === 0 ? 0 : x };
}
// What is wrong with a typed value, or null.
function adminProblem(spec, text) {
  if (adminControlValue(spec, text).ok) return null;
  const ui = adminUiSpec(spec);
  if (ui.allow_int && ui.choices?.length) return `Enter ${ui.choices.join(", ")} or a whole number from ${ui.min} to ${ui.max}`;
  if (ui.max_decimals === 1) return `Enter a number from ${ui.min} to ${ui.max} (at most 1 decimal digit)`;
  if (ui.min_exclusive) return `Enter a number above ${ui.min} and at most ${ui.max}`;
  const noun = ui.type === "int" ? "a whole number" : "a number";
  return ui.max >= 4294967295 ? `Enter ${noun} of ${ui.min} or more` : `Enter ${noun} from ${ui.min} to ${ui.max}`;
}
// A file value as its control shows it. When `key` is a percentage-scaled key, converts stored fraction (0.95..1) to display % (95..100).
function adminFileText(value, key) {
  if (key === "engram_cache_rows" && value === "0") return "off";
  if (value == null || (typeof value === "string" && value.trim() === "")) return "";
  if (key && PCT_KEYS[key]) {
    const n = Number(value);
    return Number.isFinite(n) ? String(Math.round(n * 1000) / 10) : String(value);
  }
  return String(value);
}
// The keys whose control differs from the file: { set: {key: value|null}, bad: key|null }. `badInput` names the number
// boxes holding half a number, which read as empty but are not "remove the key".
function adminChanges(specs, settings, texts, badInput = {}) {
  const set = {};
  for (const spec of specs) {
    if (settings[spec.name]?.locked || !(spec.name in texts)) continue;
    const parsed = adminControlValue(spec, texts[spec.name], badInput[spec.name]);
    if (!parsed.ok) return { set: {}, bad: spec.name };
    if (!adminSameAsFile(parsed, settings[spec.name]?.file)) set[spec.name] = parsed.value;
  }
  return { set, bad: null };
}
// A context above the token budget can never be held. A file context is lowered to the budget and the note says why; a
// context a launch flag holds is never written: the note is the server's refusal, which the save shows instead of posting.
function adminContextWithinBudget(set, settings) {
  const after = (k) => Number((k in set ? set[k] : settings[k]?.file) ?? 0) || 0;
  const budget = after("max_kv_tokens");
  if (settings.ctx_size?.locked) {
    const flag = Number(settings.ctx_size.flag) || 0;
    if (!(flag > 0 && budget > 0 && flag > budget)) return null;
    return `--ctx-size ${flag} is above this model's max_kv_tokens ${budget}, the tokens its requests may hold together; lower --ctx-size or raise max_kv_tokens`;
  }
  const ctx = after("ctx_size");
  if (!(ctx > 0 && budget > 0 && ctx > budget)) return null;
  set.ctx_size = budget;
  return `Context length lowered to ${budget.toLocaleString()} tokens: one conversation cannot exceed this model's Total KV cache (tokens).`;
}
// A parsed control against the file's value: "065536" is the saved 65536.
function adminSameAsFile(parsed, file) {
  const saved = adminFileText(file);
  return parsed.value === null ? saved === "" : String(parsed.value) === saved;
}
// The server's message, or one short line; never a page of HTML.
function adminErrorText(e) {
  const m = String(e?.message || e);
  try { return JSON.parse(m.slice(m.indexOf("{"))).error.message; } catch {}
  if (/failed to fetch|networkerror|load failed/i.test(m)) return "Cannot reach the server. Check that sushi is running.";
  const status = m.match(/^(\d{3})\b/);
  return status ? `The server answered with error ${status[1]}. Try again; if it repeats, check the server log.` : m.slice(0, 120);
}
// The failures an action left, a message per key (a Map or an object): they go the moment that action is tried again,
// so what shows afterwards belongs to the new attempt. No key clears every one.
function adminAttempt(failed, key) {
  if (key === undefined) { if (typeof failed.clear === "function") failed.clear(); else for (const k of Object.keys(failed)) delete failed[k]; }
  else if (typeof failed.clear === "function") failed.delete(key);
  else delete failed[key];
}
// A model form's Save: a refusal sits on the setting it names, else on the form, and blocks nothing; the next Save or
// an edit of that value answers it.
function adminSaveStarted(P) { adminAttempt(P.refused); P.saveError = ""; }
function adminSaveRefused(P, key, text) { if (key) P.refused[key] = text; else P.saveError = text; }
function adminEdited(P, key) { adminAttempt(P.refused, key); P.saveError = ""; }
// Decode and prefill tok/s between two server samples ([t_ms, gen_tokens, prefill_tokens, ...]); 0 across a gap or on
// the first sample. A prefill counter that fell started a new prefill, so its value is the tokens added.
function historyRates(prev, row, gapMs, idx = { t: 0, gen: 1, pre: 2 }) {
  if (!prev || idx.t < 0) return { gen: 0, pre: 0 };
  const ms = row[idx.t] - prev[idx.t];
  if (!(ms > 0) || ms > gapMs) return { gen: 0, pre: 0 };
  const gen = idx.gen >= 0 ? Math.max(0, (row[idx.gen] ?? 0) - (prev[idx.gen] ?? 0)) / (ms / 1000) : 0;
  const curPre = idx.pre >= 0 ? (row[idx.pre] ?? 0) : 0;
  const prevPre = idx.pre >= 0 ? (prev[idx.pre] ?? 0) : 0;
  const pre = idx.pre >= 0 ? Math.max(0, curPre < prevPre ? curPre : curPre - prevPre) / (ms / 1000) : 0;
  return { gen: Number.isFinite(gen) ? gen : 0, pre: Number.isFinite(pre) ? pre : 0 };
}
// Live prefill throughput from active session counters (`processed - cache` over cumulative `time_ms`), avoiding
// 2s sample-boundary spikes when `inflight_prefill_tokens` steps in whole prefill chunks.
function liveSessionPrefillRate(sessions) {
  let rate = 0;
  for (const s of Array.isArray(sessions) ? sessions : []) {
    if (s?.phase !== "prefill" || !s.prefill) continue;
    const fresh = Math.max(0, (Number(s.prefill.processed) || 0) - (Number(s.prefill.cache) || 0));
    const ms = Number(s.prefill.time_ms) || 0;
    if (fresh > 0 && ms > 0) {
      const r = fresh / (ms / 1000);
      if (Number.isFinite(r) && r > 0) rate += r;
    }
  }
  return Number.isFinite(rate) && rate > 0 ? rate : 0;
}
// Fallback prefill rate tracker over consecutive history samples when session `prefill` telemetry is absent: integrates
// across the whole active prefill run so chunk-sized jumps divide by elapsed run time instead of one 2s interval.
function nextPrefillRun(run, prev, row, stepPre, gapMs, idx = { t: 0, pre: 2, pref: 5 }) {
  if (idx.t < 0 || idx.pre < 0 || idx.pref == null || idx.pref < 0) return { run: null, rate: stepPre };
  const pref = row[idx.pref] ?? 0;
  if (!(pref > 0)) return { run: null, rate: 0 };
  const t = row[idx.t] ?? 0;
  const curPre = row[idx.pre] ?? 0;
  const prevT = prev ? (prev[idx.t] ?? 0) : 0;
  const prevPre = prev ? (prev[idx.pre] ?? 0) : 0;
  const prevPref = prev ? (prev[idx.pref] ?? 0) : 0;
  const gap = !prev || !(t > prevT) || t - prevT > gapMs;
  const dec = !gap && curPre < prevPre;
  let next = !run || gap || !(prevPref > 0)
    ? { t0: gap || dec ? t : prevT, pre0: gap || dec ? curPre : prevPre, lastRate: 0 }
    : dec
      ? { t0: curPre > 0 ? t : prevT, pre0: curPre, lastRate: curPre > 0 ? run.lastRate : 0 }
      : { t0: run.t0, pre0: run.pre0, lastRate: run.lastRate };
  if (curPre !== prevPre && curPre > next.pre0 && t > next.t0) {
    const r = (curPre - next.pre0) / ((t - next.t0) / 1000);
    if (Number.isFinite(r) && r > 0) next = { t0: next.t0, pre0: next.pre0, lastRate: r };
  }
  return { run: next, rate: next.lastRate };
}
// Compact (the default) shows the essentials; Advanced adds detail. The choice is remembered.
function uiModeOf(stored) { return stored === "advanced" ? "advanced" : "compact"; }
// Download parallel connections (1..16, default 2): exact integer or plain-digit string within bounds.
function downloadConnectionsValue(v, min = 1, max = 16, fallback = 2) {
  const n = typeof v === "number" ? v : typeof v === "string" && /^\d+$/.test(v.trim()) ? Number(v.trim()) : NaN;
  return Number.isInteger(n) && n >= min && n <= max ? n : fallback;
}
(() => {
  const q = (id) => document.getElementById(id);
  const UI = window.SushiUI;
  const SM = window.SushiModels;
  const h = (tag, attrs, ...kids) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") n.className = v; else if (k === "text") n.textContent = v; else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
    }
    n.append(...kids.filter((kid) => kid != null));
    return n;
  };
  // Writes that skip an unchanged value, so a poll that finds nothing new touches no node.
  const setText = (n, t) => { if (n.textContent !== t) n.textContent = t; };
  const setHidden = (n, hide) => { if (n.hidden !== hide) n.hidden = hide; };
  const fill = (n, sig, build) => { if (n.dataset.sig !== sig) { n.dataset.sig = sig; n.replaceChildren(...build().filter((x) => x != null && x !== false)); } };
  const modeNow = () => document.body.dataset.mode;
  const GiB = 1024 ** 3;
  const kvRows = (rows, mono) => rows.flatMap(([k, v]) => [h("span", { text: k }), h("span", { class: mono?.includes(k) ? "mono" : "", text: v })]);
  async function withBusy(btn, label, fn) {
    if (btn.disabled) return;
    const was = btn.textContent;
    btn.disabled = true; btn.setAttribute("aria-busy", "true"); btn.textContent = label;
    try { return await fn(); } finally { btn.disabled = false; btn.removeAttribute("aria-busy"); btn.textContent = was; }
  }
  const failToast = (what, e) => toast(`${what} failed: ${adminErrorText(e)}`, "err", { stay: true });
  // A server message names settings by their key; the page names them by their label.
  const labelled = (text) => text.replace(/\b[a-z]+(?:_[a-z]+)+\b/g, (key) => KEY[key]?.[0] ?? key);

  const applyMode = (mode) => {
    document.body.dataset.mode = mode;
    for (const b of document.querySelectorAll(".seg [data-mode]")) b.setAttribute("aria-pressed", String(b.dataset.mode === mode));
  };
  applyMode(uiModeOf((() => { try { return localStorage.getItem("sushi-ui-mode"); } catch { return null; } })()));
  for (const b of document.querySelectorAll(".seg [data-mode]")) b.addEventListener("click", () => {
    if (modeNow() === b.dataset.mode) return;
    try { localStorage.setItem("sushi-ui-mode", b.dataset.mode); } catch {}
    applyMode(b.dataset.mode);
    window.dispatchEvent(new Event("sushi-mode"));
  });

  // key: [label, help, launch flag, tooltip: why it matters and a sensible value, engineering name or ""]
  const KEY = {
    ctx_size: ["Context length", "Maximum tokens one conversation can hold (prompt + reply). Empty lets sushi pick the most that fits in memory.", "--ctx-size",
      "A longer context fits bigger chats and files but takes more memory. Leave it empty unless a long request is refused.", "context window"],
    kv_quant: ["KV cache precision", "How precisely the model stores its working memory of the conversation (the KV cache). 8-bit is the default; 16-bit is exact and twice the size.", "--kv-quant",
      "Fewer bits fit a longer conversation in the same memory, at a small quality cost. 8-bit suits almost everyone.", ""],
    mtp: ["Speculative decoding", "The model drafts a few tokens ahead and verifies them in one step, for faster generation. Default: on where the model can.", "--mtp",
      "Usually makes generation faster at no cost to quality. Turn it off only to save a little memory or to compare speeds. It uses the model's own draft head (MTP).", ""],
    memory_budget_gb: ["Memory budget (GiB)", "Total RAM cap for this model (weights, expert cache, KV cache, and prefill chunks). Leave Weight budget empty to auto-split, or set Weight budget lower to reserve KV & chunk room. Supports 0.1 GiB steps.", "--memory-budget-gb",
      "Caps total RAM for this model (--memory-budget-gb). When Weight budget is also set, the gap (Memory − Weight) stays reserved for KV cache and prefill chunks.", "total memory budget"],
    weight_budget_gb: ["Weight budget (GiB)", "RAM cap for resident weights, expert cache, and streaming scratch only. Keeps (Memory − Weight) free for KV cache and prefill chunks; must be ≤ Memory budget. Supports 0.1 GiB steps.", "--weight-budget-gb",
      "Caps weights + expert cache independently of KV cache and prefill chunks (--weight-budget-gb). Must be ≤ Memory budget when both are set.", "weight & expert cache budget"],
    ssd_budget_gb: ["SSD weight budget (GiB, legacy alias)", "Legacy whole-GiB alias for Weight budget (GiB). Cannot be combined with weight_budget_gb; migrate to Weight budget (GiB) for decimal precision.", "--ssd-budget-gb",
      "Legacy alias for Weight budget (GiB) (--weight-budget-gb). Composes with Memory budget (GiB), but cannot be set alongside weight_budget_gb.", "weight & expert cache budget (legacy alias)"],
    engram_cache_rows: ["Engram rows per table", "Auto uses 4M rows on >=256 GiB DeepSeek (2.2 GB), 1M below (0.57 GB). Qwen follows available RAM. Hy4.1 Flash uses 1M rows on >=48 GiB, off below.", "--engram-cache-rows",
      "More rows reduce SSD reads. Mapped tables use the OS cache. Reload to apply.", "Engram row cache"],
    engram_resident_scales: ["Keep Engram scales in RAM", "Auto keeps scales in RAM on >=256 GiB DeepSeek and reads from SSD below 256 GiB. On keeps losslessly compressed scales in RAM.", "--engram-resident-scales",
      "On adds a separate scale buffer and removes inline scales from cached rows. Reload to apply.", "Engram e8m0 scales"],
    ssd_prefetch: ["SSD read-ahead (%)", "Share of the SSD's speed sushi may use to read model parts before they are needed (0–100, or auto for adaptive credit). 0 turns it off.", "--ssd-prefetch",
      "Reading ahead can speed up a model that runs partly from the SSD. 0 (off) is the default; auto starts at 65% and adapts to hit and waste rates.", "expert prefetch"],
    preserve_thinking: ["Keep earlier thinking", "Keeps the model's earlier thinking in the conversation it rereads each turn.", "--preserve-thinking",
      "Can help long, multi-step tasks, but fills the context faster. The default follows the model's own chat format.", ""],
    vision: ["Vision (image input)", "Loads the part of the model that reads images. Off saves its memory.", "--vision",
      "Turn it off if you only chat in text and want the memory back.", ""],
    vision_dynamic: ["Dynamic vision tower", "Loads the vision tower from SSD only when a request includes an image, then frees it when done. Saves its RAM at rest.", "--vision-dynamic",
      "Keeps the vision encoder out of unified memory until an uncached image arrives, freeing its RAM for KV context or expert cache at rest. Cached repeat images take 0 ms. Takes effect the next time the model loads.", "on-demand vision tower"],
    max_tokens: ["Max generated tokens", "The most tokens a request may generate, thinking included, when an app sets no limit of its own. An app's own limit wins.", "--max-tokens",
      "A token is about three quarters of a word. Empty uses the model's default.", ""],
    temperature: ["Temperature", "How much randomness sampling has when an app sets no temperature of its own. 0 is greedy (always the most likely next token); higher is more varied. An app's own value wins, then the --temp launch flag.", "--temp",
      "0 always picks the single most likely token (deterministic). Around 0.6–0.8 is a common creative default; 1.0 leaves the model's own distribution alone. Applies at once.", ""],
    top_p: ["Top-p (nucleus sampling)", "The smallest set of most-likely tokens whose total probability reaches this share, when an app sets no top_p of its own. Must be above 0 and at most 1. An app's own value wins, then the --top-p launch flag.", "--top-p",
      "0.95 keeps 95% of the probability mass. Lower values cut the long tail and make output steadier. Applies at once.", ""],
    top_k: ["Top-k", "Only the k most likely next tokens are considered, when an app sets no top_k of its own. 0 turns top-k off. An app's own value wins, then the --top-k launch flag.", "--top-k",
      "20–40 is a common cap. 0 (off) leaves the choice to temperature and top-p alone. Applies at once.", ""],
    expert_cache_bias: ["Expert cache bias", "Approximate routing for faster SSD streaming: biases the MoE router toward experts already cached in RAM instead of reading uncached experts from SSD (DeepSeek, Qwen, Mistral 5, Hy4.1 Flash) on a unified log-weight tolerance scale (0–2). Every active level (Very low, Low, Medium, High, Max, Auto) automatically calibrates per layer from router flip gaps and reuses the cached ratio profile across brackets; Auto starts at Medium and walks strictly between Very low and High from live decode hit rates. Faster, but routing is not exact and quality may drop. Off is exact (default).", "--expert-cache-bias",
      "Only useful when generation is slow because routed experts stream from SSD. Every active level (Very low, Low, Medium, High, Max, Auto) calibrates per layer from router confidence across DeepSeek, Qwen, Mistral 5, and Hy4.1 Flash (Auto starts at Medium and walks strictly between Very low and High from live decode hit rates; switching levels reuses cached ratios instantaneously). Leave Off for exact output or when the model fits in memory. Takes effect the next time the model loads.", "expert cache bias"],
    yarn_factor: ["Context extension", "Stretches the model's context window with YaRN. It can lower quality on short prompts, and a longer context needs more memory.", "",
      "Use it only when you need a conversation longer than the model's own window. Leave it on Model default otherwise, or pick Off (native) to turn off a pack's built-in YaRN.", "YaRN rope scaling"],
    prefill_chunk_max: ["Widest prompt step (rows)", "The most tokens the model reads at once while it reads a prompt. A wider step reads a long prompt faster and takes more memory.", "--prefill-chunk-max",
      "Lower it if a long prompt runs out of memory. It takes effect the next time the model loads.", "prefill chunk max (prefill_chunk_max)"],
    prefill_chunk_min: ["Narrowest prompt step (rows)", "The fewest tokens the model reads at once while it reads a prompt, for a step that does not fit wider. Equal to the widest, it pins every step.", "--prefill-chunk-min",
      "Raise it only when a prompt that fails to fit should be refused instead of read in smaller steps. It takes effect the next time the model loads.", "prefill chunk min (prefill_chunk_min)"],
    max_concurrent: ["Max concurrent requests", "Maximum requests this model runs in parallel; additional requests wait in the queue. Empty uses the server default.", "--max-concurrent",
      "1 suits most setups (subsequent requests wait their turn). Raise it to serve multiple chats in parallel when you have enough KV cache memory. Takes effect the next time the model loads.", ""],
    max_kv_tokens: ["Total KV cache (tokens)", "Maximum KV cache tokens this model may hold across all running requests and cached conversations combined. Empty means no cap.", "",
      "Caps total KV cache tokens shared by active requests and cached prompts. A request that would pass the cap waits; a single request larger than the cap is refused. Takes effect the next time the model loads.", "max KV tokens"],
    prefix_cache_disk_gb: ["SSD prompt cache (GiB)", "Disk space for saved prompts for this model, in GiB. 0 turns the SSD tier off; empty uses the server default. Resizes a loaded model's SSD tier at once.", "--prefix-cache-disk",
      "How much SSD space this model's saved prompts may use, in GiB. 0 turns off SSD persistence for this model; empty inherits the server default.", "SSD prefix cache size"],
    prefix_cache_mem_gb: ["RAM prompt cache (GiB)", "RAM budget for hot in-memory prompt reuse for this model, in GiB (up to 1 decimal place). 0 turns RAM caching off; empty uses the server default.", "--prefix-cache-mem",
      "How much RAM this model may keep for instant prompt reuse without SSD reads. 0 turns off the RAM tier for this model; empty inherits the server default. Takes effect the next time the model loads.", "RAM prefix cache size"],
    loop: ["Enable looped reasoning", "Runs the model's recurrent core for multiple passes using its baked <model-dir>/loop/ adapter. Off by default; takes effect the next time the model loads.", "--loop",
      "Enables multi-pass looped decoding on models that ship a baked loop adapter. Leave off for standard single-pass decoding.", "looped decoder"],
    loop_depth: ["Pass depth", "Number of recurrent passes through the looped core (1–8). Empty uses the loop export's trained pass count.", "--loop-depth",
      "More passes spend extra compute per token on the looped core. Leave empty to use the export's trained pass count. Takes effect the next time the model loads.", "loop pass depth"],
    loop_cd_omega: ["LoopCD ω", "Contrastive decoding weight (0–4, step 0.05) extrapolating the final pass past an earlier reference pass during thinking. 0 turns LoopCD off.", "--loopcd-omega",
      "Amplifies the residual delta between the final pass and the reference pass at the final pass's RMS. 0 is off (default). Takes effect the next time the model loads.", "LoopCD-Hidden omega"],
    loop_cd_ref: ["Reference pass", "Earlier pass that LoopCD compares the final pass against: Previous pass (prev, default) or First pass (first).", "--loopcd-ref",
      "Only applies when LoopCD ω > 0 and pass depth is at least 2. Takes effect the next time the model loads.", "LoopCD-Hidden reference pass"],
    loop_exit_cos: ["Adaptive early exit (%)", "Skips pass 3 on easy tokens once pass 2 already agrees with pass 1 (95.0–100.0%, step 0.1%). Leave empty or 100% for off; recommended starting value: 98.0%.", "--loop-exit-cos",
      "Stops looping early on tokens that have already settled after pass 2, while still giving harder tokens the full 3 passes. 100% (default) turns early exit off so every token runs all passes. Try 98.0% as the recommended balanced starting point (99.9% is strictest; 95.0% is fastest). Only active at pass depth 3 or higher, and takes effect the next time the model loads.", "token-level adaptive early exit"],
  };
  const CONTEXT_KEYS = ["ctx_size", "kv_quant", "max_kv_tokens", "max_concurrent"];
  const LOOP_KEYS = ["loop", "loop_depth", "loop_cd_omega", "loop_cd_ref", "loop_exit_cos"];
  const CHOICE_LABEL = { yarn_factor: { 1: "Off (native)", 2: "YaRN ×2", 4: "YaRN ×4" }, kv_quant: { off: "16-bit (exact)", 4: "4-bit", 6: "6-bit", 8: "8-bit" }, expert_cache_bias: { off: "Off", verylow: "Very low", low: "Low", medium: "Medium", high: "High", max: "Max", auto: "Auto" }, loop_cd_ref: { prev: "Previous pass (prev)", first: "First pass (first)" }, engram_cache_rows: { off: "Off" }, ssd_prefetch: { auto: "Auto" } };
  const choiceLabel = (key, v) => CHOICE_LABEL[key]?.[v] ?? v;
  // What the server would use with the key unset, as the label of the Default choice; a bare "Default" when it cannot say.
  const defaultLabel = (m, spec) => {
    if (spec.name === "engram_cache_rows" || spec.name === "engram_resident_scales") return "Auto";
    if (spec.name === "ssd_prefetch" && m.defaults?.ssd_prefetch == null) return "Default (0)";
    if (spec.name === "yarn_factor") return "Model default";
    if (spec.name === "loop") return "Default (Off)";
    if (spec.name === "loop_depth") {
      const l = loopMeta(m);
      if (l?.default_depth > 1) return `Default (${l.default_depth})`;
      const tp = l?.trained_passes;
      return tp && tp > 1 ? `Default (${tp} trained)` : "Default";
    }
    if (spec.name === "loop_cd_omega") {
      const dw = loopMeta(m)?.default_cd_omega;
      return dw != null && dw > 0 ? `Default (${dw})` : "Default (0)";
    }
    if (spec.name === "loop_cd_ref") return "Default (Previous pass)";
    if (spec.name === "loop_exit_cos") return "Default (100% · Off)";
    if (spec.name === "max_kv_tokens" && !Number(m.defaults?.[spec.name] ?? 0)) return "No cap";
    if (spec.name === "prefix_cache_disk_gb") {
      const v = m.defaults?.prefix_cache_disk_gb;
      if (v != null) return Number(v) === 0 ? "Default (Off)" : `Default (${Number(v).toLocaleString("en-US")})`;
      const srv = A.settings?.server?.prefix_cache_disk_gb;
      if (srv) return !srv.ask_bytes ? "Default (Off)" : `Default (${+(srv.ask_bytes / GiB).toFixed(2)})`;
      return "Default";
    }
    if (spec.name === "prefix_cache_mem_gb") {
      const v = m.defaults?.prefix_cache_mem_gb;
      if (v != null) return Number(v) === 0 ? "Default (Off)" : `Default (${Number(v).toLocaleString("en-US")})`;
      const srv = A.settings?.server?.prefix_cache_mem_gb;
      if (srv) return !srv.ask_bytes ? "Default (Off)" : `Default (${+(srv.ask_bytes / GiB).toFixed(1)})`;
      return "Default (Off)";
    }
    if (spec.name === "max_concurrent") {
      const v = m.defaults?.max_concurrent;
      if (v != null) return `Default (${Number(v).toLocaleString("en-US")})`;
      const srv = A.settings?.server?.max_concurrent;
      if (srv) {
        const base = Number(srv.file ?? srv.default);
        if (Number.isFinite(base) && base > 0) {
          const cap = Number(m.limits?.max_concurrent?.max);
          const shown = Number.isFinite(cap) && cap > 0 ? Math.min(base, cap) : base;
          return `Default (${shown.toLocaleString("en-US")})`;
        }
      }
      return "Default";
    }
    const v = m.defaults?.[spec.name];
    if (v == null) return "Default";
    if (spec.type === "bool") return `Default (${v ? "On" : "Off"})`;
    if (spec.type === "choice") return `Default (${choiceLabel(spec.name, String(v)).replace(/ \(.*\)$/, "")})`;
    // Fractional sampling defaults (0.6, 0.95) read clean as-is; whole counts take grouping.
    if (spec.type === "number") return `Default (${String(v)})`;
    return `Default (${Number(v).toLocaleString("en-US")})`;
  };
  // The RoPE and window a Context extension choice leaves the model with, from the config.json's own `rope` (native window first).
  const ropeHint = (r, factor) => {
    const n = (x) => Number(x).toLocaleString("en-US");
    if (!r) return "";
    if (factor === 1) return `RoPE: native (no extension) · up to ${n(r.native)} tokens`;
    if (factor) return `RoPE: yarn, factor ${factor}, original ${n(r.native)} · up to ${n(r.native * factor)} tokens`;
    return r.method === "yarn" ? `Model default: yarn, factor ${r.factor}, original ${n(r.native)} · up to ${n(r.window)} tokens` : `Model default: no extension · up to ${n(r.window)} tokens`;
  };
  const isOff = (flag) => flag === "off" || flag === "false" || flag === "--loop off" || flag === "--loop-depth 1" || /^--no-/.test(flag);
  // The server may send a flag's whole spelling ("--loop off") or just its value ("8").
  const flagName = (key) => KEY[key]?.[2] ?? { prefix_cache_disk_gb: "--prefix-cache-disk", port: "--port", mcp_port: "--mcp-port", workspace_root: "--mcp-root", update_check: "--no-update-check", pack_update_check: "--no-update-check", skip_mem_preflight: "--skip-mem-preflight", wired_margin_gib: "--wired-margin-gib", continue_after_thought: "--no-continue-after-thought", hf_cache: "--hf-cache", ban_script: "--ban-script", kv_offload: "--kv-offload" }[key] ?? "";
  // The model-settings.json key beside its launch flag, after any engineering name the plain label replaced.
  const keyTerm = (key, eng = KEY[key]?.[4]) => `${[eng, key].filter(Boolean).join(", ")}${flagName(key) ? ` (${flagName(key)})` : ""}`;
  const flagText = (key, flag) => /^--/.test(flag) ? flag : key === "mtp" || key === "vision" || key === "vision_dynamic" || key === "loop" ? flagName(key).replace("--", isOff(flag) ? "--no-" : "--") : flagName(key) ? `${flagName(key)} ${flag}` : "";
  const flagHelp = (key, flag) => { const text = flagText(key, flag); return `Set by ${text ? `${text} at launch` : "a launch flag"}. Start sushi without the flag to change it here.`; };
  const flagShown = (spec, flag) => {
    if (spec.type !== "choice") return PCT_KEYS[spec.name] ? adminFileText(flag, spec.name) : String(flag);
    if (spec.name === "engram_cache_rows" && flag === "auto") return "Auto";
    if (spec.allow_int) return adminFileText(flag, spec.name);
    const text = adminFileText(flag, spec.name), hit = spec.choices.includes(text) ? text : spec.choices.find((c) => text.split(/[\s=-]+/).includes(c));
    return hit ? choiceLabel(spec.name, hit) : "Set at launch";
  };

  const A = { view: "chat", stores: { settings: new Store(), cache: new Store() },
    get settings() { return this.stores.settings.value; },
    get cache() { return this.stores.cache.value; },
    // The cache's failure counts only while the page wants the cache.
    get error() { const e = this.stores.settings.error ?? (needCache() ? this.stores.cache.error : null); return e && adminErrorText(e); },
    sel: null, auto: null, leaving: false, passNav: false, form: null, listFilter: "all", deleteConfirm: null, deleting: new Set(), per: new Map(), props: new Map(), propsSig: new Map(), propsSeq: new Map(), propsApplied: new Map(), previews: new Map(), previewSig: "", previewSeq: 0, previewApplied: 0, rowsRev: 0, savingServer: new Set(), cacheText: null, cacheMemText: null, dirText: null, portText: null, mcpPortText: null, mcpWorkspaceText: null, wiredText: null, requestText: null, concurrentText: null, marginText: null, serr: {}, timer: null, retry: null, loopTimer: null, loopWatching: new Map(), tbody: "", staleExpanded: false, staleLimit: 20,
    busy: new Set(), wsample: null, rates: new Map() };
  const per = (id) => { if (!A.per.has(id)) A.per.set(id, { texts: {}, errors: {}, refused: {}, badInput: {}, domainOpen: {}, tuningOpen: {}, domainFilter: "all", saveError: "" }); return A.per.get(id); };
  // Fields owned by live `/v1/settings` (polled for all models) that must never be shadowed by a stale `/props` snapshot.
  const LOOP_LIVE_KEYS = [
    "download_repo", "download_bytes", "download_blocked_reason",
    "download_state", "download_bytes_done", "download_error",
    "installed_version", "installed_sha", "installed_commit",
    "latest_version", "latest_sha", "latest_commit",
    "update_available", "update_checked_at", "update_check_error",
  ];
  const loopMeta = (m) => {
    if (!m) return null;
    const p = m.state === "ready" ? A.props.get(m.id)?.settings?.loop : null;
    const s = m.loop ?? null;
    const r = m.meta?.loop ?? null;
    if (!p && !s && !r) return null;
    const out = { ...(r ?? {}), ...(s ?? {}), ...(p ?? {}) };
    if (s) {
      for (const k of LOOP_LIVE_KEYS) {
        if (k in s) out[k] = s[k];
        else delete out[k];
      }
    }
    out.baked_available = !!(r?.baked_available || s?.baked_available || p?.baked_available);
    return out;
  };
  const loopVisible = (m) => { const l = loopMeta(m); return !!(l && l.supported && (l.baked_available || l.active || l.download_repo)); };
  const loopControlsVisible = (m) => { const l = loopMeta(m); return !!(l && l.supported && (l.baked_available || l.active)); };
  const loopDlActive = (l) => !!l && (l.download_state === "downloading" || l.download_state === "verifying");
  function pruneModelProps(rows) {
    const readyIds = new Set(rows.filter((x) => x.state === "ready").map((x) => x.id));
    for (const id of [...A.props.keys()]) if (!readyIds.has(id)) { A.props.delete(id); A.propsSig.delete(id); }
  }

  // /v1/models says which models exist and /v1/settings adds each one's saved settings: a model the settings still list
  // after the server dropped it is gone. Until /v1/models has answered, the settings stand in.
  const normPath = (p) => (typeof p === "string" && p ? p.replace(/\/+$/, "") : "");
  const samePath = (a, b) => !!a && !!b && normPath(a) === normPath(b);
  let rowsCache = null;
  function rowsIndex() {
    const mApp = modelStore.store?.applied;
    const sApp = A.stores.settings.applied;
    const mVal = modelStore.store?.value;
    const mList = modelStore.list;
    const mLen = mList.length;
    const sVal = A.stores.settings.value;
    const answered = modelStore.answered;
    const rev = A.rowsRev;
    if (rowsCache && rowsCache.mApp === mApp && rowsCache.sApp === sApp && rowsCache.mVal === mVal && rowsCache.mList === mList && rowsCache.mLen === mLen && rowsCache.sVal === sVal && rowsCache.answered === answered && rowsCache.rev === rev) {
      return rowsCache;
    }
    const saved = new Map();
    for (const m of A.settings?.models ?? []) saved.set(m.id, m);
    const merged = answered ? new Map() : new Map(saved);
    for (const m of mList) {
      const sv = saved.get(m.id);
      merged.set(m.id, sv ? { ...sv, ...m } : m);
    }
    const rows = [];
    const byId = new Map();
    const byPath = new Map();
    for (const raw of merged.values()) {
      const st = raw.state === "error_state" ? "error" : raw.state === "evicting" ? "unloaded" : raw.state;
      const row = { ...raw, settings: raw.settings ?? {}, state: st };
      rows.push(row);
      byId.set(row.id, row);
      const np = normPath(row.path);
      if (np && !byPath.has(np)) byPath.set(np, row);
    }
    rowsCache = { mApp, sApp, mVal, mList, mLen, sVal, answered, rev, rows, byId, byPath };
    return rowsCache;
  }
  const rowsOf = () => rowsIndex().rows;
  const info = (id) => (id ? rowsIndex().byId.get(id) : undefined);
  let packsPathCache = null;
  function installedPacksByPath() {
    const app = D.store.applied, val = D.store.value;
    if (packsPathCache && packsPathCache.app === app && packsPathCache.val === val) return packsPathCache.byPath;
    const byPath = new Map();
    for (const p of val?.packs ?? []) {
      if (!p.installed) continue;
      const np = normPath(p.path);
      if (np && !byPath.has(np)) byPath.set(np, p);
    }
    packsPathCache = { app, val, byPath };
    return byPath;
  }
  // A pack's two sizes: what loads into memory (the model row) and what the pack holds in full (the catalog row).
  const fullSizeOf = (m) => m.bytes_total ?? (m.path ? installedPacksByPath().get(normPath(m.path))?.size_bytes ?? null : null);
  const inMemorySizeOf = (p) => (p.installed && p.path ? rowsIndex().byPath.get(normPath(p.path))?.bytes_on_disk ?? null : null);
  const isLoaded = (m) => m.state === "ready" || m.state === "loading" || modelStore.pending.has(m.id);
  const selLoaded = () => info(A.sel)?.state === "ready";
  const needCache = () => A.view === "settings" || selLoaded();
  const wide = () => window.matchMedia("(min-width: 1024px)").matches;
  const hashId = () => { try { return decodeURIComponent(location.hash.slice(1)); } catch { return ""; } };

  // The write rate of each namespace's tier, from the cumulative `written_bytes` of two polls. A gap, a restarted tier or a
  // reset view shows no rate rather than one built across it.
  function sampleWrites(c, now) {
    const prev = A.wsample;
    if (prev && now - prev.t < 2000) return;
    const cur = new Map(c.namespaces.filter((n) => n.tier).map((n) => [n.id, n.tier.written_bytes]));
    A.rates = new Map();
    if (prev && now - prev.t < 60_000) for (const [id, bytes] of cur) if (prev.cur.has(id) && bytes >= prev.cur.get(id)) A.rates.set(id, (bytes - prev.cur.get(id)) / ((now - prev.t) / 1000));
    A.wsample = { t: now, cur };
  }
  async function refreshPreviews() {
    if (A.view !== "models") return;
    const mine = ++A.previewSeq;
    try {
      const r = await api("/v1/models/load-preview");
      if (!r.ok || mine < A.previewApplied) return;
      const body = await r.json();
      if (mine < A.previewApplied || !Array.isArray(body?.data)) return;
      A.previewApplied = mine;
      const next = new Map(body.data.map((row) => [row.model, row]));
      const sig = JSON.stringify(body.data);
      A.previews = next;
      if (sig !== A.previewSig) {
        A.previewSig = sig;
        renderAll();
      }
    } catch { /* non-fatal: falls back to coarse ready-list hint */ }
  }
  async function refreshModelProps(id) {
    if (A.view !== "models" || !id) return;
    const mine = (A.propsSeq.get(id) ?? 0) + 1;
    A.propsSeq.set(id, mine);
    const m = info(id);
    if (!m || m.state !== "ready") {
      A.propsApplied.set(id, mine);
      if (A.props.delete(id) || A.propsSig.delete(id)) renderAll();
      return;
    }
    try {
      const r = await api(`/props?model=${encodeURIComponent(id)}`);
      if (!r.ok || mine < (A.propsApplied.get(id) ?? 0)) return;
      const body = await r.json();
      if (mine < (A.propsApplied.get(id) ?? 0)) return;
      if (!body || typeof body !== "object" || info(id)?.state !== "ready") return;
      A.propsApplied.set(id, mine);
      const sig = JSON.stringify([body.settings?.loop ?? null, body.settings?.vision ?? null]);
      A.props.set(id, body);
      if (sig !== A.propsSig.get(id)) {
        A.propsSig.set(id, sig);
        renderAll();
      }
    } catch { /* non-fatal: falls back to /v1/settings and /v1/models loop metadata */ }
  }
  async function refresh() {
    if (A.view !== "models" && A.view !== "settings" && A.view !== "downloads") return;
    const wantCache = needCache();
    clearTimeout(A.retry);
    // Each store applies its own answer: one failing read never costs the other its good one.
    const [settingsRead, cache] = await Promise.all([A.stores.settings.read(() => apiText("/v1/settings")), wantCache ? A.stores.cache.read(() => apiText("/v1/prefix-cache")) : null, A.view === "models" ? refreshPreviews() : null, A.view === "models" && A.sel ? refreshModelProps(A.sel) : null]);
    const settingsSeq = settingsRead && !settingsRead.stale && !settingsRead.error && !A.stores.settings.error && A.settings ? settingsRead.mine : 0;
    if (settingsSeq > 0 && A.settings) window.sushiBoard?.syncSettings?.(A.settings);
    if (wantCache && cache && !cache.stale && !cache.error && A.cache) sampleWrites(A.cache, Date.now());
    if (A.error) { clearTimeout(A.retry); A.retry = setTimeout(refresh, 4000); }
    renderAll({ settingsSeq });
    // The selected model turned out loaded only now (the page opened on its link): its cache or props has not been asked for.
    if (!wantCache && needCache() && !A.cache && !A.error) refresh();
    else if (A.view === "models" && selLoaded() && A.sel && !A.props.has(A.sel)) refreshModelProps(A.sel);
  }
  function alertIn(node, message, retry) {
    if ((node.dataset.msg ?? "") === (message ?? "")) return;
    node.dataset.msg = message ?? "";
    node.hidden = !message;
    UI?.patchData(node, "ui", "banner");
    UI?.patchData(node, "tone", "err");
    UI?.patchData(node, "visible", String(Boolean(message)));
    node.replaceChildren(...(message ? [h("span", { text: message }), ...(retry ? [h("button", { class: "btn sm", type: "button", text: "Retry", onclick: refresh })] : [])] : []));
  }

  // limits[key]: { choices, max, unset: [keys], disabled, why }, present only for a constrained key.
  const specsOf = (m) => SM.filterVisibleSpecs(A.settings?.model_keys ?? [], m, {
    loopControlsVisible: loopControlsVisible(m),
    loopMeta: loopMeta(m),
    advMode: modeNow() === "advanced",
  });
  const isSet = (m, k) => { const s = m.settings[k], t = per(m.id).texts; return s?.locked ? s.flag != null : k in t ? t[k] !== "" : s?.file != null; };
  const whyDisabled = (m, key) => {
    const lim = m.limits?.[key];
    if (lim?.disabled) return lim.why || "Not available for this model.";
    if (lim?.unset?.some((k) => isSet(m, k))) return lim.why || "Not used with the settings above.";
    if (key === "vision_dynamic") {
      if (m.limits?.vision?.disabled) return m.limits.vision.why || "This model has no vision tower.";
      const P = per(m.id);
      const vSet = m.settings?.vision;
      const visionDefault = m.defaults?.vision !== undefined ? Boolean(m.defaults.vision) : true;
      const visionOn = SM.effectiveBool(m, "vision", P.texts, visionDefault);
      if (!visionOn) {
        if (vSet?.locked && isOff(vSet.flag)) {
          return "Vision is turned off by --no-vision at launch. Start sushi without --no-vision to use dynamic vision.";
        }
        if ("vision" in P.texts && P.texts.vision === "false") {
          return "Turn Vision on above to use dynamic vision.";
        }
        if (vSet?.file === false && !("vision" in P.texts)) {
          return "Vision is off in saved settings. Turn Vision on above to use dynamic vision.";
        }
        return "Vision defaults to off for this model. Turn Vision on above to use dynamic vision.";
      }
    }
    return "";
  };
  // The unsaved values worth sending: valid, for a key that is not locked or switched off
  // (keeping an explicit clear "" of a previously-saved file key when disabled only via `unset`).
  const sendable = (m) => Object.fromEntries(Object.entries(per(m.id).texts).filter(([k, v]) => {
    if (per(m.id).errors[k]) return false;
    if (!whyDisabled(m, k)) return true;
    return v === "" && m.settings[k]?.file != null && !m.settings[k]?.locked && !m.limits?.[k]?.disabled;
  }));
  function dirtyKeys(idOrModel, specs = null) {
    const m = typeof idOrModel === "string" ? info(idOrModel) : idOrModel;
    if (!m) return [];
    const P = per(m.id);
    return [...new Set([...Object.keys(adminChanges(specs || specsOf(m), m.settings, sendable(m), P.badInput).set), ...invalidKeys(m)])];
  }
  const invalidKeys = (m) => Object.keys(per(m.id).errors).filter((k) => per(m.id).errors[k] && !whyDisabled(m, k));
  const refusedKeys = (m) => Object.keys(per(m.id).refused).filter((k) => per(m.id).refused[k] && !whyDisabled(m, k));
  const isDirty = (idOrModel, specs = null) => !!idOrModel && dirtyKeys(idOrModel, specs).length > 0;
  // True when the saved file differs from what the loaded model started with.
  // A file value the loader drops (a key the model lacks, a choice it cannot store) is never stamped on a load.
  const dropped = (m, key) => { const lim = m.limits?.[key], file = adminFileText(m.settings[key]?.file); return !!lim?.disabled || (!!lim?.choices && file !== "" && !lim.choices.includes(file)); };
  const needsReload = (m, specs = null) => m.state === "ready" && !!m.loaded_with && (specs || specsOf(m)).some((spec) => spec.reaches_load !== false && !m.settings[spec.name]?.locked && !dropped(m, spec.name) && adminFileText(m.loaded_with[spec.name]) !== adminFileText(m.settings[spec.name]?.file));
  const rootsInUse = (d) => [...new Set([...d.boot_roots, ...(!d.locked && d.file ? [d.file] : [])])];
  const savedCount = (m, specs = null) => {
    let n = 0;
    for (const spec of specs || specsOf(m)) if (m.settings[spec.name]?.file != null) n += 1;
    return n;
  };

  const dotOf = (m) => modelStore.pending.has(m.id) || m.state === "loading" ? "busy" : { ready: "ok", error: "err" }[m.state] ?? "off";
  // `streaming` in /v1/models means the pack can stream; it does only when it must or an SSD budget is set.
  const streamsExperts = (m) => !!(m.streaming_required || m.memory_budget_gb || m.weight_budget_gb || m.ssd_budget_gb);

  // Why the last load failed: the server's own answer for a failed model, else this session's note of a refusal.
  const loadError = (m) => m.state === "error" ? loadFailureText(m.error ?? "") : modelStore.failed.get(m.id)?.message ?? "";
  const readyIdsOf = () => {
    const ids = [];
    for (const x of modelStore.list) if (x.state === "ready") ids.push(x.id);
    return ids;
  };
  const evictNote = (m, readyIds = null) => {
    const ids = readyIds ?? readyIdsOf();
    return adminLoadPreviewNote(A.previews.get(m.id), ids.filter((id) => id !== m.id));
  };
  function metaOf(m, specs = null, savedN = null) {
    const failed = loadError(m), n = savedN ?? savedCount(m, specs), ready = m.state === "ready" && !!m.bytes_resident, streams = streamsExperts(m);
    const phrase = A.deleting.has(m.id) ? "Deleting…" : modelStore.pending.has(m.id) || m.state === "loading" ? "Loading…" : m.state === "error" || (failed && m.state === "unloaded") ? `Load failed${failed && m.id !== A.sel ? ` · ${failed.split("\n")[0].slice(0, 60)}` : ""}` : !ready && streams ? "runs partly from SSD" : n ? `${n} saved` : "";
    return [adminSizeLine(ready ? m.bytes_resident : m.bytes_on_disk, fullSizeOf(m), !ready && streams), phrase].filter(Boolean).join(" · ");
  }
  const modelsListFilterSeg = UI?.SegmentedControl?.create({
    label: "Filter installed models", size: "xs", full: true, value: "all",
    options: [{ value: "all", label: "All" }, { value: "ready", label: "Loaded" }, { value: "updates", label: "Updates" }],
    onChange: (v) => { A.listFilter = v; renderModels(); },
  });
  if (modelsListFilterSeg && q("modelsListFilterHost")) q("modelsListFilterHost").replaceChildren(modelsListFilterSeg.el);

  function syncRowEditDot(id, dirty) {
    const list = q("modelsList");
    if (!list || !id) return;
    const row = list.querySelector(`.row[data-id="${CSS.escape(id)}"]`);
    if (!row) return;
    const dot = row.querySelector(".edit-dot");
    if (Boolean(dot) === Boolean(dirty)) return;
    if (dirty) {
      const main = row.querySelector(".main");
      const el = h("span", { class: "edit-dot", title: "Unsaved changes" });
      if (main && main.nextSibling) row.insertBefore(el, main.nextSibling);
      else row.appendChild(el);
    } else {
      dot.remove();
    }
  }

  function renderList(rows) {
    const list = q("modelsList");
    setHidden(q("modelsFilterBox"), rows.length <= 6);
    if (rows.length <= 6 && q("modelsFilter").value) q("modelsFilter").value = "";
    const hasFilterBar = rows.length > 1;
    setHidden(q("modelsListFilterBar"), !hasFilterBar);
    if (!hasFilterBar && A.listFilter !== "all") {
      A.listFilter = "all";
      modelsListFilterSeg?.setValue("all", { silent: true });
    }
    const filter = q("modelsFilter").value.trim().toLowerCase();
    q("modelsFilter").placeholder = `Filter ${rows.length} models`;
    const hasUpdate = (m) => Boolean(m.meta?.pack_update || loopMeta(m)?.update_available);
    const shown = SM.filterInstalledModels(rows, { query: filter, filter: A.listFilter, isLoaded, hasUpdate }).sort((a, b) => a.id.localeCompare(b.id));
    const live = shown.filter(isLoaded);
    const recent = !rows.some(isLoaded) ? shown.find((m) => m.id === modelStore.lastLoaded()) ?? null : null;
    const top = live.length ? live : recent ? [recent] : [];
    const topSet = new Set(top);
    const topLabel = live.length ? "Loaded" : "Last loaded";
    const both = top.length > 0 && top.length < shown.length;
    const readyIds = readyIdsOf();
    const rowData = new Map();
    const stateList = [];
    for (const m of shown) {
      const sp = specsOf(m);
      const dot = dotOf(m);
      const saved = savedCount(m, sp);
      const meta = metaOf(m, sp, saved);
      const dirty = isDirty(m, sp);
      const reload = needsReload(m, sp);
      const update = hasUpdate(m);
      const pending = modelStore.pending.has(m.id);
      const deleting = A.deleting.has(m.id);
      const evict = evictNote(m, readyIds);
      rowData.set(m, { dot, meta, dirty, reload, update, saved, pending, deleting, evict });
      stateList.push([m.id, dot, meta, m.id === A.sel, reload, update, saved, m.state, pending, deleting, evict]);
    }
    const roots = rootsInUse(A.settings?.server.models_dir ?? { boot_roots: [] }).join(", ") || "the models folder";
    const item = (m) => {
      const d = rowData.get(m);
      const canLoad = (m.state === "unloaded" || m.state === "error") && !d.pending && !d.deleting;
      const open = (e) => { if (e.metaKey || e.ctrlKey || e.shiftKey) return; e.preventDefault(); trySelect(m.id); };
      const pills = [];
      if (d.reload) pills.push(UI.StatusPill.create({ label: "Reload", tone: "warn" }).el);
      if (d.update) pills.push(UI.StatusPill.create({ label: "Update", tone: "accent" }).el);
      return h("div", { class: `row${m.id === A.sel ? " selected" : ""}`, role: "listitem", "data-id": m.id, onclick: (e) => { if (e.target === e.currentTarget) trySelect(m.id); } },
        h("span", { class: `dot ${d.dot}` }), h("a", { class: "main", href: `/models#${encodeURIComponent(m.id)}`, "aria-current": m.id === A.sel ? "true" : null, onclick: open, onkeydown: (e) => { if (e.key === " ") open(e); } }, h("div", { class: "name", text: m.id }), h("div", { class: `meta${m.state === "error" && !d.pending ? " err" : ""}`, text: d.meta }), pills.length ? h("div", { class: "pills" }, ...pills) : null),
        d.dirty ? h("span", { class: "edit-dot", title: "Unsaved changes" }) : null,
        canLoad ? h("button", { class: "btn sm", type: "button", text: "Load", title: d.evict || null, onclick: (e) => { e.stopPropagation(); modelStore.act(m.id, "load"); } }) : null);
    };
    const group = (t) => h("div", { class: "group-l", text: t });
    const at = document.activeElement, held = list.contains(at) ? { id: at.closest(".row")?.dataset.id, button: at.tagName === "BUTTON" } : null;
    const prevSig = list.dataset.sig;
    const nextSig = JSON.stringify([stateList, top.map((m) => m.id), topLabel, both, rows.length, roots, A.listFilter]);
    fill(list, nextSig, () => shown.length
      ? [...(both ? [group(topLabel)] : []), ...top.map(item), ...(both ? [group("On disk")] : []), ...shown.filter((m) => !topSet.has(m)).map(item)]
      : [h("div", { class: "empty" }, h("span", { text: rows.length ? "No model matches the filter." : `No models in ${roots}. Download a pack, or put a pack folder there.` }),
        ...(rows.length ? [] : [" ", h("button", { class: "btn sm primary", type: "button", text: "See available packs", onclick: () => q("modelsTabAvailable").click() }), " ", ...(A.settings?.server.models_dir.locked ? [] : [h("button", { class: "btn sm", type: "button", text: "Choose folder…", onclick: pickModelsDir })])]))]);
    if (prevSig === nextSig) {
      for (const m of shown) syncRowEditDot(m.id, rowData.get(m).dirty);
    }
    if (held?.id && !list.contains(document.activeElement)) {
      const r = list.querySelector(`[data-id="${CSS.escape(held.id)}"]`);
      ((held.button ? r?.querySelector("button") : null) ?? r?.querySelector(".main"))?.focus();
    }
  }
  q("modelsList").addEventListener("keydown", (e) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const rows = [...q("modelsList").querySelectorAll(".row .main")], at = rows.indexOf(e.target.closest(".main"));
    if (at < 0) return;
    e.preventDefault();
    rows[e.key === "Home" ? 0 : e.key === "End" ? rows.length - 1 : Math.max(0, Math.min(rows.length - 1, at + (e.key === "ArrowDown" ? 1 : -1)))].focus();
  });

  async function leaveOk() {
    const cur = A.sel;
    if (!cur || !isDirty(cur)) return true;
    const n = dirtyKeys(cur).length;
    const ok = await confirmAction({ title: `Discard unsaved changes to ${cur}?`, body: `${n} unsaved change${n === 1 ? "" : "s"} will be lost.`, confirm: "Discard", cancel: "Keep editing" });
    if (ok) {
      Object.assign(per(cur), { texts: {}, errors: {}, refused: {}, badInput: {}, saveError: "" });
      if (A.form?.id === cur) for (const S of A.form.sets.values()) controlInput(S.control)?.removeAttribute?.("aria-invalid");
      syncRowEditDot(cur, false);
    }
    return ok;
  }
  async function trySelect(id) {
    if (id !== A.sel && !(await leaveOk())) return;
    history.pushState(null, "", `/models#${encodeURIComponent(id)}`);
    renderAll();
    if (selLoaded() && !A.cache) refresh();
    else if (selLoaded()) refreshModelProps(id);
  }
  // With no model in the URL a wide screen opens one, and keeps it: a load elsewhere never moves it under an edit.
  function selectionNow(rows) {
    const want = hashId();
    if (want) return rows.some((m) => m.id === want) ? want : null;
    if (!wide() || !rows.length) return null;
    if (!rows.some((m) => m.id === A.auto)) {
      const last = modelStore.lastLoaded();
      A.auto = (rows.find((m) => m.state === "ready") ?? rows.find((m) => m.id === last) ?? rows.slice().sort((a, b) => a.id.localeCompare(b.id))[0]).id;
    }
    return A.auto;
  }
  // Back, Forward and a typed hash. Until the leave prompt is answered the old model stays on screen.
  async function onNav() {
    if (A.view !== "models" || A.leaving || !location.pathname.startsWith("/models")) return;
    A.auto = null;
    if (A.sel && selectionNow(rowsOf()) !== A.sel && isDirty(A.sel)) {
      A.leaving = true;
      const ok = await leaveOk();
      A.leaving = false;
      if (!ok) history.replaceState(null, "", `/models#${encodeURIComponent(A.sel)}`);
    }
    renderAll();
    if (selLoaded() && !A.cache) refresh();
    else if (selLoaded() && A.sel) refreshModelProps(A.sel);
  }
  window.addEventListener("popstate", onNav);
  window.addEventListener("hashchange", onNav);
  window.addEventListener("beforeunload", (e) => { if ([...A.per.keys()].some((id) => isDirty(id))) e.preventDefault(); });
  // Leaving the Models tab by the top bar, or for its Available list, asks first when the open model has unsaved edits.
  document.addEventListener("click", async (e) => {
    const link = e.target.closest?.("#navChat, #navDashboard, #navSettings, #navBoard, #modelsTabAvailable, #serverDot");
    if (!link || A.passNav || A.view !== "models" || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || !isDirty(A.sel)) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (!(await leaveOk())) return;
    A.passNav = true;
    link.click();
    A.passNav = false;
  }, true);
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || A.view !== "models" || !A.deleteConfirm) return;
    if (document.querySelector("dialog[open]") || $("tip")?.classList.contains("show")) return;
    const targetId = A.deleteConfirm;
    const inDetail = q("modelsDetail")?.contains(document.activeElement);
    A.deleteConfirm = null;
    if (A.form?.id === targetId) {
      patchDetail(info(targetId));
      if (inDetail) A.form.actions.querySelector('[data-action="delete-model"]')?.focus();
    }
  });
  q("modelsFilter").addEventListener("input", () => renderModels());
  async function backToList() {
    if (!(await leaveOk())) return;
    history.pushState(null, "", "/models");
    renderAll();
  }
  q("modelsBack").addEventListener("click", backToList);
  q("modelsRescan").addEventListener("click", rescan);
  async function rescan(event) {
    const btn = event?.currentTarget?.tagName === "BUTTON" ? event.currentTarget : q("modelsRescan");
    await withBusy(btn, "Rescanning…", async () => {
      try {
        const r = await postJson("/v1/models/rescan", {});
        const n = (k, word) => `${k} ${word} model${k === 1 ? "" : "s"}`;
        const parts = [r.added ? n(r.added, "new") : "", r.removed ? `${r.removed} removed (folder gone)` : ""].filter(Boolean);
        toast(parts.length ? parts.join(", ") : "No changes");
        await invalidate({ models: true, settings: true, failures: true });
      } catch (e) { failToast("Rescan", e); }
    });
  }

  // The models folder: picked from the server's folders, saved at once, then rescanned. "Use the default" clears it.
  function pickModelsDir() {
    const d = A.settings?.server.models_dir;
    if (!d || d.locked) return;
    openFolderPicker({
      title: "Models folder",
      text: "sushi reads models from this folder and saves new downloads into it. Choosing one rescans at once.",
      start: d.file || d.default, typed: true,
      alt: d.file ? { label: "Use the default folder" } : null,
      choose: async (path) => {
        let r;
        try { r = await postJson("/v1/settings", { server: { models_dir: path } }); } catch (e) { throw new Error(folderSentence(adminErrorText(e).replace(/^models_dir: /, ""))); }
        toast(typeof r.applied?.models_dir === "string" && r.applied.models_dir ? sentence(r.applied.models_dir) : path ? "Saved. Rescanning the folder." : "Back to the default folder.");
        await invalidate({ models: true, settings: true, failures: true });
      },
    });
  }
  q("modelsDirChange").addEventListener("click", pickModelsDir);
  q("modelsHfCache").addEventListener("click", () => {
    const hf = A.settings?.server.hf_cache, btn = q("modelsHfCache");
    if (!hf || hf.locked || A.savingServer.has("hf_cache") || btn.getAttribute("aria-busy") === "true") return;
    const on = !!(hf.file ?? hf.default);
    saveServer("hf_cache", !on, on ? "Hugging Face cache turned off." : "Hugging Face cache turned on.", btn, on ? "Turning off…" : "Scanning…");
  });

  function renderModels({ settingsSeq = 0 } = {}) {
    if (!A.settings && !modelStore.list.length) return;
    const rows = rowsOf(), sel = A.leaving ? A.sel : selectionNow(rows);
    pruneModelProps(rows);
    syncLoopWatch(rows, settingsSeq);
    if (sel !== A.sel) { A.sel = sel; A.deleteConfirm = null; destroyForm(A.form); A.form = null; }
    if (A.deleteConfirm && !info(A.deleteConfirm)) A.deleteConfirm = null;
    const dir = A.settings?.server.models_dir, hf = A.settings?.server.hf_cache;
    setText(q("modelsDir"), dir ? rootsInUse(dir).join(", ") : "");
    q("modelsDir").dataset.tip = !dir ? "" : dir.locked ? "Set by --model-dir at launch. Start sushi without it to change it here." : dir.file ? `Chosen here; the default is ${dir.default}.` : "The default models folder.";
    setHidden(q("modelsDirChange"), !dir || dir.locked);
    const hfBtn = q("modelsHfCache");
    setHidden(hfBtn, !hf);
    if (hf) {
      const hfOn = hf.locked ? !isOff(hf.flag ?? "") : !!(hf.file ?? hf.default);
      const busy = hfBtn.getAttribute("aria-busy") === "true";
      if (!busy) setText(hfBtn, hfOn ? "HF cache: On" : "+ HF cache");
      hfBtn.setAttribute("aria-pressed", String(hfOn));
      // Use aria-disabled when locked by --hf-cache so hover and keyboard focus still open the lock tooltip.
      hfBtn.disabled = busy;
      if (hf.locked) hfBtn.setAttribute("aria-disabled", "true"); else hfBtn.removeAttribute("aria-disabled");
      hfBtn.dataset.tip = hf.locked ? flagHelp("hf_cache", hf.flag)
        : hfOn ? `Discovering models from ${hf.path || "the Hugging Face Hub cache"} (read-only). Click to turn off.`
        : `Also discover models already downloaded into ${hf.path || "the Hugging Face Hub cache"} (read-only). Rescans at once.`;
    }
    const hasHash = A.leaving ? !!A.sel : !!hashId(), phoneDetail = hasHash && !wide();
    q("modelsMd").classList.toggle("detail-open", hasHash);
    q("modelsMd").classList.toggle("none", !rows.length);
    setHidden(q("modelsBack"), !phoneDetail);
    setHidden(q("modelsRescan"), phoneDetail);
    setHidden(q("modelsDirLine"), phoneDetail);
    setHidden(q("modelsTabs"), phoneDetail);
    setText(q("modelsTitle"), "Models");
    renderList(rows);
    // A model the filter hides has no detail, unless it holds unsaved edits.
    const filter = q("modelsFilter").value.trim().toLowerCase();
    const hasUpdate = (x) => Boolean(x.meta?.pack_update || loopMeta(x)?.update_available);
    const listShown = new Set(SM.filterInstalledModels(rows, { query: filter, filter: A.listFilter, isLoaded, hasUpdate }).map((x) => x.id));
    const selRow = info(A.sel);
    const m = selRow && (listShown.has(selRow.id) || isDirty(selRow)) ? selRow : null;
    if (!m) {
      destroyForm(A.form);
      A.form = null;
      const curHash = hashId();
      const gone = A.leaving || A.deleting.has(curHash) || rows.some((x) => x.id === curHash) ? "" : curHash;
      fill(q("modelsDetail"), `gone:${gone}`, () => gone ? [h("div", { class: "empty" }, h("span", { text: `Model ${gone} was not found.` }), " ", h("button", { class: "btn sm", type: "button", text: "Back to Models", onclick: backToList }))] : []);
      return;
    }
    if (!A.form || A.form.id !== m.id) buildDetail(m);
    patchDetail(m);
  }

  // The server's sentence for when a setting takes effect, as one word.
  const whenOf = (applies) => /at once/.test(applies) ? "Now" : /next[- ]start|until a start/.test(applies) ? "Next start" : "Next load";
  const BADGE_TIP = { "Set at launch": "Fixed by an option sushi was started with. Start sushi without that option to change it here.",
    "Locked by --mcp-root": "Fixed by --mcp-root at launch. Start sushi without --mcp-root to change it here.",
    Saved: "A value of your own is saved here; without it the default applies.", Now: "Takes effect as soon as you save.",
    "Next load": "Takes effect the next time the model loads. If it is loaded now, Reload it.", "Next start": "Takes effect the next time sushi starts." };
  const BADGE_TERM = { "Set at launch": "launch flag", "Locked by --mcp-root": "--mcp-root launch flag", Saved: "value saved in model-settings.json", Now: "applied live", "Next load": "applied at model load", "Next start": "applied at server start" };
  const badge = (cls, text, ...kids) => {
    const tone = cls === "flag" ? "warn" : cls === "saved" ? "info" : cls === "live" ? "ok" : "neutral";
    return h("span", { class: `badge ui-pill ${cls}`.trim(), tabindex: "0", "data-ui": "status-pill", "data-tone": tone, "data-tip": BADGE_TIP[text], "data-term": BADGE_TERM[text] }, ...kids, text);
  };
  function badges(node, st, applies, flagLabel = "Set at launch") {
    const sig = `${st.locked}|${st.file != null}|${applies}|${flagLabel}`;
    fill(node, sig, () => [...(st.locked ? [badge("flag", flagLabel, icon("lock", 11))] : st.file != null ? [badge("saved", "Saved")] : []),
      ...(applies && !st.locked ? [badge(/at once/.test(applies) ? "live" : "", whenOf(applies))] : [])]);
  }
  function setRow(key, label, forId, tip, term) {
    const badgeEl = h("span", { class: "badges" }), help = h("div", { class: "help ui-field-help" }), ctl = h("div", { class: "ctl ui-field-ctl" }), hint = h("div", { class: "hint ui-field-hint" }), bad = h("div", { class: "bad ui-field-err", role: "alert" });
    const name = { class: "tip-u", tabindex: "0", "data-tip": tip, "data-term": term, text: label };
    const row = h("div", {
      class: "set ui-field ui-field-row",
      "data-ui": "field-row",
      "data-key": key,
      "data-name": key,
      "data-layout": "row",
      "data-source": "default",
      "data-apply-mode": "next-load",
      "data-dirty": "false",
      "data-invalid": "false",
      "data-locked": "false",
    }, h("div", { class: "lab ui-field-lab" }, forId ? h("label", { for: forId, ...name }) : h("span", name), badgeEl), help, ctl);
    return { row, badge: badgeEl, help, ctl, hint, bad };
  }
  // Keys whose bool control is a checkbox rather than the Default/On/Off segments.
  // Maps key -> { inlineLabel, defaultOn }.
  const CHECKBOX_KEYS = {
    vision_dynamic: { inlineLabel: "Load vision tower on demand", defaultOn: false },
  };
  // Keys whose choice control is a horizontal segmented button bar rather than a dropdown.
  const SEGMENTED_KEYS = ["expert_cache_bias"];
  // Number keys rendered as `<input type="number">` with an explicit step attribute.
  const STEP_KEYS = { loop_cd_omega: "0.05", loop_exit_cos: "0.1", temperature: "0.05", top_p: "0.05" };
  // A control for one key: a checkbox, segmented Default/On/Off, a select, or a text box. `lock` disables it (showing the
  // launch flag's value when it has one); `allow` limits a select to the choices this model supports.
  function control(spec, onChange) {
    const key = spec.name, label = KEY[key][0];
    if (spec.type === "bool" && Object.prototype.hasOwnProperty.call(CHECKBOX_KEYS, key)) {
      const cfg = CHECKBOX_KEYS[key];
      let cur = "", saved = "", defOn = Boolean(cfg.defaultOn), locked = false, lockFlag;
      const checkedOf = (v) => (v === "true" ? true : v === "false" ? false : defOn);
      const paint = () => { box.checked = locked && lockFlag !== undefined ? !isOff(lockFlag) : checkedOf(cur); };
      const box = h("input", {
        type: "checkbox",
        id: `set-${key}`,
        onchange: () => {
          const want = box.checked;
          cur = want === defOn ? (saved === String(want) ? saved : "") : String(want);
          onChange();
        },
      });
      const inlineLabel = h("label", { for: `set-${key}`, text: cfg.inlineLabel });
      const node = h("div", { class: "chk" }, box, inlineLabel);
      paint();
      return {
        node,
        input: box,
        get: () => cur,
        set: (v) => { cur = v; paint(); },
        saved: (v) => { saved = v; },
        defaultBool: (on) => { defOn = Boolean(on); paint(); },
        focused: () => document.activeElement === box,
        def: () => {},
        lock: (on, flag) => {
          locked = Boolean(on);
          lockFlag = flag;
          box.disabled = locked;
          node.classList.toggle("locked", locked);
          paint();
        },
      };
    }
    const rows = key === "engram_cache_rows", scales = key === "engram_resident_scales";
    if (rows) {
      const names = [["", "Auto"], ...spec.choices.map((v) => [v, v === "off" ? "Off" : v])];
      const opts = names.map(([v, text]) => h("option", { value: v, text }));
      const node = h("select", { "aria-label": label, onchange: () => onChange() }, ...opts);
      const extra = h("option", { value: "\0" });
      let lockedFlag;
      return {
        node,
        get: () => node.value,
        badInput: () => false,
        focused: () => document.activeElement === node,
        def: () => {},
        set: (v) => {
          if (v && ![...node.options].some((o) => o.value === v)) node.append(h("option", { value: v, text: `${v} (not valid)`, disabled: true }));
          node.value = v;
        },
        lock: (on, flag) => {
          node.disabled = on;
          if (!on) { lockedFlag = undefined; extra.remove(); return; }
          lockedFlag = flag;
          if (flag === undefined) return;
          setText(extra, flagShown(spec, flag));
          if (extra.parentNode !== node) node.append(extra);
          node.value = "\0";
        },
        costs: (limits, mode) => {
          const lim = limits?.[key], meta = limits?.engram_resident_scales;
          const auto = (v) => limits.engram_cache_rows?.auto_scales?.[v] ?? meta?.auto_on;
          const labelFor = (v, title) => {
            const resident = mode ? !isOff(mode) : auto(v);
            const bill = (!resident && lim?.disk_bytes) || lim?.bytes;
            return adminRamLabel(title, bill?.[v || "auto"]);
          };
          opts.forEach((opt, i) => {
            const [v, title] = names[i];
            const excluded = !!(v && lim?.choices && !lim.choices.includes(v));
            setHidden(opt, excluded);
            opt.disabled = excluded;
            setText(opt, excluded ? `${title} (not for this model)` : labelFor(v, title));
          });
          if (lockedFlag !== undefined && extra.parentNode === node) {
            const fk = lockedFlag === "auto" ? "" : adminFileText(lockedFlag, key);
            const hit = names.find(([v]) => v === fk);
            setText(extra, hit ? labelFor(hit[0], hit[1]) : flagShown(spec, lockedFlag));
          }
        },
      };
    }
    if (key === "ssd_prefetch") {
      let locked = false;
      const input = h("input", {
        type: "text",
        inputmode: "numeric",
        autocomplete: "off",
        placeholder: "Default (0)",
        "aria-label": label,
        oninput: () => { syncAuto(); onChange(); },
      });
      const autoBtn = h("button", {
        type: "button",
        class: "btn sm",
        text: "Auto",
        "aria-pressed": "false",
        onclick: () => {
          if (locked) return;
          input.value = input.value.trim() === "auto" ? "" : "auto";
          syncAuto();
          onChange();
        },
      });
      const syncAuto = () => {
        autoBtn.setAttribute("aria-pressed", String(input.value.trim() === "auto"));
      };
      const node = h("div", { class: "row-in" }, input, autoBtn);
      return {
        node,
        input,
        get: () => input.value,
        badInput: () => false,
        focused: () => document.activeElement === input,
        def: (t) => { if (input.placeholder !== t) input.placeholder = t; },
        set: (v) => { input.value = v; syncAuto(); },
        lock: (on, flag) => {
          locked = on;
          input.disabled = on;
          autoBtn.disabled = on;
          if (on && flag !== undefined) input.value = flagShown(spec, flag);
          syncAuto();
        },
      };
    }
    if (spec.type === "bool") {
      const names = [["", "Auto"], ["true", "On"], ["false", "Off"]];
      let cur = "";
      const paint = (v) => btns.forEach((b, i) => b.setAttribute("aria-pressed", String(names[i][0] === v)));
      const btns = names.map(([v, text]) => h("button", { type: "button", text, onclick: () => { cur = v; paint(v); onChange(); } }));
      const node = h("div", { class: scales ? "seg engram" : "tri", role: "group", "aria-label": label }, ...btns);
      return { node, get: () => cur, set: (v) => { cur = v; paint(v); }, focused: () => false,
        def: (t) => { if (!scales) setText(btns[0], t); },
        lock(on, flag) {
          btns.forEach((b) => { b.disabled = on; });
          paint(!on || flag === undefined ? cur : flag === "auto" ? "" : isOff(flag) ? "false" : "true");
        },
        costs: scales ? (limits, _mode, cap) => {
          const meta = limits?.engram_resident_scales;
          const auto = (v) => limits.engram_cache_rows?.auto_scales?.[v] ?? meta?.auto_on;
          const bill = { auto: auto(cap) ? meta?.on_bytes : 0, true: meta?.on_bytes, false: 0 };
          btns.forEach((b, i) => {
            const [v, title] = names[i];
            setText(b, adminRamLabel(title, bill[v || "auto"]));
          });
        } : null };
    }
    if (spec.type === "choice" && SEGMENTED_KEYS.includes(key)) {
      const names = spec.choices.map((c) => [c, choiceLabel(key, c)]);
      let cur = "", saved = "", locked = false, lockFlag;
      const active = (v) => (v === "" || v === "0" ? "off" : v);
      const paint = (v = locked && lockFlag !== undefined ? lockFlag : cur) => {
        const shown = active(v);
        btns.forEach((b, i) => b.setAttribute("aria-pressed", String(!b.hidden && names[i][0] === shown)));
      };
      const btns = names.map(([v, t]) => h("button", { type: "button", text: t, onclick: () => { cur = v === "off" && saved === "" ? "" : v; paint(); onChange(); } }));
      paint();
      const grp = h("div", { class: "seg", role: "group", "aria-label": label }, ...btns);
      return { node: grp, get: () => cur, set: (v) => { cur = v; paint(); }, saved: (v) => { saved = v; }, focused: () => false,
        def: () => {},
        lock: (on, flag) => { locked = on; lockFlag = flag; grp.classList.toggle("locked", on); btns.forEach((b) => { b.disabled = on; }); paint(); },
        allow: (list) => { btns.forEach((b, i) => setHidden(b, !!(list && !list.includes(names[i][0])))); paint(); } };
    }
    const choice = spec.type === "choice", step = STEP_KEYS[key], uiSpec = adminUiSpec(spec);
    const node = choice ? h("select", { "aria-label": label, onchange: () => onChange() }, h("option", { value: "", text: "Default" }), ...spec.choices.map((c) => h("option", { value: c, text: choiceLabel(key, c) })))
      : step ? h("input", { type: "number", min: String(uiSpec.min), max: String(uiSpec.max), step, inputmode: "decimal", autocomplete: "off", placeholder: "Default", "aria-label": label, oninput: () => onChange() })
      : h("input", { type: "text", inputmode: spec.type === "int" ? "numeric" : "decimal", autocomplete: "off", placeholder: "Default", "aria-label": label, oninput: () => onChange() });
    const extra = h("option", { value: "\0" });
    return { node, get: () => node.value, badInput: () => !!node.validity?.badInput, focused: () => document.activeElement === node,
      def: (t) => { if (choice) setText(node.options[0], t); else if (node.placeholder !== t) node.placeholder = t; },
      bounds: (sp) => { if (step) { const u = adminUiSpec(sp); node.min = String(u.min); node.max = String(u.max); } },
      set: (v) => { if (choice && v && ![...node.options].some((o) => o.value === v)) node.append(h("option", { value: v, text: `${v} (not valid)`, disabled: true })); node.value = v; },
      lock: (on, flag) => {
        node.disabled = on;
        if (!on) { extra.remove(); return; }
        if (flag === undefined) return;
        if (!choice) { node.value = flagShown(spec, flag); return; }
        setText(extra, flagShown(spec, flag));
        if (extra.parentNode !== node) node.append(extra);
        node.value = "\0";
      },
      allow: (list) => { if (choice) for (const o of node.options) if (o.value && o.value !== "\0") { const ok = !list || list.includes(o.value), t = choiceLabel(key, o.value) + (ok ? "" : " (not for this model)"); o.disabled = !ok; if (o.textContent !== t) o.textContent = t; } } };
  }
  const BUDGET_KEYS = ["memory_budget_gb", "weight_budget_gb", "ssd_budget_gb"];
  const BUDGET_KEY_SET = new Set(BUDGET_KEYS);
  const controlInput = (c) => c?.input ?? (c?.node?.tagName === "INPUT" ? c.node : null);
  function singleFieldProblem(S, m, text, badIn) {
    const key = S.spec.name;
    const problem = (S.spec.type === "choice" && !S.spec.allow_int) || S.spec.type === "bool" ? null : (badIn ? adminProblem(S.spec, "x") : adminProblem(S.spec, text));
    const uiMax = adminUiSpec(S.spec).max;
    return problem ? (!badIn && m.limits?.[key]?.max != null && Number(text) > uiMax ? m.limits[key].why || `This model's maximum is ${uiMax}.` : problem) : "";
  }
  function parseBudgetVal(raw) {
    const s = String(raw ?? "").trim();
    if (!s || /^off$/i.test(s)) return null;
    if (!/^\d+(?:\.\d+)?$/.test(s)) return null;
    const n = Number(s);
    return Number.isFinite(n) && n > 0 ? n : null;
  }
  function syncBudgetErrors(F, m) {
    if (!F || !m) return;
    const P = per(F.id);
    const isLocked = (k) => Boolean(m.settings[k]?.locked);
    const isHardDisabled = (k) => Boolean(!isLocked(k) && m.limits?.[k]?.disabled);
    const isDisabled = (k) => Boolean(!isLocked(k) && whyDisabled(m, k));
    const isEditable = (k) => F.sets.has(k) && !isLocked(k) && !isDisabled(k);
    const isCross = (k) => isLocked(k) && (
      (k === "ssd_budget_gb" && SM.isCrossLockedSsdFlag(m.settings[k]?.flag)) ||
      (k === "weight_budget_gb" && SM.isCrossLockedWeightFlag(m.settings[k]?.flag))
    );
    const effRaw = (k) => {
      if (isCross(k)) return "";
      if (isLocked(k)) return String(m.settings[k]?.flag ?? "");
      if (k === "ssd_budget_gb") {
        if (isHardDisabled(k)) return "";
        if (k in P.texts) return String(P.texts[k] ?? "");
        const fileText = adminFileText(m.settings[k]?.file, k);
        if (fileText !== "") return fileText;
        return isDisabled(k) ? "" : fileText;
      }
      if (isDisabled(k)) return "";
      if (k in P.texts) return String(P.texts[k] ?? "");
      return adminFileText(m.settings[k]?.file, k);
    };
    const singleErr = {};
    for (const k of BUDGET_KEYS) {
      const S = F.sets.get(k);
      singleErr[k] = S && (k in P.texts) ? singleFieldProblem(S, m, P.texts[k], !!P.badInput[k]) : "";
    }
    const crossErr = {};
    const wtRaw = effRaw("weight_budget_gb").trim();
    const ssdRaw = effRaw("ssd_budget_gb").trim();
    const memRaw = effRaw("memory_budget_gb").trim();
    const wtActive = wtRaw !== "" && !singleErr.weight_budget_gb && parseBudgetVal(wtRaw) != null;
    const ssdActive = ssdRaw !== "" && !singleErr.ssd_budget_gb && parseBudgetVal(ssdRaw) != null;
    const memNum = !singleErr.memory_budget_gb ? parseBudgetVal(memRaw) : null;
    const wtNum = wtActive ? parseBudgetVal(wtRaw) : null;
    const ssdNum = ssdActive ? parseBudgetVal(ssdRaw) : null;
    // Rule 1: weight_budget_gb and ssd_budget_gb cannot both be set.
    if (wtActive && ssdActive) {
      const dupMsg = "weight_budget_gb and ssd_budget_gb cannot both be set. Clear ssd_budget_gb and keep weight_budget_gb.";
      if (isEditable("ssd_budget_gb")) crossErr.ssd_budget_gb = dupMsg;
      if (isEditable("weight_budget_gb")) crossErr.weight_budget_gb = dupMsg;
    } else {
      // Rule 2: effective weight budget cannot exceed effective memory budget (W <= M).
      const effW = wtNum != null ? wtNum : ssdNum;
      const effWKey = wtNum != null ? "weight_budget_gb" : "ssd_budget_gb";
      if (memNum != null && effW != null && effW > memNum + 1e-6) {
        if (isEditable(effWKey)) {
          crossErr[effWKey] = isLocked("memory_budget_gb")
            ? `Weight budget (GiB) cannot exceed Memory budget (GiB) locked at ${memNum} GiB.`
            : `Weight budget (GiB) cannot exceed Memory budget (GiB) (${memNum} GiB). Lower Weight budget or raise Memory budget.`;
        } else if (isEditable("memory_budget_gb")) {
          crossErr.memory_budget_gb = isLocked(effWKey)
            ? `Memory budget (GiB) cannot be below Weight budget (GiB) locked at ${effW} GiB.`
            : `Memory budget (GiB) cannot be below Weight budget (GiB) (${effW} GiB). Raise Memory budget or lower Weight budget.`;
        }
      }
    }
    for (const k of BUDGET_KEYS) {
      const S = F.sets.get(k);
      const msg = singleErr[k] || crossErr[k] || "";
      if (msg || k in P.texts) P.errors[k] = msg;
      else delete P.errors[k];
      if (S?.control?.node?.tagName === "INPUT") S.control.node.setAttribute("aria-invalid", String(!!msg));
    }
  }
  function validateSet(F, S, m) {
    const key = S.spec.name, P = per(F.id);
    if (BUDGET_KEY_SET.has(key)) {
      syncBudgetErrors(F, m);
      return;
    }
    if (!(key in P.texts)) return;
    P.errors[key] = singleFieldProblem(S, m, P.texts[key], !!P.badInput[key]);
    controlInput(S.control)?.setAttribute("aria-invalid", String(!!P.errors[key]));
  }
  function makeSet(F, spec) {
    const key = spec.name, S = { spec, ...setRow(key, KEY[key][0], null, KEY[key][3], keyTerm(key)) };
    const onChange = () => {
      const P = per(F.id), m = info(F.id), text = S.control.get(), badIn = !!S.control.badInput?.();
      P.texts[key] = text;
      P.badInput[key] = badIn;
      adminEdited(P, key);
      validateSet(F, S, m);
      patchDetail(m);
    };
    S.control = control(spec, onChange);
    S.remove = h("button", { class: "btn sm", type: "button", text: "Remove saved value", hidden: true, onclick: () => removeSaved(F, key) });
    S.ctl.append(S.control.node, S.hint, S.bad, S.remove);
    return S;
  }
  function visionMeta(m) {
    if (!m) return null;
    const p = m.state === "ready" ? A.props.get(m.id)?.settings?.vision : null;
    const v = m.vision ?? null;
    if (!p && !v) return null;
    return { ...(v ?? {}), ...(p ?? {}) };
  }
  function visionHeroState(m, P) {
    const vMeta = visionMeta(m);
    const hasImageMod = (m.input_modalities ?? []).includes("image");
    const hasVideoMod = (m.input_modalities ?? []).includes("video");
    const mediaWord = hasVideoMod ? "image/video" : "image";
    const textOnly = Boolean(m.limits?.vision?.disabled || m.limits?.vision_dynamic?.disabled);
    const isVisionCapable = !textOnly && Boolean(
      hasImageMod
      || (vMeta && (vMeta.mode === "dynamic" || vMeta.mode === "resident" || vMeta.mode === "off"))
      || ((m.keys ?? []).includes("vision") || m.settings?.vision?.file != null || m.settings?.vision?.flag != null)
    );
    if (!isVisionCapable) return { pill: null, fact: null };

    const attachBytes = Math.max(0, Number(vMeta?.attach_bytes) || Number(m.limits?.vision_dynamic?.attach_bytes) || 0);
    const towerBytes = Math.max(0, Number(vMeta?.tower_bytes) || 0);
    const attachStr = attachBytes > 0 ? adminBytes(attachBytes) : "";
    const towerStr = towerBytes > 0 ? adminBytes(towerBytes) : "";

    let mode = null;
    let attached = false;
    if (vMeta) {
      if (vMeta.mode === "dynamic" || vMeta.mode === "resident" || vMeta.mode === "off") {
        mode = vMeta.mode;
      } else if (vMeta.dynamic) {
        mode = "dynamic";
      } else if (vMeta.loaded === false) {
        mode = "off";
      } else {
        mode = "resident";
      }
      attached = Boolean(vMeta.attached);
    } else {
      const visionDefault = m.defaults?.vision !== undefined ? Boolean(m.defaults.vision) : hasImageMod;
      const dynLockedOn = Boolean(m.settings?.vision_dynamic?.locked && !isOff(m.settings.vision_dynamic.flag));
      const visionLockedOff = Boolean(m.settings?.vision?.locked && isOff(m.settings.vision.flag));
      const visionOn = visionLockedOff ? false : dynLockedOn ? true : SM.effectiveBool(m, "vision", P?.texts, visionDefault);
      if (!visionOn) {
        mode = "off";
      } else {
        const dynOn = SM.effectiveBool(m, "vision_dynamic", P?.texts, Boolean(m.defaults?.vision_dynamic));
        mode = dynOn ? "dynamic" : "resident";
      }
    }

    if (mode === "dynamic") {
      if (attached) {
        const sizePart = attachStr || towerStr;
        return {
          pill: ["Vision · Dynamic (active)", "info", null],
          fact: [
            sizePart ? `Dynamic vision (${sizePart} active)` : "Dynamic vision (active)",
            "Vision tower is currently attached in memory for an active image request and frees automatically when done.",
            "vision (mode: dynamic, attached: true, attach_bytes)",
          ],
        };
      }
      return {
        pill: ["Vision · Dynamic", "info", null],
        fact: [
          attachStr ? `Dynamic vision (0 B at rest, ${attachStr} on ${mediaWord})` : "Dynamic vision (0 B at rest)",
          `Vision tower stays on SSD (0 B in memory at rest) and attaches on demand when an uncached ${mediaWord} arrives.`,
          "vision (mode: dynamic, attached: false, attach_bytes)",
        ],
      };
    }
    if (mode === "off") {
      return {
        pill: null,
        fact: [
          "Vision off",
          "This model has a vision tower, but vision is currently disabled.",
          "vision (mode: off)",
        ],
      };
    }
    return {
      pill: ["Vision", "info", null],
      fact: [
        towerStr ? `Resident vision (${towerStr})` : "Resident vision",
        "Vision tower stays loaded in memory for instant image encoding.",
        "vision (mode: resident, input_modalities: image, tower_bytes)",
      ],
    };
  }
  function patchSet(F, S, m) {
    const key = S.spec.name, s = m.settings[key] ?? { file: null, flag: null, locked: false }, P = per(F.id), lim = m.limits?.[key];
    const locked = !!s.locked, why = locked ? "" : whyDisabled(m, key);
    // A key the model takes at one value only (an exclusive model's max_concurrent) shows that value, disabled —
    // unless a saved override exists, in which case keep the saved value and Remove button visible so it can be cleared.
    const fixed = !!lim && lim.max != null && lim.max > 0 && lim.max <= Math.max(1, S.spec.min);
    const fixedSaved = fixed && !locked && s.file != null;
    if (fixed && !fixedSaved) S.control.set(String(lim.max));
    const isLocked = locked || !!why || fixed;
    S.row.classList.toggle("locked", isLocked);
    if (S.control.defaultBool) {
      const defBool = m.defaults?.[key] ?? CHECKBOX_KEYS[key]?.defaultOn ?? false;
      S.control.defaultBool(defBool);
    }
    S.control.saved?.(adminFileText(s.file, key));
    if (!locked && (!fixed || fixedSaved) && !(key in P.texts) && !S.control.focused()) { const want = adminFileText(s.file, key); if (S.control.get() !== want || S.control.badInput?.()) S.control.set(want); }
    S.control.lock(isLocked, locked ? s.flag ?? "" : fixed && !fixedSaved ? String(lim.max) : undefined);
    S.control.allow?.(lim?.choices);
    if (S.control.costs) {
      const pick = k => m.settings[k]?.locked ? m.settings[k].flag : P.texts[k] ?? adminFileText(m.settings[k]?.file, k);
      const mode = pick("engram_resident_scales");
      S.control.costs(m.limits || {}, mode === "auto" ? "" : mode, pick("engram_cache_rows"));
    }
    S.control.def(defaultLabel(m, S.spec));
    let defaultHelp = KEY[key][1];
    if (key === "vision_dynamic") {
      const attachBytes = Math.max(0, Number(lim?.attach_bytes) || Number(visionMeta(m)?.attach_bytes) || 0);
      if (attachBytes > 0) {
        const mediaWord = (m.input_modalities ?? []).includes("video") ? "image or video" : "image";
        defaultHelp = `Loads the vision tower from SSD only when a request includes an ${mediaWord}, then frees it when done (~${adminBytes(attachBytes)} saved at rest).`;
      }
    }
    setText(S.help, locked ? (key === "yarn_factor" ? "The --config-overrides launch flag sets the RoPE or the window, and outranks this setting. Start sushi without it to change it here." : flagHelp(key, s.flag)) : why || (fixed && lim ? lim.why ?? "" : "") || defaultHelp);
    setHidden(S.remove, locked || (!why && !fixed) || s.file == null);
    S.remove.disabled = A.deleting.has(m.id) || Boolean(F.saving) || S.remove.getAttribute("aria-busy") === "true";
    const text = S.control.get(), saved = adminFileText(s.file, key), parsed = adminControlValue(S.spec, text, P.badInput[key]);
    const changed = !locked && !why && !fixed && key in P.texts && !(parsed.ok && adminSameAsFile(parsed, s.file));
    const hasErr = !!((P.errors[key] || P.refused[key]) && !why);
    const isDirtyRow = changed || hasErr;
    S.row.classList.toggle("dirty", isDirtyRow);
    const applyMode = SM.keyApplyMode(m, key, text);
    const showTiming = !locked && (applyMode === "now" || LOOP_KEYS.includes(key) || changed || modeNow() === "advanced");
    const appliesStr = showTiming ? (applyMode === "now" ? "applies at once" : (A.settings?.applies || "next load of the model")) : undefined;
    badges(S.badge, s, appliesStr);
    UI.patchData(S.row, "source", locked ? "flag" : s.file != null ? "file" : "default");
    UI.patchData(S.row, "applyMode", applyMode);
    UI.patchData(S.row, "dirty", String(isDirtyRow));
    UI.patchData(S.row, "invalid", String(hasErr));
    UI.patchData(S.row, "locked", String(isLocked));
    const cut = !S.control.costs && lim?.choices && S.spec.choices?.filter((c) => !lim.choices.includes(c)).map((c) => choiceLabel(key, c));
    let hint = fixedSaved ? (saved !== String(lim.max) ? `Saved value (${saved}) is capped at ${lim.max} while this model is fixed at ${lim.max}.` : `Saved value (${saved}) matches this model's fixed limit (${lim.max}).`)
      : (key === "ctx_size" || (key === "max_kv_tokens" && Number(text) > 0)) && text && !P.errors[key] ? `${adminTokens(Number(text))} tokens` : cut?.length && !locked && !why ? lim.why || `${cut.join(", ")} not available for this model.` : "";
    if (key === "yarn_factor" && !locked && !why) hint = ropeHint(m.rope, Number(text));
    if (key === "ssd_prefetch" && !locked && !why && !P.errors[key] && text.trim() === "auto") hint = "Adaptive (starts at 65%)";
    if (key === "engram_cache_rows" && !locked && !why && text && lim?.choices && !lim.choices.includes(text)) hint = `${choiceLabel(key, text)} is not available for this model; pick a supported size.`;
    if (key === "expert_cache_bias" && !locked && text !== "" && S.spec.choices && !S.spec.choices.includes(text)) hint = `Custom value (${text}); pick a preset to replace.`;
    if (key === "loop_depth" && !locked && !why) { const tp = loopMeta(m)?.trained_passes; if (tp && tp > 1) hint = `Trained for ${tp} passes`; }
    if (key === "loop_exit_cos" && !locked && !why && !P.errors[key] && text !== "") {
      const val = Number(text);
      if (val === 100) {
        hint = "Off (always runs all passes)";
      } else if (val < 100) {
        const depthText = "loop_depth" in P.texts ? P.texts.loop_depth : m.settings.loop_depth?.locked ? m.settings.loop_depth.flag : adminFileText(m.settings.loop_depth?.file);
        const l = loopMeta(m);
        const effDepth = depthText !== "" && Number(depthText) > 0 ? Number(depthText)
          : l?.default_depth > 1 ? Number(l.default_depth)
          : l?.trained_passes > 1 ? Number(l.trained_passes)
          : l?.active && l?.depth > 0 ? Number(l.depth)
          : null;
        hint = effDepth != null && effDepth < 3 ? "Inactive below pass depth 3" : "Active at pass depth ≥ 3";
      }
    }
    if (key === "ctx_size" && !P.errors[key]) {
      const ssd = SM.estimateKvOffloadSsd(m, P.texts, A.settings?.server);
      if (ssd) {
        const ssdNote = ssd.liveSpillBytes === 0
          ? `SSD KV offload: 0 B spill (fits RAM pool)`
          : ssd.fits
            ? `SSD KV offload: up to ${adminBytes(ssd.liveSpillBytes)} (${ssd.maxConcurrent}×${adminBytes(ssd.perReqBytes)}${ssd.availBytes != null ? `; ${adminBytes(ssd.availBytes)} free` : ""})`
            : `SSD KV offload needs ${adminBytes(ssd.liveSpillBytes)} for ${ssd.maxConcurrent}×${adminTokens(ssd.contextTokens)} ctx, only ${adminBytes(ssd.availBytes)} free (max ~${adminTokens(ssd.maxCtx)} ctx — load will be refused)`;
        const capNote = ssd.autoCapped ? `Context may auto-cap at ~${adminTokens(ssd.contextTokens)} tokens for SSD space` : "";
        hint = [hint, capNote, ssdNote].filter(Boolean).join(" · ");
      }
    }
    if (changed) hint = [hint, `was ${saved ? (PCT_KEYS[key] ? `${saved}%` : saved) : "Default"}`].filter(Boolean).join(" · ");
    setText(S.hint, hint);
    const ignored = s.invalid ? `The saved value ${JSON.stringify(s.invalid.value)} is not valid (expected ${s.invalid.expected}), so it is ignored until you change it.` : "";
    const ssdErr = key === "ctx_size" && !why && !P.errors[key] && !P.refused[key]
      ? (() => {
          const ssd = SM.estimateKvOffloadSsd(m, P.texts, A.settings?.server);
          return ssd && !ssd.fits && ssd.availBytes != null
            ? `Not enough free SSD space for KV offload: needs ${adminBytes(ssd.liveSpillBytes)}, only ${adminBytes(ssd.availBytes)} available after 4 GiB reserve (max ~${adminTokens(ssd.maxCtx)} ctx).`
            : "";
        })()
      : "";
    setText(S.bad, why ? "" : P.errors[key] || P.refused[key] || ssdErr || ignored);
  }

  function destroyForm(F) {
    if (!F) return;
    F.domainFilterSeg?.destroy?.();
    F.expandAllBtn?.destroy?.();
    F.saveImpact?.destroy?.();
    F.memMeter?.destroy?.();
    F.ctxMeter?.destroy?.();
    F.cacheMeter?.destroy?.();
    if (F.domains) {
      for (const d of F.domains.values()) {
        d.paneCtrl?.destroy?.();
        d.tuningCtrl?.destroy?.();
      }
      F.domains.clear();
    }
  }

  function buildDetail(m) {
    destroyForm(A.form);
    const F = A.form = { id: m.id, sig: "", sets: new Map(), domains: new Map(), heroMeterSig: "", cacheMeterSig: "", saving: false };
    F.name = h("h2");
    F.caps = h("div", { class: "model-hero-caps" });
    F.facts = h("div", { class: "facts" });
    F.actions = h("div", { class: "d-actions" });
    F.memMeter = UI.MeterBar.create({ label: "Model memory footprint", height: 6 });
    UI.patchData(F.memMeter.el, "meter", "memory");
    F.ctxMeter = UI.MeterBar.create({ label: "Context window", height: 6, tone: "info" });
    UI.patchData(F.ctxMeter.el, "meter", "context");
    F.heroMeters = h("div", { class: "model-hero-meters", hidden: true }, F.memMeter.el, F.ctxMeter.el);
    const hero = h("div", { class: "d-head model-hero" },
      h("div", { class: "model-hero-top" }, h("div", { class: "grow" }, F.name, F.caps), F.actions),
      F.heroMeters,
      F.facts);

    F.preview = h("div", { class: "ui-banner", "data-ui": "banner", "data-banner": "load-preview", "data-tone": "info", "data-visible": "false", role: "status", hidden: true }, F.previewText = h("span"));
    F.alert = h("div", { class: "alert err ui-banner", "data-ui": "banner", "data-tone": "err", "data-visible": "false", role: "alert", hidden: true });
    F.calloutReloadBtn = h("button", { class: "btn sm primary", type: "button", text: "Reload now", onclick: () => actOn(F.id, "reload") });
    F.callout = h("div", { class: "callout ui-banner", "data-ui": "banner", "data-banner": "reload", "data-tone": "warn", "data-visible": "false", role: "status", hidden: true },
      h("span", { text: "Your saved settings are not in use yet. Reload the model to apply them." }),
      F.calloutReloadBtn);
    F.update = h("div", { class: "callout ui-banner", "data-ui": "banner", "data-banner": "update", "data-tone": "accent", "data-visible": "false", role: "status", hidden: true },
      F.updateText = h("span"),
      h("button", { class: "btn sm primary", type: "button", text: "View update", onclick: () => { D.pick = F.pick; D.filter = "all"; dlFilterSeg?.setValue("all", { silent: true }); q("modelsTabAvailable").click(); } }));
    F.saveErr = h("div", { class: "alert err ui-banner", "data-ui": "banner", "data-tone": "err", "data-visible": "false", role: "alert", hidden: true });
    F.banners = h("div", { class: "model-banners", hidden: true }, F.preview, F.callout, F.update, F.alert, F.saveErr);

    const P = per(F.id);
    F.domainFilterSeg = UI.SegmentedControl.create({
      label: "Filter setting domains", size: "xs", value: P.domainFilter || "all",
      options: [{ value: "all", label: "All domains" }, { value: "customized", label: "Customized (0)" }],
      onChange: (v) => { per(F.id).domainFilter = v; patchDetail(info(F.id)); },
    });
    F.modeHint = h("span", { class: "domain-toolbar-meta" });
    F.expandAllBtn = UI.ActionButton.create({
      label: "Expand all", size: "xs", variant: "ghost",
      onClick: () => {
        const curP = per(F.id);
        const visible = [...F.domains.values()].filter((d) => !d.paneEl.hidden);
        const allOpen = visible.length > 0 && visible.every((d) => d.paneCtrl.isOpen());
        const next = !allOpen;
        for (const d of visible) {
          curP.domainOpen[d.id] = next;
          if (next) d.paneCtrl.open({ reason: "bulk" });
          else d.paneCtrl.close({ reason: "bulk" });
          UI.patchData(d.paneEl, "state", next ? "open" : "closed");
        }
        patchDomainToolbar(F, info(F.id));
      },
    });
    F.toolbar = h("div", { class: "domain-toolbar" }, F.domainFilterSeg.el, h("div", { class: "bulk" }, F.modeHint, F.expandAllBtn.el));

    F.rows = h("div", { class: "sect domain-stack rows" });
    F.emptyFilter = h("div", { class: "ui-table-empty", text: "No customized overrides on this model yet. Switch to All domains to tune settings.", hidden: true });
    F.think = h("div", { class: "domain-inline-card think-line", hidden: true });
    F.cacheMeter = UI.MeterBar.create({ label: "Model SSD prompt cache", height: 6, thresholds: { warn: 80, err: 95 } });
    F.cacheBtn = h("button", { class: "btn sm danger", type: "button", onclick: () => clearModel(F.id) });
    F.cacheBox = h("div", { class: "domain-cache-box", hidden: true },
      F.cacheMeter.el,
      h("div", { class: "domain-cache-foot" },
        h("span", { text: "Saved prompt prefixes let follow-ups skip re-reading shared context." }),
        F.cacheBtn));
    F.cacheEmpty = h("div", { class: "domain-inline-card", hidden: true }, F.cacheEmptyText = h("span"));
    F.budgetSplitHead = h("span", { class: "budget-bar-title" });
    F.budgetSplitDetail = h("span", { class: "budget-bar-meta num" });
    F.budgetSplitTrack = h("div", { class: "budget-bar-track", role: "img", hidden: true });
    F.budgetSplitLegend = h("div", { class: "budget-bar-legend", hidden: true });
    F.budgetSplitNote = h("div", { class: "budget-bar-note", hidden: true });
    F.budgetSplit = h("div", { class: "domain-inline-card budget-split-card", "data-budget-split": "true", "data-tone": "plan", "data-overflow": "false", role: "status", hidden: true },
      h("div", { class: "budget-bar-head" }, F.budgetSplitHead, F.budgetSplitDetail),
      F.budgetSplitTrack,
      F.budgetSplitLegend,
      F.budgetSplitNote);
    F.budgetSplitSegs = new Map();
    F.budgetSplitItems = new Map();
    F.budgetSplitSig = "";
    F.deprecatedSsdBtn = h("button", { class: "btn xs primary", type: "button", text: "Migrate to Weight budget", onclick: () => migrateSsdBudget(F) });
    F.deprecatedSsdText = h("span", { text: "Legacy alias: ssd_budget_gb can migrate directly to Weight budget (GiB)." });
    F.deprecatedSsdNote = h("div", { class: "deprecated-note", hidden: true },
      F.deprecatedSsdText,
      F.deprecatedSsdBtn);
    F.loopStatus = h("div", { class: "loop-dl" });

    F.saveMsg = h("span", { class: "msg" });
    F.saveImpact = UI.StatusPill.create({ label: "", tone: "neutral", hidden: true });
    F.discard = h("button", { class: "btn sm ghost", type: "button", text: "Discard", onclick: () => { Object.assign(per(F.id), { texts: {}, errors: {}, refused: {}, badInput: {}, saveError: "" }); for (const S of F.sets.values()) controlInput(S.control)?.removeAttribute?.("aria-invalid"); patchDetail(info(F.id)); } });
    F.save = h("button", { class: "btn sm primary", type: "button", text: "Save", onclick: () => saveModel(F) });
    F.saveReload = h("button", { class: "btn sm primary", type: "button", text: "Save & Reload", hidden: true, onclick: () => saveModel(F, { reloadAfter: true }) });
    F.savebar = h("div", { class: "savebar", "data-dirty-count": "0", "data-invalid-count": "0", "data-reload-needed": "false", hidden: true },
      F.saveMsg, F.saveImpact.el, h("span", { class: "spacer" }), F.discard, F.save, F.saveReload);

    delete q("modelsDetail").dataset.sig;
    q("modelsDetail").replaceChildren(hero, F.banners, F.toolbar, F.rows, F.savebar);
  }

  function domainStateOf(F, m, pre = null) {
    const P = per(F.id);
    const ns = pre && "cacheNs" in pre ? pre.cacheNs : (m.state === "ready" ? (A.cache?.namespaces ?? []).find((x) => x.model === m.id) ?? null : null);
    const think = pre && "effortInfo" in pre ? pre.effortInfo : effortSummary(modelStore.byId ? modelStore.byId(m.id) : modelStore.list.find((x) => x.id === m.id));
    const specs = pre?.specs || F.specs || specsOf(m);
    return SM.partitionDomains(m, specs, {
      loopVisible: loopVisible(m),
      loopMeta: loopMeta(m),
      streamsExperts: streamsExperts(m),
      cacheNs: ns,
      serverSettings: A.settings?.server ?? null,
      effortInfo: think,
      draftTexts: P.texts,
      dirtyKeys: pre?.dirtyKeys ?? dirtyKeys(m, specs),
      invalidKeys: pre?.invalidKeys ?? invalidKeys(m),
      refusedKeys: pre?.refusedKeys ?? refusedKeys(m),
      advMode: modeNow() === "advanced",
    });
  }

  function syncChildOrder(parent, desired) {
    const cur = parent.children;
    if (cur.length === desired.length) {
      let same = true;
      for (let i = 0; i < desired.length; i += 1) {
        if (cur[i] !== desired[i]) { same = false; break; }
      }
      if (same) return;
    }
    parent.replaceChildren(...desired);
  }

  function patchBudgetSplit(F, split) {
    const bar = split?.bar || null;
    const segs = Array.isArray(bar?.segments) ? bar.segments : [];
    const sig = split.hidden
      ? "hidden"
      : `${split.tone}|${bar?.overflow ? 1 : 0}|${split.headline || ""}|${split.detail || ""}|${split.note || ""}|${bar?.ariaLabel || ""}|${segs.map((s) => `${s.key}:${s.tone}:${s.pct}:${s.label}:${s.valueText}`).join(",")}`;
    if (F.budgetSplitSig === sig) return;
    F.budgetSplitSig = sig;

    setHidden(F.budgetSplit, split.hidden);
    if (split.hidden) return;

    UI.patchData(F.budgetSplit, "tone", split.tone);
    UI.patchData(F.budgetSplit, "overflow", bar?.overflow ? "true" : "false");
    UI.patchAttr(F.budgetSplit, "role", split.tone === "error" ? "alert" : "status");
    setText(F.budgetSplitHead, split.headline || "");
    setText(F.budgetSplitDetail, split.detail || "");
    setHidden(F.budgetSplitDetail, !split.detail);
    setText(F.budgetSplitNote, split.note || "");
    setHidden(F.budgetSplitNote, !split.note);

    const barSegs = bar ? segs.filter((s) => s.pct > 0) : [];
    const hasBar = barSegs.length > 0;
    setHidden(F.budgetSplitTrack, !hasBar);
    if (hasBar) {
      UI.patchAttr(F.budgetSplitTrack, "aria-label", bar.ariaLabel || split.headline || "");
      const desiredSegs = [];
      const seenSegs = new Set();
      for (const s of barSegs) {
        seenSegs.add(s.key);
        let el = F.budgetSplitSegs.get(s.key);
        if (!el) {
          el = h("span", { class: "budget-bar-seg", "data-seg": s.tone, "data-key": s.key });
          F.budgetSplitSegs.set(s.key, el);
        }
        UI.patchData(el, "seg", s.tone);
        UI.patchAttr(el, "title", `${s.label}: ${s.valueText}`);
        const w = `${s.pct}%`;
        if (el.style.width !== w) el.style.width = w;
        desiredSegs.push(el);
      }
      for (const k of [...F.budgetSplitSegs.keys()]) {
        if (!seenSegs.has(k)) F.budgetSplitSegs.delete(k);
      }
      syncChildOrder(F.budgetSplitTrack, desiredSegs);
    } else if (F.budgetSplitTrack.children.length) {
      F.budgetSplitTrack.replaceChildren();
      F.budgetSplitSegs.clear();
    }

    const hasLegend = Boolean(bar && segs.length > 0);
    setHidden(F.budgetSplitLegend, !hasLegend);
    if (hasLegend) {
      const desiredItems = [];
      const seenItems = new Set();
      for (const s of segs) {
        seenItems.add(s.key);
        let rec = F.budgetSplitItems.get(s.key);
        if (!rec) {
          const swatch = h("span", { class: "budget-bar-swatch", "data-seg": s.tone, "aria-hidden": "true" });
          const label = h("span", { class: "budget-bar-label" });
          const val = h("span", { class: "budget-bar-val num" });
          const el = h("span", { class: "budget-bar-item", "data-key": s.key }, swatch, label, val);
          rec = { el, swatch, label, val };
          F.budgetSplitItems.set(s.key, rec);
        }
        UI.patchData(rec.swatch, "seg", s.tone);
        setText(rec.label, s.label);
        setText(rec.val, s.valueText);
        desiredItems.push(rec.el);
      }
      for (const k of [...F.budgetSplitItems.keys()]) {
        if (!seenItems.has(k)) F.budgetSplitItems.delete(k);
      }
      syncChildOrder(F.budgetSplitLegend, desiredItems);
    } else if (F.budgetSplitLegend.children.length) {
      F.budgetSplitLegend.replaceChildren();
      F.budgetSplitItems.clear();
    }
  }

  function patchDomainToolbar(F, m) {
    if (!F || !m) return;
    const visible = [...F.domains.values()].filter((d) => !d.paneEl.hidden);
    const allOpen = visible.length > 0 && visible.every((d) => d.paneCtrl.isOpen());
    F.expandAllBtn.setLabel(allOpen ? "Collapse all" : "Expand all");
    F.expandAllBtn.setDisabled(visible.length === 0);
    setText(F.modeHint, modeNow() === "advanced" ? "Advanced tuning expanded" : "Compact view");
  }

  function buildRows(F, m) {
    const specs = F.specs = specsOf(m), P = per(F.id);
    F.sets = new Map(specs.map((spec) => {
      const prev = F.sets.get(spec.name);
      if (prev) {
        prev.spec = spec;
        prev.control.bounds?.(spec);
        return [spec.name, prev];
      }
      return [spec.name, makeSet(F, spec)];
    }));
    for (const prev of F.domains.values()) {
      prev.paneCtrl?.destroy();
      prev.tuningCtrl?.destroy();
    }
    F.domains.clear();

    const domains = domainStateOf(F, m);
    const adv = modeNow() === "advanced";
    const safeId = F.id.replace(/[^a-z0-9]/gi, "-");
    const domainEls = [];

    for (const d of domains) {
      const paneId = `domain-${safeId}-${d.id}`;
      const headId = `${paneId}-head`;
      const titleEl = d.id === "context"
        ? h("span", { class: "ui-domain-title", text: "Context & KV cache" })
        : h("span", { class: "ui-domain-title", text: d.title });
      const sumEl = h("span", { class: "ui-domain-sum", text: d.summary });
      const badgesEl = h("span", { class: "ui-domain-badges" });
      const chev = UI.svg("svg", { class: "ui-domain-chev", viewBox: "0 0 24 24", "aria-hidden": "true" }, UI.svg("use", { href: "#i-chev" }));
      const triggerBtn = h("button", { type: "button", id: headId, class: "ui-domain-head" },
        h("span", { class: "ui-domain-head-l" }, chev, h("span", { class: "ui-domain-titles" }, titleEl, sumEl)),
        badgesEl);

      const bodyKids = [];
      if (d.hasBudgetSplit) bodyKids.push(F.budgetSplit);
      if (d.hasThinkBar) bodyKids.push(F.think);
      if (d.hasCacheBox) bodyKids.push(F.cacheBox, F.cacheEmpty);
      if (d.hasLoopPanel) bodyKids.push(F.loopStatus);
      for (const sp of d.quickSpecs) {
        const S = F.sets.get(sp.name);
        if (S) bodyKids.push(S.row);
      }

      let tuningWrap = null, tuningBtn = null, tuningTitleEl = null, tuningBadgesEl = null, tuningBodyEl = null, tuningCtrl = null;
      if (d.tuningSpecs.length) {
        const tHeadId = `${paneId}-tuning-head`;
        const tChev = UI.svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, UI.svg("use", { href: "#i-chev" }));
        tuningTitleEl = h("span", { text: `Tuning (${d.tuningSpecs.length})` });
        tuningBadgesEl = h("span", { class: "ui-domain-badges" });
        tuningBtn = h("button", { type: "button", id: tHeadId, class: "ui-tuning-toggle" }, tChev, tuningTitleEl, tuningBadgesEl);
        const tKids = [];
        for (const sp of d.tuningSpecs) {
          if (sp.name === "ssd_budget_gb") tKids.push(F.deprecatedSsdNote);
          const S = F.sets.get(sp.name);
          if (S) tKids.push(S.row);
        }
        tuningBodyEl = h("div", { class: "ui-tuning-body", id: `${paneId}-tuning`, "aria-labelledby": tHeadId }, ...tKids);
        const tHasActive = d.tuningSpecs.some((sp) => SM.isKeyCustomized(m, sp.name) || Boolean(m.settings[sp.name]?.locked) || sp.name in P.texts || Boolean(P.errors[sp.name]) || Boolean(P.refused[sp.name]));
        const tInitOpen = P.tuningOpen[d.id] ?? (adv || tHasActive);
        tuningCtrl = UI.CollapsiblePane.bind(tuningBodyEl, tuningBtn, {
          id: `${paneId}-tuning`, open: tInitOpen, closeOnEscape: false,
          onToggle: (open, { reason }) => { if (reason !== "sync") per(F.id).tuningOpen[d.id] = open; },
        });
        tuningWrap = h("div", { class: "ui-tuning-wrap" }, tuningBtn, tuningBodyEl);
        bodyKids.push(tuningWrap);
      }

      const bodyEl = h("div", { class: "ui-domain-body", id: paneId, "aria-labelledby": headId }, ...bodyKids);
      const initOpen = P.domainOpen[d.id] ?? (adv || d.defaultOpen);
      const paneEl = h("div", {
        class: "grp ui-domain-pane",
        "data-ui": "domain-pane",
        "data-domain": d.id,
        "data-group": d.legacyGroup || null,
        "data-state": initOpen ? "open" : "closed",
        "data-customized-count": String(d.customizedCount),
        "data-dirty-count": String(d.dirtyCount),
        "data-locked-count": String(d.lockedCount),
        "data-invalid-count": String(d.invalidCount),
      }, triggerBtn, bodyEl);

      const paneCtrl = UI.CollapsiblePane.bind(bodyEl, triggerBtn, {
        id: paneId, open: initOpen, closeOnEscape: false,
        onToggle: (open, { reason }) => {
          UI.patchData(paneEl, "state", open ? "open" : "closed");
          if (reason !== "sync") {
            per(F.id).domainOpen[d.id] = open;
            patchDomainToolbar(F, info(F.id));
          }
        },
      });
      F.domains.set(d.id, {
        id: d.id, paneEl, triggerBtn, titleEl, sumEl, badgesEl, bodyEl, paneCtrl,
        tuningWrap, tuningBtn, tuningTitleEl, tuningBadgesEl, tuningBodyEl, tuningCtrl,
        quickKeys: d.quickSpecs.map((s) => s.name),
        tuningKeys: d.tuningSpecs.map((s) => s.name),
      });
      domainEls.push(paneEl);
    }

    F.rows.replaceChildren(...domainEls, F.emptyFilter);
    for (const S of F.sets.values()) if (S.spec.name in P.texts) {
      if (!(S.control.focused() && S.control.badInput?.())) S.control.set(P.texts[S.spec.name]);
      validateSet(F, S, m);
    }
    syncBudgetErrors(F, m);
  }
  const loopBlockedHint = (reason) => reason === "hf_cache"
    ? "This model is in the read-only Hugging Face Hub cache. Copy or pull it into your models folder to install a loop adapter."
    : "Loop adapter downloads are disabled for this model folder.";
  async function startLoopDownload(id, isUpdate, btn) {
    await withBusy(btn, isUpdate ? "Starting update…" : "Starting…", async () => {
      try {
        const r = await postJson("/v1/models/loop/download", isUpdate ? { model: id, update: true } : { model: id });
        if (r?.already_installed) {
          toast("Loop adapter is already up to date.");
        } else {
          A.loopWatching.set(id, { update: !!isUpdate, pending: true, afterSeq: A.stores.settings.seq, startedAt: Date.now() });
        }
      } catch (e) {
        failToast(isUpdate ? "Update loop adapter" : "Download loop adapter", e);
      }
    });
    await refresh();
  }
  async function checkLoopUpdate(id, btn) {
    await withBusy(btn, "Checking…", async () => {
      try {
        const r = await postJson("/v1/models/loop/check", { model: id });
        if (r?.update_available) toast(`Loop adapter update available${r.latest_version ? ` (${r.latest_version})` : ""}.`);
        else toast("Loop adapter is up to date.");
      } catch (e) {
        failToast("Check for update", e);
      }
    });
    await refresh();
  }
  function patchLoopPanel(F, m) {
    if (!F.loopStatus || !loopVisible(m)) return;
    const l = loopMeta(m);
    const deleting = A.deleting.has(m.id);
    const activeDl = loopDlActive(l), failedDl = l.download_state === "failed";
    const blocked = !!l.download_blocked_reason, blockedText = blocked ? loopBlockedHint(l.download_blocked_reason) : "";
    const sizeText = l.download_bytes > 0 ? adminBytes(l.download_bytes) : "";
    const mode = !l.baked_available && !l.active ? "missing" : l.baked_available && l.update_available ? "update" : l.baked_available ? "installed" : "explicit";
    const cls = `loop-dl${mode === "update" ? " loop-dl-update" : mode === "installed" || mode === "explicit" ? " loop-dl-ok" : ""}`;
    if (F.loopStatus.className !== cls) F.loopStatus.className = cls;
    const sig = JSON.stringify([mode, l.download_repo ?? null, l.download_bytes ?? 0, l.download_blocked_reason ?? null, l.download_state ?? "idle", l.download_error ?? null, l.installed_version ?? null, l.latest_version ?? null, m.state === "ready" && !!l.active, deleting]);
    fill(F.loopStatus, sig, () => {
      const prog = activeDl ? h("div", { class: "loop-dl-prog" },
        h("div", { class: "meter", role: "progressbar", "aria-label": `${m.id} loop adapter download`, "aria-valuemin": "0", "aria-valuemax": "100" }, h("span")),
        h("div", { class: "meter-text" }, h("span", { class: "a" }), h("span", { class: "b" }))) : null;
      const errEl = failedDl ? h("div", { class: "why err", role: "alert", text: l.download_error || "Loop adapter download failed." }) : null;
      if (mode === "missing") {
        if (!l.download_repo) {
          return [h("div", { class: "loop-dl-body" },
            h("div", { class: "loop-dl-text", text: "This model supports looped reasoning, but no /loop folder was detected and no official adapter is cataloged for this geometry. Place a compatible adapter in <model-dir>/loop/ or pass --loop <dir>." }))];
        }
        const meta = [l.download_repo, sizeText, l.latest_version].filter(Boolean).join(" · ");
        const btnText = l.download_state === "verifying" ? "Verifying…" : l.download_state === "downloading" ? "Downloading…" : failedDl ? "Retry download" : sizeText ? `Download loop adapter (${sizeText})` : "Download loop adapter";
        const btn = h("button", { class: "btn sm primary", type: "button", text: btnText, disabled: activeDl || blocked || deleting, title: blocked ? blockedText : null });
        btn.addEventListener("click", () => { if (!A.deleting.has(m.id)) startLoopDownload(m.id, false, btn); });
        return [
          h("div", { class: "loop-dl-row" },
            h("div", { class: "loop-dl-body" },
              h("div", { class: "loop-dl-text", text: "This model supports looped reasoning, but no /loop folder was detected in the pack." }),
              h("div", { class: "loop-dl-meta", text: meta }),
              blocked ? h("div", { class: "loop-dl-hint", text: blockedText }) : null),
            h("div", { class: "loop-dl-act" }, btn)),
          prog, errEl,
        ];
      }
      if (mode === "update") {
        const verSpan = l.installed_version && l.latest_version ? `${l.installed_version} → ${l.latest_version}` : l.latest_version || "";
        const reloadHint = m.state === "ready" && l.active ? " Reload the model after updating to use the new adapter." : "";
        const btnText = l.download_state === "verifying" ? "Verifying…" : l.download_state === "downloading" ? "Updating…" : failedDl ? "Retry update" : "Update loop adapter";
        const btn = h("button", { class: "btn sm primary", type: "button", text: btnText, disabled: activeDl || blocked || deleting, title: blocked ? blockedText : null });
        btn.addEventListener("click", () => { if (!A.deleting.has(m.id)) startLoopDownload(m.id, true, btn); });
        return [
          h("div", { class: "loop-dl-row" },
            h("div", { class: "loop-dl-body" },
              h("div", { class: "loop-dl-text", text: `Loop adapter update available${verSpan ? ` (${verSpan})` : ""}.${reloadHint}` }),
              h("div", { class: "loop-dl-meta", text: [l.download_repo, sizeText].filter(Boolean).join(" · ") }),
              blocked ? h("div", { class: "loop-dl-hint", text: blockedText }) : null),
            h("div", { class: "loop-dl-act" }, btn)),
          prog, errEl,
        ];
      }
      if (mode === "installed") {
        const status = `Adapter installed in /loop${l.installed_version ? ` · ${l.installed_version}` : ""}`;
        const checkBtn = l.download_repo && !activeDl ? (() => {
          const b = h("button", { class: "btn sm ghost", type: "button", text: "Check for update", disabled: deleting });
          b.addEventListener("click", () => { if (!A.deleting.has(m.id)) checkLoopUpdate(m.id, b); });
          return b;
        })() : null;
        return [
          h("div", { class: "loop-dl-row" },
            h("div", { class: "loop-dl-body" }, h("div", { class: "loop-dl-meta", text: status })),
            checkBtn ? h("div", { class: "loop-dl-act" }, checkBtn) : null),
          prog, errEl,
        ];
      }
      return [h("div", { class: "loop-dl-row" }, h("div", { class: "loop-dl-body" }, h("div", { class: "loop-dl-meta", text: "Running with an explicit --loop adapter directory." })))];
    });
    if (activeDl) {
      const progEl = F.loopStatus.querySelector(".loop-dl-prog");
      if (progEl) {
        const total = l.download_bytes || 0, done = l.download_bytes_done || 0;
        const pct = l.download_state === "verifying" ? 100 : total > 0 ? Math.min(100, (100 * done) / total) : 0;
        const bar = progEl.querySelector(".meter"), fillEl = bar.firstChild, w = `${+pct.toFixed(1)}%`;
        if (fillEl.style.width !== w) fillEl.style.width = w;
        if (bar.getAttribute("aria-valuenow") !== String(Math.round(pct))) bar.setAttribute("aria-valuenow", String(Math.round(pct)));
        const verb = mode === "update" ? "Updating" : "Downloading";
        const step = l.download_state === "verifying" ? "Verifying SHA-256…" : total > 0 ? `${verb}… ${adminBytes(done)} / ${adminBytes(total)}` : `${verb}…`;
        setText(progEl.querySelector(".a"), step);
        setText(progEl.querySelector(".b"), total > 0 && l.download_state === "downloading" ? `${Math.round(pct)}%` : "");
      }
    }
  }
  function syncLoopWatch(rows, settingsSeq = 0) {
    const rowIds = new Set(rows.map((m) => m.id));
    if (settingsSeq > 0) {
      for (const id of [...A.loopWatching.keys()]) {
        if (!rowIds.has(id)) A.loopWatching.delete(id);
      }
    }
    const now = Date.now();
    let anyActive = false;
    for (const m of rows) {
      const l = loopMeta(m);
      const active = loopDlActive(l);
      if (active) anyActive = true;
      const w = A.loopWatching.get(m.id);
      if (w && active) w.pending = false;
      if (w && !active && settingsSeq > w.afterSeq) {
        const finished = !!l && l.download_state !== "failed" && (w.update ? (l.baked_available && !l.update_available) : !!l.baked_available);
        const failed = l?.download_state === "failed";
        if (w.pending && !finished && !failed && now - w.startedAt < 2500) continue;
        w.pending = false;
        A.loopWatching.delete(m.id);
        if (finished) {
          per(m.id).domainOpen.loop = true;
          toast(w.update ? `Loop adapter updated for ${m.id}.` : `Loop adapter installed for ${m.id}.`);
          invalidate({ models: true, settings: true });
          if (m.state === "ready") refreshModelProps(m.id);
        }
      }
    }
    clearTimeout(A.loopTimer);
    A.loopTimer = null;
    if (A.view === "models" && (anyActive || A.loopWatching.size > 0)) {
      A.loopTimer = setTimeout(() => { if (!document.hidden && A.view === "models") refresh(); }, 800);
    }
  }
  function patchDetail(m) {
    const F = A.form;
    if (!m || !F || F.id !== m.id) return;
    const P = per(F.id), pend = modelStore.pending.get(m.id), why = loadError(m);
    setText(F.name, m.id);
    const words = pend ? (pend === "unload" ? "Unloading…" : "Loading…") : { ready: "Loaded", loading: "Loading…", error: "Load failed" }[m.state] ?? "Not loaded";
    const stateTone = pend || m.state === "loading" ? "info" : m.state === "ready" ? "ok" : m.state === "error" ? "err" : "neutral";
    const lMeta = loopMeta(m);
    const visionHero = visionHeroState(m, P);
    const loopReady = Boolean(lMeta?.supported && (lMeta.baked_available || lMeta.active));
    const loopOn = Boolean(loopReady && SM.effectiveBool(m, "loop", P.texts, Boolean(lMeta.active)));
    const loopDepthLabel = SM.effectiveRaw(m, "loop_depth", P.texts) || lMeta?.default_depth || lMeta?.trained_passes || lMeta?.depth || "";
    const capsSpec = [
      [words, stateTone, dotOf(m)],
      visionHero.pill,
      streamsExperts(m) ? ["SSD Streaming", "warn", null] : m.streaming ? ["Streaming-capable", "neutral", null] : null,
      loopReady ? [loopOn ? `Looped${loopDepthLabel ? ` · T=${loopDepthLabel}` : ""}` : "Looped-ready", loopOn ? "accent" : "neutral", null] : null,
    ].filter(Boolean);
    fill(F.caps, JSON.stringify(capsSpec), () => capsSpec.map(([lbl, tone, dot]) => UI.StatusPill.create({ label: lbl, tone, dot }).el));

    const meters = SM.computeHeroMeters(m, A.settings?.gpu_limit, P.texts);
    const meterSig = JSON.stringify(meters);
    if (F.heroMeterSig !== meterSig) {
      F.heroMeterSig = meterSig;
      setHidden(F.heroMeters, !meters.memory.visible && !meters.context.visible);
      F.memMeter.update({ hidden: !meters.memory.visible, value: meters.memory.value, max: meters.memory.max, thresholds: meters.memory.thresholds, captionLeft: meters.memory.captionLeft, captionRight: meters.memory.captionRight });
      F.ctxMeter.update({ hidden: !meters.context.visible, value: meters.context.value, max: meters.context.max, tone: meters.context.tone, captionLeft: meters.context.captionLeft, captionRight: meters.context.captionRight });
    }

    const facts = [m.bytes_on_disk && [`${adminBytes(m.bytes_on_disk)} in-memory size`, "The weight files (*.safetensors) the engine loads and bills against memory; tables it reads from the SSD (Engram) are left out.", "bytes_on_disk"], fullSizeOf(m) && [`${adminBytes(fullSizeOf(m))} full weight size`, "Everything the pack holds, a lookup table such as ngram_table.bin included: what Hugging Face downloads.", "size_bytes (Hugging Face repo)"], m.bytes_linked > 0 && [`${adminBytes(m.bytes_linked)} linked from elsewhere`, "Bytes the pack folder reaches through links to files kept elsewhere.", "bytes_linked"], m.state === "ready" && m.bytes_resident && [`${adminBytes(m.bytes_resident)} in memory`, "Memory the loaded model holds now: its weights and caches.", "bytes_resident (GPU weights + caches)"], m.context_length && [`${adminTokens(m.context_length)} max context`, "The most text one conversation can hold, prompt and generated tokens together.", "context_length (ctx_size)"], visionHero.fact, streamsExperts(m) ? ["runs partly from SSD", "Part of this model stays on the SSD and is read as it runs, so it needs less memory than its size, at some cost in speed.", "expert streaming (streams_experts, memory_budget_gb, weight_budget_gb, ssd_budget_gb)"] : m.streaming && ["can run partly from SSD", "When memory is short, part of this model can stay on the SSD. Set Memory budget (GiB) or Weight budget (GiB) below.", "expert streaming (streams_experts, memory_budget_gb, weight_budget_gb, ssd_budget_gb)"]].filter(Boolean);
    fill(F.facts, [dotOf(m), words, ...facts.map(([t]) => t), m.path].join("|"), () => [h("span", {}, h("span", { class: `dot ${dotOf(m)}` }), words), ...facts.map(([t, tip, term]) => h("span", { class: "tip-u", tabindex: "0", "data-tip": tip, "data-term": term, text: t })), ...(m.path ? [h("span", { class: "adv mono", text: m.path })] : [])]);

    const stale = needsReload(m);
    const deleting = A.deleting.has(m.id);
    const savingForm = Boolean(F.saving);
    const confirmingDel = !deleting && !savingForm && !pend && m.state !== "loading" && A.deleteConfirm === m.id;
    const hfReadOnly = Boolean(m.from_hf_cache);
    const actionsNote = confirmingDel ? "" : evictNote(m);
    fill(F.actions, `${m.state}|${pend ?? ""}|${stale}|${actionsNote}|${deleting}|${savingForm}|${confirmingDel}|${hfReadOnly}`, () => {
      const btn = (text, kind, cls = "", busy = false, title = "") => h("button", { class: `btn sm ${cls}`, type: "button", text, title: title || null, disabled: busy, "aria-busy": busy ? "true" : null, onclick: () => actOn(F.id, kind) });
      if (deleting) return [btn("Deleting…", "", "danger", true)];
      if (pend) return [btn(pend === "unload" ? "Unloading…" : pend === "reload" ? "Reloading…" : "Loading…", "", "primary", true)];
      if (m.state === "loading") return [btn("Loading…", "", "primary", true)];
      const base = m.state === "ready" ? [...(stale ? [] : [btn("Reload", "reload")]), btn("Unload", "unload")] : [btn("Load", "load", "primary", false, evictNote(m))];
      if (confirmingDel) {
        const cancelConfirm = () => {
          A.deleteConfirm = null;
          patchDetail(info(F.id));
          F.actions.querySelector('[data-action="delete-model"]')?.focus();
        };
        const confirmBox = h("span", {
          class: "inline-confirm",
          role: "group",
          "aria-label": `Confirm deleting ${m.id}`,
          onkeydown: (e) => { if (e.key === "Escape") { e.stopPropagation(); cancelConfirm(); } },
        },
          h("span", { class: "inline-confirm-label", text: m.state === "ready" ? "Unload & delete?" : "Delete?" }),
          h("button", { class: "btn sm danger-fill", type: "button", "data-action": "delete-yes", text: "Yes", disabled: savingForm, onclick: () => { if (!F.saving) deleteModel(F.id); } }),
          h("button", { class: "btn sm", type: "button", "data-action": "delete-no", text: "No", onclick: cancelConfirm }));
        return [...base, confirmBox];
      }
      const trashTip = hfReadOnly ? "Hugging Face Hub cache models are read-only and cannot be deleted here." : "Delete model from disk";
      const trashBtn = h("button", {
        class: "btn sm danger icon-btn",
        type: "button",
        "data-action": "delete-model",
        "aria-label": `Delete ${m.id}`,
        title: trashTip,
        disabled: hfReadOnly || savingForm,
        onclick: () => {
          if (hfReadOnly || F.saving) return;
          A.deleteConfirm = F.id;
          patchDetail(info(F.id));
          F.actions.querySelector('[data-action="delete-no"]')?.focus();
        },
      }, icon("trash", 14));
      return [...base, trashBtn];
    });

    const previewRow = A.previews.get(m.id);
    const note = evictNote(m);
    const showPreview = !pend && m.state !== "ready" && A.previews.has(m.id) && !!note;
    setHidden(F.preview, !showPreview);
    UI.patchData(F.preview, "visible", String(showPreview));
    if (showPreview) {
      const pTone = SM.previewTone(previewRow, note);
      UI.patchData(F.preview, "tone", pTone);
      UI.patchAttr(F.preview, "role", pTone === "err" ? "alert" : "status");
      setText(F.previewText, note);
    }
    const loadErrMsg = !pend && m.state !== "ready" && (why || m.state === "error") ? (why ? `Load failed: ${why}` : "The last load failed.") : "";
    alertIn(F.alert, loadErrMsg);
    const saveErrMsg = P.saveError ? `Couldn't save: ${P.saveError}` : "";
    alertIn(F.saveErr, saveErrMsg);
    setHidden(F.callout, !stale);
    UI.patchData(F.callout, "visible", String(stale));
    if (F.calloutReloadBtn) F.calloutReloadBtn.disabled = deleting || savingForm || Boolean(pend) || m.state === "loading";
    const up = m.meta?.pack_update;
    F.pick = up?.repo;
    setHidden(F.update, !up);
    UI.patchData(F.update, "visible", String(Boolean(up)));
    if (up) setText(F.updateText, `A newer version of this model (${up.latest}) is available; you have ${up.current}.`);
    setHidden(F.banners, !showPreview && !stale && !up && !loadErrMsg && !saveErrMsg);

    const think = effortSummary(modelStore.list.find((x) => x.id === m.id));
    setHidden(F.think, !think);
    if (think) fill(F.think, JSON.stringify(think), () => [h("span", { class: "tip-u", tabindex: "0", text: think.text, "data-tip": "The effort a request gets when it names none, and the most thinking tokens each effort level allows. Change them on Settings.", "data-term": "default_reasoning_effort, reasoning_effort_budgets" }), " · ", h("a", { href: "/settings", "data-fam": think.family, text: "Edit",
      "data-tip": `Edit the ${EFFORT_FAMILY_LABEL[think.family]} thinking-effort table on Settings.`, onclick: (e) => { e.preventDefault(); openEffort(think.family); } })]);

    const visSpecs = specsOf(m);
    const sig = `${visSpecs.map((s) => `${s.name}:${s.min}:${s.max}`).join()}|loop:${loopVisible(m) ? 1 : 0}|ready:${m.state === "ready" ? 1 : 0}|think:${think ? 1 : 0}`;
    if (F.sig !== sig) { F.sig = sig; buildRows(F, m); }

    patchLoopPanel(F, m);
    syncBudgetErrors(F, m);
    for (const k of Object.keys(P.texts)) { const S = F.sets.get(k); if (S && !P.errors[k] && P.texts[k] === adminFileText(m.settings[k]?.file, k)) delete P.texts[k]; }
    for (const S of F.sets.values()) patchSet(F, S, m);

    const gpuLimitBytes = Number(A.settings?.gpu_limit?.in_use_mb) > 0
      ? Number(A.settings.gpu_limit.in_use_mb) * 1024 * 1024
      : Number(A.settings?.gpu_limit?.total_ram_bytes) || 0;
    patchBudgetSplit(F, SM.computeBudgetSplitSummary(m, P.texts, gpuLimitBytes));

    const hasSsdBudget = F.sets.has("ssd_budget_gb");
    const ssdLocked = Boolean(m.settings.ssd_budget_gb?.locked);
    const mig = ssdMigrationState(m, P.texts);
    setHidden(F.deprecatedSsdNote, !hasSsdBudget);
    if (hasSsdBudget) {
      setText(F.deprecatedSsdText, mig.canMigrate
        ? `Legacy alias: ssd_budget_gb (${mig.value} GiB) can migrate directly to Weight budget (GiB) with decimal precision.`
        : mig.exceedsMem
          ? `Legacy alias: ssd_budget_gb (${mig.value} GiB) exceeds memory_budget_gb (${SM.formatGiBShort(mig.memVal)} GiB). Remove ssd_budget_gb or raise memory_budget_gb before migrating.`
          : "Legacy alias: ssd_budget_gb cannot be set alongside weight_budget_gb. Remove ssd_budget_gb to use Weight budget (GiB).");
      if (F.deprecatedSsdBtn.getAttribute("aria-busy") !== "true") {
        setText(F.deprecatedSsdBtn, mig.canMigrate ? "Migrate to Weight budget" : "Remove legacy ssd_budget_gb");
      }
      F.deprecatedSsdBtn.classList.toggle("primary", mig.canMigrate);
      F.deprecatedSsdBtn.classList.toggle("danger", !mig.canMigrate);
    }
    setHidden(F.deprecatedSsdBtn, ssdLocked || m.settings.ssd_budget_gb?.file == null);
    F.deprecatedSsdBtn.disabled = deleting || savingForm || F.deprecatedSsdBtn.getAttribute("aria-busy") === "true";

    // Unified Prompt Cache live SSD meter & Clear cache button inside Domain 4
    const ns = m.state === "ready" ? (A.cache?.namespaces ?? []).find((x) => x.model === m.id) ?? null : null;
    setHidden(F.cacheBox, !(m.state === "ready" && ns));
    setHidden(F.cacheEmpty, Boolean(m.state === "ready" && ns));
    if (m.state === "ready" && ns) {
      const savedDiskGb = Number(m.settings.prefix_cache_disk_gb?.file);
      const rawCap = Number(ns.tier?.cap_bytes) || (Number.isFinite(savedDiskGb) && savedDiskGb > 0 ? savedDiskGb * GiB : 0) || Number(A.settings?.server?.prefix_cache_disk_gb?.effective_bytes) || 0;
      const hasCap = Number.isFinite(rawCap) && rawCap > 0;
      const agoStr = adminAgo(ns.newest_mtime, Date.now());
      const nsKvp = Number(ns.kvp_bytes) || 0;
      const cSig = `${ns.bytes}|${hasCap ? rawCap : 0}|${ns.entries}|${agoStr}|${nsKvp}`;
      if (F.cacheMeterSig !== cSig) {
        F.cacheMeterSig = cSig;
        F.cacheMeter.update({
          value: ns.bytes,
          max: hasCap ? rawCap : 0,
          thresholds: hasCap ? { warn: 80, err: 95 } : null,
          tone: "info",
          captionLeft: hasCap ? `SSD cache used: ${adminBytes(ns.bytes)} / ${adminBytes(rawCap)}` : `SSD cache used: ${adminBytes(ns.bytes)} (uncapped)`,
          captionRight: `${ns.entries} ${ns.entries === 1 ? "entry" : "entries"}${nsKvp > 0 ? ` · ${adminBytes(nsKvp)} .kvp` : ""} · last used ${agoStr}`,
        });
      }
      const mine = A.busy.has(JSON.stringify(reqModel(m.id)));
      setText(F.cacheBtn, mine ? "Clearing…" : `Clear this model's cache (${adminBytes(ns.bytes)})…`);
      F.cacheBtn.disabled = A.busy.size > 0 || deleting;
      if (mine) F.cacheBtn.setAttribute("aria-busy", "true"); else F.cacheBtn.removeAttribute("aria-busy");
    } else {
      setText(F.cacheEmptyText, m.state === "ready" ? (A.cache ? "Nothing cached yet. Prompts save automatically after the first reply." : "Loading cache status…") : "Load this model to inspect or clear its live SSD prompt cache.");
    }

    // Patch domain headers, badges, filters, and CollapsiblePane open/closed persistence
    const dirtyList = dirtyKeys(m, visSpecs);
    const badList = invalidKeys(m);
    const refusedList = refusedKeys(m);
    const domains = domainStateOf(F, m, { specs: visSpecs, cacheNs: ns, effortInfo: think, dirtyKeys: dirtyList, invalidKeys: badList, refusedKeys: refusedList });
    const totalFiltered = domains.reduce((sum, d) => sum + d.filterMatchCount, 0);
    F.domainFilterSeg.updateOption("all", { label: `All domains (${domains.length})` });
    F.domainFilterSeg.updateOption("customized", { label: `Customized (${totalFiltered})` });
    const domFilter = P.domainFilter || "all";
    if (F.domainFilterSeg.getValue() !== domFilter) F.domainFilterSeg.setValue(domFilter, { silent: true });

    const adv = modeNow() === "advanced";
    const dirtySet = new Set(dirtyList);
    const badSet = new Set(badList);
    const refusedSet = new Set(refusedList);
    let visibleDomains = 0;

    for (const d of domains) {
      const uiD = F.domains.get(d.id);
      if (!uiD) continue;
      const matchesFilter = domFilter === "all" || d.filterMatchCount > 0;
      setHidden(uiD.paneEl, !matchesFilter);
      if (matchesFilter) visibleDomains++;

      setText(uiD.sumEl, d.summary);
      UI.patchData(uiD.paneEl, "customizedCount", d.customizedCount);
      UI.patchData(uiD.paneEl, "dirtyCount", d.dirtyCount);
      UI.patchData(uiD.paneEl, "lockedCount", d.lockedCount);
      UI.patchData(uiD.paneEl, "invalidCount", d.invalidCount);

      const headPills = [];
      if (d.invalidCount > 0) headPills.push([`${d.invalidCount} invalid`, "err", false]);
      if (d.refusedCount > 0) headPills.push([`${d.refusedCount} refused`, "err", false]);
      if (d.dirtyCount > 0) headPills.push([`${d.dirtyCount} unsaved`, "warn", false]);
      if (d.customizedCount > 0) headPills.push([`${d.customizedCount} customized`, "accent", false]);
      if (d.lockedCount > 0) headPills.push([`${d.lockedCount} locked`, "neutral", true]);
      if (d.liveTag) headPills.push([d.liveTag, "ok", false]);
      if (d.streamingTag) headPills.push([d.streamingTag, d.streamingTag === "Resident" ? "neutral" : "warn", false]);
      fill(uiD.badgesEl, JSON.stringify(headPills), () => headPills.map(([lbl, tone, lockIc]) =>
        lockIc
          ? h("span", { class: "badge ui-pill", "data-ui": "status-pill", "data-tone": tone }, icon("lock", 10), h("span", { class: "ui-pill-label", text: lbl }))
          : UI.StatusPill.create({ label: lbl, tone }).el));

      // Row visibility under `Customized` filter
      const rowMatches = (k) => domFilter === "all" || SM.isKeyCustomized(m, k) || dirtySet.has(k) || badSet.has(k) || refusedSet.has(k) || Boolean(m.settings[k]?.locked);
      for (const k of uiD.quickKeys) { const S = F.sets.get(k); if (S) setHidden(S.row, !rowMatches(k)); }
      if (uiD.tuningWrap) {
        let visTuning = 0, tCust = 0, tDirty = 0, tBad = 0, tRefused = 0, tLocked = 0;
        for (const k of uiD.tuningKeys) {
          const S = F.sets.get(k);
          const vis = rowMatches(k);
          if (S) setHidden(S.row, !vis);
          if (vis) visTuning++;
          if (SM.isKeyCustomized(m, k)) tCust++;
          if (dirtySet.has(k)) tDirty++;
          if (badSet.has(k)) tBad++;
          if (refusedSet.has(k)) tRefused++;
          if (m.settings[k]?.locked) tLocked++;
        }
        setHidden(uiD.tuningWrap, visTuning === 0);
        setText(uiD.tuningTitleEl, `Tuning (${visTuning})`);
        const tPills = [];
        if (tBad > 0) tPills.push([`${tBad} invalid`, "err"]);
        if (tRefused > 0) tPills.push([`${tRefused} refused`, "err"]);
        if (tDirty > 0) tPills.push([`${tDirty} unsaved`, "warn"]);
        if (tCust > 0) tPills.push([`${tCust} custom`, "accent"]);
        fill(uiD.tuningBadgesEl, JSON.stringify(tPills), () => tPills.map(([lbl, tone]) => UI.StatusPill.create({ label: lbl, tone }).el));

        const wantTOpen = tBad > 0 || tRefused > 0 || (P.tuningOpen[d.id] ?? (adv || domFilter === "customized" || tCust > 0 || tDirty > 0 || tLocked > 0));
        if (wantTOpen && !uiD.tuningCtrl.isOpen()) uiD.tuningCtrl.open({ reason: "sync" });
        else if (!wantTOpen && uiD.tuningCtrl.isOpen()) uiD.tuningCtrl.close({ reason: "sync" });
      }

      const wantOpen = d.invalidCount > 0 || d.refusedCount > 0 || (P.domainOpen[d.id] ?? (adv || domFilter === "customized" || d.defaultOpen || d.dirtyCount > 0));
      if (wantOpen && !uiD.paneCtrl.isOpen()) uiD.paneCtrl.open({ reason: "sync" });
      else if (!wantOpen && uiD.paneCtrl.isOpen()) uiD.paneCtrl.close({ reason: "sync" });
      UI.patchData(uiD.paneEl, "state", uiD.paneCtrl.isOpen() ? "open" : "closed");
    }
    setHidden(F.emptyFilter, !(domFilter === "customized" && visibleDomains === 0));
    patchDomainToolbar(F, m);

    // Smart Sticky Savebar
    const keys = [...dirtySet], n = keys.length;
    setHidden(F.savebar, n === 0);
    const impact = SM.computeSaveImpact(m, keys, badList, P.texts);
    UI.patchData(F.savebar, "dirtyCount", n);
    UI.patchData(F.savebar, "invalidCount", badList.length);
    UI.patchData(F.savebar, "reloadNeeded", String(impact.reloadNeeded));
    setText(F.saveMsg, `${n} change${n === 1 ? "" : "s"}${badList.length ? ` · ${badList.length} invalid` : ""}`);
    F.saveImpact.update({ label: impact.label, tone: impact.tone, hidden: !impact.label });
    const busySave = deleting || Boolean(F.saving) || F.save.getAttribute("aria-busy") === "true" || F.saveReload.getAttribute("aria-busy") === "true";
    F.save.disabled = badList.length > 0 || busySave;
    F.save.classList.toggle("primary", !impact.canSaveAndReload);
    setHidden(F.saveReload, !impact.canSaveAndReload);
    F.saveReload.disabled = badList.length > 0 || busySave;
    F.discard.disabled = busySave;

    syncRowEditDot(m.id, n > 0);
  }
  async function actOn(id, kind) {
    if (A.deleting.has(id)) return false;
    if (A.deleteConfirm === id) A.deleteConfirm = null;
    if ((kind === "unload" || kind === "reload") && chatAbort && $("modelSelect").value === id) {
      const verb = kind === "unload" ? "Unload" : "Reload";
      if (!(await confirmAction({ title: `${verb} ${id}?`, body: "The reply being written will stop.", confirm: verb }))) return false;
      chatAbort?.abort();
    }
    const nextSeq = (A.propsSeq.get(id) ?? 0) + 1;
    A.propsSeq.set(id, nextSeq);
    A.propsApplied.set(id, nextSeq);
    A.props.delete(id);
    A.propsSig.delete(id);
    await modelStore.act(id, kind);
    if (info(id)?.state === "ready") refreshModelProps(id);
    return true;
  }
  async function deleteModel(id) {
    if (!id || A.deleting.has(id) || (A.form?.id === id && A.form.saving)) return false;
    if (chatAbort && $("modelSelect")?.value === id) {
      if (!(await confirmAction({ title: `Delete ${id}?`, body: "The reply being written will stop.", confirm: "Delete" }))) return false;
      if (A.deleting.has(id) || (A.form?.id === id && A.form.saving)) return false;
      chatAbort?.abort();
      for (let i = 0; i < 10 && chatAbort; i += 1) await new Promise((r) => setTimeout(r, 20));
      if (A.deleting.has(id) || (A.form?.id === id && A.form.saving)) return false;
    }
    A.deleteConfirm = null;
    A.deleting.add(id);
    renderAll();
    try {
      const r = await postJson("/v1/models/delete", { model: id });
      A.per.delete(id);
      A.props.delete(id);
      A.propsSig.delete(id);
      A.propsSeq.delete(id);
      A.propsApplied.delete(id);
      A.previews.delete(id);
      if (hashId() === id) history.replaceState(null, "", "/models");
      if (A.auto === id) A.auto = null;
      const freed = r?.freed_bytes > 0 ? ` (freed ${adminBytes(r.freed_bytes)})` : "";
      toast(`Deleted ${id}${freed}`, "ok");
      await invalidate({ models: true, settings: true, failures: true });
      if (D.store.value) refreshDownloads();
      return true;
    } catch (e) {
      failToast("Delete model", e);
      return false;
    } finally {
      A.deleting.delete(id);
      renderAll();
    }
  }
  // The page's copy of the file follows a save at once, so the form is clean before the next poll.
  function noteSaved(F, set) {
    let row = A.settings?.models?.find((x) => x.id === F.id);
    if (!row && Array.isArray(A.settings?.models)) {
      row = { id: F.id, settings: {} };
      A.settings.models.push(row);
    }
    for (const [k, v] of Object.entries(set)) {
      delete per(F.id).texts[k];
      if (row) row.settings[k] = { ...row.settings[k], file: v, source: v === null ? "default" : "file" };
    }
    A.rowsRev += 1;
  }
  function ssdMigrationState(m, draftTexts = {}) {
    const ssd = m?.settings?.ssd_budget_gb;
    const wt = m?.settings?.weight_budget_gb;
    const ssdVal = ssd?.file != null ? Number(ssd.file) : NaN;
    const ssdValid = Number.isInteger(ssdVal) && ssdVal >= 1 && ssdVal <= 512 && !ssd?.invalid;
    const wtDraft = draftTexts && "weight_budget_gb" in draftTexts && String(draftTexts.weight_budget_gb).trim() !== "";
    const wtUnset = wt?.file == null && !wt?.locked && !wt?.invalid && !wtDraft;
    const memRaw = SM.effectiveRaw(m, "memory_budget_gb", {});
    const memVal = memRaw !== "" && /^\d+(?:\.\d+)?$/.test(memRaw.trim()) ? Number(memRaw) : null;
    const fitsMem = memVal == null || !Number.isFinite(memVal) || ssdVal <= memVal + 1e-6;
    const exceedsMem = Boolean(ssdValid && !ssd?.locked && wtUnset && !fitsMem);
    const canMigrate = Boolean(ssdValid && !ssd?.locked && wtUnset && fitsMem);
    return { canMigrate, exceedsMem, value: ssdValid ? ssdVal : null, memVal };
  }
  async function migrateSsdBudget(F) {
    const m = info(F.id);
    if (!m || A.deleting.has(F.id) || F.saving) return;
    const mig = ssdMigrationState(m, per(F.id).texts);
    if (!mig.canMigrate) return removeSaved(F, "ssd_budget_gb", F.deprecatedSsdBtn);
    let migrated = false;
    F.saving = true;
    try {
      await withBusy(F.deprecatedSsdBtn, "Migrating…", async () => {
        if (info(F.id) && A.form === F) patchDetail(info(F.id));
        try {
          const setPayload = { weight_budget_gb: mig.value, ssd_budget_gb: null };
          await postJson("/v1/settings", { model: F.id, set: setPayload });
          migrated = true;
          noteSaved(F, setPayload);
          const P = per(F.id);
          for (const k of ["ssd_budget_gb", "weight_budget_gb"]) {
            delete P.errors[k];
            delete P.badInput[k];
            delete P.refused[k];
            F.sets.get(k)?.control?.node?.removeAttribute?.("aria-invalid");
          }
          toast(`Migrated ssd_budget_gb (${mig.value} GiB) to Weight budget (GiB).`);
        } catch (e) { failToast("Migrate", e); }
      });
    } finally {
      F.saving = false;
      if (info(F.id) && A.form === F) patchDetail(info(F.id));
    }
    await invalidate({ models: true, settings: true, failures: migrated && F.id });
  }
  async function removeSaved(F, key, btnOverride = null) {
    if (A.deleting.has(F.id) || F.saving) return;
    let removed = false;
    const targetBtn = btnOverride || F.sets.get(key)?.remove;
    if (!targetBtn) return;
    F.saving = true;
    try {
      await withBusy(targetBtn, "Removing…", async () => {
        if (info(F.id) && A.form === F) patchDetail(info(F.id));
        try {
          await postJson("/v1/settings", { model: F.id, set: { [key]: null } });
          removed = true;
          noteSaved(F, { [key]: null });
          delete per(F.id).errors[key];
          delete per(F.id).badInput[key];
          delete per(F.id).refused[key];
          controlInput(F.sets.get(key)?.control)?.removeAttribute?.("aria-invalid");
          toast(`Removed the saved ${KEY[key][0].toLowerCase()}.`);
        } catch (e) { failToast("Remove", e); }
      });
    } finally {
      F.saving = false;
      if (info(F.id) && A.form === F) patchDetail(info(F.id));
    }
    await invalidate({ models: true, settings: true, failures: removed && F.id });
  }
  async function saveModel(F, { reloadAfter = false } = {}) {
    if (F.saving || A.deleting.has(F.id)) return;
    const m = info(F.id);
    if (!m) return;
    const P = per(F.id), { set } = adminChanges(F.specs, m.settings, sendable(m), P.badInput);
    if (!Object.keys(set).length) return;
    const lowered = adminContextWithinBudget(set, m.settings);
    let shown = null;
    adminSaveStarted(P);
    if (lowered && m.settings.ctx_size?.locked) {
      const ctxRow = F.sets.get("max_kv_tokens")?.row;
      adminSaveRefused(P, ctxRow ? "max_kv_tokens" : null, labelled(lowered));
      shown = ctxRow ?? F.saveErr;
      await invalidate({ models: true, settings: true });
      shown?.scrollIntoView({ block: "nearest" });
      return;
    }
    const triggerBtn = reloadAfter ? F.saveReload : F.save;
    const siblingSave = reloadAfter ? F.save : F.saveReload;
    if (triggerBtn.disabled) return;
    let savedOk = false, doneMsg = "";
    F.saving = true;
    if (A.deleteConfirm === F.id) A.deleteConfirm = null;
    siblingSave.disabled = true;
    F.discard.disabled = true;
    try {
      await withBusy(triggerBtn, "Saving…", async () => {
        if (info(F.id) && A.form === F) patchDetail(info(F.id));
        try {
          if (A.deleting.has(F.id) || !info(F.id)) return;
          const r = await postJson("/v1/settings", { model: F.id, set });
          savedOk = true;
          noteSaved(F, set);
          const modelMsg = typeof r.applied?.model === "string" ? r.applied.model : "";
          doneMsg = modelMsg === "applied to the running tier"
            ? "Saved. Applied to the running tier."
            : modelMsg === "applied to the running model"
              ? "Saved. Applied to the running model."
              : modelMsg.startsWith("saved; ") && /now/.test(modelMsg)
                ? `Saved. ${sentence(modelMsg.slice(7))}`
                : r.model_loaded
                  ? `Saved. Reload ${F.id} to use them.`
                  : `Saved. Applies the next time ${F.id} loads.`;
          if (!reloadAfter) toast(lowered ? `${doneMsg} ${lowered}` : doneMsg);
        } catch (e) {
          // A refusal that names a setting belongs on that setting's row; either way it is shown there, not as a toast.
          const raw = adminErrorText(e), key = F.specs.find((sp) => new RegExp(`\\b${sp.name}\\b`).test(raw))?.name, text = labelled(raw);
          const keyRow = key ? F.sets.get(key)?.row : null;
          adminSaveRefused(P, keyRow ? key : null, text);
          shown = keyRow ?? F.saveErr;
        }
      });
    } finally {
      F.saving = false;
      F.discard.disabled = false;
      if (info(F.id) && A.form === F) patchDetail(info(F.id));
    }
    await invalidate({ models: true, settings: true, cache: !shown && "prefix_cache_disk_gb" in set, failures: !shown && F.id });
    if (A.deleting.has(F.id) || !info(F.id)) return;
    if (savedOk && reloadAfter) {
      const reloaded = await actOn(F.id, "reload");
      if (!reloaded) toast(lowered ? `${doneMsg} ${lowered}` : doneMsg);
      else if (lowered) toast(`Saved and reloading ${F.id}. ${lowered}`);
    }
    shown?.scrollIntoView({ block: "nearest" });
  }

  // One clear at a time: every clear control stays off from the confirmation until the refreshed bytes are on screen.
  async function clearCache({ title, body, bytes, kept, req }) {
    if (A.busy.size) return;
    const rows = [["Frees", adminBytes(bytes)], ...(kept ? [["Kept", kept]] : [])];
    if (!(await confirmAction({ title, body, rows, confirm: `Clear ${adminBytes(bytes)}` })) || A.busy.size) return;
    A.busy.add(JSON.stringify(req));
    renderAll();
    try {
      const r = await postJson("/v1/prefix-cache/clear", req);
      const parts = [`Freed ${adminBytes(r.freed_bytes ?? r.stale_freed_bytes)}.`];
      if (r.busy_models?.length) parts.push(`Busy, not cleared: ${r.busy_models.join(", ")}.`);
      if (r.skipped_live_namespaces) parts.push(`${r.skipped_live_namespaces} in use by another server, kept.`);
      toast(parts.join(" "));
    } catch (e) { failToast("Clear", e); }
    try { await invalidate({ settings: true, cache: true }); } finally { A.busy.clear(); renderAll(); }
  }
  const reqModel = (id) => ({ scope: "model", model: id });
  const clearModel = (id) => clearCache({ title: `Clear ${id}'s cache?`, body: "Deletes this model's saved conversations. Follow-up requests re-read their prompts in full until it rebuilds.",
    bytes: (A.cache?.namespaces ?? []).find((n) => n.model === id)?.bytes ?? 0, req: reqModel(id) });
  const clearNamespace = (n) => clearCache({ title: "Clear this cache?", body: "Deletes a cache no loaded model uses. It cannot be restored.", bytes: n.bytes, req: { scope: "namespace", id: n.id } });
  const staleBytes = (c) => c.namespaces.filter((n) => !n.model && !n.held_by_other_process).reduce((a, n) => a + n.bytes, 0);
  const allBytes = (c) => c.namespaces.filter((n) => !n.held_by_other_process).reduce((a, n) => a + n.bytes, 0);
  const kvpBytes = (c) => c.namespaces.filter((n) => !n.held_by_other_process).reduce((a, n) => a + (Number(n.kvp_bytes) || 0), 0);
  function clearScope(scope) {
    const c = A.cache, all = scope === "all", kvp = scope === "kvp";
    if (!c) return;
    const loaded = c.namespaces.filter((n) => n.model).map((n) => n.model), other = c.namespaces.filter((n) => n.held_by_other_process).length;
    return clearCache({
      title: kvp ? "Clear .kvp sidecars?" : all ? "Clear all caches?" : "Clear unused caches?",
      body: kvp ? "Deletes SSD KV-offload .kvp page sidecars. Offloaded prompts will re-read from scratch until they rebuild." : all ? `Deletes every cache${loaded.length ? `, including ${loaded.join(", ")}'s` : ""}. Requests re-read their prompts in full until they rebuild.` : "Deletes the caches no loaded model uses. A model rebuilds its cache as you chat; these cannot be restored.",
      bytes: kvp ? kvpBytes(c) : all ? allBytes(c) : staleBytes(c),
      kept: kvp ? (other ? `${other} in use by another server` : "") : [...(all ? [] : loaded.map((id) => `${id} (loaded)`)), ...(other ? [`${other} in use by another server`] : [])].join(", "),
      req: { scope },
    });
  }
  q("clearStale").addEventListener("click", () => clearScope("stale"));
  q("clearAll").addEventListener("click", () => clearScope("all"));
  q("clearKvp")?.addEventListener("click", () => clearScope("kvp"));

  // The wired-limit command: the limit in MB is the box (default: RAM in GB less 4), kept in this browser.
  const WIRED_KEY = "sushi-wired-limit-mb", WIRED_SPEC = { type: "int", min: 1, max: 4294967 };
  const wiredDefault = () => { const g = A.settings?.gpu_limit; return g ? Math.max(1, Math.round(g.total_ram_bytes / 2 ** 30) * 1000 - 4000) : 0; };
  const wiredSaved = () => { const v = readStore(WIRED_KEY); return v !== null && /^\d+$/.test(v) ? v : ""; };
  const wiredRow = setRow("wired_limit_mb", "Limit (MB)", "wiredMb", "iogpu.wired_limit_mb: how much memory the GPU may wire. The two user-wire limits get the same amount in bytes. Empty uses the default: the Mac's memory in GB less 4.", "iogpu.wired_limit_mb");
  const wiredIn = h("input", { id: "wiredMb", type: "text", inputmode: "numeric", autocomplete: "off", "aria-label": "GPU memory limit in MB", oninput: () => { A.wiredText = wiredIn.value; renderWired(); }, onkeydown: (e) => enterTo(wiredSave)(e) });
  const wiredSave = h("button", { class: "btn sm primary", id: "wiredSave", type: "button", onclick: () => {
    const text = wiredIn.value.trim();
    if (text === "") dropStore(WIRED_KEY); else if (adminControlValue(WIRED_SPEC, text).ok) writeStore(WIRED_KEY, String(adminControlValue(WIRED_SPEC, text).value));
    A.wiredText = null;
    toast("Saved in this browser.", "ok");
    renderWired();
  } });
  wiredRow.ctl.append(h("div", { class: "row-in" }, wiredIn, wiredSave), wiredRow.hint, wiredRow.bad);
  q("wiredSet").replaceWith(wiredRow.row);
  q("wiredCopy").append(icon("copy", 14));
  q("wiredCopy").addEventListener("click", () => copyText(q("wiredCmd").textContent));
  const applyModeOf = (applies) => /at once/.test(applies || "") ? "now" : /next[- ]start|until a start/.test(applies || "") ? "next-start" : "next-load";
  function syncFieldRowState(rowEl, { source = "default", applyMode = "next-load", dirty = false, invalid = false, locked = false } = {}) {
    if (!rowEl) return;
    UI?.patchData(rowEl, "source", source);
    UI?.patchData(rowEl, "applyMode", applyMode);
    UI?.patchData(rowEl, "dirty", String(Boolean(dirty)));
    UI?.patchData(rowEl, "invalid", String(Boolean(invalid)));
    UI?.patchData(rowEl, "locked", String(Boolean(locked)));
  }

  function renderWired() {
    const def = wiredDefault();
    setHidden(q("secWired"), !def);
    setHidden(q("wiredCard"), !def);
    if (!def) return;
    const saved = wiredSaved();
    if (A.wiredText === saved) A.wiredText = null;
    if (A.wiredText == null) wiredIn.value = saved || String(def);
    const text = wiredIn.value.trim(), parsed = adminControlValue(WIRED_SPEC, text);
    const shown = saved || String(def), dirty = text !== shown;
    const mb = text === "" ? def : parsed.ok ? parsed.value : null;
    setText(q("wiredCmd"), mb ? `sudo sysctl iogpu.wired_limit_mb=${mb} vm.global_user_wire_limit=${mb * 2 ** 20} vm.user_wire_limit=${mb * 2 ** 20}` : "");
    q("wiredCopy").disabled = !mb;
    setHidden(wiredSave, !dirty);
    wiredSave.disabled = !dirty || (text !== "" && !parsed.ok);
    setText(wiredSave, text === "" ? "Use default" : "Save");
    setText(wiredRow.bad, text !== "" && !parsed.ok ? "Enter a whole number of MB." : "");
    wiredIn.setAttribute("aria-invalid", String(!!wiredRow.bad.textContent));
    syncFieldRowState(wiredRow.row, { source: saved ? "file" : "default", applyMode: "next-start", dirty, invalid: !!wiredRow.bad.textContent, locked: false });
    setText(wiredRow.hint, `Default ${def} (Mac memory ${Math.round(A.settings.gpu_limit.total_ram_bytes / 2 ** 30)} GB less 4)`);
    // The three wire limits as they read now, and whether sushi started under another one.
    const g = A.settings.gpu_limit, mbText = (n) => n ? adminBytes(n * 2 ** 20) : "macOS default";
    const kv = [["iogpu.wired_limit_mb", mbText(g.iogpu_mb)], ["vm.global_user_wire_limit", adminBytes(g.global_user_wire_bytes)], ["vm.user_wire_limit", adminBytes(g.user_wire_bytes)]];
    fill(q("wiredNow"), JSON.stringify(kv), () => kvRows(kv, kv.map(([k]) => k)));
    setHidden(q("wiredWarn"), g.iogpu_mb === g.in_use_mb);
    setText(q("wiredWarn"), `sushi started with ${mbText(g.in_use_mb)}. Restart sushi to use the new GPU limit.`);
  }
  // The range is the server's, as for the request limit. The launch flag shows read-only in the box.
  const marginSpec = (p) => ({ type: "int", min: p.min, max: p.max });
  const marginRow = setRow("wired_margin_gib", "Safety margin (GB)", "marginGib", "Memory under the GPU limit that sushi never plans to use, kept for macOS and your other apps.", keyTerm("wired_margin_gib", "GPU safety margin"));
  const marginIn = h("input", { id: "marginGib", type: "text", inputmode: "numeric", autocomplete: "off", placeholder: "Default (0)", "aria-label": "Safety margin under the GPU memory limit in GB", oninput: () => { A.marginText = marginIn.value; typed("wired_margin_gib"); renderMargin(A.settings.server.wired_margin_gib); }, onkeydown: (e) => enterTo(marginSave)(e) });
  const marginSave = h("button", { class: "btn sm primary", id: "marginSave", type: "button", text: "Save", onclick: () => {
    const v = adminControlValue(marginSpec(A.settings.server.wired_margin_gib), marginIn.value);
    if (v.ok) saveServer("wired_margin_gib", v.value, "Saved.", marginSave, "Saving…");
  } });
  marginRow.ctl.append(h("div", { class: "row-in" }, marginIn, marginSave), marginRow.hint, marginRow.bad);
  q("marginSet").replaceWith(marginRow.row);
  const GB_SPEC = { type: "int", min: 0, max: 1048576 };
  // Assigned space reuses the setting row; the models folder is chosen on the Models page.
  const cacheRow = setRow("prefix_cache_disk_gb", "Assigned space", "cacheGb", "How much disk space saved conversations may take, in GiB. More space keeps more conversations ready to continue fast; 0 turns the cache off.", keyTerm("prefix_cache_disk_gb", "SSD prefix cache size"));
  const enterTo = (button) => (e) => { if (e.key === "Enter") { e.preventDefault(); if (!button.disabled && !button.hidden) button.click(); } };
  // Typing starts a new attempt: the last refusal of this setting goes.
  const typed = (key) => { delete A.serr[key]; };
  const cacheIn = h("input", { id: "cacheGb", type: "text", inputmode: "numeric", autocomplete: "off", placeholder: "Default", "aria-label": "Assigned prompt cache space in GiB", oninput: () => { A.cacheText = cacheIn.value; typed("prefix_cache_disk_gb"); renderSettings(); }, onkeydown: (e) => enterTo(cacheSave)(e) });
  const cacheUnit = h("span", { class: "muted", text: "GiB" }), cacheWarn = h("div", { class: "warn", role: "status", hidden: true });
  const cacheSave = h("button", { class: "btn sm primary", id: "cacheSave", type: "button", text: "Save", onclick: saveCache });
  cacheRow.ctl.append(h("div", { class: "row-in" }, cacheIn, cacheUnit, cacheSave), cacheRow.bad, cacheWarn);
  q("cacheSet").replaceWith(cacheRow.row);

  const MEM_GB_SPEC = { type: "number", min: 0, max: 512, max_decimals: 1 };
  const cacheMemRow = setRow("prefix_cache_mem_gb", "RAM cache size", "cacheMemGb", "How much RAM saved prompts may keep in memory for instant reuse without SSD reads, in GiB. Empty or 0 turns the RAM cache off by default; a model's own setting outranks it.", keyTerm("prefix_cache_mem_gb", "RAM prefix cache size"));
  const cacheMemIn = h("input", { id: "cacheMemGb", type: "text", inputmode: "decimal", autocomplete: "off", placeholder: "Default (Off)", "aria-label": "RAM prompt cache size in GiB", oninput: () => { A.cacheMemText = cacheMemIn.value; typed("prefix_cache_mem_gb"); renderCacheMem(A.settings.server.prefix_cache_mem_gb); }, onkeydown: (e) => enterTo(cacheMemSave)(e) });
  const cacheMemUnit = h("span", { class: "muted", text: "GiB" });
  const cacheMemSave = h("button", { class: "btn sm primary", id: "cacheMemSave", type: "button", text: "Save", onclick: saveCacheMem });
  cacheMemRow.ctl.append(h("div", { class: "row-in" }, cacheMemIn, cacheMemUnit, cacheMemSave), cacheMemRow.bad);
  q("cacheMemSet").replaceWith(cacheMemRow.row);

  // The default port: where `sushi --serve` binds without --port, and what sushibar and `sushi launch` target.
  const PORT_SPEC = { type: "int", min: 1, max: 65535 };
  const portRow = setRow("port", "Default port", "portNum", "The number after the colon in this page's address. Change it only if another app already uses this port.", keyTerm("port"));
  const portIn = h("input", { id: "portNum", type: "text", inputmode: "numeric", autocomplete: "off", placeholder: "Default (12345)", "aria-label": "Default port", oninput: () => { A.portText = portIn.value; typed("port"); renderPort(A.settings.server.port); }, onkeydown: (e) => enterTo(portSave)(e) });
  const portSave = h("button", { class: "btn sm primary", id: "portSave", type: "button", text: "Save", onclick: () => {
    const v = adminControlValue(PORT_SPEC, portIn.value);
    if (v.ok) saveServer("port", v.value, v.value === null ? "Back to the default port." : "Saved.", portSave, "Saving…");
  } });
  const portWarn = h("div", { class: "warn", role: "status", hidden: true });
  portRow.ctl.append(h("div", { class: "row-in" }, portIn, portSave), portRow.bad, portWarn);
  q("portSet").replaceWith(portRow.row);

  // MCP Board single Enable/Disable switch (`--mcp-port`): off by default (0 -> zero threads, 0% idle CPU);
  // all agentic/fleet defaults (Fast Model, auto-compact %, max turns, default access) live inside Board -> Board Settings.
  const mcpServerPort = () => Number(A.settings?.server?.port?.flag ?? A.settings?.server?.port?.file ?? A.settings?.server?.port?.default ?? 12345);
  const mcpSuggestedPort = (p) => {
    const base = p?.suggested ?? 12346, srvPort = mcpServerPort();
    return base === srvPort ? (base === 65535 ? 12345 : base + 1) : base;
  };
  const mcpPortRow = setRow("mcp_port", "Enable MCP Board", null, "Enable or disable the loopback HTTP MCP Board server (127.0.0.1). Enabling automatically uses ~/.sushi/workspace unless a custom absolute workspace path is set below. Off uses zero threads and 0% idle CPU.", keyTerm("mcp_port", "MCP message board"));
  const mcpStatusPill = UI?.StatusPill?.create({ label: "Off · 0% idle CPU", tone: "neutral", dot: "off", mono: true });
  if (mcpStatusPill && q("mcpCardBadgeHost")) q("mcpCardBadgeHost").replaceChildren(mcpStatusPill.el);
  function mcpBoardEnabledFile() {
    const raw = A.settings?.server?.board?.enabled;
    if (raw && typeof raw === "object") {
      if (raw.locked && raw.flag != null) {
        if (typeof raw.flag === "boolean") return raw.flag;
        const n = Number(raw.flag);
        return Number.isFinite(n) ? n > 0 : !isOff(String(raw.flag));
      }
      return typeof raw.file === "boolean" ? raw.file : null;
    }
    return typeof raw === "boolean" ? raw : null;
  }
  async function saveMcpToggle(nextVal, targetBtn) {
    if (A.savingServer.has("mcp_port") || A.settings?.server?.mcp_port?.locked) return;
    const enabled = nextVal > 0;
    const msg = enabled ? `MCP Board enabled on port ${nextVal}.` : "MCP Board disabled.";
    if (!A.settings?.server?.board) {
      return saveServer("mcp_port", nextVal, msg, targetBtn, "Saving…");
    }
    adminAttempt(A.serr, "mcp_port");
    A.savingServer.add("mcp_port");
    if (mcpToggleSeg) {
      mcpToggleSeg.setValue(enabled ? "on" : "off", { silent: true });
      mcpToggleSeg.setLocked(true);
    } else {
      mcpPortToggle.disabled = true;
    }
    const wasText = targetBtn && !mcpToggleSeg ? targetBtn.textContent : null;
    if (targetBtn) {
      targetBtn.setAttribute("aria-busy", "true");
      if (wasText !== null) targetBtn.textContent = "Saving…";
    }
    let saved = false;
    try {
      try {
        const r = await postJson("/v1/settings", { server: { mcp_port: nextVal, board: { enabled } } });
        typed("mcp_port");
        toast(typeof r.applied?.mcp_port === "string" && r.applied.mcp_port ? sentence(r.applied.mcp_port) : msg);
        A.mcpPortText = null;
        saved = true;
      } catch (e) {
        A.serr.mcp_port = adminErrorText(e);
        if (A.view !== "settings") failToast("mcp_port", e);
      }
      await invalidate({ models: true, settings: true, failures: saved });
    } finally {
      A.savingServer.delete("mcp_port");
      if (targetBtn) {
        targetBtn.removeAttribute("aria-busy");
        if (wasText !== null) targetBtn.textContent = wasText;
      }
      if (A.settings?.server?.mcp_port) renderMcpPort(A.settings.server.mcp_port);
    }
  }
  const mcpToggleSeg = UI?.SegmentedControl?.create({
    id: "mcpPortToggle",
    label: "Enable MCP Board",
    value: "off",
    options: [
      { value: "off", label: "Disabled" },
      { value: "on", label: "Enabled" },
    ],
    onChange: (val) => {
      const p = A.settings?.server?.mcp_port;
      const suggested = mcpSuggestedPort(p);
      const nextVal = val === "on" ? (p?.file != null && Number(p.file) > 0 ? Number(p.file) : suggested) : 0;
      const targetBtn = mcpToggleSeg.el.querySelector(`button[data-value="${val}"]`) || mcpToggleSeg.el;
      saveMcpToggle(nextVal, targetBtn);
    },
  });
  const mcpPortToggle = mcpToggleSeg ? mcpToggleSeg.el : h("button", { class: "btn sm", id: "mcpPortToggle", type: "button", text: "Enable (12346)", onclick: () => {
    const p = A.settings?.server?.mcp_port;
    const be = mcpBoardEnabledFile();
    const active = be === true || (be === null && p && p.file != null && p.file > 0);
    const suggested = mcpSuggestedPort(p);
    const nextOn = p?.file != null && Number(p.file) > 0 ? Number(p.file) : suggested;
    saveMcpToggle(active ? 0 : nextOn, mcpPortToggle);
  } });
  const mcpBoardSettingsBtn = UI?.ActionButton?.create({
    label: "Configure fleet defaults in Board →",
    variant: "ghost",
    size: "xs",
    onClick: () => {
      if (A.settings) window.sushiBoard?.syncSettings?.(A.settings);
      q("navBoard")?.click();
      window.sushiBoard?.openSettings?.();
    },
  });
  const mcpActions = h("div", { class: "mcp-switch-actions" }, mcpPortToggle, ...(mcpBoardSettingsBtn ? [mcpBoardSettingsBtn.el] : []));
  mcpPortRow.ctl.append(mcpActions, mcpPortRow.bad);
  q("mcpPortSet").replaceWith(mcpPortRow.row);

  function validateWorkspaceRoot(raw) {
    const text = String(raw ?? "").trim();
    if (text === "") return { ok: true, value: null, error: "" };
    if (/[\x00-\x1f\x7f]/.test(text)) return { ok: false, value: null, error: "Path must not contain control characters." };
    if (!(text.startsWith("/") || text === "~" || text.startsWith("~/"))) return { ok: false, value: null, error: "Enter an absolute path starting with /, ~, or ~/ (or leave blank for ~/.sushi/workspace)." };
    if (text.split("/").includes("..")) return { ok: false, value: null, error: "Path must not contain '..' segments." };
    return { ok: true, value: text, error: "" };
  }
  const mcpWorkspaceRow = setRow("workspace_root", "Default workspace directory", "mcpWorkspaceRoot", "Absolute path or ~/... directory where MCP Board workers run by default. Leave blank to use ~/.sushi/workspace. Applies at the next start.", keyTerm("workspace_root", "MCP workspace directory"));
  const mcpWorkspaceIn = h("input", {
    id: "mcpWorkspaceRoot",
    class: "mono",
    type: "text",
    autocomplete: "off",
    spellcheck: "false",
    placeholder: "~/.sushi/workspace",
    "aria-label": "Default workspace directory",
    oninput: () => {
      A.mcpWorkspaceText = mcpWorkspaceIn.value;
      typed("workspace_root");
      if (A.settings?.server?.board?.workspace_root) renderMcpWorkspaceRoot(A.settings.server.board.workspace_root, A.settings.server.board.mcp_root);
    },
    onkeydown: (e) => enterTo(mcpWorkspaceSave)(e),
  });
  const mcpWorkspaceSave = h("button", {
    class: "btn sm primary",
    id: "mcpWorkspaceSave",
    type: "button",
    text: "Save",
    onclick: () => {
      const v = validateWorkspaceRoot(mcpWorkspaceIn.value);
      if (v.ok) saveMcpWorkspaceRoot(v.value, mcpWorkspaceSave);
    },
  });
  const mcpWorkspaceReset = h("button", {
    class: "btn sm",
    id: "mcpWorkspaceReset",
    type: "button",
    text: "Reset",
    title: "Reset to default (~/.sushi/workspace)",
    onclick: () => saveMcpWorkspaceRoot(null, mcpWorkspaceReset),
  });
  mcpWorkspaceRow.ctl.append(h("div", { class: "row-in" }, mcpWorkspaceIn, mcpWorkspaceSave, mcpWorkspaceReset), mcpWorkspaceRow.hint, mcpWorkspaceRow.bad);
  q("mcpWorkspaceRootSet").replaceWith(mcpWorkspaceRow.row);

  async function saveMcpWorkspaceRoot(value, targetBtn) {
    const ws = A.settings?.server?.board?.workspace_root;
    if (A.savingServer.has("workspace_root") || ws?.locked) return;
    adminAttempt(A.serr, "workspace_root");
    A.savingServer.add("workspace_root");
    mcpWorkspaceIn.disabled = true;
    if (targetBtn !== mcpWorkspaceSave) mcpWorkspaceSave.disabled = true;
    if (targetBtn !== mcpWorkspaceReset) mcpWorkspaceReset.disabled = true;
    const label = value === null ? "Resetting…" : "Saving…";
    const fallbackMsg = value === null
      ? "Workspace directory reset to default (~/.sushi/workspace). Applies at the next start."
      : "Workspace directory saved. Applies at the next start.";
    let saved = false;
    try {
      await withBusy(targetBtn, label, async () => {
        try {
          const r = await postJson("/v1/settings", { server: { board: { workspace_root: value } } });
          typed("workspace_root");
          toast(typeof r.applied?.board === "string" && r.applied.board ? sentence(r.applied.board) : fallbackMsg);
          A.mcpWorkspaceText = null;
          saved = true;
        } catch (e) {
          A.serr.workspace_root = adminErrorText(e);
          if (A.view !== "settings") failToast("workspace_root", e);
        }
      });
      await invalidate({ models: true, settings: true, failures: saved });
    } finally {
      A.savingServer.delete("workspace_root");
      if (A.settings?.server?.board?.workspace_root) {
        renderMcpWorkspaceRoot(A.settings.server.board.workspace_root, A.settings.server.board.mcp_root);
      }
    }
  }

  // The range is the server's, so the page never refuses a value the server takes or the reverse.
  const requestSpec = (p) => ({ type: "int", min: p.min, max: p.max });
  const requestRow = setRow("max_request_mb", "Request size limit", "requestMb", "The largest request sushi accepts, in MiB. Every message resends the whole conversation, images included, so a long chat with many images can be refused as too large. 128 fits most; raise it only after such a refusal.", keyTerm("max_request_mb", "HTTP request size limit"));
  const requestIn = h("input", { id: "requestMb", type: "text", inputmode: "numeric", autocomplete: "off", placeholder: "Default (128)", "aria-label": "HTTP request size limit in MiB", oninput: () => { A.requestText = requestIn.value; typed("max_request_mb"); renderRequestLimit(A.settings.server.max_request_mb); }, onkeydown: (e) => enterTo(requestSave)(e) });
  const requestSave = h("button", { class: "btn sm primary", id: "requestSave", type: "button", text: "Save", onclick: () => {
    const v = adminControlValue(requestSpec(A.settings.server.max_request_mb), requestIn.value);
    if (v.ok) saveServer("max_request_mb", v.value, "Saved.", requestSave, "Saving…");
  } });
  requestRow.ctl.append(h("div", { class: "row-in" }, requestIn, h("span", { class: "muted", text: "MiB" }), requestSave), requestRow.bad);
  q("requestSet").replaceWith(requestRow.row);

  // Every model's default for Max concurrent requests; a model's own value outranks it, and --max-concurrent outranks both.
  const concurrentSpec = (p) => ({ type: "int", min: p.min, max: p.max });
  const concurrentRow = setRow("max_concurrent", "Max concurrent requests", "concurrentN", "Maximum requests of one model that run in parallel, for every model that has no value of its own.", keyTerm("max_concurrent", ""));
  const concurrentIn = h("input", { id: "concurrentN", type: "text", inputmode: "numeric", autocomplete: "off", placeholder: "Default (1)", "aria-label": "Max concurrent requests per model", oninput: () => { A.concurrentText = concurrentIn.value; typed("max_concurrent"); renderConcurrent(A.settings.server.max_concurrent); }, onkeydown: (e) => enterTo(concurrentSave)(e) });
  const concurrentSave = h("button", { class: "btn sm primary", id: "concurrentSave", type: "button", text: "Save", onclick: () => {
    const v = adminControlValue(concurrentSpec(A.settings.server.max_concurrent), concurrentIn.value);
    if (v.ok) saveServer("max_concurrent", v.value, "Saved.", concurrentSave, "Saving…");
  } });
  concurrentRow.ctl.append(h("div", { class: "row-in" }, concurrentIn, concurrentSave), concurrentRow.hint, concurrentRow.bad);
  q("concurrentSet").replaceWith(concurrentRow.row);

  // The on/off server keys: Default, On or Off. A file value of null is the default, shown as "Default (On)".
  const TOGGLE_KEYS = [
    ["update_check", "updateSet", "sushi releases", "Look for a newer sushi release on GitHub once a day. Off stops automatic checks; a check you start yourself still runs.", "When a newer sushi is out, a banner offers it. Nothing installs without you."],
    ["pack_update_check", "packUpdateSet", "Model packs", "Look for a newer revision of each model pack on Hugging Face once a day. Off stops automatic checks, the Available list's included; Check again on Available still looks.", "A model with a newer version gets a note on Models. Nothing downloads without you."],
    ["skip_mem_preflight", "memorySet", "Skip the memory check before loading", "Load a model even when sushi thinks there is not enough free memory. The check is cautious and can refuse a model that would fit. If the model really does not fit, the Mac can run out of memory: sushi may crash or the system may stall.", "Turn this on only if a model you know fits is refused with \"Not enough free memory\". If it does not fit, the Mac can run out of memory: sushi may crash or the whole system may stall. Applies to the next load."],
    ["continue_after_thought", "thoughtSet", "Continue a reply that ends its turn with only its thinking", "When a model ends its turn with its thinking and no answer or tool call, sushi closes the thought and lets it continue once, so agents do not receive an empty turn. On by default.", "The reply says so beside its finish (finish_details, or stop_details on /v1/messages). Off returns the thought alone, as the model left it."],
    ["hf_cache", "hfCacheSet", "Hugging Face Hub cache", "Also discover models already downloaded into your Hugging Face Hub cache. Read-only: sushi never downloads into or modifies this cache. Off by default.", "Discover models already downloaded with huggingface-cli or hf in your Hugging Face Hub cache (read-only). Rescans at once without restarting."],
  ].map(([key, slot, label, help, tip]) => {
    const row = setRow(key, label, null, tip, keyTerm(key));
    const btns = [[null, "Default"], [true, "On"], [false, "Off"]].map(([value, text]) => h("button", { type: "button", "data-value": String(value), text, onclick: async (e) => {
      const button = e.currentTarget;
      if (A.savingServer.has(key) || A.settings?.server?.[key]?.locked) return;
      if (key === "skip_mem_preflight" && value === true && !(await confirmAction({ title: "Skip the memory check?", body: "A model that does not fit can make the Mac run out of memory: sushi may crash or the whole system may stall.", confirm: "Skip the check", cancel: "Cancel" }))) return;
      if (A.savingServer.has(key) || A.settings?.server?.[key]?.locked) return;
      saveServer(key, value, "Saved.", button, "Saving…");
    } }));
    const tri = h("div", { class: "tri", role: "group", "aria-label": label, "data-ui": "segmented-control" }, ...btns);
    row.ctl.append(tri, row.bad);
    q(slot).replaceWith(row.row);
    return { key, row, btns, tri, help };
  });
  const TOGGLE_BY_KEY = new Map(TOGGLE_KEYS.map((t) => [t.key, t]));

  const BAN_SCRIPT_CHOICES = [[null, "Default (Off)"], ["off", "Off"], ["cjk", "CJK"]];
  const banScriptRow = setRow(
    "ban_script",
    "Ban script in output",
    null,
    "Suppresses output tokens of the selected writing script from sampling at model load while keeping prompt tokenization intact. Applies at each model's next load.",
    keyTerm("ban_script", "output script suppression"),
  );
  const banScriptBtns = BAN_SCRIPT_CHOICES.map(([value, text]) => h("button", {
    type: "button",
    "data-value": String(value),
    text,
    onclick: (e) => {
      const button = e.currentTarget;
      if (A.savingServer.has("ban_script") || A.settings?.server?.ban_script?.locked) return;
      saveServer("ban_script", value, "Saved.", button, "Saving…");
    },
  }));
  const banScriptTri = h("div", { class: "tri", role: "group", "aria-label": "Ban script in output", "data-ui": "segmented-control" }, ...banScriptBtns);
  banScriptRow.ctl.append(banScriptTri, banScriptRow.bad);
  q("banScriptSet").replaceWith(banScriptRow.row);

  const KV_OFFLOAD_CHOICES = [[null, "Default (Off)"], ["off", "Off"], ["on", "On"]];
  const KV_OFFLOAD_HELP = "(Experimental) Spills KV-cache pages to the SSD and prefetches them behind decode so very long contexts fit in RAM; the memory bill sizes the RAM page pool itself. Applies at each model's next load; models with no offloadable KV ignore it.";
  const kvOffloadRow = setRow(
    "kv_offload",
    "SSD KV offload",
    null,
    KV_OFFLOAD_HELP,
    keyTerm("kv_offload", "SSD KV-cache offload"),
  );
  const kvOffloadBtns = KV_OFFLOAD_CHOICES.map(([value, text]) => h("button", {
    type: "button",
    "data-value": String(value),
    text,
    onclick: (e) => {
      const button = e.currentTarget;
      if (A.savingServer.has("kv_offload") || A.settings?.server?.kv_offload?.locked) return;
      saveServer("kv_offload", value, "Saved.", button, "Saving…");
    },
  }));
  const kvOffloadTri = h("div", { class: "tri", role: "group", "aria-label": "SSD KV offload", "data-ui": "segmented-control" }, ...kvOffloadBtns);
  kvOffloadRow.ctl.append(kvOffloadTri, kvOffloadRow.bad);
  q("kvOffloadSet").replaceWith(kvOffloadRow.row);

  // The thinking-effort card: one tab per family, a row per effort word.
  const E = { fam: null, drafts: {}, defaults: {}, sel: {}, errs: {}, serr: "", sig: {}, saving: false };
  const effFam = () => A.settings?.effort?.families?.find((f) => f.family === E.fam);
  // The default a request gets now: the --think word while the flag locks it, else the draft (which is what a save writes).
  const effShownDefault = (fam) => fam.default.locked ? fam.default.value : E.defaults[fam.family];
  function effortBase(fam) { return { rows: Object.fromEntries(fam.rows.map((r) => [r.word, effortDraftOf(r)])), def: fam.default.file ?? fam.default.builtin }; }
  // The drafts follow the server until the user edits; a save or a reset drops them.
  function effortSync(fam) {
    const sig = JSON.stringify(fam);
    if (E.sig[fam.family] === sig && E.drafts[fam.family]) return;
    E.sig[fam.family] = sig;
    if (!E.drafts[fam.family] || !effortDirty(fam)) { const b = effortBase(fam); E.drafts[fam.family] = b.rows; E.defaults[fam.family] = b.def; }
  }
  function effortDirty(fam) {
    const b = effortBase(fam), d = E.drafts[fam.family];
    return !!d && (JSON.stringify(b.rows) !== JSON.stringify(d) || b.def !== E.defaults[fam.family]);
  }
  const effortTabs = q("effortTabs");
  function effortTab(next, focus) {
    if (!next || next === E.fam) return;
    E.fam = next; E.serr = "";
    renderEffort(A.settings.effort);
    if (focus) effortTabs.querySelector(`[data-fam="${next}"]`)?.focus();
  }
  effortTabs.addEventListener("keydown", (e) => {
    const fams = [...effortTabs.querySelectorAll("button")].map((b) => b.dataset.fam), i = fams.indexOf(E.fam);
    const step = { ArrowRight: 1, ArrowLeft: -1, Home: -i, End: fams.length - 1 - i }[e.key];
    if (step === undefined) return;
    e.preventDefault();
    effortTab(fams[(i + step + fams.length) % fams.length], true);
  });
  function effortEdit(word, change) {
    const fam = effFam();
    Object.assign(E.drafts[fam.family][word], change);
    E.sel[fam.family] = word; E.serr = "";
    renderEffort(A.settings.effort);
  }
  function effortRowNode(fam, row, locked) {
    const word = row.word, d = E.drafts[fam.family][word], off = word === "off", id = `eff-${word}`;
    const fold = row.builtin.fold_to;
    const offeredBox = h("input", { type: "checkbox", role: "switch", id: `${id}-on`, "aria-label": `Accept ${word}`, checked: d.offered, disabled: off && !fam.off_offerable,
      "data-tip": off && !fam.off_offerable ? "This template has no thinking-off switch." : fold ? `${effortUses(fam.family, word, fold)}. Untick to refuse ${word}.` : `Default: ${row.builtin.offered ? "offered" : "not offered"}.`,
      onchange: (e) => effortEdit(word, { offered: e.currentTarget.checked, own: e.currentTarget.checked && d.own }) });
    let sendsCell, sendsBox = null, presetBtns = [];
    if (off) sendsCell = h("span", { class: "muted", text: "thinking off" });
    else if (fam.sends.kind === "scale") {
      const box = h("input", { type: "text", inputmode: "numeric", autocomplete: "off", id: `${id}-sends`, "aria-label": `${word} sends`, placeholder: String(row.builtin.sends), value: d.sends,
        oninput: (e) => { E.drafts[fam.family][word].sends = e.currentTarget.value.trim(); E.sel[fam.family] = word; E.serr = ""; effortPatch(); } });
      sendsBox = box;
      presetBtns = Object.entries(fam.sends.presets).map(([name, n]) =>
        h("button", { type: "button", text: String(n), "data-tip": `${name}: the encoder's own ${name} is ${n}.`, "aria-pressed": String(d.sends === String(n) || (d.sends === "" && row.builtin.sends === n)),
          onclick: () => effortEdit(word, { sends: n === row.builtin.sends ? "" : String(n) }) }));
      const chips = h("span", { class: "presets", role: "group", "aria-label": `${word} presets` }, ...presetBtns);
      sendsCell = h("span", { style: "display:inline-flex;align-items:center" }, box, chips);
    } else {
      const foldNow = effortIsFold(row, d) || (!!fold && !d.offered);
      sendsCell = h("select", { id: `${id}-sends`, "aria-label": `${word} sends`, class: d.sends === "" ? "builtin" : "",
        "data-tip": fold ? `${effortUses(fam.family, word, fold)}. Pick a value to give ${word} its own.` : null,
        onchange: (e) => effortEdit(word, { sends: e.currentTarget.value, offered: e.currentTarget.value !== "" || d.offered }) },
        h("option", { value: "", text: foldNow ? `same as ${fold}` : row.builtin.sends == null ? "Choose…" : String(row.builtin.sends) }), ...fam.sends.choices.map((c) => h("option", { value: c, text: c })));
      sendsCell.value = d.sends;
      sendsBox = sendsCell;
    }
    const capBox = off ? null : h("input", { type: "text", inputmode: "numeric", autocomplete: "off", id: `${id}-cap`, "aria-label": `${word} cap in tokens`,
      placeholder: effortIsFold(row, d) ? `same as ${fold}` : row.builtin.cap != null ? String(row.builtin.cap) : "none", value: d.cap,
      oninput: (e) => { E.drafts[fam.family][word].cap = e.currentTarget.value.trim(); E.sel[fam.family] = word; E.serr = ""; effortPatch(); } });
    const capCell = capBox || h("span", { class: "muted", text: "-" });
    const radio = h("input", { type: "radio", name: "effortDefault", id: `${id}-def`, "aria-label": `${word} is the default`, checked: effShownDefault(fam) === word, disabled: locked,
      onchange: () => { E.defaults[fam.family] = word; E.sel[fam.family] = word; E.serr = ""; renderEffort(A.settings.effort); } });
    const bad = h("span", { class: "bad", role: "alert", "data-bad": word });
    const changedTag = h("span", { class: "tag", "data-changed": "", hidden: true, text: "changed" });
    const tr = h("tr", { "data-word": word, class: off ? "off-row" : "" },
      h("th", { scope: "row", class: "word" }, h("span", { text: word }), changedTag, bad), h("td", {}, offeredBox), h("td", {}, sendsCell), h("td", {}, capCell), h("td", {}, radio));
    tr._refs = { bad, changedTag, sendsBox, capBox, inputs: [sendsBox, capBox].filter(Boolean), presetBtns };
    tr.addEventListener("focusin", () => { if (E.sel[fam.family] !== word) { E.sel[fam.family] = word; effortPatch(); } });
    tr.addEventListener("click", () => { if (E.sel[fam.family] !== word) { E.sel[fam.family] = word; effortPatch(); } });
    return tr;
  }
  // The parts that change as the user types: errors, the selection, the preview and the buttons.
  function effortPatch() {
    const ef = A.settings?.effort, fam = effFam();
    if (!fam) return;
    const drafts = E.drafts[fam.family], def = E.defaults[fam.family], sel = E.sel[fam.family] ?? effShownDefault(fam);
    const rowByWord = new Map();
    for (const r of fam.rows) rowByWord.set(r.word, r);
    const serrHead = E.serr ? E.serr.split(":")[0] : "";
    let invalid = false, serrMatchedRow = false;
    for (const tr of q("effortRows").children) {
      const word = tr.dataset.word;
      const row = rowByWord.get(word);
      const draft = drafts[word];
      if (!row || !draft) continue;
      const refs = tr._refs;
      const prob = effortRowProblem(fam, word, draft, def, row);
      const matched = !!serrHead && new RegExp(`\\b${word}\\b`).test(serrHead);
      const msg = prob || (matched ? E.serr : "");
      if (matched && !prob) serrMatchedRow = true;
      if (prob) invalid = true;
      setText(refs ? refs.bad : tr.querySelector("[data-bad]"), msg);
      const inputs = refs ? refs.inputs : tr.querySelectorAll("input[type=text], select");
      for (const n of inputs) n.setAttribute("aria-invalid", String(!!msg && ((/^Sends/.test(msg) && /sends$/.test(n.id)) || (/^Cap/.test(msg) && /cap$/.test(n.id)))));
      tr.classList.toggle("sel", word === sel);
      const box = refs ? refs.sendsBox : tr.querySelector(`#eff-${word}-sends`);
      const fold = row.builtin.fold_to;
      if (box && box.tagName === "SELECT") {
        box.classList.toggle("builtin", box.value === "");
        setText(box.options[0], fold && (effortIsFold(row, draft) || !draft.offered) ? `same as ${fold}` : row.builtin.sends == null ? "Choose…" : String(row.builtin.sends));
      }
      const capBox = refs ? refs.capBox : tr.querySelector(`#eff-${word}-cap`);
      const capHint = effortIsFold(row, draft) ? `same as ${fold}` : row.builtin.cap != null ? String(row.builtin.cap) : "none";
      const changed = effortRowChanged(row, draft);
      tr.classList.toggle("changed", changed);
      setHidden(refs ? refs.changedTag : tr.querySelector("[data-changed]"), !changed);
      if (capBox && capBox.placeholder !== capHint) capBox.placeholder = capHint;
      const presets = refs ? refs.presetBtns : tr.querySelectorAll(".presets button");
      const builtinSends = String(row.builtin.sends);
      for (const b of presets) b.setAttribute("aria-pressed", String(draft.sends === b.textContent || (draft.sends === "" && builtinSends === b.textContent)));
    }
    const p = effortPreview(fam, sel, drafts);
    fill(q("effortPreview"), JSON.stringify(p), () => [h("span", { text: p.head }), ...(p.text ? [h("span", { class: "mono", text: p.text })] : [])]);
    const dirty = effortDirty(fam), hasFile = fam.rows.some((r) => r.file) || fam.default.file != null;
    const busy = Boolean(E.saving) || q("effortSave").getAttribute("aria-busy") === "true" || q("effortReset").getAttribute("aria-busy") === "true";
    setHidden(q("effortSave"), !dirty);
    setHidden(q("effortUndo"), !dirty);
    q("effortSave").disabled = invalid || busy;
    q("effortUndo").disabled = busy;
    setHidden(q("effortReset"), !hasFile);
    q("effortReset").disabled = busy;
    if (q("effortReset").getAttribute("aria-busy") !== "true") setText(q("effortReset"), `Reset ${EFFORT_FAMILY_LABEL[fam.family]} to defaults`);
    setText(q("effortErr"), E.serr && !serrMatchedRow ? E.serr : "");
    setHidden(q("effortErr"), !q("effortErr").textContent);
    badges(q("effortBadges"), { locked: false, file: hasFile ? true : null }, ef.applies);
  }
  function renderEffort(ef) {
    if (!ef) return;
    const fams = ef.families ?? [];
    if (!E.fam || !fams.some((f) => f.family === E.fam)) E.fam = fams[0]?.family ?? null;
    fill(effortTabs, fams.map((f) => f.family).join() + E.fam, () => fams.map((f) => h("button", { type: "button", role: "tab", "data-fam": f.family, text: EFFORT_FAMILY_LABEL[f.family] ?? f.family,
      "aria-selected": String(f.family === E.fam), "aria-pressed": String(f.family === E.fam), tabindex: f.family === E.fam ? "0" : "-1", onclick: () => effortTab(f.family) })));
    const fam = effFam();
    if (!fam) return;
    effortSync(fam);
    const locked = !!fam.default.locked;
    setText(q("effortFlag"), locked ? `Default set by ${fam.default.flag} at launch` : "");
    const sig = JSON.stringify([fam, E.drafts[fam.family], E.defaults[fam.family]]);
    const focusId = document.activeElement?.id;
    fill(q("effortRows"), sig, () => fam.rows.map((r) => effortRowNode(fam, r, locked)));
    if (focusId && document.activeElement?.id !== focusId) document.getElementById(focusId)?.focus();
    effortPatch();
  }
  async function effortSave(body, btn, label, done) {
    if (E.saving || btn.disabled) return;
    E.serr = "";
    const fam = E.fam;
    const snapDraft = JSON.stringify(E.drafts[fam]);
    const snapDef = E.defaults[fam];
    let saved = false;
    E.saving = true;
    for (const id of ["effortSave", "effortUndo", "effortReset"]) {
      const b = q(id);
      if (b && b !== btn) b.disabled = true;
    }
    try {
      await withBusy(btn, label, async () => {
        try {
          const r = await postJson("/v1/settings", body);
          E.serr = "";
          saved = true;
          toast(typeof r.applied?.effort === "string" ? sentence(r.applied.effort) : done);
        } catch (e) { E.serr = adminErrorText(e).replace(/^effort [a-z0-9_]+\./, ""); }
      });
      btn.disabled = true;
      await invalidate({ models: true, settings: true });
      // Drafts go only once the saved settings are in and only if the user did not edit while saving.
      if (saved && !A.error) {
        const unchanged = JSON.stringify(E.drafts[fam]) === snapDraft && E.defaults[fam] === snapDef;
        if (unchanged) {
          delete E.drafts[fam];
          E.sig[fam] = "";
        }
        if (A.settings?.effort) renderEffort(A.settings.effort);
      }
    } finally {
      E.saving = false;
      effortPatch();
    }
  }
  q("effortSave").addEventListener("click", () => { if (E.saving) return; const fam = effFam(); effortSave(effortPostBody(fam, E.drafts[fam.family], E.defaults[fam.family]), q("effortSave"), "Saving…", "Saved."); });
  q("effortUndo").addEventListener("click", () => { if (E.saving) return; const fam = effFam(); delete E.drafts[fam.family]; E.sig[fam.family] = ""; E.serr = ""; renderEffort(A.settings.effort); });
  q("effortReset").addEventListener("click", async () => {
    if (E.saving) return;
    const fam = effFam(), name = EFFORT_FAMILY_LABEL[fam.family];
    if (!(await confirmAction({ title: `Reset ${name} to defaults?`, body: `Every ${name} effort word goes back to its default from the next request.`, confirm: "Reset" })) || E.saving) return;
    effortSave({ effort: { [fam.family]: null } }, q("effortReset"), "Resetting…", `${name} is back to its defaults.`);
  });
  // The Models page's Edit link: Settings, on that family's tab.
  function openEffort(family) {
    E.fam = family;
    q("navSettings").click();
    requestAnimationFrame(() => { q("effortCard").scrollIntoView({ block: "start" }); effortTabs.querySelector(`[data-fam="${family}"]`)?.focus(); });
  }

  // The server's own words for when a server setting takes effect ("saved; applies at the next model load").
  const sentence = (note) => `${note[0].toUpperCase()}${note.slice(1)}.`;
  async function saveServer(key, value, text, btn, label) {
    if (A.savingServer.has(key)) return;
    adminAttempt(A.serr, key);
    A.savingServer.add(key);
    let saved = false;
    const toggleEntry = TOGGLE_BY_KEY.get(key) || (key === "ban_script" ? { key: "ban_script", btns: banScriptBtns, tri: banScriptTri } : key === "kv_offload" ? { key: "kv_offload", btns: kvOffloadBtns, tri: kvOffloadTri } : null);
    const isMcp = key === "mcp_port";
    const runPost = async () => {
      try {
        const r = await postJson("/v1/settings", { server: { [key]: value } });
        typed(key);
        toast(typeof r.applied?.[key] === "string" && r.applied[key] ? sentence(r.applied[key]) : text);
        if (key === "port") A.portText = null; else if (key === "mcp_port") A.mcpPortText = null; else if (key === "prefix_cache_disk_gb") A.cacheText = null; else if (key === "prefix_cache_mem_gb") A.cacheMemText = null; else if (key === "max_request_mb") A.requestText = null; else if (key === "max_concurrent") A.concurrentText = null; else if (key === "wired_margin_gib") A.marginText = null;
        saved = true;
      } catch (e) {
        A.serr[key] = adminErrorText(e);
        if (A.view !== "settings") failToast(key === "hf_cache" ? "Hugging Face cache" : key, e);
      }
    };
    if (isMcp) {
      if (mcpToggleSeg) {
        mcpToggleSeg.setValue(Number(value) > 0 ? "on" : "off", { silent: true });
        mcpToggleSeg.setLocked(true);
      } else {
        mcpPortToggle.disabled = true;
      }
      const wasText = btn && !mcpToggleSeg ? btn.textContent : null;
      if (btn) {
        btn.setAttribute("aria-busy", "true");
        if (wasText !== null && label) btn.textContent = label;
      }
      try {
        await runPost();
        await invalidate({ models: true, settings: true, failures: saved });
      } finally {
        A.savingServer.delete(key);
        if (btn) {
          btn.removeAttribute("aria-busy");
          if (wasText !== null) btn.textContent = wasText;
        }
        if (A.settings?.server?.mcp_port) renderMcpPort(A.settings.server.mcp_port);
      }
      return;
    }
    if (toggleEntry) {
      const isToggleBtn = toggleEntry.btns.includes(btn);
      const wasText = btn ? btn.textContent : null;
      for (const b of toggleEntry.btns) b.disabled = true;
      UI?.patchData(toggleEntry.tri, "locked", "true");
      if (btn) {
        btn.disabled = true;
        btn.setAttribute("aria-busy", "true");
        if (label) btn.textContent = label;
      }
      try {
        await runPost();
        await invalidate({ models: true, settings: true, failures: saved });
      } finally {
        A.savingServer.delete(key);
        if (btn) {
          btn.removeAttribute("aria-busy");
          if (wasText !== null) btn.textContent = wasText;
          if (!isToggleBtn) btn.disabled = false;
        }
        if (A.settings?.server) {
          if (key === "ban_script" && A.settings.server.ban_script) renderBanScript(A.settings.server.ban_script);
          else if (key === "kv_offload" && A.settings.server.kv_offload) renderKvOffload(A.settings.server.kv_offload);
          else renderToggles(A.settings.server);
        }
        if (A.view === "models" && !isToggleBtn) renderModels();
      }
      return;
    }
    try {
      await withBusy(btn, label, runPost);
      await invalidate({ models: true, settings: true, cache: saved && key === "prefix_cache_disk_gb", failures: saved });
    } finally {
      A.savingServer.delete(key);
    }
  }
  async function saveCache() {
    const v = adminControlValue(GB_SPEC, cacheIn.value);
    if (!v.ok) return;
    if (v.value === 0 && !(await confirmAction({ title: "Turn the prompt cache off?", body: "Takes effect at the next model load; existing caches stay on disk until cleared.", confirm: "Turn off" }))) return;
    saveServer("prefix_cache_disk_gb", v.value, v.value === null ? "Back to the default size." : "Saved.", cacheSave, "Saving…");
  }
  async function saveCacheMem() {
    const v = adminControlValue(MEM_GB_SPEC, cacheMemIn.value);
    if (!v.ok) return;
    saveServer("prefix_cache_mem_gb", v.value, v.value === null ? "Back to the default (off)." : "Saved.", cacheMemSave, "Saving…");
  }
  function renderSettings() {
    const s = A.settings, c = A.cache;
    if (!s) return;
    setHidden(q("settingsSkel"), true);
    for (const id of ["hfCacheCard", "cacheCard", "portCard", "requestCard", "repliesCard", "memoryCard", "updatesCard", "aboutCard"]) setHidden(q(id), false);
    for (const id of ["secStorage", "secServer"]) setHidden(q(id), false);
    renderWired();
    if (s.server.wired_margin_gib) renderMargin(s.server.wired_margin_gib);
    const hasConcurrent = !!s.server.max_concurrent;
    setHidden(q("secInference"), !s.effort && !hasConcurrent);
    setHidden(q("effortCard"), !s.effort);
    setHidden(q("concurrencyCard"), !hasConcurrent);
    renderEffort(s.effort);
    setText(q("settingsFile"), `Saved in ${s.file}`);
    if (c) renderCache(c, s.server.prefix_cache_disk_gb);
    if (s.server.prefix_cache_mem_gb) renderCacheMem(s.server.prefix_cache_mem_gb);
    if (s.server.port) renderPort(s.server.port);
    setHidden(q("mcpCard"), !s.server.mcp_port);
    if (s.server.mcp_port) renderMcpPort(s.server.mcp_port);
    const ws = s.server.board?.workspace_root;
    setHidden(mcpWorkspaceRow.row, !s.server.mcp_port || !ws);
    if (s.server.mcp_port && ws) renderMcpWorkspaceRoot(ws, s.server.board?.mcp_root);
    if (s.server.max_request_mb) renderRequestLimit(s.server.max_request_mb);
    if (s.server.max_concurrent) renderConcurrent(s.server.max_concurrent);
    const hasBanScript = !!s.server.ban_script;
    const hasKvOffload = !!s.server.kv_offload;
    setHidden(q("secAdvanced"), !hasBanScript && !hasKvOffload);
    setHidden(q("banScriptCard"), !hasBanScript);
    if (hasBanScript) renderBanScript(s.server.ban_script);
    setHidden(q("kvOffloadCard"), !hasKvOffload);
    if (hasKvOffload) renderKvOffload(s.server.kv_offload);
    renderToggles(s.server);
  }
  function renderKvOffload(st) {
    const locked = !!st.locked, saving = A.savingServer.has("kv_offload");
    const shown = locked ? String(st.flag ?? "off") : String(st.file);
    badges(kvOffloadRow.badge, st, st.applies);
    if (!saving) UI?.patchData(kvOffloadTri, "value", shown);
    UI?.patchData(kvOffloadTri, "locked", String(locked || saving));
    for (const b of kvOffloadBtns) {
      const sel = b.dataset.value === shown;
      b.disabled = locked || saving;
      if (!saving) {
        b.setAttribute("aria-pressed", String(sel));
        UI?.patchData(b, "selected", String(sel));
      }
    }
    setText(kvOffloadRow.help, locked ? flagHelp("kv_offload", st.flag) : KV_OFFLOAD_HELP);
    setText(kvOffloadRow.bad, A.serr.kv_offload || "");
    syncFieldRowState(kvOffloadRow.row, {
      source: locked ? "flag" : st.file != null ? "file" : "default",
      applyMode: applyModeOf(st.applies),
      dirty: false,
      invalid: !!kvOffloadRow.bad.textContent,
      locked,
    });
  }
  function renderBanScript(st) {
    const locked = !!st.locked, saving = A.savingServer.has("ban_script");
    const shown = locked ? String(st.flag ?? "off") : String(st.file);
    badges(banScriptRow.badge, st, st.applies);
    if (!saving) UI?.patchData(banScriptTri, "value", shown);
    UI?.patchData(banScriptTri, "locked", String(locked || saving));
    for (const b of banScriptBtns) {
      const sel = b.dataset.value === shown;
      b.disabled = locked || saving;
      if (!saving) {
        b.setAttribute("aria-pressed", String(sel));
        UI?.patchData(b, "selected", String(sel));
      }
    }
    setText(banScriptRow.help, locked
      ? flagHelp("ban_script", st.flag)
      : "Suppresses output tokens of the selected writing script from sampling (CJK blocks ideographs, Kana, Bopomofo, and CJK/fullwidth punctuation) while keeping prompt tokenization intact. Applies at each model's next load.");
    setText(banScriptRow.bad, A.serr.ban_script || "");
    syncFieldRowState(banScriptRow.row, {
      source: locked ? "flag" : st.file != null ? "file" : "default",
      applyMode: applyModeOf(st.applies),
      dirty: false,
      invalid: !!banScriptRow.bad.textContent,
      locked,
    });
  }
  function renderCacheMem(mem) {
    const busy = (b) => b.getAttribute("aria-busy") === "true";
    const locked = !!mem.locked, file = adminFileText(mem.file);
    badges(cacheMemRow.badge, mem, mem.applies);
    const shown = locked ? adminFileText(mem.flag) || (mem.ask_bytes ? adminBytes(mem.ask_bytes) : "off") : file;
    if (A.cacheMemText === shown) A.cacheMemText = null;
    if ((locked || A.cacheMemText === null) && cacheMemIn.value !== shown) cacheMemIn.value = shown;
    if (cacheMemIn.placeholder !== "Default (Off)") cacheMemIn.placeholder = "Default (Off)";
    setHidden(cacheMemUnit, locked);
    setText(cacheMemRow.help, locked ? flagHelp("prefix_cache_mem_gb", mem.flag) : "RAM budget for hot in-memory prompt reuse across models without their own value. Empty or 0 turns RAM caching off at each model's next load.");
    const text = cacheMemIn.value.trim(), parsed = adminControlValue(MEM_GB_SPEC, text), dirty = !locked && text !== file;
    cacheMemIn.disabled = locked;
    setHidden(cacheMemSave, !dirty);
    cacheMemSave.disabled = !dirty || !parsed.ok || busy(cacheMemSave);
    if (!busy(cacheMemSave)) setText(cacheMemSave, text === "" ? "Use default" : "Save");
    setText(cacheMemRow.bad, (dirty && text && !parsed.ok ? "Enter a number from 0 to 512 with at most 1 decimal digit (0 turns RAM caching off)." : "") || A.serr.prefix_cache_mem_gb || "");
    cacheMemIn.setAttribute("aria-invalid", String(!!cacheMemRow.bad.textContent));
    syncFieldRowState(cacheMemRow.row, { source: locked ? "flag" : mem.file != null ? "file" : "default", applyMode: applyModeOf(mem.applies), dirty, invalid: !!cacheMemRow.bad.textContent, locked });
  }
  function renderCache(c, gb) {
    const cap = gb.effective_bytes, used = c.total_bytes, busy = (b) => b.getAttribute("aria-busy") === "true", clearing = A.busy.size > 0;
    setText(q("cacheUsage"), `${used > 0 ? `${adminBytes(used)} of` : "Empty ·"} ${adminBytes(cap)} assigned`);
    setText(q("cacheFree"), c.volume ? `${adminBytes(c.volume.free_bytes)} free on disk` : "");
    const pct = cap > 0 ? Math.min(100, (100 * used) / cap) : 0;
    if (UI?.MeterBar?.sync) UI.MeterBar.sync(q("cacheMeter"), q("cacheBar"), { value: used, max: cap, thresholds: { warn: 80, err: 95 } });
    else {
      q("cacheBar").style.width = `${pct}%`;
      q("cacheMeter").setAttribute("aria-valuenow", String(Math.round(pct)));
    }
    const rate = A.rates.size ? [...A.rates.values()].reduce((a, b) => a + b, 0) : null;
    const volume = c.volume;
    const volumeLabel = volume?.name || "Cache disk not found";
    const cachePath = volume?.path || c.root || "-";
    const totalKvp = Number(c.total_kvp_bytes) || c.namespaces.reduce((a, n) => a + (Number(n.kvp_bytes) || 0), 0);
    const kvpNsCount = c.namespaces.filter((n) => (Number(n.kvp_bytes) || 0) > 0).length;
    const kv = [["Stored on", `${volumeLabel} · ${cachePath}`], ["Write rate", rate === null ? "-" : rate ? `${adminBytes(rate)}/s` : "idle"]];
    if (totalKvp > 0) kv.push(["KV-offload (.kvp)", `${adminBytes(totalKvp)} across ${kvpNsCount} ${kvpNsCount === 1 ? "cache" : "caches"}`]);
    fill(q("cacheKv"), JSON.stringify(kv), () => kvRows(kv, ["Stored on"]));
    const folderRow = q("cacheKv").querySelectorAll("span");
    if (folderRow.length > 1 && folderRow[1].title !== cachePath) folderRow[1].title = cachePath;
    const locked = !!gb.locked, file = adminFileText(gb.file);
    badges(cacheRow.badge, gb, gb.file === 0 && !locked ? "at the next load" : gb.applies);
    // A pinned size shows the flag as typed; the box is a draft only while it differs from what the page would show.
    const shown = locked ? adminFileText(gb.flag) || adminBytes(cap) : file;
    if (A.cacheText === shown) A.cacheText = null;
    if ((locked || A.cacheText === null) && cacheIn.value !== shown) cacheIn.value = shown;
    const askText = `Default (${+(gb.ask_bytes / GiB).toFixed(2)})`;
    if (cacheIn.placeholder !== askText) cacheIn.placeholder = askText;
    setHidden(cacheUnit, locked);
    setText(cacheRow.help, locked ? flagHelp("prefix_cache_disk_gb", gb.flag) : "Disk space for saved conversations, so a follow-up starts fast. A smaller size deletes the oldest at once; 0 turns the cache off at the next model load.");
    const text = cacheIn.value.trim(), parsed = adminControlValue(GB_SPEC, text), dirty = !locked && text !== file;
    cacheIn.disabled = locked;
    setHidden(cacheSave, !dirty);
    cacheSave.disabled = !dirty || !parsed.ok || busy(cacheSave);
    if (!busy(cacheSave)) setText(cacheSave, text === "" ? "Use default" : "Save");
    setText(cacheRow.bad, (dirty && text && !parsed.ok ? "Enter a whole number of GiB (0 turns the cache off)." : "") || A.serr.prefix_cache_disk_gb || "");
    cacheIn.setAttribute("aria-invalid", String(!!cacheRow.bad.textContent));
    syncFieldRowState(cacheRow.row, { source: locked ? "flag" : gb.file != null ? "file" : "default", applyMode: applyModeOf(gb.file === 0 && !locked ? "at the next load" : gb.applies), dirty, invalid: !!cacheRow.bad.textContent, locked });
    const want = dirty && parsed.ok && parsed.value !== null ? parsed.value * GiB : cap, room = c.volume ? c.volume.free_bytes + used : Infinity;
    setText(cacheWarn, want > room ? `More than this disk has free (${adminBytes(room)}, counting this cache's own use).` : "");
    setHidden(cacheWarn, want <= room);
    // The table is rebuilt only when the answer or the loaded set changed.
    const sig = A.stores.cache.text + rowsOf().filter((m) => m.state === "ready").map((m) => m.id) + [...A.busy] + JSON.stringify([...A.rates]) + A.staleExpanded + A.staleLimit;
    if (A.tbody !== sig) {
      A.tbody = sig;
      const now = Date.now(), td = (text, cls, extra) => h("td", { class: cls, text, ...extra });
      const clear = (fn, req) => { const mine = A.busy.has(JSON.stringify(req)); return h("button", { class: "btn sm danger", type: "button", text: mine ? "Clearing…" : "Clear…", disabled: clearing, "aria-busy": mine ? "true" : null, onclick: fn }); };
      const act = (n) => n.model ? clear(() => clearModel(n.model), reqModel(n.model)) : n.held_by_other_process ? h("span", { class: "muted", text: "kept: in use" })
        : clear(() => clearNamespace(n), { scope: "namespace", id: n.id });
      const perSec = (n) => { const r = A.rates.get(n.id); return r === undefined ? "-" : r ? `${adminBytes(r)}/s` : "idle"; };
      const nsSizeCell = (n) => {
        const phys = adminBytes(n.bytes);
        const subs = [];
        const logNote = adminCacheLogicalNote(n.bytes, n.logical_bytes);
        if (logNote) subs.push(h("span", { class: "muted", style: "display:block;font-size:var(--fs-xs)", text: logNote }));
        if ((Number(n.kvp_bytes) || 0) > 0) subs.push(h("span", { class: "muted", style: "display:block;font-size:var(--fs-xs)", text: `${adminBytes(n.kvp_bytes)} .kvp` }));
        return subs.length ? h("td", { class: "n" }, phys, ...subs) : td(phys, "n");
      };
      const nsRow = (n) => h("tr", {},
        h("td", { class: "wrap" }, h("span", { class: `dot ${n.model ? "ok" : "off"}`, style: "display:inline-block;margin-right:6px" }), n.model || (n.held_by_other_process ? "Other sushi server" : h("span", { class: "tip-u", tabindex: "0", text: "Unused", "data-tip": "No loaded model uses this cache: an older sushi version, a changed model, or a model that is not loaded.", "data-term": "stale prefix cache namespace" }))),
        nsSizeCell(n), td(adminAgo(n.newest_mtime, now)), td(String(n.entries), "n adv"), td(n.id.slice(0, 8), "adv mono", { title: n.id }),
        td(n.tier ? `${adminBytes(n.tier.used_bytes)} / ${adminBytes(n.tier.cap_bytes)}` : "-", "n adv"), td(n.tier ? adminBytes(n.tier.written_bytes) : "-", "n adv"), td(perSec(n), "n adv"),
        h("td", { class: "n" }, act(n)));
      // Many unused namespaces would make the page grow without bound: collapse them behind one summary row.
      const STALE_INLINE_LIMIT = 5;
      const STALE_PAGE_SIZE = 20;
      const active = c.namespaces.filter((n) => n.model || n.held_by_other_process);
      const stale = c.namespaces.filter((n) => !n.model && !n.held_by_other_process);
      let rows;
      if (stale.length <= STALE_INLINE_LIMIT) {
        A.staleExpanded = false;
        A.staleLimit = STALE_PAGE_SIZE;
        rows = c.namespaces.length ? c.namespaces.map(nsRow) : [h("tr", {}, h("td", { colspan: 9, class: "muted", text: "Nothing cached yet. Caches appear after a loaded model answers." }))];
      } else {
        const totalStaleBytes = stale.reduce((a, n) => a + (Number(n.bytes) || 0), 0);
        const totalStaleEntries = stale.reduce((a, n) => a + (Number(n.entries) || 0), 0);
        const newestStaleMtime = stale.reduce((a, n) => Math.max(a, Number(n.newest_mtime) || 0), 0);
        const mine = A.busy.has(JSON.stringify({ scope: "stale" }));
        const toggleStale = () => {
          if (A.staleExpanded) { A.staleExpanded = false; A.staleLimit = STALE_PAGE_SIZE; } else A.staleExpanded = true;
          renderSettings();
        };
        const summary = h("tr", { class: "cache-stale-summary", "data-role": "stale-summary" },
          h("td", { class: "wrap" },
            h("span", { class: "dot off", style: "display:inline-block;margin-right:6px" }),
            `${stale.length} unused caches`,
            " ",
            h("button", { class: "btn sm", type: "button", "data-action": "toggle-stale", text: A.staleExpanded ? "Hide list" : "Show list", onclick: toggleStale })),
          td(adminBytes(totalStaleBytes), "n"),
          td(adminAgo(newestStaleMtime, now)),
          td(String(totalStaleEntries), "n adv"),
          td("-", "adv"), td("-", "n adv"), td("-", "n adv"), td("-", "n adv"),
          h("td", { class: "n" }, h("button", { class: "btn sm danger", type: "button", text: mine ? "Clearing…" : "Clear all…", disabled: clearing, "aria-busy": mine ? "true" : null, onclick: () => clearScope("stale") })));
        rows = [...active.map(nsRow), summary];
        if (A.staleExpanded) {
          const shownStale = stale.slice(0, Math.min(stale.length, A.staleLimit));
          rows.push(...shownStale.map(nsRow));
          if (stale.length > A.staleLimit) {
            const remaining = stale.length - A.staleLimit;
            const show = Math.min(STALE_PAGE_SIZE, remaining);
            rows.push(h("tr", { class: "cache-stale-more", "data-role": "stale-more" },
              h("td", { colspan: 9 },
                h("button", { class: "btn sm", type: "button", text: `Show ${show} more (${remaining} remaining)`, onclick: () => { A.staleLimit += STALE_PAGE_SIZE; renderSettings(); } }),
                " ",
                h("button", { class: "btn sm", type: "button", text: "Hide list", onclick: toggleStale }))));
          }
        }
      }
      q("cacheRows").replaceChildren(...rows);
    }
    setHidden(q("clearBox"), allBytes(c) === 0);
    setHidden(q("clearNote"), staleBytes(c) === 0);
    for (const [id, bytes, label, scope] of [["clearStale", staleBytes(c), "Clear unused caches", "stale"], ["clearAll", allBytes(c), "Clear all caches", "all"], ["clearKvp", kvpBytes(c), "Clear .kvp sidecars", "kvp"]]) {
      if (!q(id)) continue;
      const mine = A.busy.has(JSON.stringify({ scope }));
      setText(q(id), mine ? "Clearing…" : `${label} (${adminBytes(bytes)})…`);
      setHidden(q(id), bytes === 0);
      q(id).disabled = bytes === 0 || clearing;
      if (mine) q(id).setAttribute("aria-busy", "true"); else q(id).removeAttribute("aria-busy");
    }
  }
  function renderToggles(srv) {
    for (const { key, row, btns, tri, help } of TOGGLE_KEYS) {
      const st = srv[key];
      if (!st) continue;
      const locked = !!st.locked, saving = A.savingServer.has(key), shown = locked ? String(!isOff(st.flag ?? "")) : String(st.file);
      badges(row.badge, st, st.applies);
      if (!saving) UI?.patchData(tri, "value", shown);
      UI?.patchData(tri, "locked", String(locked || saving));
      for (const b of btns) {
        const sel = b.dataset.value === shown;
        b.disabled = locked || saving;
        if (!saving) {
          b.setAttribute("aria-pressed", String(sel));
          UI?.patchData(b, "selected", String(sel));
        }
        if (b.dataset.value === "null" && !saving && b.getAttribute("aria-busy") !== "true") setText(b, `Default (${st.default ? "On" : "Off"})`);
      }
      const baseHelp = key === "hf_cache" && st.path ? `${help} Folder: ${st.path}.` : help;
      setText(row.help, locked ? flagHelp(key, st.flag) : baseHelp);
      setText(row.bad, A.serr[key] || "");
      syncFieldRowState(row.row, { source: locked ? "flag" : st.file != null ? "file" : "default", applyMode: applyModeOf(st.applies), dirty: false, invalid: !!row.bad.textContent, locked });
    }
  }
  function renderMargin(p) {
    const locked = !!p.locked, file = adminFileText(p.file), shown = locked ? adminFileText(p.flag) : file;
    badges(marginRow.badge, p, p.applies);
    if (A.marginText === shown) A.marginText = null;
    if ((locked || A.marginText === null) && marginIn.value !== shown) marginIn.value = shown;
    marginIn.placeholder = `Default (${p.default})`;
    setText(marginRow.help, "Memory under the GPU limit that sushi never plans to use. macOS, the window server and your other apps use GPU memory too; this keeps room for them so a long prompt cannot push the Mac into a freeze or make other apps fail when the limit is reached. Default 0 GB (auto): sushi automatically leaves other apps' measured GPU floor plus 512 MB slack unplanned under the limit. Raise it if your Mac stutters or apps misbehave while sushi works. It applies once a GPU limit is set with the command above.");
    setText(marginRow.hint, locked ? flagHelp("wired_margin_gib", p.flag) : "");
    const text = marginIn.value.trim(), parsed = adminControlValue(marginSpec(p), text), dirty = !locked && text !== file, busy = marginSave.getAttribute("aria-busy") === "true";
    marginIn.disabled = locked;
    setHidden(marginSave, !dirty);
    marginSave.disabled = !dirty || !parsed.ok || busy;
    if (!busy) setText(marginSave, text === "" ? "Use default" : "Save");
    setText(marginRow.bad, (dirty && text && !parsed.ok ? `Enter a whole number from ${p.min} to ${p.max} GB.` : "") || A.serr.wired_margin_gib || "");
    marginIn.setAttribute("aria-invalid", String(!!marginRow.bad.textContent));
    syncFieldRowState(marginRow.row, { source: locked ? "flag" : p.file != null ? "file" : "default", applyMode: applyModeOf(p.applies), dirty, invalid: !!marginRow.bad.textContent, locked });
  }
  function renderRequestLimit(p) {
    const file = adminFileText(p.file);
    badges(requestRow.badge, p, p.applies);
    if (A.requestText === file) A.requestText = null;
    if (A.requestText === null && requestIn.value !== file) requestIn.value = file;
    requestIn.placeholder = `Default (${p.default})`;
    setText(requestRow.help, "How large one request may be, its conversation and images included. A larger limit lets one request use more memory.");
    const text = requestIn.value.trim(), parsed = adminControlValue(requestSpec(p), text), dirty = text !== file, busy = requestSave.getAttribute("aria-busy") === "true";
    setHidden(requestSave, !dirty);
    requestSave.disabled = !dirty || !parsed.ok || busy;
    if (!busy) setText(requestSave, text === "" ? "Use default" : "Save");
    setText(requestRow.bad, (dirty && text && !parsed.ok ? `Enter a whole number from ${p.min} to ${p.max} MiB.` : "") || A.serr.max_request_mb || "");
    requestIn.setAttribute("aria-invalid", String(!!requestRow.bad.textContent));
    syncFieldRowState(requestRow.row, { source: p.file != null ? "file" : "default", applyMode: applyModeOf(p.applies), dirty, invalid: !!requestRow.bad.textContent, locked: false });
  }
  function renderConcurrent(p) {
    const locked = !!p.locked, file = adminFileText(p.file), shown = locked ? adminFileText(p.flag) : file;
    badges(concurrentRow.badge, p, p.applies);
    if (A.concurrentText === shown) A.concurrentText = null;
    if ((locked || A.concurrentText === null) && concurrentIn.value !== shown) concurrentIn.value = shown;
    concurrentIn.placeholder = `Default (${p.default})`;
    setText(concurrentRow.help, "How many requests of one model run at the same time; the next waits in the queue. A model's own value outranks it. One suits almost every model: raise it only when the model can answer several chats at once without slowing down. A model never runs more than its own batch width, and some run one at a time. It takes effect the next time each model loads.");
    setText(concurrentRow.hint, locked ? flagHelp("max_concurrent", p.flag) : "");
    const text = concurrentIn.value.trim(), parsed = adminControlValue(concurrentSpec(p), text), dirty = !locked && text !== file, busy = concurrentSave.getAttribute("aria-busy") === "true";
    concurrentIn.disabled = locked;
    setHidden(concurrentSave, !dirty);
    concurrentSave.disabled = !dirty || !parsed.ok || busy;
    if (!busy) setText(concurrentSave, text === "" ? "Use default" : "Save");
    setText(concurrentRow.bad, (dirty && text && !parsed.ok ? `Enter a whole number from ${p.min} to ${p.max}.` : "") || A.serr.max_concurrent || "");
    concurrentIn.setAttribute("aria-invalid", String(!!concurrentRow.bad.textContent));
    syncFieldRowState(concurrentRow.row, { source: locked ? "flag" : p.file != null ? "file" : "default", applyMode: applyModeOf(p.applies), dirty, invalid: !!concurrentRow.bad.textContent, locked });
  }
  function renderPort(p) {
    const locked = !!p.locked, file = adminFileText(p.file), shown = locked ? adminFileText(p.flag) : file;
    badges(portRow.badge, p, p.applies);
    if (A.portText === shown) A.portText = null;
    if ((locked || A.portText === null) && portIn.value !== shown) portIn.value = shown;
    const hint = `Default (${p.default})`;
    if (portIn.placeholder !== hint) portIn.placeholder = hint;
    setText(portRow.help, locked ? flagHelp("port", p.flag) : "The port sushi listens on when started without --port; the menu-bar app and sushi launch use it too. It applies at the next start.");
    const text = portIn.value.trim(), parsed = adminControlValue(PORT_SPEC, text), dirty = !locked && text !== file, busy = (b) => b.getAttribute("aria-busy") === "true";
    portIn.disabled = locked;
    setHidden(portSave, !dirty);
    portSave.disabled = !dirty || !parsed.ok || busy(portSave);
    if (!busy(portSave)) setText(portSave, text === "" ? "Use default" : "Save");
    setText(portRow.bad, (dirty && text && !parsed.ok ? "Enter a whole number from 1 to 65535." : "") || A.serr.port || "");
    portIn.setAttribute("aria-invalid", String(!!portRow.bad.textContent));
    syncFieldRowState(portRow.row, { source: locked ? "flag" : p.file != null ? "file" : "default", applyMode: applyModeOf(p.applies), dirty, invalid: !!portRow.bad.textContent, locked });
    const low = dirty && parsed.ok && parsed.value !== null && parsed.value < 1024;
    setText(portWarn, low ? "Ports below 1024 need administrator rights; sushi cannot listen there when started normally." : "");
    setHidden(portWarn, !low);
  }
  function renderMcpPort(p) {
    const locked = !!p.locked;
    const saving = A.savingServer.has("mcp_port");
    const suggested = mcpSuggestedPort(p);
    const boardEnabled = mcpBoardEnabledFile();
    let activePort = 0;
    let enabled = false;
    if (locked) {
      activePort = Number(p.flag);
      enabled = Number.isFinite(activePort) && activePort > 0;
    } else if (boardEnabled === true) {
      enabled = true;
      activePort = p.file != null && Number(p.file) > 0 ? Number(p.file) : suggested;
    } else if (boardEnabled === false) {
      enabled = false;
      activePort = 0;
    } else {
      activePort = Number(p.file ?? 0);
      enabled = Number.isFinite(activePort) && activePort > 0;
    }
    const badgeSpec = boardEnabled !== null && p.file == null ? { ...p, file: enabled ? activePort : 0 } : p;
    badges(mcpPortRow.badge, badgeSpec, p.applies);
    setText(mcpPortRow.help, locked
      ? flagHelp("mcp_port", p.flag)
      : `Single switch in Settings (127.0.0.1:${enabled ? activePort : suggested}). Enabling automatically uses ~/.sushi/workspace unless a custom absolute workspace path is set below. Off uses zero threads and 0% idle CPU. Applies at the next start.`);
    if (mcpStatusPill) {
      mcpStatusPill.update(enabled
        ? { label: `Enabled · 127.0.0.1:${activePort}`, tone: "ok", dot: "ok" }
        : { label: "Off · 0% idle CPU", tone: "neutral", dot: "off" });
    }
    if (mcpToggleSeg) {
      if (!saving) mcpToggleSeg.setValue(enabled ? "on" : "off", { silent: true });
      mcpToggleSeg.setLocked(locked || saving);
    } else {
      mcpPortToggle.disabled = locked || saving;
      if (!saving) setText(mcpPortToggle, enabled ? "Disable" : `Enable (${suggested})`);
    }
    setText(mcpPortRow.bad, A.serr.mcp_port || "");
    syncFieldRowState(mcpPortRow.row, { source: locked ? "flag" : (p.file != null || boardEnabled !== null) ? "file" : "default", applyMode: applyModeOf(p.applies), dirty: false, invalid: !!mcpPortRow.bad.textContent, locked });
  }
  function renderMcpWorkspaceRoot(ws, activeRoot) {
    const locked = !!ws.locked;
    const saving = A.savingServer.has("workspace_root");
    const busy = (b) => b.getAttribute("aria-busy") === "true";
    const file = adminFileText(ws.file);
    const shown = locked ? adminFileText(ws.flag ?? ws.file) : file;
    const defPath = (typeof ws.default === "string" && ws.default.trim()) ? ws.default.trim() : "~/.sushi/workspace";
    const applies = ws.applies || "next start";
    badges(mcpWorkspaceRow.badge, ws, applies, "Locked by --mcp-root");
    if (A.mcpWorkspaceText === shown) A.mcpWorkspaceText = null;
    if ((locked || A.mcpWorkspaceText === null) && mcpWorkspaceIn.value !== shown) mcpWorkspaceIn.value = shown;
    if (mcpWorkspaceIn.placeholder !== defPath) mcpWorkspaceIn.placeholder = defPath;
    setText(mcpWorkspaceRow.help, locked
      ? (ws.flag ? flagHelp("workspace_root", ws.flag) : "Set by --mcp-root at launch. Start sushi without --mcp-root to change it here.")
      : `Absolute path or ~/... directory where MCP Board workers run by default. Leave blank to use ${defPath}. Applies at the next start.`);
    const text = mcpWorkspaceIn.value.trim();
    const parsed = validateWorkspaceRoot(text);
    const dirty = !locked && text !== file;
    mcpWorkspaceIn.disabled = locked || saving;
    setHidden(mcpWorkspaceSave, locked || !dirty);
    mcpWorkspaceSave.disabled = locked || !dirty || !parsed.ok || saving || busy(mcpWorkspaceSave);
    if (!busy(mcpWorkspaceSave)) setText(mcpWorkspaceSave, text === "" ? "Use default" : "Save");
    const showReset = !locked && ws.file != null && text !== "";
    setHidden(mcpWorkspaceReset, !showReset);
    mcpWorkspaceReset.disabled = !showReset || saving || busy(mcpWorkspaceReset);
    const active = typeof activeRoot === "string" && activeRoot.trim() ? activeRoot.trim() : "";
    const effectiveNext = file || defPath;
    setText(mcpWorkspaceRow.hint, !locked && active && effectiveNext !== active
      ? `Active now: ${active} · ${file ? "saved" : "default"} path applies at next start.`
      : "");
    setText(mcpWorkspaceRow.bad, (dirty && text && !parsed.ok ? parsed.error : "") || A.serr.workspace_root || "");
    mcpWorkspaceIn.setAttribute("aria-invalid", String(!!mcpWorkspaceRow.bad.textContent));
    mcpWorkspaceRow.row.classList.toggle("dirty", dirty);
    mcpWorkspaceRow.row.classList.toggle("locked", locked);
    syncFieldRowState(mcpWorkspaceRow.row, {
      source: locked ? "flag" : ws.file != null ? "file" : "default",
      applyMode: applyModeOf(applies),
      dirty,
      invalid: !!mcpWorkspaceRow.bad.textContent,
      locked,
    });
  }

  function renderAll({ settingsSeq = 0 } = {}) {
    const msg = modelStore.online === false ? "Can't reach the sushi server. Retrying…" : modelStore.error ? `Couldn't load models: ${modelStore.error}` : A.error ? `Couldn't load: ${A.error}` : "";
    alertIn(q("modelsAlert"), msg, true);
    alertIn(q("settingsAlert"), msg, true);
    const off = !!msg && !!A.settings;
    for (const id of ["modelsMd", "wiredCard", "hfCacheCard", "cacheCard", "effortCard", "concurrencyCard", "portCard", "mcpCard", "requestCard", "repliesCard", "memoryCard", "updatesCard", "aboutCard", "banScriptCard", "kvOffloadCard"]) {
      q(id).classList.toggle("stale-view", off);
      if (q(id).inert !== off) q(id).inert = off;
    }
    if (A.view === "models") renderModels({ settingsSeq }); else if (A.view === "settings") renderSettings(); else if (A.view === "downloads") renderDownloads();
  }
  let lastReadySig = "";
  modelStore.subscribe(() => {
    if (modelStore.online && A.error) refresh();
    const readySig = modelStore.list.map((m) => `${m.id}:${m.state}:${m.bytes_resident}`).join("|");
    if (A.view === "models" && modelStore.online && readySig !== lastReadySig) {
      lastReadySig = readySig;
      refreshPreviews();
    }
    renderAll();
  });
  window.addEventListener("sushi-mode", () => { if (A.view === "models" || A.view === "settings") renderAll(); });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
  // Back from Terminal after raising a limit: Settings reads the sysctls again.
  window.addEventListener("focus", () => refresh());

  // Downloads: the packs on Hugging Face, this Mac's fit and the server's download queue (/v1/downloads).
  const D = { store: new Store(), get data() { return this.store.value; }, get error() { return this.store.error && adminErrorText(this.store.error); }, timer: null, rows: new Map(), order: "", filter: "all", seen: null, pick: null, scrolled: false, savingConn: false };
  const dlFilterSeg = UI?.SegmentedControl?.create({
    label: "Filter catalog packs", size: "xs", value: "all",
    options: [
      { value: "all", label: "All" },
      { value: "fits", label: "Fits this Mac" },
      { value: "installed", label: "Downloaded" },
      { value: "updates", label: "Updates" },
    ],
    onChange: (v) => { D.filter = v; D.order = ""; renderDownloads(); },
  });
  if (dlFilterSeg && q("dlFilterHost")) q("dlFilterHost").replaceChildren(dlFilterSeg.el);
  const SEEN_KEY = "sushi-seen-packs";
  const packKeys = (d) => d.packs.flatMap((p) => [p.repo, ...(p.update ? [`${p.repo}@${p.update.latest}`] : [])]);
  // The dot names a pack (or an update) this browser has not listed before; the first full catalog seeds the list
  // silently. A catalog still loading is only the packs this build knows, so it neither seeds nor marks.
  function markNew(d, viewing) {
    if (d.catalog !== "ready" || d.refreshing || !d.update_check) return;
    let seen = null;
    try { seen = JSON.parse(localStorage.getItem(SEEN_KEY)); } catch {}
    const keys = packKeys(d);
    if (!Array.isArray(seen) || viewing) {
      seen = [...new Set([...(Array.isArray(seen) ? seen : []), ...keys])];
      try { localStorage.setItem(SEEN_KEY, JSON.stringify(seen)); } catch {}
    }
    const seenSet = new Set(seen);
    const fresh = !viewing && !keys.every((k) => seenSet.has(k));
    setHidden(q("navModelsDot"), !fresh);
    setHidden(q("modelsTabDot"), !fresh);
    const name = fresh ? "Models, new packs" : "Models";
    if (q("navModels").getAttribute("aria-label") !== name) q("navModels").setAttribute("aria-label", name);
  }
  // The installed list shows a running download's percent on the Available switch.
  function tabProgress() {
    const j = D.data?.jobs.find(isActive);
    setText(q("modelsTabPct"), j?.total_bytes ? `${Math.floor((100 * j.done_bytes) / j.total_bytes)}%` : "");
  }
  // A downloaded pack opens in the installed list (its id is its folder's name), where it loads.
  function openInstalled(p) {
    landed([{ dest: p.path }]);
    history.pushState(null, "", `/models#${encodeURIComponent(modelAt(p.path)?.id ?? p.path.split("/").pop())}`);
    window.dispatchEvent(new PopStateEvent("popstate"));
  }
  const eta = (s) => s < 90 ? `${Math.max(1, Math.round(s))} s left` : s < 5400 ? `${Math.round(s / 60)} min left` : `${Math.floor(Math.round(s / 60) / 60)} h ${Math.round(s / 60) % 60} min left`;
  const jobOf = (repo) => D.data?.jobs.filter((j) => j.repo === repo).pop();
  const PHASE = { queued: "Queued", listing: "Listing files…", checking: "Checking the files already on disk…", downloading: "Downloading", verifying: "Verifying", done: "Downloaded", failed: "Failed", cancelled: "Stopped" };
  const isActive = (j) => !!j && !["done", "failed", "cancelled"].includes(j.phase);
  const label = (p) => p.tag ? `${p.name}:${p.tag}` : p.name;
  // `sushi list`'s tier words: a pack below this Mac's tier "may stream (--ssd-budget-gb)"; DeepSeek always streams.
  const tierText = (p) => p.streams_experts ? `Needs ${p.tier_gb} GB of memory, reading part of the model from the SSD as it runs; this Mac has ${D.data.ram_gb} GB.`
    : `Made for Macs with ${p.tier_gb} GB of memory or more; this Mac has ${D.data.ram_gb} GB. It may still run, more slowly, with part of it read from the SSD.`;
  const tierTerm = (p) => p.streams_experts ? "tier_gb (expert streaming, memory_budget_gb, weight_budget_gb)" : "tier_gb";
  const BPW_TIP = "bpw is bits per weight: how tightly the model is compressed. Fewer bits download smaller and need less memory, at some quality cost. STQ is sushi's own compression.";
  async function startDownload(p, btn) {
    if (p.fits === false && !(await confirmAction({ title: `Download ${label(p)}?`, body: `${tierText(p)} Nothing promises it runs here.`, confirm: "Download anyway" }))) return;
    await withBusy(btn, "Starting…", async () => {
      try {
        const r = await postJson("/v1/downloads", { repo: p.repo });
        toast(r.warning ? `Downloading ${label(p)}; it ${r.warning}.` : `Downloading ${label(p)}.`);
      } catch (e) { failToast("Download", e); }
    });
    refreshDownloads();
  }
  async function stopDownload(p, btn) {
    await withBusy(btn, "Stopping…", async () => {
      try { await postJson("/v1/downloads/cancel", { repo: p.repo }); } catch (e) { failToast("Stop", e); }
    });
    refreshDownloads();
  }
  // A row is rebuilt only when what it shows changes; the live numbers of a running download are text writes.
  function packRow(p, j = jobOf(p.repo)) {
    const live = isActive(j);
    const memory = inMemorySizeOf(p);
    // A running download's folder grows: its size on disk is no part of the row while it runs.
    const sig = JSON.stringify([{ ...p, partial_bytes: live ? null : p.partial_bytes }, j && [j.phase, j.message, j.stopping], memory]);
    const old = D.rows.get(p.repo);
    if (old?.sig === sig) return old;
    const badges = [
      p.recommended ? h("span", { class: "badge ok", tabindex: "0", "data-tip": tierText(p) + (p.size_bytes != null ? ` ${adminBytes(p.size_bytes)} to download.` : ""), "data-term": tierTerm(p), text: "Recommended for this Mac" }) : null,
      p.installed ? h("span", { class: "badge saved", text: "Downloaded" }) : null,
      p.update ? h("span", { class: "badge flag", text: `Update ${p.update.latest}` }) : null,
      p.fits === false ? h("span", { class: "badge", tabindex: "0", "data-tip": tierText(p), "data-term": tierTerm(p), text: `Needs ${p.tier_gb} GB` }) : null,
    ];
    const meta = [p.size_bytes != null ? `${adminBytes(p.size_bytes)} full weight size` : "size unknown", memory ? `${adminBytes(memory)} in-memory size` : "", p.partial_bytes ? `${adminBytes(p.partial_bytes)} on disk, not complete` : "", p.repo].filter(Boolean).join(" · ");
    const why = j?.phase === "failed" ? `Failed: ${j.message || "the download stopped"}. The downloaded part is kept; Resume tries again.` : j?.phase === "cancelled" ? "Stopped. The downloaded part is kept; Resume continues from it."
      : p.fits === false ? tierText(p) : "";
    const btn = (text, cls, fn, off) => { const b = h("button", { class: `btn sm ${cls}`, type: "button", text, "aria-label": `${text} ${label(p)}${fn === openInstalled ? " in Installed" : ""}`, disabled: !!off }); b.addEventListener("click", () => fn(p, b)); return b; };
    const action = live ? (j.stopping ? btn("Stopping…", "", stopDownload, true) : btn(j.phase === "queued" ? "Remove" : "Stop", "", stopDownload))
      : p.update ? btn("Update", "primary", startDownload)
      : p.installed ? (p.path ? btn("Open", "", openInstalled) : null)
      : btn(p.partial_bytes || j?.phase === "cancelled" || j?.phase === "failed" ? "Resume" : "Download", p.recommended ? "primary" : "", startDownload);
    const prog = h("div", { class: "prog", hidden: !live }, h("div", { class: "meter", role: "progressbar", "aria-label": `${label(p)} download`, "aria-valuemin": "0", "aria-valuemax": "100" }, h("span")), h("div", { class: "meter-text" }, h("span", { class: "a" }), h("span", { class: "b" })));
    const el = h("div", {
      class: "dl-row",
      "data-repo": p.repo,
      "data-fit": SM.packFitTag(p),
      "data-installed": String(Boolean(p.installed)),
      "data-has-update": String(Boolean(p.update)),
    },
      h("div", { class: "main" }, h("div", { class: "name" }, h("span", /bpw/i.test(p.repo) ? { class: "tip-u", tabindex: "0", "data-tip": BPW_TIP, text: label(p) } : { text: label(p) }), ...badges), h("div", { class: "meta", text: meta }),
        why ? h("div", { class: `why${j?.phase === "failed" ? " err" : ""}`, text: why }) : null),
      h("div", { class: "act" }, action), prog);
    const row = { sig, el, prog };
    D.rows.set(p.repo, row);
    return row;
  }
  function progress(row, j) {
    if (!isActive(j)) return;
    const pct = j.total_bytes ? Math.min(100, (100 * j.done_bytes) / j.total_bytes) : 0;
    const bar = row.prog.querySelector(".meter"), fillEl = bar.firstChild, w = `${+pct.toFixed(1)}%`;
    if (fillEl.style.width !== w) fillEl.style.width = w;
    if (bar.getAttribute("aria-valuenow") !== String(Math.round(pct))) bar.setAttribute("aria-valuenow", String(Math.round(pct)));
    const step = j.phase === "downloading" || j.phase === "verifying" ? `${PHASE[j.phase]} ${j.file ? `${j.file.path} (${j.file_index} of ${j.files})` : ""}` : PHASE[j.phase];
    const nums = j.total_bytes ? [`${adminBytes(j.done_bytes)} of ${adminBytes(j.total_bytes)}`, j.speed_bps != null ? `${adminBytes(j.speed_bps)}/s` : "", j.eta_s != null ? eta(j.eta_s) : ""].filter(Boolean).join(" · ") : "";
    setText(row.prog.querySelector(".a"), step.trim());
    setText(row.prog.querySelector(".b"), nums);
  }
  function renderDownloads() {
    const d = D.data;
    const failed = D.error || A.error;
    alertIn(q("dlAlert"), failed ? `Couldn't load: ${failed}` : "", false);
    if (!d) return;
    const where = d.dest.locked ? "set by --model-dir" : d.dest.source === "file" ? "the models folder chosen on Models" : "the default models folder";
    const space = d.dest.free_bytes != null ? `${adminBytes(d.dest.free_bytes)} free${d.dest.volume ? ` on ${d.dest.volume}` : ""}` : "unknown";
    const kv = [["This Mac", `${d.ram_gb} GB of memory`], ["Saves to", `${d.dest.path} (${where})`], ["Free space", space]];
    fill(q("dlMac"), JSON.stringify(kv), () => kvRows(kv, ["Saves to"]));
    const connEl = q("dlConnections");
    if (connEl && !D.savingConn) {
      const cur = String(downloadConnectionsValue(d.connections, d.connections_min ?? 1, d.connections_max ?? 16, 2));
      if (connEl.value !== cur) connEl.value = cur;
    }
    const note = d.catalog === "offline" ? "Hugging Face can't be reached, so this list shows only the packs this sushi version knows, without sizes. Check the internet connection, then Check again." : d.catalog === "loading" ? "Checking Hugging Face…" : "";
    setText(q("dlNote"), note);
    setHidden(q("dlNote"), !note);
    const visiblePacks = SM.filterCatalogPacks(d.packs, D.filter);
    setHidden(q("dlToolbar"), d.packs.length === 0);
    if (q("dlCountLabel")) setText(q("dlCountLabel"), `${visiblePacks.length} of ${d.packs.length} pack${d.packs.length === 1 ? "" : "s"}`);
    const jobsByRepo = new Map();
    for (const j of d.jobs) jobsByRepo.set(j.repo, j);
    const liveRepos = new Set();
    for (const p of d.packs) liveRepos.add(p.repo);
    const rows = visiblePacks.map((p) => packRow(p, jobsByRepo.get(p.repo)));
    for (const repo of [...D.rows.keys()]) if (!liveRepos.has(repo)) D.rows.delete(repo);
    const order = `${D.filter}|${visiblePacks.map((p) => D.rows.get(p.repo).sig).join("\n")}`;
    if (D.order !== order) {
      D.order = order;
      q("dlList").replaceChildren(...(rows.length ? rows.map((r) => r.el) : [h("div", { class: "card-b muted", text: d.packs.length ? "No packs match this filter." : "No packs are published yet." })]));
    }
    for (const p of visiblePacks) progress(D.rows.get(p.repo), jobsByRepo.get(p.repo));
    // A pack the Models tab sent us here for is marked, and scrolled to once.
    for (const [repo, r] of D.rows) r.el.classList.toggle("pick", repo === D.pick);
    if (D.pick && !D.scrolled && D.rows.has(D.pick)) { D.scrolled = true; D.rows.get(D.pick).el.scrollIntoView({ block: "center" }); }
  }
  // The server marks a download done a moment before it lists the pack: ask again, for a bounded few answers, until
  // each finished pack's model is listed (an Update's, until its row stops offering the update). A pack is found by its
  // folder, which settings list as `path`: a model's id may be `org/name`.
  const landing = new Set();
  const modelAt = (dest) => (dest ? rowsIndex().byPath.get(normPath(dest)) : undefined);
  async function landed(jobs) {
    const dests = jobs.map((j) => j.dest).filter((dest) => dest && ![...landing].some((l) => samePath(l, dest)));
    dests.forEach((dest) => landing.add(dest));
    for (let tries = 0; dests.length && tries < 6; tries++) {
      if (tries) await new Promise((resolve) => setTimeout(resolve, 1000));
      await invalidate({ models: true, settings: true });
      if (dests.every((dest) => modelAt(dest) && !modelAt(dest).meta?.pack_update)) break;
    }
    dests.forEach((dest) => landing.delete(dest));
  }
  async function refreshDownloads(force) {
    clearTimeout(D.timer);
    const viewing = A.view === "downloads", near = () => viewing || (A.view === "models" && !!D.data?.jobs.some(isActive));
    if (document.hidden && near()) { D.timer = setTimeout(refreshDownloads, 5000); return; }
    const read = await D.store.read(() => apiText(force ? "/v1/downloads?refresh=1" : viewing ? "/v1/downloads" : "/v1/downloads?background=1", { silentAuth: !viewing }));
    if (!read.stale && !read.error) {
      // A finished download is a new model: the Models tab and the chat's list hear of it now.
      if (read.changed) landed(read.value.jobs.filter((j) => j.phase === "done" && !read.previous?.jobs.some((o) => o.repo === j.repo && o.phase === "done")));
      if (D.data && (read.changed || viewing)) markNew(D.data, viewing);
    }
    if (viewing) renderDownloads();
    else if (A.view === "models") {
      if (read.changed) renderList(rowsOf());
      if (A.sel) patchDetail(info(A.sel));
    }
    tabProgress();
    const loading = D.data?.refreshing || D.data?.catalog === "loading";
    // Under --no-update-check another tab asks nothing: Hugging Face is read only while this list is open.
    if (!near() && D.data && !D.data.update_check) return;
    D.timer = setTimeout(refreshDownloads, viewing ? (loading || D.data?.jobs.some(isActive) ? 1000 : 5000) : near() ? 2000 : loading ? 5000 : 30 * 60 * 1000);
  }
  q("dlRefresh").addEventListener("click", () => withBusy(q("dlRefresh"), "Checking…", () => refreshDownloads(true)));
  {
    const sel = q("dlConnections");
    if (sel) {
      for (let i = 1; i <= 16; i++) sel.append(h("option", { value: i, text: i }));
      sel.value = "2";
      sel.addEventListener("change", async () => {
        const min = D.data?.connections_min ?? 1, max = D.data?.connections_max ?? 16;
        const prev = downloadConnectionsValue(D.data?.connections, min, max, 2);
        const next = downloadConnectionsValue(sel.value, min, max, NaN);
        if (!Number.isInteger(next)) { sel.value = String(prev); return; }
        D.savingConn = true; sel.disabled = true;
        try {
          const r = await postJson("/v1/downloads/settings", { connections: next });
          const saved = downloadConnectionsValue(r?.connections ?? next, min, max, next);
          if (D.data) D.data.connections = saved;
          sel.value = String(saved);
          toast(`Download connections set to ${saved}.`);
        } catch (e) { sel.value = String(prev); failToast("Download settings", e); }
        finally { D.savingConn = false; sel.disabled = false; }
        refreshDownloads();
      });
    }
  }
  setTimeout(() => { if (A.view !== "downloads") refreshDownloads(); }, 3000);

  window.sushiAdmin = {
    refresh,
    syncSettings(snapshot) {
      if (!snapshot || typeof snapshot !== "object") return;
      const st = A.stores.settings;
      if (snapshot.server && typeof snapshot.server === "object") {
        const mine = ++st.seq;
        st.applied = mine;
        st.value = snapshot;
        try { st.text = JSON.stringify(snapshot); } catch { st.text = null; }
        st.error = null;
      } else if (snapshot.board_patch && typeof snapshot.board_patch === "object" && st.value?.server?.board) {
        const bp = snapshot.board_patch;
        const curBoard = st.value.server.board;
        const nextBoard = { ...curBoard };
        if ("workspace_root" in bp && curBoard.workspace_root && typeof curBoard.workspace_root === "object" && !curBoard.workspace_root.locked) {
          const nextFile = typeof bp.workspace_root === "string" && bp.workspace_root ? bp.workspace_root : null;
          nextBoard.workspace_root = {
            ...curBoard.workspace_root,
            file: nextFile,
            source: nextFile != null ? "file" : "default",
          };
        }
        const nextVal = { ...st.value, server: { ...st.value.server, board: nextBoard } };
        const mine = ++st.seq;
        st.applied = mine;
        st.value = nextVal;
        try { st.text = JSON.stringify(nextVal); } catch { st.text = null; }
        st.error = null;
      } else {
        return;
      }
      if (A.view !== "settings") A.mcpWorkspaceText = null;
      if (A.view === "settings") renderSettings();
      else if (A.view === "models") renderModels();
    },
    refreshDownloads: () => { if (A.view === "downloads") return refreshDownloads(); },
    shows: (id) => A.view === "models" && A.sel === id,
    show(view) {
      const sub = view === "downloads" ? "available" : "installed", panel = q("modelsPanel");
      // Switching between Installed and Available fades the new list in; the switch's thumb slides in CSS.
      if (!panel.hidden && (view === "models" || view === "downloads") && panel.dataset.sub !== sub && !matchMedia("(prefers-reduced-motion: reduce)").matches)
        q(sub === "available" ? "downloadsPanel" : "modelsBody").animate([{ opacity: 0, transform: "translateY(4px)" }, { opacity: 1, transform: "none" }], { duration: 180, easing: "ease-out" });
      A.view = view;
      panel.dataset.sub = sub;
      for (const [id, on] of [["modelsTabInstalled", sub === "installed"], ["modelsTabAvailable", sub === "available"]]) {
        if (on) q(id).setAttribute("aria-current", "page"); else q(id).removeAttribute("aria-current");
      }
      if (view !== "downloads") Object.assign(D, { pick: null, scrolled: false });
      panel.hidden = view !== "models" && view !== "downloads";
      q("settingsPanel").hidden = view !== "settings";
      if (view === "downloads") { setText(q("modelsTitle"), "Models"); setHidden(q("modelsTabs"), false); renderDownloads(); refreshDownloads(); }
      else if (view === "models" && D.data?.jobs.some(isActive)) refreshDownloads();
      clearInterval(A.timer);
      clearTimeout(A.retry);
      clearTimeout(A.loopTimer);
      A.timer = null;
      A.loopTimer = null;
      A.wsample = null;
      A.rates = new Map();
      if (view === "downloads") { refresh(); return; }
      if (view !== "models" && view !== "settings") return;
      if (view === "models" && !hashId() && A.sel && wide()) history.replaceState(null, "", `/models#${encodeURIComponent(A.sel)}`);
      renderAll();
      refresh();
      A.timer = setInterval(() => { if (!document.hidden) refresh(); }, view === "settings" ? 10000 : 15000);
    },
  };
})();
