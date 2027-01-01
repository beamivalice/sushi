"use strict";

const LOGO = "data:image/webp;base64,UklGRigEAABXRUJQVlA4IBwEAAAwFwCdASpgAGAAPpVAmUglpCIhK5dt4LASiWIA0tVcet4q3VH9QG2Y8ynnb6clvNGAMbV9hv1S7V+aNOM40jhKD86z+aSOf/8f+wJVRcTolN0TE9ldmM/3NqNATSXga3bdH6FDcK/UhakM1u+rvMTuQ5bOn0NMMN3y+/+RQSc03q2eQqqEkVskZzTUgevWVbStvoyzfVbTOXcJCP+9iRVXNTbhVyZCMbtlpVtMrVePkEIPD+uIIgDakSke0cgTm3jY6AD++/YAGuiQrITz4FKJrQnouMJEnedkfqae+qXDfm0teTDQUHGLr3IqPW2dQb3bmefEK4JxZLTp+duT5sglK8wgl9n/HWD7snUu7W8C3qI5VsJ+POHabvA/FPW9Eh0/ZfxF0NEIk0Zns7CeClUQ6MR63bxLkax7wU3Lipcp90gCk4jv1oOIX/ocYGGi9ggQ2/pxLi+iGfLMlGRDl24pKQLeyL6yTm/oy+gZR5ierEpmtDaTaxrH0pEknoquutTY8c/BH4C7Trgcyd6t5Uk71B5pk4qJFAMMGeOqBfti6CxO/285gmLZHdTH6vUnYIu5wmnGp48154YURwp/3TVHbBKG+Ql1oZkQfoZBwI87nGlhbn+R3GTkOSm6zpLBpvcqE3+k5W+b8ytB93rmO5q2EOkk8wxYOYq8tC6E0KGlLEbEeYRhP63d80O87Yb37QYe2nok4ov92kkoNaz0n8UsUqKEbojF1tkRpubl0RTOtCbNtacJw0nPNHnFyzIK+X99msqT+AFAUYW/d0uDOwWUizkqAdTWnMY0qTp5rPT3xoYwP07JRokja1KIBSDNxeETmQ8rtG+4bqXTbAxLUfx5HuyYwY6JWenlRNxfKTjWf/ls9TqLfvsSdfBWJ5wSOBa0cV0B7iVnTPQY0U4IvmZwmsTMMxPQFZVIJ1Wrn2qnb00VtCFmzPZymXL48lWRTLEZmf4XqSB7nnO6u3cwTnbLjvWXRI91UBf/t1RBT937Ny+VYdrtmW25oqT5JsIAEtzgSUCJdtf1O9liN6FAY+kzYVdSSvmoDzFM6u5USK1LK2PDJ+2A9jsFhtu2V2dP1FBYgZohWIIOHoKA2Ml2zWrvjFKnmF8Rni/LID/t+W/N4Wzs2oYG2Ofq+atHA22ktnKmC3XeOdsa1/TbXL6w2Ul61m/jRVFeKXiYnPf9o4jmwrg1MZHJgNHKx/uepcyZ8mTxjf6uGHQoUCsmE4B4q4qbCSJIr8SG9990QqAnQA5l8I2EiQrEMxGzz99/5T6cOGleqtQOySmPr20PQmDWczdWyWK5NX/sz8g/c0c0YI3iGSBR2GzmUEGOKejIUiIUtSSnRKwtdY8Iz6rpztOPm9q93NkGI1nQAF4acfQroP3SfKfMRQU82iCJCAAAAA==";
const $ = (id) => document.getElementById(id);

function fmtInt(value) {
  return fmtTokens(value);
}
function relativeTime(epochMs) {
  if (!epochMs) return "";
  const delta = (Date.now() - Number(epochMs)) / 1000;
  if (delta < 60) return "just now";
  if (delta < 3600) return `${Math.floor(delta / 60)}m ago`;
  if (delta < 86400) return `${Math.floor(delta / 3600)}h ago`;
  if (delta < 7 * 86400) return `${Math.floor(delta / 86400)}d ago`;
  return new Date(epochMs).toLocaleDateString();
}
function icon(name, size = 16) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", size);
  svg.setAttribute("height", size);
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.appendChild(use);
  return svg;
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
async function copyText(text, message = "Copied to clipboard") {
  try {
    await navigator.clipboard.writeText(text);
    toast(message, "ok");
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand("copy");
      toast(message, "ok");
    } catch {
      toast("Copy failed", "err");
    }
    area.remove();
  }
}
// Guards IME composition commit keys (including Safari firing compositionend right before Enter or keyCode 229).
const _createImeGuard = (input) => {
  if (!input) return () => false;
  let composing = false;
  let sawComposingEnter = false;
  let compositionEndAt = 0;
  input.addEventListener("compositionstart", () => {
    composing = true;
    sawComposingEnter = false;
    compositionEndAt = 0;
  });
  input.addEventListener("compositionend", () => {
    composing = false;
    compositionEndAt = sawComposingEnter ? 0 : performance.now();
    sawComposingEnter = false;
  });
  return (event) => {
    const isEnter = event.key === "Enter" || event.code === "Enter" || event.code === "NumpadEnter";
    if (event.isComposing || composing || event.keyCode === 229 || event.which === 229) {
      if (isEnter && (composing || event.isComposing)) sawComposingEnter = true;
      compositionEndAt = 0;
      return true;
    }
    if (event.key === "Enter" && compositionEndAt && performance.now() - compositionEndAt < 100) {
      compositionEndAt = 0;
      return true;
    }
    if (event.key !== "Enter") compositionEndAt = 0;
    return false;
  };
};
if (typeof window !== "undefined") window.createImeGuard = _createImeGuard;
if (typeof globalThis !== "undefined") globalThis.createImeGuard = _createImeGuard;

function toast(message, tone = "ok", opts = {}) {
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  if (ui?.toast) return ui.toast(message, tone, opts);
  return null;
}
/* A confirmation dialog resolving "ok", "alt", or "cancel" (Escape, backdrop, Cancel, or aborted signal). */
function confirmChoice({ title, body = "", rows = [], confirm = "Confirm", alt = "", cancel = "Cancel", danger = true, signal = null }) {
  const dialog = $("confirmDialog");
  if (dialog.open || signal?.aborted) return Promise.resolve("cancel");
  $("cdTitle").textContent = title;
  $("cdBody").textContent = body;
  $("cdBody").hidden = !body;
  $("cdRows").replaceChildren(...rows.flatMap(([k, v]) => [el("span", "", k), el("span", "", v)]));
  $("cdRows").hidden = !rows.length;
  $("cdOk").textContent = confirm;
  $("cdOk").classList.toggle("danger-fill", danger);
  $("cdOk").classList.toggle("primary", !danger);
  $("cdAlt").textContent = alt;
  $("cdAlt").hidden = !alt;
  $("cdCancel").textContent = cancel;
  dialog.returnValue = "";
  return new Promise((resolve) => {
    const onAbort = () => { if (dialog.open) dialog.close("cancel"); };
    const done = () => {
      dialog.removeEventListener("close", done);
      signal?.removeEventListener?.("abort", onAbort);
      resolve(dialog.returnValue || "cancel");
    };
    dialog.addEventListener("close", done);
    signal?.addEventListener?.("abort", onAbort, { once: true });
    dialog.showModal();
    $("cdCancel").focus();
  });
}
/* A confirmation that names what it will do; resolves true only on the confirm button. */
function confirmAction(opts) {
  return confirmChoice({ ...opts, alt: "", danger: true }).then((choice) => choice === "ok");
}
$("cdOk").onclick = () => $("confirmDialog").close("ok");
$("cdAlt").onclick = () => $("confirmDialog").close("alt");
$("cdCancel").onclick = () => $("confirmDialog").close("cancel");
$("confirmDialog").addEventListener("click", (event) => {
  const box = event.currentTarget.getBoundingClientRect();
  const outside = event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom;
  if (event.target === event.currentTarget && outside) event.currentTarget.close("cancel");
});

/* Browser storage can throw (private windows, blocked site data), so every access is guarded. */
function readStore(key) {
  try {
    return localStorage.getItem(key) ?? sessionStorage.getItem(key);
  } catch {
    return null;
  }
}
function writeStore(key, value, session = false) {
  try {
    (session ? sessionStorage : localStorage).setItem(key, value);
    return true;
  } catch {
    return false;
  }
}
function dropStore(key) {
  try {
    localStorage.removeItem(key);
    sessionStorage.removeItem(key);
  } catch {}
}

let apiKey = readStore("sushi-api-key") || "";
let keyOverlayPath = null;
const apiPathOnly = (path) => String(path).split("?")[0];
const ADMIN_AUTH_PATHS = new Set([
  "/metrics/enable", "/v1/load-model", "/v1/unload-model", "/v1/models/rescan",
  "/v1/models/delete", "/v1/models/loop/download", "/v1/models/loop/check",
  "/v1/settings", "/v1/prefix-cache", "/v1/prefix-cache/clear",
  "/v1/downloads", "/v1/downloads/cancel", "/v1/downloads/settings",
  "/v1/slots/cancel", "/v1/tools", "/v1/update",
]);
const isAdminAuthPath = (path) => !!path && (ADMIN_AUTH_PATHS.has(path) || path.startsWith("/api/board/"));
async function api(path, options = {}) {
  const { silentAuth = false, ...fetchOptions } = options;
  const headers = new Headers(fetchOptions.headers ?? {}), sent = apiKey;
  if (sent) headers.set("Authorization", `Bearer ${sent}`);
  // Forwarding proxies may require a cookie. Ask for a non-interactive challenge on 401.
  headers.set("X-Requested-With", "XMLHttpRequest");
  const response = await fetch(path, { ...fetchOptions, headers, credentials: "same-origin", cache: "no-store" });
  // A 401 judges the key the request carried: when a key was entered since, it says nothing about the new one.
  if (response.status === 401) {
    if (!silentAuth && sent === apiKey) {
      const hadKey = !!sent;
      if (hadKey) {
        dropStore("sushi-api-key");
        apiKey = "";
        renderForgetKey();
      }
      if ($("keyOverlay").hidden) keyOverlayPath = apiPathOnly(path);
      showKeyOverlay(hadKey ? "That key was not accepted. Check it and try again." : "");
    }
  }
  // The server answered a request: whatever it asked for, it asks no more (it restarted without --api-key, or the key was taken).
  // Under --admin-key only, keyless polls (/v1/models, /props, /metrics.json) still answer 200 while an admin route
  // awaits the admin key, so only an ok answer on the route that triggered the overlay dismisses it.
  else if (response.ok && (keyOverlayPath === null || apiPathOnly(path) === keyOverlayPath)) hideKeyOverlay();
  return response;
}
async function apiJson(path, options = {}) {
  const response = await api(path, options);
  if (!response.ok) throw new Error(`${response.status} ${await response.text()}`);
  return response.json();
}
// A GET's body; a failed answer throws `${status} ${body}`, which `adminErrorText` words.
async function apiText(path, options = {}) {
  const response = await api(path, options);
  const body = await response.text();
  if (!response.ok) throw new Error(`${response.status} ${body}`);
  return body;
}
function showKeyOverlay(error) {
  const overlay = $("keyOverlay");
  if (error || overlay.hidden) {
    $("keyError").textContent = error;
    $("keyError").hidden = !error;
  }
  if (!overlay.hidden) return;
  overlay.hidden = false;
  $("keyInput").value = "";
  // The overlay is modal: the page behind it takes no keystrokes and has no tab stops.
  $("appShell").inert = true;
  $("keyInput").focus();
}
function hideKeyOverlay() {
  keyOverlayPath = null;
  $("keyOverlay").hidden = true;
  $("appShell").inert = false;
}
$("keyForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const key = $("keyInput").value.trim();
  if (!key) {
    $("keyError").textContent = "Enter the API key.";
    $("keyError").hidden = false;
    $("keyInput").focus();
    return;
  }
  const triggerPath = keyOverlayPath;
  apiKey = key;
  dropStore("sushi-api-key");
  writeStore("sushi-api-key", key, !$("keyRemember").checked);
  hideKeyOverlay();
  renderForgetKey();
  const activeView = $("appMain")?.dataset.view || "";
  window.sushiAdmin?.refresh();
  window.sushiAdmin?.refreshDownloads?.();
  window.sushiBoard?.refresh();
  window.sushiDash?.refresh?.();
  // When an admin action on Chat/Dashboard triggered the overlay, those views do not poll an admin route
  // on refresh — probe GET /v1/settings so a wrong key (or inference-only --api-key) is rejected immediately.
  if (isAdminAuthPath(triggerPath) && activeView !== "models" && activeView !== "settings" && activeView !== "downloads" && activeView !== "board") {
    api("/v1/settings").catch(() => {});
  }
  await refreshModels();
  if (typeof loadEditDefault === "function") loadEditDefault();
  loadVersion();
  if (location.pathname === "/chat") $("promptInput").focus();
});
for (const button of [$("forgetKeyButton"), $("forgetKeyMenu")]) {
  button.onclick = () => {
    dropStore("sushi-api-key");
    apiKey = "";
    window.location.reload();
  };
}
function renderForgetKey() {
  $("forgetKeyButton").hidden = !apiKey;
  $("forgetKeyMenu").hidden = !apiKey;
}

const postJson = (path, body) => apiJson(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// Load failures this session recorded: only a refusal needs one, since the server keeps no record of it and lists the
// model unloaded. A note is { message, seq }, `seq` the models read last sent when it was written. A model the server
// lists loaded, loading or failed has its own answer, which owns the row from then on (a failure it reports is its
// `error`; one it no longer reports is gone), but only when that answer's read (`mine`) was sent after the note was
// written. True when one was dropped.
function forgetAnsweredLoads(failed, models, mine) {
  let dropped = false;
  for (const m of models) if ((m.state === "ready" || m.state === "loading" || m.state === "error") && failed.get(m.id)?.seq < mine && failed.delete(m.id)) dropped = true;
  return dropped;
}
// The one reading of a token count, everywhere it is shown: thousands, not 1024s.
function fmtTokens(n) {
  const num = Number(n ?? 0);
  if (!Number.isFinite(num)) return "0";
  const abs = Math.abs(num);
  if (abs >= 1e6) return `${+(num / 1e6).toFixed(1)}M`;
  if (abs >= 1e4) {
    const k = +(num / 1e3).toFixed(1);
    if (Math.abs(k) >= 1000) return `${+(num / 1e6).toFixed(1)}M`;
    return `${k}k`;
  }
  return num.toLocaleString("en-US");
}
// The engine names a load failure by its Zig error tag; the user gets what to do about it.
function loadFailureText(message) {
  const tag = /^Failed to load model: (\w+)$/.exec(message)?.[1];
  if (!tag) return message;
  return {
    ExpertCacheTooSmall: "This model needs more memory for SSD streaming. Raise Memory budget (GiB) or Weight budget (GiB) in its settings, or start sushi with --memory-budget-gb / --weight-budget-gb.",
    SsdBudgetBelowResident: "Weight budget (GiB) is too small for this model's resident weights. Raise Weight budget (GiB) or Memory budget (GiB) in its settings.",
    ConflictingBudgetSettings: "This model sets both weight_budget_gb and ssd_budget_gb in model-settings.json. Keep weight_budget_gb and remove ssd_budget_gb.",
    WeightBudgetExceedsMemoryBudget: "Weight budget (GiB) cannot exceed Memory budget (GiB). Lower Weight budget or raise Memory budget in model settings.",
    OutOfMemory: "Not enough memory to load this model. Unload another model or close other apps, then try again.",
  }[tag] ?? `The model could not be loaded (${tag}). The server log has the details.`;
}
// One server answer, as every view reads it. A read takes a number as it goes out, and one that answers after a newer
// read was applied is dropped whatever it says (ok or failed): the newest answer owns the store. An applied answer sets
// its text and the value parsed from it together; a failed one sets only `error`, so the last good value stays.
class Store {
  seq = 0; applied = 0; text = null; value = null; error = null;
  // `fetchText` resolves the answer's text (null: nothing to keep, as for a 401) or throws a failed read. Never rejects.
  async read(fetchText, parse = JSON.parse) {
    const mine = ++this.seq;
    let text = null, error = null;
    try { text = await fetchText(); } catch (e) { error = e; }
    if (mine < this.applied) return { mine, stale: true, changed: false, error: null, previous: this.value };
    this.applied = mine;
    const previous = this.value;
    let changed = false;
    if (text !== null && text !== this.text) {
      try { this.value = parse(text); this.text = text; changed = true; } catch (e) { error = e; }
    }
    this.error = error;
    return { mine, stale: false, changed, error, previous, value: this.value };
  }
}
const LAST_LOADED_KEY = "sushi-last-loaded";
const modelStore = {
  store: new Store(), online: null, error: "", view: "chat", timer: null,
  subs: new Set(), pending: new Map(), failed: new Map(), seenReady: null, lastLoadedId: null,
  _byId: new Map(), _byIdList: null,
  get list() { return this.store.value?.data ?? []; },
  get answered() { return this.store.value !== null; },
  byId(id) {
    const list = this.list;
    if (this._byIdList !== list) {
      this._byId.clear();
      for (const model of list) this._byId.set(model.id, model);
      this._byIdList = list;
    }
    return this._byId.get(id);
  },
  lastLoaded() { return readStore(LAST_LOADED_KEY) || this.lastLoadedId || ""; },
  rememberLoaded(id) {
    if (!id) return false;
    const prev = this.lastLoaded();
    this.lastLoadedId = writeStore(LAST_LOADED_KEY, id) ? null : id;
    return prev !== id;
  },
  // The model the server last reported loaded, remembered by this browser; shared by Chat and Models when nothing is loaded.
  noteLoaded(list) {
    const ready = [];
    for (const m of list) {
      if (m.state ? m.state === "ready" || m.state === "loading" : !!m.loaded) ready.push(m.id);
    }
    const readySet = new Set(ready);
    const prev = this.lastLoaded();
    const fresh = this.seenReady
      ? ready.filter((id) => !this.seenReady.has(id))
      : readySet.has(prev) ? [] : ready.slice(0, 1);
    this.seenReady = readySet;
    return fresh.length ? this.rememberLoaded(fresh.at(-1)) : false;
  },
  subscribe(fn) { this.subs.add(fn); return () => this.subs.delete(fn); },
  emit() { for (const fn of this.subs) fn(this); },
  async refresh() {
    clearTimeout(this.timer);
    const read = await this.store.read(async () => {
      let response, body;
      try { response = await api("/v1/models"); body = await response.text(); } catch (e) { throw Object.assign(e, { offline: true }); }
      if (response.status === 401) return null;
      if (!response.ok) throw new Error(`${response.status} ${body}`);
      return body;
    }, (text) => { try { return JSON.parse(text); } catch { throw new Error("The server sent a model list this page cannot read."); } });
    if (read.stale) return;
    const online = !read.error?.offline, error = read.error && online ? adminErrorText(read.error) : "";
    let changed = read.changed || online !== this.online || error !== this.error;
    this.error = error;
    // A server that was unreachable may have restarted, and a restarted server remembers no refusal written before this read.
    if (this.online === false && online) for (const [id, note] of this.failed) if (note.seq < read.mine && this.failed.delete(id)) changed = true;
    this.online = online;
    if (forgetAnsweredLoads(this.failed, this.list, read.mine)) changed = true;
    if (this.answered && !read.error && this.noteLoaded(this.list)) changed = true;
    if (changed) this.emit();
    this.schedule();
  },
  busy() { return this.pending.size > 0 || this.list.some((model) => model.state === "loading"); },
  schedule() {
    clearTimeout(this.timer);
    if (document.hidden) return;
    const wait = this.busy() ? 2000 : this.online === false ? 4000 : this.view === "dashboard" || this.view === "models" ? 5000 : 30000;
    this.timer = setTimeout(() => { if (chatAbort && this.view === "chat") this.schedule(); else this.refresh(); }, wait);
  },
  setView(view) { this.view = view; this.schedule(); },
  // A refusal note is a guess that nothing it depended on changed: an action that may have changed it ends the note.
  forgetFailures(id) {
    const had = this.failed.size;
    if (id === true) this.failed.clear(); else this.failed.delete(id);
    if (this.failed.size !== had) this.emit();
  },
  async act(id, kind) {
    if (this.pending.has(id)) return;
    this.pending.set(id, kind);
    this.failed.delete(id);
    this.emit();
    this.schedule();
    const verbs = { load: ["Loaded", "Load"], unload: ["Unloaded", "Unload"], reload: ["Reloaded", "Reload"] }[kind];
    const before = this.list.filter((model) => model.state === "ready").map((model) => model.id);
    let done = false;
    try {
      if (kind !== "load") await postJson("/v1/unload-model", { model: id });
      if (kind !== "unload") await postJson("/v1/load-model", { model: id });
      done = true;
    } catch (error) {
      const message = loadFailureText(adminErrorText(error));
      this.failed.set(id, { message, seq: this.store.seq });
      if (!window.sushiAdmin?.shows(id)) toast(`${verbs[1]} failed: ${message}`, "err", { stay: true });
    }
    if (done && kind !== "unload") this.rememberLoaded(id);
    this.pending.delete(id);
    // A reload empties the model's cache without changing who is loaded, and a load or unload changes what the models
    // run with: the models, their settings and the chat's cache meter are read again.
    await invalidate({ models: true, settings: true, cache: true });
    this.emit();
    if (!done) return;
    // A load can evict other models to fit; the list after it says which.
    const evicted = kind === "unload" ? [] : before.filter((other) => other !== id && this.byId(other)?.state !== "ready");
    toast(`${verbs[0]} ${id}${evicted.length ? ` · unloaded ${evicted.join(", ")}` : ""}`);
  },
};
document.addEventListener("visibilitychange", () => { if (document.hidden) clearTimeout(modelStore.timer); else modelStore.refresh(); });
// The one way an action tells the page what it moved on the server: each store named (models, settings, the chat's
// prompt-cache meter) is read again, and every view renders the answer. `failures` (true, or a model id) ends the refusal note of an action that may have lifted it.
function invalidate({ models = false, settings = false, cache = false, failures = false }) {
  if (failures) modelStore.forgetFailures(failures);
  return Promise.all([models && modelStore.refresh(), settings && window.sushiAdmin?.refresh(), cache && readPrefixCache()]);
}
/* The status in the top bar: what is loaded, or why nothing is. */
function renderServerStatus() {
  const { list, online } = modelStore;
  const ready = list.filter((model) => model.state === "ready"), loading = list.filter((model) => model.state === "loading");
  let tone = "", text = "Checking…";
  if (online === false) [tone, text] = ["err", "Offline"];
  else if (modelStore.error) [tone, text] = ["err", "Server error"];
  else if (online && ready.length) [tone, text] = ["ok", ready[0].id + (ready.length > 1 ? ` +${ready.length - 1}` : "")];
  else if (online && loading.length) [tone, text] = ["busy", `Loading ${loading[0].id}…`];
  else if (online) [tone, text] = ["off", "No model loaded"];
  $("serverDotLight").className = `dot ${tone}`;
  $("serverDotLabel").textContent = text;
  const full = online === false ? "Server unreachable" : modelStore.error ? `Server error: ${modelStore.error}` : `Server online. ${text}`;
  $("serverDot").title = full;
  $("serverDot").setAttribute("aria-label", full);
}
modelStore.subscribe(renderServerStatus);

const THEME_MODES = ["system", "day", "night"];
const THEME_LABELS = { system: "System", day: "Light", night: "Dark" };
const THEME_ICONS = { system: "#i-auto", day: "#i-sun", night: "#i-moon" };
function applyThemeMode(mode) {
  const normalized = THEME_MODES.includes(mode) ? mode : "system", root = document.documentElement;
  // A switch the user makes cross-fades the colours; the first paint and reduced motion do not.
  if (root.dataset.theme !== normalized && fadeTheme && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    root.classList.add("theme-fade");
    clearTimeout(applyThemeMode.timer);
    applyThemeMode.timer = setTimeout(() => root.classList.remove("theme-fade"), 300);
  }
  root.dataset.theme = normalized;
  writeStore("sushi-theme", normalized);
  $("themeToggleIcon").firstElementChild?.setAttribute("href", THEME_ICONS[normalized]);
  for (const button of document.querySelectorAll("[data-theme-mode]")) button.setAttribute("aria-pressed", String(button.dataset.themeMode === normalized));
  $("themeToggle").dataset.tip = `Theme: ${THEME_LABELS[normalized]}. Click for ${THEME_LABELS[THEME_MODES[(THEME_MODES.indexOf(normalized) + 1) % THEME_MODES.length]]}`;
  $("themeToggle").setAttribute("aria-label", `Theme: ${THEME_LABELS[normalized]}. Select the next theme`);
  requestAnimationFrame(() => {
    document.querySelector("meta[name='theme-color']")?.setAttribute("content", getComputedStyle(document.body).backgroundColor);
  });
}
let fadeTheme = false;
function setupThemeMode() {
  applyThemeMode(readStore("sushi-theme") || "system");
  fadeTheme = true;
  $("themeToggle").onclick = () => {
    const current = document.documentElement.dataset.theme;
    applyThemeMode(THEME_MODES[(THEME_MODES.indexOf(current) + 1) % THEME_MODES.length]);
  };
  for (const button of document.querySelectorAll("[data-theme-mode]")) button.onclick = () => applyThemeMode(button.dataset.themeMode);
  window.matchMedia?.("(prefers-color-scheme: dark)")?.addEventListener("change", () => {
    if (document.documentElement.dataset.theme === "system") applyThemeMode("system");
  });
}

const tipState = { anchor: null, timer: 0 };
function tipOpen(anchor) {
  const tip = $("tip");
  clearTimeout(tipState.timer);
  tipState.timer = 0;
  if (!anchor.isConnected || !anchor.dataset.tip) return;
  if (tipState.anchor !== anchor) tipClose();
  tipState.anchor = anchor;
  tip.textContent = anchor.dataset.tip;
  if (anchor.dataset.term) { const line = el("span", "tip-term", "Technical name: "); line.append(el("span", "tip-term-v", anchor.dataset.term)); tip.append(line); }
  anchor.setAttribute("aria-describedby", "tip");
  const r = anchor.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
  const minTop = $("appTopbar").getBoundingClientRect().bottom + 4;
  // A side panel's fields sit in a column: beside them the tip covers no neighbour.
  const side = anchor.closest("[data-tip-side]") && r.left - w - 12 >= 8;
  const above = r.top - h - 8 >= minTop || r.bottom + h + 8 > innerHeight;
  tip.dataset.side = side ? "left" : above ? "top" : "bottom";
  tip.style.left = `${side ? r.left - w - 12 : Math.max(8, Math.min(r.left + r.width / 2 - w / 2, innerWidth - w - 8))}px`;
  tip.style.top = `${side ? Math.max(minTop, Math.min(r.top + r.height / 2 - h / 2, innerHeight - h - 8)) : above ? Math.max(4, r.top - h - 8) : r.bottom + 8}px`;
  tip.classList.add("show");
}
function tipClose() {
  clearTimeout(tipState.timer);
  tipState.timer = 0;
  if (!tipState.anchor) return;
  tipState.anchor.removeAttribute("aria-describedby");
  tipState.anchor = null;
  $("tip").classList.remove("show");
}
function setupTips() {
  const tip = el("div", "tip");
  tip.id = "tip";
  tip.setAttribute("role", "tooltip");
  document.body.appendChild(tip);
  const within = (node) => !!node && (tip.contains(node) || !!tipState.anchor?.contains(node));
  document.addEventListener("pointerover", (event) => {
    if (tip.contains(event.target)) { clearTimeout(tipState.timer); tipState.timer = 0; return; }
    const anchor = event.target.closest?.("[data-tip]");
    if (!anchor || anchor === tipState.anchor) return;
    clearTimeout(tipState.timer);
    tipState.timer = setTimeout(() => tipOpen(anchor), event.pointerType === "touch" || tipState.anchor ? 0 : 400);
  });
  document.addEventListener("pointerout", (event) => {
    if (!tipState.anchor && !tipState.timer) return;
    if (within(event.relatedTarget)) return;
    if (tipState.anchor || event.target.closest?.("[data-tip]")) {
      clearTimeout(tipState.timer);
      tipState.timer = setTimeout(tipClose, 100);
    }
  });
  document.addEventListener("focusin", (event) => {
    const anchor = event.target.closest?.("[data-tip]");
    if (anchor && event.target.matches(":focus-visible")) tipOpen(anchor);
  });
  document.addEventListener("focusout", (event) => { if (tipState.anchor && !within(event.relatedTarget)) tipClose(); });
  document.addEventListener("pointerdown", (event) => { if (!tip.contains(event.target)) tipClose(); });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && tipState.anchor) { event.preventDefault(); tipClose(); }
    else if (event.metaKey || event.ctrlKey) tipClose();
  }, true);
  addEventListener("scroll", (event) => { if (!tipState.anchor) return; if (event.target === document || event.target.contains?.(tipState.anchor)) tipClose(); }, true);
  addEventListener("resize", tipClose);
}
