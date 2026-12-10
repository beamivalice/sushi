/* ------------------------------------------------------------
   SSE helper
   ------------------------------------------------------------ */
function readSsePayloads(buffer, onPayload, flush = false, normalized = false) {
  if (!normalized && buffer.includes("\r")) buffer = buffer.replace(/\r\n/g, "\n");
  let cursor = 0;
  while (true) {
    const boundary = buffer.indexOf("\n\n", cursor);
    if (boundary === -1) break;
    const chunk = buffer.slice(cursor, boundary);
    cursor = boundary + 2;
    const data = chunk
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (data) onPayload(data);
  }
  const rest = buffer.slice(cursor);
  if (flush && rest) {
    const data = rest
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart())
      .join("\n");
    if (data) onPayload(data);
    return "";
  }
  return rest;
}

/* ------------------------------------------------------------
   Server status + version
   ------------------------------------------------------------ */
/* The SSD prefix cache's use, from /props `settings.prefix_cache`; hidden while the tier is off. */
function prefixCacheMeter(pc) {
  const budget = Number(pc?.disk_bytes ?? 0);
  if (!(budget > 0)) return null;
  const used = Math.max(0, Number(pc?.disk_used_bytes ?? 0));
  const gb = (bytes) => (bytes / 1024 ** 3).toFixed(bytes >= 10 * 1024 ** 3 ? 1 : 2);
  return { percent: Math.min(100, (used / budget) * 100), text: `${gb(used)} / ${gb(budget)} GiB`, entries: Number(pc?.disk_entries ?? 0) };
}
function renderPrefixCache(pc) {
  const meter = prefixCacheMeter(pc);
  $("prefixCacheSection").hidden = !meter;
  if (!meter) {
    if (typeof syncPrefixCacheChrome === "function") syncPrefixCacheChrome(null);
    return;
  }
  $("prefixCacheBar").style.width = `${meter.percent}%`;
  $("prefixCacheMeter").setAttribute("aria-valuenow", String(Math.round(meter.percent)));
  $("prefixCacheUsage").textContent = meter.text;
  $("prefixCacheEntries").textContent = `${meter.entries} ${meter.entries === 1 ? "entry" : "entries"}`;
  if (typeof syncPrefixCacheChrome === "function") syncPrefixCacheChrome(meter);
}
function cacheVolumeText(volume) {
  if (!volume?.name || !(volume.total_bytes > 0) || volume.free_bytes == null) return 'Cache disk not found';
  const free = Math.max(0, Number(volume.free_bytes));
  const percent = Math.round(100 * free / Number(volume.total_bytes));
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let n = free, unit = 0;
  while (n >= 1024 && unit < units.length - 1) { n /= 1024; unit++; }
  const warning = free <= 5 * 1024 ** 3 ? ' · almost full: free some disk space' : free / Number(volume.total_bytes) < 0.1 ? ' · less than 10% free' : '';
  return `${volume.name} · ${n.toFixed(unit ? 2 : 0)} ${units[unit]} free (${percent}%)${warning}`;
}
// The meter is the chat model's: /props?model=<id> (bare /props answers for the server's default model). It shows the
// latest read: one that lands after a newer one is dropped, and with no model chosen there is nothing to read.
let propsSeq = 0, propsApplied = 0;
function readPrefixCache() {
  const mine = ++propsSeq, id = $("modelSelect").value;
  if (!id) { propsApplied = mine; renderPrefixCache(null); return Promise.resolve(); }
  return apiJson(`/props?model=${encodeURIComponent(id)}`).then((props) => {
    if (mine < propsApplied) return;
    propsApplied = mine;
    renderPrefixCache(props?.settings?.prefix_cache);
  }).catch(() => {});
}
// The chat model, or whether it is loaded, changing (a pick, a load or unload by any tab) changes the meter.
let meterKey = null;
function syncPrefixCache() {
  const id = $("modelSelect").value, key = `${id}|${selectedModel()?.state === "ready"}`;
  if (key !== meterKey) { meterKey = key; readPrefixCache(); }
}
// The server flushes a turn's entry after it answers, so a second read catches the stored bytes.
function refreshPrefixCache() {
  readPrefixCache();
  setTimeout(readPrefixCache, 2500);
}
function loadVersion() {
  apiJson("/props")
    .then((props) => {
      const version = props?.update?.current ?? props?.settings?.version;
      if (version) $("brandVersion").textContent = $("aboutVersion").textContent = `v${String(version).replace(/^v/, "")}`;
      showUpdate(props?.update);
      reportUpdateResult(props?.update);
    })
    .catch(() => {});
}

/* ------------------------------------------------------------
   Self-update: the server offers a newer release and restarts into it
   ------------------------------------------------------------ */
const UPDATE_KEY = "sushi-update-pending";
let updateFrom = "";
function showUpdate(update) {
  if (!update || $("updateButton").disabled) return;
  updateFrom = update.current;
  $("updateBanner").hidden = !update.available;
  $("updateText").textContent = `sushi ${update.latest} is available (this is ${update.current})` + (update.command ? `: run ${update.command}` : ".");
  $("updateButton").hidden = !!update.command;
  $("updateNotes").hidden = !update.url;
  if (update.url) $("updateNotes").href = update.url;
}
function reportUpdateResult(update) {
  const from = readStore(UPDATE_KEY);
  if (!from || !update) return;
  dropStore(UPDATE_KEY);
  if (update.current !== from) toast(`Updated to sushi ${update.current}`, "ok");
  else toast(`Update failed: ${update.error || "sushi restarted on the version it had"}`, "err", { stay: true });
}
/* The server goes down while the updater runs; back up (or on another version) means the restart is over. */
async function waitForRestart(from) {
  let down = false;
  for (let i = 0; i < 1200; i++) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    let ok = false;
    try {
      ok = (await fetch("/health", { credentials: "omit", cache: "no-store" })).ok;
    } catch {}
    if (!ok) {
      down = true;
      continue;
    }
    if (down) return;
    const props = await apiJson("/props").catch(() => null);
    if (props?.update?.current && props.update.current !== from) return;
  }
}
$("updateButton").onclick = async () => {
  const button = $("updateButton");
  button.disabled = true;
  const response = await api("/v1/update", { method: "POST" }).catch(() => null);
  if (response?.status !== 202) {
    const detail = await response?.json().catch(() => null);
    toast(detail?.error?.message || "The server did not accept the update", "err", { stay: true });
    button.disabled = false;
    return;
  }
  writeStore(UPDATE_KEY, updateFrom, true);
  $("updateText").textContent = "Updating: sushi restarts once the new version is in place…";
  $("updateNotes").hidden = true;
  button.hidden = true;
  await waitForRestart(updateFrom);
  window.location.reload();
};

/* ------------------------------------------------------------
   Chat options
   ------------------------------------------------------------ */
const OPTIONS_KEY = "sushi-chat-options";
const optionFields = ["optSystem", "optMaxTokens", "optTemperature", "optTopP", "optTopK", "optMinP"];
function loadChatOptions() {
  try {
    const stored = JSON.parse(readStore(OPTIONS_KEY) ?? "{}");
    for (const id of optionFields) if (typeof stored[id] === "string") $(id).value = stored[id];
  } catch {}
}
function persistChatOptions() {
  const stored = {};
  for (const id of optionFields) stored[id] = $(id).value;
  writeStore(OPTIONS_KEY, JSON.stringify(stored));
}
for (const id of optionFields) $(id).addEventListener("change", persistChatOptions);
$("optSystem").addEventListener("input", () => { if (typeof syncSamplingDomain === "function") syncSamplingDomain(); });
const chatNumberFields = ["optMaxTokens", "optTemperature", "optTopP", "optTopK", "optMinP", "optThinkBudget"];
// Flags every setting field that cannot be sent; returns the first one.
function checkChatNumbers() {
  let first = null;
  let invalidCount = 0;
  for (const id of chatNumberFields) {
    const input = $(id), problem = input.disabled ? undefined : chatNumber(id).problem;
    input.setAttribute("aria-invalid", String(!!problem));
    input.parentElement.querySelector(".field-bad").textContent = problem ?? "";
    if (problem) {
      invalidCount += 1;
      first ??= input;
    }
  }
  if (typeof syncSamplingDomain === "function") syncSamplingDomain(invalidCount);
  return first;
}
function chatSettingsOk() {
  const bad = checkChatNumbers();
  if (!bad) return true;
  if (!$("chatPanel").classList.contains("right-open")) setChatAside("right", true);
  const det = bad.closest?.("details");
  if (det) {
    det.open = true;
    if (det.dataset) det.dataset.state = "open";
  }
  bad.focus();
  toast(`${bad.parentElement.firstChild.textContent.trim()}: ${bad.parentElement.querySelector(".field-bad").textContent}`, "err");
  return false;
}
for (const id of chatNumberFields) {
  const note = el("span", "field-bad");
  note.setAttribute("role", "alert");
  $(id).after(note);
  $(id).addEventListener("input", checkChatNumbers);
  $(id).addEventListener("change", checkChatNumbers);
}
$("chatOptionsReset").onclick = () => {
  for (const id of optionFields) $(id).value = "";
  persistChatOptions();
  $("optThinkBudget").dataset.budgetFor = "";
  applyEffortBudget();
  checkChatNumbers();
  toast("Chat settings reset", "ok");
};

/* ------------------------------------------------------------
   Collapsible sidebars: in-flow on desktop, overlay drawers on phones
   ------------------------------------------------------------ */
const chatAsideSides = {
  left: { class: "left-open", storageKey: "sushi-chat-left", toggleId: "sidebarToggle" },
  right: { class: "right-open", storageKey: "sushi-chat-right", toggleId: "rightbarToggle" },
};
const isMobileViewport = () => window.matchMedia("(max-width: 880px)").matches;
function setChatAside(side, open, { focus = true } = {}) {
  const aside = chatAsideSides[side], was = $("chatPanel").classList.contains(aside.class);
  $("chatPanel").classList.toggle(aside.class, open);
  $(aside.toggleId).setAttribute("aria-expanded", open ? "true" : "false");
  if (!isMobileViewport()) writeStore(aside.storageKey, open ? "open" : "closed");
  else if (focus && open !== was) (open ? $(side === "left" ? "sidebarClose" : "rightbarClose") : $(aside.toggleId)).focus();
}
function toggleChatAside(side) {
  const open = !$("chatPanel").classList.contains(chatAsideSides[side].class);
  if (open && isMobileViewport()) setChatAside(side === "left" ? "right" : "left", false);
  setChatAside(side, open);
}
function applyChatAsideDefaults() {
  for (const side of Object.keys(chatAsideSides)) {
    const open = !isMobileViewport() && readStore(chatAsideSides[side].storageKey) !== "closed";
    $("chatPanel").classList.toggle(chatAsideSides[side].class, open);
    $(chatAsideSides[side].toggleId).setAttribute("aria-expanded", open ? "true" : "false");
  }
}
function closeChatDrawersOnMobile() {
  if (!isMobileViewport()) return;
  for (const side of Object.keys(chatAsideSides)) setChatAside(side, false, { focus: false });
}
$("sidebarToggle").onclick = () => toggleChatAside("left");
$("sidebarClose").onclick = () => setChatAside("left", false);
$("rightbarClose").onclick = () => setChatAside("right", false);
$("chatScrim").onclick = () => { setChatAside("left", false); setChatAside("right", false); };
$("rightbarToggle").onclick = () => toggleChatAside("right");
$("composerModelLabel").onclick = () => setChatAside("right", true);
window.matchMedia("(max-width: 880px)").addEventListener("change", applyChatAsideDefaults);

/* ------------------------------------------------------------
   Models and thinking effort (from GET /v1/models)
   ------------------------------------------------------------ */
let modelCatalog = [];
let modelCatalogById = new Map();
let pickedModel = "";
function isChatModel(model) {
  return !Array.isArray(model.capabilities) || model.capabilities.includes("chat");
}
function modelSeesImages(model) {
  return Boolean(model && ((model.capabilities ?? []).includes("vision") || (model.input_modalities ?? []).includes("image")));
}
function selectedModel() {
  const id = $("modelSelect").value;
  if (!id) return null;
  if (modelCatalogById.size !== modelCatalog.length) {
    modelCatalogById = new Map(modelCatalog.map((m) => [m.id, m]));
  }
  return modelCatalogById.get(id) ?? null;
}
const refreshModels = () => modelStore.refresh();
modelStore.subscribe(() => {
  modelCatalog = modelStore.list.filter(isChatModel);
  modelCatalogById = new Map(modelCatalog.map((m) => [m.id, m]));
  renderModelOptions();
});
function noChatModel() {
  if (modelCatalog.length) {
    if (!$("chatPanel").classList.contains("right-open")) setChatAside("right", true);
    openChatDetails($("chatDomainModel"));
    $("modelSelect").focus();
  }
  toast(modelCatalog.length ? "Choose a model in Chat settings first." : "No chat model yet. Download or load one on Models.", "err");
}
function renderModelOptions() {
  const select = $("modelSelect");
  const shown = select.value;
  if (modelCatalogById.size !== modelCatalog.length) {
    modelCatalogById = new Map(modelCatalog.map((m) => [m.id, m]));
  }
  // Rebuild only when the set changed, so a poll does not snap an open dropdown shut.
  const signature = modelCatalog.map((model) => `${model.id}${model.loaded ? "*" : ""}`).join("|");
  if (select.dataset.signature !== signature) {
    select.dataset.signature = signature;
    select.textContent = "";
    for (const model of modelCatalog) {
      const option = el("option", null, model.loaded ? `${model.id} · loaded` : model.id);
      option.value = model.id;
      select.appendChild(option);
    }
  }
  const ids = modelCatalog.map((model) => model.id);
  const isLoaded = (id) => { const m = modelCatalogById.get(id); return Boolean(m && (m.state ? m.state === "ready" || m.state === "loading" : m.loaded)); };
  // A send to a model that is not loaded cold-loads it and evicts the loaded one, so the loaded model wins unless this session picked another.
  const wanted = [shown].filter((id) => id && modelCatalogById.has(id));
  const last = modelStore.lastLoaded();
  select.value = modelCatalogById.has(pickedModel) ? pickedModel : wanted.find(isLoaded) ?? ids.find(isLoaded) ?? (modelCatalogById.has(last) ? last : "");
  select.querySelector('option[value=""]')?.remove();
  if (!select.value) {
    const choose = el("option", null, "Choose a model");
    choose.value = "";
    select.prepend(choose);
    select.value = "";
  }
  renderEffortOptions();
  renderModelStatus();
  syncPrefixCache();
}
function renderEffortOptions() {
  const select = $("effortSelect");
  const model = selectedModel();
  const efforts = model?.reasoning_efforts ?? [];
  if (select.dataset.signature !== efforts.join("|")) {
    select.dataset.signature = efforts.join("|");
    select.textContent = "";
    for (const value of efforts) {
      const option = el("option", null, value);
      option.value = value;
      select.appendChild(option);
    }
  }
  // The stored choice is global; a model without that word starts on its own default.
  const stored = readStore("sushi-effort");
  select.value = efforts.includes(stored) ? stored : model?.default_reasoning_effort ?? efforts[0] ?? "";
  select.disabled = efforts.length === 0;
  $("composerEffortName").textContent = select.value || "—";
  applyEffortBudget();
}
// The box takes the word's budget when the model or the word changes, and again when a saved cap changes it under a
// box still holding what the page filled in (`dataset.auto`); a typed value holds until the model or the word changes.
function applyEffortBudget() {
  const box = $("optThinkBudget");
  const model = selectedModel();
  const effort = $("effortSelect").value;
  box.disabled = !effort || effort === "off";
  const budget = box.disabled ? null : model?.reasoning_effort_budgets?.[effort];
  // An empty box sends no budget, so the request runs under the word's own cap: say so, never "no cap" over one.
  box.placeholder = box.disabled ? "off" : budget == null ? "no cap" : `${Number(budget).toLocaleString("en-US")} (level cap)`;
  const key = `${model?.id ?? ""}|${effort}`;
  const filled = budget == null ? "" : String(budget);
  if (box.dataset.budgetFor === key && (box.value !== box.dataset.auto || filled === box.dataset.auto)) return;
  box.dataset.budgetFor = key;
  box.dataset.auto = filled;
  box.value = filled;
  if (typeof checkChatNumbers === "function") checkChatNumbers();
}
// "Default (value)" when the server reports what the model uses unset, else a bare "Default".
function defaultWith(value) { return value == null ? "Default" : `Default (${value})`; }
const decimalText = (n) => (Number.isInteger(n) ? n.toFixed(1) : String(n));
function renderChatDefaults(model) {
  const meta = model?.meta ?? {};
  const known = (v) => (Number.isFinite(v) ? v : null);
  const tokens = known(meta.default_max_tokens);
  const shown = {
    optMaxTokens: tokens == null ? null : tokens.toLocaleString("en-US"),
    optTemperature: known(meta.default_temperature) == null ? null : decimalText(meta.default_temperature),
    optTopP: known(meta.default_top_p) == null ? null : decimalText(meta.default_top_p),
    optTopK: known(meta.default_top_k) == null ? null : meta.default_top_k === 0 ? "off" : String(meta.default_top_k),
  };
  for (const [id, value] of Object.entries(shown)) {
    const text = defaultWith(value);
    if ($(id).placeholder !== text) $(id).placeholder = text;
  }
}
function renderModelStatus() {
  const model = selectedModel();
  renderChatDefaults(model);
  $("composerModelName").textContent = model?.id ?? "no model";
  const vision = modelSeesImages(model);
  $("attachButton").hidden = !vision;
  if (!vision && pendingImages.length) {
    const count = pendingImages.length;
    pendingImages = [];
    renderComposerAttachments();
    toast(`${count} attached image${count === 1 ? " was" : "s were"} removed: ${model ? model.id : "this model"} does not accept images`, "err");
  }
  const host = $("modelStatus");
  host.textContent = "";
  if (!model) {
    host.appendChild(el("span", "badge flag", modelCatalog.length ? "choose a model" : "no chat model found"));
    if (typeof syncModelChrome === "function") syncModelChrome();
    return;
  }
  const ready = model.state ? model.state === "ready" : Boolean(model.loaded);
  const label = { ready: "loaded", loading: "loading…", evicting: "unloading…", error: "failed to load" }[model.state] ?? (ready ? "loaded" : "loads on first message");
  host.appendChild(el("span", `badge ${ready ? "ok" : model.state === "error" ? "flag" : ""}`, label));
  if (!ready && model.state !== "loading" && model.state !== "evicting") {
    const busy = modelStore.pending.has(model.id);
    const load = el("button", "btn sm", busy ? "Loading…" : model.state === "error" ? "Retry load" : "Load now");
    load.type = "button";
    load.disabled = busy;
    if (busy) load.setAttribute("aria-busy", "true");
    load.dataset.busy = busy ? "true" : "false";
    load.onclick = () => modelStore.act(model.id, "load");
    host.appendChild(load);
  }
  const context = Number(model.context_length ?? 0);
  const tipped = (node, tip, term) => { node.tabIndex = 0; node.dataset.tip = tip; node.dataset.term = term; return node; };
  if (context > 0) host.appendChild(tipped(el("span", "badge", `${fmtTokens(context)}-token context`), "The most text one conversation can hold: messages, replies and attachments together, in tokens.", "ctx_size (context window, input and output tokens)"));
  if (vision) host.appendChild(tipped(el("span", "badge", "sees images"), "This model can read images you attach.", "vision (input_modalities: image)"));
  if (typeof syncModelChrome === "function") syncModelChrome();
}
$("modelSelect").addEventListener("change", () => {
  pickedModel = $("modelSelect").value;
  renderEffortOptions();
  renderModelStatus();
  syncPrefixCache();
});
$("effortSelect").addEventListener("change", () => {
  writeStore("sushi-effort", $("effortSelect").value);
  $("composerEffortName").textContent = $("effortSelect").value;
  applyEffortBudget();
  if (typeof syncModelChrome === "function") syncModelChrome();
});

/* ------------------------------------------------------------
   Conversations (kept in this browser)
   ------------------------------------------------------------ */
const CHATS_KEY = "sushi-chats";
const MAX_SAVED_CHATS = 50;
const MAX_CHAT_IMAGES = 8;
const MAX_CHAT_IMAGE_BYTES = 8 * 1024 * 1024;
const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"];
let chats = loadChats();
const chatsById = new Map();
let chatsIndexRef = null;
let chatsIndexLen = -1;
function syncChatsIndex() {
  chatsById.clear();
  for (let i = 0; i < chats.length; i += 1) chatsById.set(chats[i].id, chats[i]);
  chatsIndexRef = chats;
  chatsIndexLen = chats.length;
}
function lookupChat(id) {
  if (chatsIndexRef !== chats || chatsIndexLen !== chats.length) syncChatsIndex();
  const found = chatsById.get(id);
  if (found) return found;
  syncChatsIndex();
  return chatsById.get(id) ?? null;
}
syncChatsIndex();
let currentChat = null;
let draftDirectory = "";
let draftEdit = false;
// Whether a new chat starts with editing on: the server's --edit, read once at load.
let editDefault = false;
let chatAbort = null;
let lastTurnError = null;
let renamingChatId = null;
let pendingDeleteChatId = null;
let pendingImages = [];

function isRecord(value) {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}
// Saved history is untrusted: anything of the wrong shape is dropped or coerced so one bad chat cannot stop the page.
function sanitizeMessage(message) {
  if (!isRecord(message) || !["user", "assistant", "tool"].includes(message.role)) return null;
  const clean = { ...message, content: typeof message.content === "string" ? message.content : typeof message.content === "number" ? String(message.content) : "" };
  if (Array.isArray(message.tool_calls)) clean.tool_calls = message.tool_calls.filter(isRecord);
  else delete clean.tool_calls;
  if (Array.isArray(message.images)) clean.images = message.images.filter((url) => typeof url === "string");
  else delete clean.images;
  if (typeof clean.reasoning !== "string") delete clean.reasoning;
  return clean;
}
function sanitizeChat(chat) {
  if (!isRecord(chat) || !Array.isArray(chat.messages)) return null;
  return {
    ...chat,
    id: typeof chat.id === "string" && chat.id ? chat.id : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`,
    title: typeof chat.title === "string" ? chat.title : "",
    updated: Number.isFinite(chat.updated) ? chat.updated : 0,
    messages: chat.messages.map(sanitizeMessage).filter(Boolean),
  };
}
function loadChats() {
  try {
    const parsed = JSON.parse(readStore(CHATS_KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.map(sanitizeChat).filter(Boolean) : [];
  } catch {
    return [];
  }
}
// Guards IME composition commit keys (including Safari firing compositionend right before Enter or keyCode 229).
// Uses global createImeGuard if exposed by core.js, else provides a local fallback.
const _chatImeGuard = (typeof window !== "undefined" && typeof window.createImeGuard === "function")
  ? window.createImeGuard
  : (typeof createImeGuard === "function" ? createImeGuard : function (input) {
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
  });
if (typeof window !== "undefined" && typeof window.createImeGuard !== "function") window.createImeGuard = _chatImeGuard;
function mergeChatFromStorage(existing, incoming) {
  let changed =
    existing.title !== incoming.title ||
    existing.updated !== incoming.updated ||
    (existing.directory || "") !== (incoming.directory || "") ||
    Boolean(existing.edit) !== Boolean(incoming.edit) ||
    existing.messages.length !== incoming.messages.length;
  const mergedMessages = incoming.messages.map((msg, i) => {
    const prev = existing.messages[i];
    const sameBase =
      prev &&
      prev.role === msg.role &&
      (prev.content ?? "") === (msg.content ?? "") &&
      (prev.reasoning || "") === (msg.reasoning || "") &&
      (prev.meta || "") === (msg.meta || "") &&
      Boolean(prev.toolImages) === Boolean(msg.toolImages) &&
      (prev.tool_call_id || "") === (msg.tool_call_id || "") &&
      (prev.name || "") === (msg.name || "") &&
      JSON.stringify(prev.tool_calls ?? null) === JSON.stringify(msg.tool_calls ?? null);
    if (sameBase && prev.images?.length && msg.droppedImages === prev.images.length) {
      const kept = { ...msg, images: prev.images };
      delete kept.droppedImages;
      return kept;
    }
    if (!sameBase || (prev.droppedImages || 0) !== (msg.droppedImages || 0) || Boolean(prev.images?.length)) {
      changed = true;
    }
    return msg;
  });
  if (!changed) return false;
  existing.title = incoming.title;
  existing.updated = incoming.updated;
  if (incoming.directory !== undefined) existing.directory = incoming.directory;
  else delete existing.directory;
  if (incoming.edit !== undefined) existing.edit = incoming.edit;
  else delete existing.edit;
  existing.messages = mergedMessages;
  return true;
}
// This tab's own deletions: another tab's older copy must not bring them back when the lists are merged.
const deletedChatIds = new Set();
// Ids this tab has seen in the store: one that is gone from it was removed by another tab, not held only here.
let storedChatIds = new Set(chats.map((chat) => chat.id));
let storageFullShown = false;
function saveChats() {
  // Another tab may have saved since this one loaded: its conversations stay, this tab's win on a shared id.
  const mine = new Set(chats.map((chat) => chat.id));
  const theirs = loadChats().filter((chat) => !mine.has(chat.id) && !deletedChatIds.has(chat.id));
  const all = [...chats, ...theirs].sort((a, b) => (b.updated ?? 0) - (a.updated ?? 0));
  const merged = all.slice(0, MAX_SAVED_CHATS);
  if (currentChat && merged.length > 0 && !merged.some((chat) => chat.id === currentChat.id)) {
    const cur = all.find((chat) => chat.id === currentChat.id);
    if (cur) merged[merged.length - 1] = cur;
  }
  const pruned = all.length - merged.length;
  if (pruned > 0) {
    const keptIds = new Set(merged.map((chat) => chat.id));
    chats = chats.filter((chat) => keptIds.has(chat.id) || chat.id === currentChat?.id);
    syncChatsIndex();
  }
  // Images stay in memory only: a few photos would fill the browser's small storage quota.
  const slim = merged.map((chat) => ({
    ...chat,
    messages: chat.messages.map(({ images, ...rest }) => (images?.length ? { ...rest, droppedImages: images.length } : rest)),
  }));
  // A full store drops the oldest conversations from what is kept, never the newest, and never the open one
  // (pinned last above) while any other conversation is left to drop.
  let kept = slim;
  while (kept && !writeStore(CHATS_KEY, JSON.stringify(kept))) {
    // The oldest conversation that is not the open one; the open one is only given up when it is all that is left.
    let at = -1;
    for (let i = kept.length - 1; i >= 0; i -= 1) if (kept[i].id !== currentChat?.id) { at = i; break; }
    kept = at >= 0 && kept.length > 1 ? kept.filter((_, i) => i !== at) : null;
  }
  if (kept) storedChatIds = new Set(kept.map((chat) => chat.id));
  if (kept === slim) {
    storageFullShown = false;
    if (pruned > 0) {
      toast(`History limit (${MAX_SAVED_CHATS}) reached: removed ${pruned} oldest conversation${pruned === 1 ? "" : "s"}.`, "ok");
    }
  } else if (!storageFullShown) {
    storageFullShown = true;
    // The drop walks past the open conversation, so only it is left when nothing else could go.
    toast(kept ? "Browser storage is full: the oldest conversations will not be kept after a reload." : "Browser storage is full: this conversation will not be kept after a reload.", "err");
  }
}
// Another tab saved: merge by id so in-memory images, object identity and active edits survive untouched.
window.addEventListener("storage", (event) => {
  if (event.key !== CHATS_KEY || event.storageArea !== localStorage) return;
  const loaded = loadChats().filter((chat) => !deletedChatIds.has(chat.id));
  const live = chatAbort ? currentChat : null;
  const viewed = currentChat;
  const existingById = new Map(chats.map((chat) => [chat.id, chat]));
  if (viewed && !existingById.has(viewed.id)) existingById.set(viewed.id, viewed);
  let viewedChanged = false;
  const next = [];
  if (live) next.push(live);
  for (const incoming of loaded) {
    storedChatIds.add(incoming.id);
    if (live && incoming.id === live.id) continue;
    const existing = existingById.get(incoming.id);
    if (existing) {
      const changed = mergeChatFromStorage(existing, incoming);
      if (viewed && existing.id === viewed.id && changed) viewedChanged = true;
      next.push(existing);
    } else {
      next.push(incoming);
    }
  }
  // A conversation this tab never managed to store lives only here: another tab's write must not drop it.
  const seen = new Set(next.map((chat) => chat.id));
  for (const chat of chats) {
    if (seen.has(chat.id) || deletedChatIds.has(chat.id)) continue;
    if (storedChatIds.has(chat.id)) { storedChatIds.delete(chat.id); continue; }
    seen.add(chat.id);
    next.push(chat);
  }
  chats = next;
  syncChatsIndex();
  if (!live && viewed) {
    const matched = chatsById.get(viewed.id) ?? null;
    if (matched !== viewed) viewedChanged = true;
    currentChat = matched;
  }
  if (renamingChatId === null) renderConversationList();
  if (!live && viewed && viewedChanged) renderTranscript();
});
function touchChat(chat) {
  chat.updated = Date.now();
  chats = [chat, ...chats.filter((entry) => entry.id !== chat.id)];
  syncChatsIndex();
  saveChats();
  renderConversationList();
}
function chatTitle(chat) {
  if (chat.title) return chat.title;
  const msgs = chat.messages;
  if (!msgs || !msgs.length) return "New chat";
  const cache = chatTitle._c || (chatTitle._c = new WeakMap());
  const prev = cache.get(chat);
  let target = null;
  let targetIdx = -1;
  if (msgs[0]?.role === "user") {
    target = msgs[0];
    targetIdx = 0;
  } else if (prev && prev.msgs === msgs && prev.target && msgs[prev.idx] === prev.target) {
    target = prev.target;
    targetIdx = prev.idx;
  } else if (prev && prev.msgs === msgs && prev.target === null && prev.len === msgs.length) {
    return "New chat";
  } else {
    for (let i = 0; i < msgs.length; i += 1) {
      if (msgs[i].role === "user") { target = msgs[i]; targetIdx = i; break; }
    }
  }
  if (!target) {
    cache.set(chat, { msgs, target: null, idx: -1, len: msgs.length, content: "", hasImg: false, title: "New chat" });
    return "New chat";
  }
  const content = target.content;
  const hasImg = Boolean(target.images?.length || target.droppedImages);
  if (prev && prev.msgs === msgs && prev.target === target && prev.content === content && prev.hasImg === hasImg) {
    return prev.title;
  }
  const trimmed = content?.trim();
  const title = trimmed ? trimmed.slice(0, 60) : hasImg ? "Image" : "New chat";
  cache.set(chat, { msgs, target, idx: targetIdx, len: msgs.length, content, hasImg, title });
  return title;
}
const convRowMap = new Map();
let convEmptyNode = null;
function buildConversationRow(chat, { selected, renaming, deleting, title, timeText, folderText }) {
  const item = el("div", `conv-item${selected ? " selected" : ""}`);
  item.dataset.chat = chat.id;
  item.setAttribute("role", "listitem");
  const body = renaming ? el("div", "c-body") : el("button", "c-body c-open");
  if (renaming) {
    const input = el("input");
    input.type = "text";
    input.setAttribute("aria-label", "Conversation title");
    input.value = title;
    input.onclick = (event) => event.stopPropagation();
    const isIme = _chatImeGuard(input);
    let settled = false;
    const settle = (save) => {
      if (settled) return;
      settled = true;
      if (save) {
        chat.title = input.value.trim();
        chat.updated = Date.now();
      }
      renamingChatId = null;
      if (save) saveChats();
      renderConversationList();
    };
    input.onkeydown = (event) => {
      if (isIme(event)) return;
      if (event.key === "Enter") {
        // The rebuilt row takes the focus before the key's default action; Enter must not also press its button.
        event.preventDefault();
        settle(true);
      } else if (event.key === "Escape") {
        event.stopPropagation();
        settle(false);
      }
    };
    input.onblur = () => settle(true);
    body.appendChild(input);
    item.appendChild(body);
    return { item, input, renaming: true, deleting: false };
  }
  body.type = "button";
  if (selected) body.setAttribute("aria-current", "true");
  body.onclick = () => openChat(chat.id);
  const titleNode = el("span", "c-title", title);
  body.appendChild(titleNode);
  const sub = el("span", "c-sub");
  const timeNode = el("span", null, timeText);
  sub.appendChild(timeNode);
  let folderNode = null;
  if (folderText) {
    folderNode = el("span", "c-folder", folderText);
    sub.appendChild(folderNode);
  }
  body.appendChild(sub);
  item.appendChild(body);

  const actions = el("div", "c-actions");
  if (deleting) {
    const confirm = el("button", "btn sm danger", "Delete?");
    confirm.onclick = (event) => {
      event.stopPropagation();
      deleteChat(chat.id);
    };
    actions.appendChild(confirm);
  } else {
    const rename = el("button", "icon-btn");
    rename.setAttribute("aria-label", "Rename conversation");
    rename.appendChild(icon("pencil", 14));
    rename.onclick = (event) => {
      event.stopPropagation();
      renamingChatId = chat.id;
      pendingDeleteChatId = null;
      renderConversationList();
    };
    const del = el("button", "icon-btn");
    del.setAttribute("aria-label", "Delete conversation");
    del.appendChild(icon("trash", 14));
    del.onclick = (event) => {
      event.stopPropagation();
      pendingDeleteChatId = chat.id;
      renderConversationList();
      setTimeout(() => {
        if (pendingDeleteChatId === chat.id) {
          pendingDeleteChatId = null;
          renderConversationList();
        }
      }, 4000);
    };
    actions.append(rename, del);
  }
  item.appendChild(actions);
  item.onclick = (event) => {
    if (event.target === item) openChat(chat.id);
  };
  return { item, body, titleNode, sub, timeNode, folderNode, renaming: false, deleting };
}
function applyConversationFilter() {
  const host = $("conversationList");
  if (!chats.length || convRowMap.size !== chats.length || renamingChatId !== null) {
    renderConversationList();
    return;
  }
  const query = typeof getChatFilterText === "function" ? getChatFilterText() : "";
  const q = String(query || "").trim().toLowerCase();
  let visibleCount = 0;
  for (let i = 0; i < chats.length; i += 1) {
    const chat = chats[i];
    const entry = convRowMap.get(chat.id);
    if (!entry) { renderConversationList(); return; }
    const match = !q || chatTitle(chat).toLowerCase().includes(q) || String(chat.directory || "").toLowerCase().includes(q);
    if (entry.item.hidden !== !match) entry.item.hidden = !match;
    if (match) visibleCount += 1;
  }
  if (typeof syncConversationSidebarMeta === "function") syncConversationSidebarMeta(visibleCount, chats.length, query);
  if (visibleCount) host.setAttribute("role", "list");
  else host.removeAttribute("role");
  if (visibleCount === 0) {
    if (!convEmptyNode) convEmptyNode = el("div", "conv-empty", "No matching conversations.");
    else if (convEmptyNode.textContent !== "No matching conversations.") convEmptyNode.textContent = "No matching conversations.";
    if (convEmptyNode.parentNode !== host) host.appendChild(convEmptyNode);
  } else if (convEmptyNode?.parentNode === host) {
    convEmptyNode.remove();
  }
}
function renderConversationList() {
  const host = $("conversationList");
  // A rebuild must not drop the keyboard's place: focus returns to the same row, or to its last action button.
  const at = document.activeElement, held = host.contains(at) ? { id: at.closest(".conv-item")?.dataset.chat, action: Boolean(at.closest(".c-actions")) } : null;
  const query = typeof getChatFilterText === "function" ? getChatFilterText() : "";
  const q = String(query || "").trim().toLowerCase();
  if (chats.length === 0) {
    convRowMap.clear();
    if (!convEmptyNode) convEmptyNode = el("div", "conv-empty", "No conversations yet.\nStart one below.");
    else convEmptyNode.textContent = "No conversations yet.\nStart one below.";
    host.replaceChildren(convEmptyNode);
    host.removeAttribute("role");
    if (typeof syncConversationSidebarMeta === "function") syncConversationSidebarMeta(0, 0, query);
    if (typeof syncChatStageTitle === "function") syncChatStageTitle();
    return;
  }
  if (convEmptyNode?.parentNode === host) convEmptyNode.remove();
  const liveIds = new Set();
  for (let i = 0; i < chats.length; i += 1) liveIds.add(chats[i].id);
  // Prune removed rows before positioning surviving rows so moving rows up never disturbs focus.
  for (const [id, entry] of convRowMap) {
    if (!liveIds.has(id)) {
      entry.item.remove();
      convRowMap.delete(id);
    }
  }
  let visibleCount = 0;
  let focusInput = null;
  let replacedHeldRow = false;
  for (let i = 0; i < chats.length; i += 1) {
    const chat = chats[i];
    const title = chatTitle(chat);
    const match = !q || title.toLowerCase().includes(q) || String(chat.directory || "").toLowerCase().includes(q);
    if (match) visibleCount += 1;
    const selected = chat.id === currentChat?.id;
    const renaming = renamingChatId === chat.id;
    const deleting = !renaming && pendingDeleteChatId === chat.id;
    const timeText = relativeTime(chat.updated);
    const folderText = chat.directory ? (typeof chatDirBase === "function" ? chatDirBase(chat.directory) : chat.directory) : "";
    let entry = convRowMap.get(chat.id);
    if (!entry || entry.renaming !== renaming || entry.deleting !== deleting) {
      const oldItem = entry?.item ?? null;
      entry = buildConversationRow(chat, { selected, renaming, deleting, title, timeText, folderText });
      convRowMap.set(chat.id, entry);
      if (oldItem && oldItem.parentNode === host) {
        host.insertBefore(entry.item, oldItem);
        oldItem.remove();
      }
      if (held?.id === chat.id) replacedHeldRow = true;
      if (renaming && entry.input) focusInput = entry.input;
    } else if (!renaming) {
      entry.item.classList.toggle("selected", selected);
      if (selected) entry.body.setAttribute("aria-current", "true");
      else entry.body.removeAttribute("aria-current");
      if (entry.titleNode.textContent !== title) entry.titleNode.textContent = title;
      if (entry.timeNode.textContent !== timeText) entry.timeNode.textContent = timeText;
      if (folderText) {
        if (!entry.folderNode) {
          entry.folderNode = el("span", "c-folder", folderText);
          entry.sub.appendChild(entry.folderNode);
        } else if (entry.folderNode.textContent !== folderText) {
          entry.folderNode.textContent = folderText;
        }
      } else if (entry.folderNode) {
        entry.folderNode.remove();
        entry.folderNode = null;
      }
    }
    if (entry.item.hidden !== !match) entry.item.hidden = !match;
    if (host.children[i] !== entry.item) host.insertBefore(entry.item, host.children[i] ?? null);
  }
  if (typeof syncConversationSidebarMeta === "function") syncConversationSidebarMeta(visibleCount, chats.length, query);
  if (visibleCount) host.setAttribute("role", "list");
  else host.removeAttribute("role");
  if (visibleCount === 0) {
    if (!convEmptyNode) convEmptyNode = el("div", "conv-empty", "No matching conversations.");
    else if (convEmptyNode.textContent !== "No matching conversations.") convEmptyNode.textContent = "No matching conversations.";
    if (convEmptyNode.parentNode !== host) host.appendChild(convEmptyNode);
  }
  if (focusInput) {
    queueMicrotask(() => {
      focusInput.focus();
      focusInput.select();
    });
  } else if (held?.id && (replacedHeldRow || !host.contains(document.activeElement))) {
    const row = convRowMap.get(held.id)?.item;
    if (row && !row.hidden) {
      // The row first: its actions show only while focus is within it.
      row.querySelector(".c-open")?.focus();
      if (held.action) row.querySelector(".c-actions button:last-child")?.focus();
    }
  }
  if (typeof syncChatStageTitle === "function") syncChatStageTitle();
}
function openChat(id) {
  if (chatAbort) return;
  const next = (typeof lookupChat === "function" ? lookupChat(id) : chats.find((chat) => chat.id === id)) ?? null;
  if (typeof editing !== "undefined" && editing && editing.chatId !== next?.id && typeof endEdit === "function") {
    endEdit(false);
    $("promptInput").value = "";
    pendingImages = [];
    renderComposerAttachments();
    autosizePrompt();
  }
  if (typeof toolSession !== "undefined" && toolSession) toolSession.fileContentSeen = false;
  currentChat = next;
  lastTurnError = null;
  renderTranscript(true);
  renderConversationList();
  closeChatDrawersOnMobile();
  $("promptInput").focus();
}
function deleteChat(id) {
  pendingDeleteChatId = null;
  deletedChatIds.add(id);
  if (currentChat?.id === id) newChat();
  chats = chats.filter((chat) => chat.id !== id);
  if (typeof syncChatsIndex === "function") syncChatsIndex();
  saveChats();
  renderConversationList();
}
function newChat() {
  if (chatAbort) chatAbort.abort();
  if (typeof editing !== "undefined" && editing && typeof endEdit === "function") {
    endEdit(false);
    $("promptInput").value = "";
    pendingImages = [];
    renderComposerAttachments();
    autosizePrompt();
  }
  if (typeof toolSession !== "undefined" && toolSession) toolSession.fileContentSeen = false;
  currentChat = null;
  draftDirectory = "";
  draftEdit = editDefault;
  lastTurnError = null;
  renderTranscript(true);
  renderConversationList();
  closeChatDrawersOnMobile();
  $("promptInput").focus();
  refreshModels();
}
$("newChatButton").onclick = newChat;

/* ------------------------------------------------------------
   Transcript
   ------------------------------------------------------------ */
function messageTools(message, extras = []) {
  const tools = el("div", "msg-tools");
  for (const extra of extras) tools.appendChild(extra);
  const copy = el("button", "icon-btn");
  copy.setAttribute("aria-label", "Copy message");
  copy.title = "Copy";
  copy.appendChild(icon("copy", 14));
  copy.onclick = () => copyText(message.content ?? "");
  tools.appendChild(copy);
  return tools;
}
// Editing a user message refills the composer; Send then cuts the chat from that message and answers the new text.
let editing = null;
let editBannerCtrl = null;
function getEditBanner() {
  if (editBannerCtrl) return editBannerCtrl;
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  const bannerEl = $("editBanner");
  if (!ui?.Banner || !bannerEl) return null;
  $("editText")?.classList?.add("ui-banner-msg");
  editBannerCtrl = ui.Banner.bind(bannerEl);
  return editBannerCtrl;
}
function editButton() {
  const edit = el("button", "icon-btn");
  edit.type = "button";
  edit.setAttribute("aria-label", "Edit message");
  edit.title = "Edit";
  edit.appendChild(icon("pencil", 14));
  edit.onclick = () => beginEdit(Number(edit.closest(".msg").dataset.mi), edit);
  return edit;
}
function markEditing() {
  for (const node of $("chatMessages").querySelectorAll(".msg.editing")) node.classList.remove("editing");
  if (editing && editing.chatId === currentChat?.id) $("chatMessages").querySelector(`.msg[data-mi="${editing.index}"]`)?.classList.add("editing");
}
function beginEdit(index, button) {
  const message = currentChat?.messages[index];
  if (chatAbort || !message) return;
  editing = { draft: editing?.draft ?? $("promptInput").value, images: editing?.images ?? pendingImages.slice(), chat: currentChat, chatId: currentChat.id, index, button };
  $("promptInput").value = message.content ?? "";
  pendingImages = (message.images ?? []).slice();
  renderComposerAttachments();
  autosizePrompt();
  const editMsg = "Editing your message. Send replaces it and every message after it.";
  const banner = getEditBanner();
  if (banner) {
    banner.show(editMsg, { tone: "info" });
  } else {
    $("editText").textContent = editMsg;
    $("editBanner").hidden = false;
    if ($("editBanner").dataset) $("editBanner").dataset.visible = "true";
  }
  markEditing();
  $("promptInput").focus();
}
// `restore` puts the composer back as it was before Edit; a Send has already emptied it.
function endEdit(restore) {
  if (!editing) return;
  const { draft, images, button, chatId, index } = editing;
  editing = null;
  const banner = getEditBanner();
  if (banner) {
    banner.clear();
  } else {
    $("editBanner").hidden = true;
    if ($("editBanner").dataset) $("editBanner").dataset.visible = "false";
    $("editText").textContent = "";
  }
  markEditing();
  if (!restore) return;
  $("promptInput").value = draft;
  pendingImages = images;
  renderComposerAttachments();
  autosizePrompt();
  const target = button?.isConnected
    ? button
    : (chatId === currentChat?.id ? $("chatMessages").querySelector(`.msg[data-mi="${index}"] button[aria-label="Edit message"]`) : null);
  (target ?? $("promptInput")).focus();
}
$("editCancel").onclick = () => endEdit(true);
function cloneChatMessage(message) {
  const copy = { ...message };
  if (Array.isArray(message.images)) copy.images = message.images.slice();
  if (Array.isArray(message.tool_calls)) {
    copy.tool_calls = message.tool_calls.map((call) => ({
      ...call,
      ...(call.function ? { function: { ...call.function } } : {}),
    }));
  }
  return copy;
}
function forkChatAt(index) {
  if (chatAbort || !currentChat) return null;
  const messages = currentChat.messages;
  if (!Number.isInteger(index) || index < 0 || index >= messages.length) return null;
  let end = index + 1;
  if (messages[index]?.tool_calls?.length) {
    while (end < messages.length && (messages[end]?.role === "tool" || messages[end]?.toolImages)) end += 1;
  }
  const baseTitle = chatTitle(currentChat);
  const forked = {
    id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`,
    title: !baseTitle ? "" : /\(fork\)$/.test(baseTitle) ? baseTitle : `${baseTitle} (fork)`,
    updated: Date.now(),
    messages: messages.slice(0, end).map(cloneChatMessage),
    directory: currentChat.directory || "",
    edit: !!currentChat.edit,
  };
  chats = [forked, ...chats];
  if (typeof syncChatsIndex === "function") syncChatsIndex();
  saveChats();
  openChat(forked.id);
  return forked;
}
function forkButton() {
  const fork = el("button", "icon-btn");
  fork.type = "button";
  fork.setAttribute("aria-label", "Fork conversation here");
  fork.title = "Fork";
  fork.appendChild(icon("fork", 14));
  fork.onclick = () => forkChatAt(Number(fork.closest(".msg").dataset.mi));
  return fork;
}
function regenerateButton() {
  const regen = el("button", "icon-btn");
  regen.setAttribute("aria-label", "Regenerate the reply");
  regen.title = "Regenerate";
  regen.appendChild(icon("refresh", 14));
  regen.onclick = regenerateLast;
  return regen;
}
function toolCallLabel(call) {
  const name = call?.function?.name || "Tool result";
  try {
    const args = JSON.parse(call.function.arguments);
    const key = { web_search: "query", fetch_url: "url", read_file: "path", write_file: "path", edit_file: "path", list_dir: "path", search_files: "pattern", view_image: "path_or_url" }[name];
    const detail = typeof args?.[key] === "string" ? args[key].replace(/\s+/g, " ").trim() : "";
    return detail ? `${name} · ${detail}` : name;
  } catch {
    return name;
  }
}
function appendMessageNode(message, { last = false, toolCall = null } = {}) {
  if (message.toolImages) return;
  if (message.role === "tool") {
    const named = toolCall || { function: { name: message.name } };
    const toolName = named.function?.name || "";
    const writing = toolName === "write_file" || toolName === "edit_file";
    const details = el("details", `thinking tool-result${writing ? " tool-write" : ""}`);
    details.dataset.toolName = toolName;
    details.dataset.toolKind = writing ? "write" : "read";
    const bodyText = String(message.content ?? "").trim();
    details.dataset.toolStatus = /^(?:tool call denied|refused:|denied:|blocked:)/i.test(bodyText)
      ? "denied"
      : /^(?:tool error:|tool call cancelled|tool failed:|error:|failed:|no such file)/i.test(bodyText)
        ? "error"
        : "ok";
    const label = toolCallLabel(named);
    const summary = el("summary");
    summary.title = label;
    summary.append(icon(writing ? "pencil" : "tools", 13), el("span", "tool-call-label", label));
    details.append(summary, el("div", "t-body", message.content));
    for (const url of message.images ?? []) {
      const img = el("img", "chat-image");
      img.alt = "Image returned by the tool";
      img.src = url;
      details.appendChild(img);
    }
    $("chatMessages").appendChild(details);
    return details;
  }
  $("chatEmpty").hidden = true;
  const node = el("div", `msg ${message.role}${last ? " last" : ""}`);
  if (message.role === "user") {
    if (message.images?.length) {
      const media = el("div", "msg-media");
      for (const url of message.images) {
        const img = document.createElement("img");
        img.className = "msg-thumb";
        img.src = url;
        img.alt = "attached image";
        media.appendChild(img);
      }
      node.appendChild(media);
    }
    if (message.droppedImages) {
      const count = message.droppedImages;
      node.appendChild(el("div", "msg-note", `${count} image${count === 1 ? " was" : "s were"} not kept after reload`));
    }
    if (message.content) node.appendChild(el("div", "bubble", message.content));
    node.appendChild(messageTools(message, [editButton()]));
  } else {
    if (message.reasoning) {
      const thinking = el("details", "thinking");
      const summary = el("summary");
      summary.append(icon("spark", 13), document.createTextNode("Thought process"));
      thinking.append(summary, el("div", "t-body", message.reasoning));
      node.appendChild(thinking);
    }
    if (message.tool_calls?.length) {
      const label = message.tool_calls.map(toolCallLabel).join("; ");
      const note = el("div", "msg-note tool-call-label", `Tools: ${label}`);
      note.title = label;
      node.appendChild(note);
    }
    const content = el("div", "content");
    try {
      content.appendChild(renderMarkdown(message.content || ""));
    } catch {
      content.appendChild(el("p", null, String(message.content ?? "")));
    }
    node.appendChild(content);
    const extras = [];
    if (message.meta) extras.push(el("span", "msg-meta", message.meta));
    if (!chatAbort) extras.push(forkButton());
    if (last && !chatAbort) extras.push(regenerateButton());
    node.appendChild(messageTools(message, extras));
  }
  $("chatMessages").appendChild(node);
  return node;
}
const CHAT_FOLLOW_PX = 24;
function isChatAtBottom(scroller = $("chatScroll")) {
  return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < CHAT_FOLLOW_PX;
}
function captureChatScroll() {
  const scroller = $("chatScroll");
  return { atBottom: isChatAtBottom(scroller), scrollTop: scroller.scrollTop };
}
// A rebuild follows the bottom only when the view was there (or the caller starts a turn or opens a chat); a reader
// scrolled up keeps the same offset. `scroll` can carry a snapshot taken before a streaming node was removed.
function renderTranscript(toBottom = false, scroll = null) {
  renderDirectoryButton();
  const scroller = $("chatScroll");
  const keepTop = scroll ? scroll.scrollTop : scroller.scrollTop;
  toBottom ||= scroll ? scroll.atBottom : isChatAtBottom(scroller);
  const messages = currentChat?.messages ?? [];
  $("chatMessages").textContent = "";
  $("chatEmpty").hidden = messages.length > 0 || Boolean(lastTurnError);
  const lastAssistantIndex = messages.map((message) => message?.role).lastIndexOf("assistant");
  const callsById = new Map();
  messages.forEach((message, index) => {
    try {
      for (const call of Array.isArray(message?.tool_calls) ? message.tool_calls : []) callsById.set(call.id, call);
      const node = appendMessageNode(message, { last: index === lastAssistantIndex, toolCall: callsById.get(message?.tool_call_id) });
      if (node) node.dataset.mi = String(index);
    } catch {
      $("chatEmpty").hidden = true;
      const role = message?.role === "user" ? "user" : "assistant";
      const fallback = el("div", `msg ${role}${index === lastAssistantIndex ? " last" : ""}`);
      fallback.dataset.mi = String(index);
      const body = el("div", role === "user" ? "bubble" : "content", String(message?.content ?? ""));
      fallback.appendChild(body);
      $("chatMessages").appendChild(fallback);
    }
  });
  if (editing && (editing.chatId !== currentChat?.id || currentChat?.messages[editing.index]?.role !== "user")) endEdit(true);
  markEditing();
  if (lastTurnError) {
    const notice = el("div", "chat-error");
    notice.append(icon("x", 15), el("span", null, lastTurnError));
    const retry = el("button", "btn sm", "Retry");
    retry.onclick = regenerateLast;
    notice.appendChild(retry);
    $("chatMessages").appendChild(notice);
  }
  if (toBottom) scrollChat(true);
  else scroller.scrollTop = keepTop;
  if (typeof syncChatStageTitle === "function") syncChatStageTitle();
  if (typeof syncChatEmptyState === "function") syncChatEmptyState();
}
function scrollChat(force = false) {
  const scroller = $("chatScroll");
  if (force || isChatAtBottom(scroller)) scroller.scrollTop = scroller.scrollHeight;
}

/* ------------------------------------------------------------
   Last-request readout: live counts while streaming, then the server's own usage + timings
   ------------------------------------------------------------ */
const perfMon = {
  startedAt: 0,
  firstAt: 0,
  deltas: 0,
  timer: 0,
  set(id, text, unit) {
    const host = $(id);
    host.textContent = text;
    if (unit) host.appendChild(el("em", null, unit));
  },
  begin(tools = null) {
    this.startedAt = performance.now();
    this.firstAt = 0;
    this.deltas = 0;
    this.set("perfStatus", "streaming");
    $("perfStatus").style.color = "var(--accent)";
    for (const id of ["perfFirstToken", "perfPrompt", "perfPrefill", "perfGeneration"]) this.set(id, "…");
    this.set("perfTokens", "0");
    if ($("perfTools")) {
      const toolNames = Array.isArray(tools)
        ? tools
            .map((t) => {
              const name = t?.function?.name ?? t?.name;
              return typeof name === "string" ? name.trim() : "";
            })
            .filter(Boolean)
        : [];
      this.set("perfTools", toolNames.length ? toolNames.join(", ") : "none");
    }
    clearInterval(this.timer);
    this.timer = setInterval(() => this.renderLive(), 250);
    if (typeof syncTelemetryDomain === "function") syncTelemetryDomain({ status: "streaming" });
  },
  delta() {
    if (!this.firstAt) {
      this.firstAt = performance.now();
      this.set("perfFirstToken", `${Math.round(this.firstAt - this.startedAt)}`, "ms");
    }
    this.deltas += 1;
  },
  renderLive() {
    if (!this.startedAt) return;
    this.set("perfDuration", ((performance.now() - this.startedAt) / 1000).toFixed(1), "s");
    if (this.firstAt && this.deltas > 1) {
      const perSecond = this.deltas / ((performance.now() - this.firstAt) / 1000);
      if (Number.isFinite(perSecond) && perSecond > 0) this.set("perfGeneration", perSecond.toFixed(1), "tokens/s");
      this.set("perfTokens", fmtInt(this.deltas), "so far");
      if (typeof syncTelemetryDomain === "function") syncTelemetryDomain({ status: "streaming", decodeRate: perSecond, tokens: this.deltas });
    }
  },
  finish(usage, timings, broken = false) {
    clearInterval(this.timer);
    this.timer = 0;
    if (!this.startedAt) return;
    const now = performance.now();
    this.set("perfStatus", broken ? "interrupted" : "idle");
    $("perfStatus").style.color = broken ? "var(--err)" : "";
    this.set("perfDuration", ((now - this.startedAt) / 1000).toFixed(1), "s");
    if (!this.firstAt) this.set("perfFirstToken", "—");
    const promptTokens = Number(usage?.prompt_tokens ?? 0);
    const cached = Number(usage?.prompt_tokens_details?.cached_tokens ?? 0);
    if (promptTokens > 0) this.set("perfPrompt", fmtInt(promptTokens), cached > 0 ? `tokens, ${fmtInt(cached)} reused` : "tokens");
    else this.set("perfPrompt", "—");
    const prefillRate = Number(timings?.prompt_per_second ?? 0);
    if (prefillRate > 0) this.set("perfPrefill", prefillRate.toFixed(1), "tokens/s");
    else this.set("perfPrefill", "—");
    const outputTokens = Number(usage?.completion_tokens ?? 0) || this.deltas;
    const clientSeconds = this.firstAt ? (now - this.firstAt) / 1000 : 0;
    const decodeRate = Number(timings?.predicted_per_second ?? 0) || (outputTokens > 1 && clientSeconds > 0.05 ? outputTokens / clientSeconds : 0);
    if (decodeRate > 0) this.set("perfGeneration", decodeRate.toFixed(1), "tokens/s");
    else this.set("perfGeneration", "—");
    this.set("perfTokens", fmtInt(outputTokens), usage?.completion_tokens ? "tokens" : broken ? "received" : "so far");
    this.startedAt = 0;
    if (typeof syncTelemetryDomain === "function") {
      syncTelemetryDomain({ status: broken ? "interrupted" : "idle", decodeRate, prefillRate, tokens: outputTokens });
    }
  },
};

/* ------------------------------------------------------------
   Attachments
   ------------------------------------------------------------ */
function renderComposerAttachments() {
  const host = $("composerAttachRow");
  host.textContent = "";
  host.hidden = pendingImages.length === 0;
  pendingImages.forEach((url, index) => {
    const chip = el("div", "attach-chip");
    const img = document.createElement("img");
    img.src = url;
    img.alt = "image to send";
    chip.appendChild(img);
    const remove = el("button", "attach-remove");
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove image");
    remove.appendChild(icon("x", 10));
    remove.onclick = () => {
      pendingImages.splice(index, 1);
      renderComposerAttachments();
    };
    chip.appendChild(remove);
    host.appendChild(chip);
  });
}
function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("Could not read that file"));
    reader.readAsDataURL(file);
  });
}
async function addComposerFiles(fileList) {
  if (!modelSeesImages(selectedModel())) {
    toast("This model does not read images. Pick one that does in Chat settings.", "err");
    return;
  }
  for (const file of [...fileList]) {
    if (!IMAGE_TYPES.includes(file.type)) {
      toast("Attach PNG, JPEG, WebP, GIF or BMP images", "err");
      continue;
    }
    if (pendingImages.length >= MAX_CHAT_IMAGES) {
      toast(`At most ${MAX_CHAT_IMAGES} images per message`, "err");
      break;
    }
    if (file.size > MAX_CHAT_IMAGE_BYTES) {
      toast("That image is larger than 8 MB", "err");
      continue;
    }
    try {
      pendingImages.push(await readFileAsDataUrl(file));
    } catch (error) {
      toast(String(error.message ?? error), "err");
    }
  }
  renderComposerAttachments();
}

/* ------------------------------------------------------------
   Chat Redesign Chrome (SushiUI stage header, sidebar search, empty state, domain inspector)
   ------------------------------------------------------------ */
let chatFilterText = "";
let chatConvCountPill = null;
let chatCachePctPill = null;
let chatTelemetryStatusPill = null;
const samplingNumberFields = ["optMaxTokens", "optTemperature", "optTopP", "optTopK", "optMinP"];

function chatDirBase(path) {
  return path ? String(path).split("/").filter(Boolean).pop() || "/" : "";
}
function getChatFilterText() {
  return chatFilterText;
}
function filterChats(list, query) {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return list;
  return list.filter((chat) => {
    const title = chatTitle(chat).toLowerCase();
    const dir = String(chat.directory || "").toLowerCase();
    return title.includes(q) || dir.includes(q);
  });
}
function syncConversationSidebarMeta(visibleCount, totalCount, query) {
  const filterInput = $("chatConvFilter");
  if (filterInput) {
    filterInput.dataset.visibleCount = String(visibleCount);
    filterInput.dataset.totalCount = String(totalCount);
  }
  const clearBtn = $("chatConvFilterClear");
  if (clearBtn) clearBtn.hidden = !query;
  const host = $("chatConvCountHost");
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  if (host && ui?.StatusPill) {
    if (!chatConvCountPill) {
      chatConvCountPill = ui.StatusPill.create({ label: `${totalCount} / ${MAX_SAVED_CHATS}`, tone: "neutral" });
      host.replaceChildren(chatConvCountPill.el);
    }
    chatConvCountPill.update({
      label: query ? `${visibleCount} of ${totalCount}` : `${totalCount} / ${MAX_SAVED_CHATS}`,
      tone: query ? "info" : "neutral",
    });
  }
}
function chatCustomizedSummary() {
  const pairs = [];
  const valOf = (id) => ($(id)?.value ?? "").trim();
  if (valOf("optSystem")) pairs.push("system");
  if (valOf("optMaxTokens")) pairs.push(`max ${valOf("optMaxTokens")}`);
  if (valOf("optTemperature")) pairs.push(`temp ${valOf("optTemperature")}`);
  if (valOf("optTopP")) pairs.push(`top_p ${valOf("optTopP")}`);
  if (valOf("optTopK")) pairs.push(`top_k ${valOf("optTopK")}`);
  if (valOf("optMinP")) pairs.push(`min_p ${valOf("optMinP")}`);
  const budget = $("optThinkBudget");
  if (budget && !budget.disabled) {
    const raw = budget.value.trim();
    const auto = (budget.dataset?.auto ?? "").trim();
    if (raw !== "" && raw !== auto) pairs.push(`budget ${raw}`);
  }
  return { count: pairs.length, pairs };
}
function chatCustomizedCount() {
  return chatCustomizedSummary().count;
}
function openChatDetails(det) {
  if (!det) return;
  det.open = true;
  if (det.dataset) det.dataset.state = "open";
}
function chatModelStateKey(model) {
  if (!model) return "none";
  if (model.state === "ready" || (!model.state && model.loaded)) return "ready";
  if (model.state === "loading" || model.state === "evicting" || modelStore.pending.has(model.id)) return "loading";
  if (model.state === "error") return "error";
  return "idle";
}
function syncChatStageTitle() {
  const node = $("chatActiveTitle");
  if (node) node.textContent = currentChat ? chatTitle(currentChat) : "New chat";
}
function syncChatStageHeader() {
  const head = $("chatStageHead");
  const pillsHost = $("chatStagePills");
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  if (!head || !pillsHost || !ui?.StatusPill) return;
  const model = selectedModel();
  const stateKey = chatModelStateKey(model);
  head.dataset.modelState = stateKey;
  const sig = `${model?.id ?? ""}|${stateKey}|${model?.state ?? ""}|${model && modelStore.pending.has(model.id) ? 1 : 0}|${modelSeesImages(model) ? 1 : 0}`;
  if (pillsHost.dataset.sig === sig) return;
  pillsHost.dataset.sig = sig;
  const pills = [];
  if (model) {
    const ready = stateKey === "ready";
    const loading = stateKey === "loading";
    const failed = stateKey === "error";
    const label = ready
      ? model.id
      : loading
        ? `${model.id} · ${model.state === "evicting" ? "Unloading…" : "Loading…"}`
        : failed
          ? `${model.id} · Load failed`
          : `${model.id} · Not loaded`;
    const tone = ready ? "ok" : loading ? "info" : failed ? "err" : "warn";
    const dot = ready ? "ok" : loading ? "busy" : failed ? "err" : "off";
    pills.push(ui.StatusPill.create({
      tag: "button",
      label,
      tone,
      dot,
      title: "Open Model / Thinking settings",
      onClick: () => {
        setChatAside("right", true);
        openChatDetails($("chatDomainModel"));
        $("modelSelect")?.focus();
      },
    }).el);
    if (!ready && !loading && ui.ActionButton) {
      const loadBtn = ui.ActionButton.create({
        label: failed ? "Retry load" : "Load now",
        size: "xs",
        variant: "primary",
        onClick: () => modelStore.act(model.id, "load"),
      });
      pills.push(loadBtn.el);
    } else if (ready && modelSeesImages(model)) {
      const vp = ui.StatusPill.create({ label: "Vision", tone: "info", className: "stage-hide-sm" }).el;
      pills.push(vp);
    }
  }
  pillsHost.replaceChildren(...pills);
}
const CHAT_EMPTY_STARTERS = [
  { title: "Explain a codebase module", sub: "Walk through architecture and key invariants", prompt: "Walk me through how this module works and point out its main invariants." },
  { title: "Review a diff for bugs", sub: "Check edge cases, leaks, and error paths", prompt: "Review these changes for bugs, edge cases, resource leaks, and missing error checks." },
  { title: "Write focused unit tests", sub: "Cover happy paths and failure modes", prompt: "Write focused unit tests covering both the happy path and failure modes." },
  { title: "Summarize technical notes", sub: "Turn rough notes into a clear action list", prompt: "Summarize these notes into decisions, open questions, and concrete next steps." },
];
function syncChatEmptyState() {
  const readyHost = $("chatEmptyReady");
  const capsHost = $("chatEmptyCaps");
  const startersHost = $("chatEmptyStarters");
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  if (!readyHost || !capsHost || !ui?.StatusPill) return;
  const model = selectedModel();
  const stateKey = chatModelStateKey(model);
  const ctx = Number(model?.context_length ?? 0);
  const vision = modelSeesImages(model);
  const busy = Boolean(model && modelStore.pending.has(model.id));
  const toolsOn = $("toolsButton")?.getAttribute("aria-pressed") === "true";
  const dir = typeof chatDirectory === "function" ? chatDirectory() : (currentChat?.directory || draftDirectory || "");
  const readySig = `${model?.id ?? ""}|${stateKey}|${model?.state ?? ""}|${busy ? 1 : 0}|${ctx}|${modelCatalog.length > 0 ? 1 : 0}`;
  const capsSig = `${model?.id ?? ""}|${ctx}|${vision ? 1 : 0}|${toolsOn ? 1 : 0}|${dir}`;

  if (readyHost.dataset.sig !== readySig) {
    readyHost.dataset.sig = readySig;
    let bannerTone = "info";
    let bannerText = "";
    let bannerAction = null;
    if (!model) {
      bannerTone = "info";
      if (modelCatalog.length > 0) {
        bannerText = "Choose a model in Chat settings to start.";
        if (ui.ActionButton) {
          bannerAction = ui.ActionButton.create({
            label: "Choose model",
            size: "xs",
            variant: "primary",
            onClick: () => {
              setChatAside("right", true);
              openChatDetails($("chatDomainModel"));
              $("modelSelect")?.focus();
            },
          }).el;
        }
      } else {
        bannerText = "No chat model yet. Download or load one on Models.";
        if (ui.ActionButton) {
          bannerAction = ui.ActionButton.create({
            label: "Models",
            size: "xs",
            variant: "primary",
            onClick: () => $("navModels")?.click(),
          }).el;
        }
      }
    } else if (stateKey === "ready") {
      bannerTone = "ok";
      bannerText = `${model.id} is loaded and ready${ctx > 0 ? ` (${fmtTokens(ctx)}-token context)` : ""}.`;
      if (ui.ActionButton) {
        bannerAction = ui.ActionButton.create({
          label: "Models",
          size: "xs",
          variant: "ghost",
          onClick: () => $("navModels")?.click(),
        }).el;
      }
    } else if (stateKey === "loading") {
      bannerTone = "info";
      bannerText = `${model.id} is ${model.state === "evicting" ? "unloading…" : "loading…"}`;
    } else if (stateKey === "error") {
      bannerTone = "err";
      bannerText = `${model.id} failed to load.`;
      if (ui.ActionButton) {
        const retryBtn = ui.ActionButton.create({
          label: "Retry load",
          size: "xs",
          variant: "primary",
          disabled: busy,
          onClick: () => modelStore.act(model.id, "load"),
        });
        if (typeof retryBtn.setBusy === "function") {
          retryBtn.setBusy(busy, "Loading…");
        } else {
          if (busy) {
            retryBtn.setLabel("Loading…");
            retryBtn.el.setAttribute("aria-busy", "true");
          }
          retryBtn.el.dataset.busy = busy ? "true" : "false";
        }
        bannerAction = retryBtn.el;
      }
    } else {
      bannerTone = "warn";
      bannerText = `${model.id} is not loaded yet — load it now or send a message to load it.`;
      if (ui.ActionButton) {
        const loadBtn = ui.ActionButton.create({
          label: "Load now",
          size: "xs",
          variant: "primary",
          disabled: busy,
          onClick: () => modelStore.act(model.id, "load"),
        });
        if (typeof loadBtn.setBusy === "function") {
          loadBtn.setBusy(busy, "Loading…");
        } else {
          if (busy) {
            loadBtn.setLabel("Loading…");
            loadBtn.el.setAttribute("aria-busy", "true");
          }
          loadBtn.el.dataset.busy = busy ? "true" : "false";
        }
        bannerAction = loadBtn.el;
      }
    }

    const banner = ui.el("div", {
      class: "ui-banner",
      role: bannerTone === "err" ? "alert" : "status",
      dataset: { ui: "banner", banner: "chat-model-ready", tone: bannerTone, visible: "true" },
    }, ui.el("span", { text: bannerText }), bannerAction);
    readyHost.replaceChildren(banner);
  }

  if (capsHost.dataset.sig !== capsSig) {
    capsHost.dataset.sig = capsSig;
    const caps = [];
    if (ctx > 0) caps.push(ui.StatusPill.create({ label: `${fmtTokens(ctx)}-token context`, tone: "info" }).el);
    if (model) caps.push(ui.StatusPill.create({ label: vision ? "Sees images" : "Text & code", tone: vision ? "accent" : "neutral" }).el);
    caps.push(ui.StatusPill.create({
      label: toolsOn ? `Tools: ${chatDirBase(dir) || "workspace"}` : "Tools off",
      tone: toolsOn ? "ok" : "neutral",
    }).el);
    capsHost.replaceChildren(...caps);
  }

  if (startersHost && startersHost.childNodes.length === 0) {
    startersHost.replaceChildren(...CHAT_EMPTY_STARTERS.map((s) => ui.el("button", {
      type: "button",
      class: "starter-btn",
      onclick: () => {
        const input = $("promptInput");
        if (!input) return;
        input.value = s.prompt;
        if (typeof autosizePrompt === "function") autosizePrompt();
        input.focus();
      },
    }, ui.el("strong", { text: s.title }), ui.el("span", { text: s.sub }))));
  }
}
function syncModelDomain() {
  const pane = $("chatDomainModel");
  const sum = $("chatModelDomainSum");
  const badges = $("chatModelDomainBadges");
  if (!sum || !badges) return;
  const model = selectedModel();
  const effort = $("effortSelect")?.value || "";
  const thinkBad = $("optThinkBudget")?.getAttribute("aria-invalid") === "true" ? 1 : 0;
  if (pane?.dataset) pane.dataset.invalidCount = String(thinkBad);
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  if (!model) {
    sum.textContent = "No model selected";
    const sig = `none|${thinkBad}`;
    if (badges.dataset.sig !== sig) {
      badges.dataset.sig = sig;
      const items = [];
      if (thinkBad > 0 && ui?.StatusPill) items.push(ui.StatusPill.create({ label: "1 invalid", tone: "err" }).el);
      const dot = el("span", "dot off");
      dot.setAttribute("aria-hidden", "true");
      items.push(dot);
      badges.replaceChildren(...items);
    }
    return;
  }
  sum.textContent = effort ? `${model.id} · ${effort}` : model.id;
  const stateKey = chatModelStateKey(model);
  const dotClass = stateKey === "ready" ? "ok" : stateKey === "loading" ? "busy" : stateKey === "error" ? "err" : "off";
  const sig = `${dotClass}|${thinkBad}`;
  if (badges.dataset.sig !== sig) {
    badges.dataset.sig = sig;
    const items = [];
    if (thinkBad > 0 && ui?.StatusPill) items.push(ui.StatusPill.create({ label: "1 invalid", tone: "err" }).el);
    const dot = el("span", `dot ${dotClass}`);
    dot.setAttribute("aria-hidden", "true");
    items.push(dot);
    badges.replaceChildren(...items);
  }
}
function syncModelChrome() {
  syncModelDomain();
  syncChatStageHeader();
  syncChatEmptyState();
  syncSamplingDomain(undefined, { syncModel: false });
}
function syncSamplingDomain(_invalidHint, { syncModel = true } = {}) {
  const pane = $("chatDomainSampling");
  const sum = $("chatSamplingDomainSum");
  const badgesHost = $("chatSamplingDomainBadges");
  const head = $("chatStageHead");
  const stageCustomHost = $("chatStageCustomHost");
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  if (!pane || !sum || !badgesHost) return;

  const { count: custCount, pairs } = chatCustomizedSummary();
  const samplingBadCount = samplingNumberFields.filter((id) => $(id)?.getAttribute("aria-invalid") === "true").length;
  const thinkBadCount = $("optThinkBudget")?.getAttribute("aria-invalid") === "true" ? 1 : 0;
  const totalBadCount = samplingBadCount + thinkBadCount;
  if (syncModel) syncModelDomain();

  pane.dataset.customizedCount = String(custCount);
  pane.dataset.invalidCount = String(samplingBadCount);
  sum.textContent = custCount
    ? pairs.slice(0, 3).join(" · ") + (custCount > 3 ? ` +${custCount - 3}` : "")
    : "Model defaults";

  const badgeSig = `${samplingBadCount}|${custCount}`;
  if (badgesHost.dataset.sig !== badgeSig) {
    badgesHost.dataset.sig = badgeSig;
    const badges = [];
    if (ui?.StatusPill) {
      if (samplingBadCount > 0) badges.push(ui.StatusPill.create({ label: `${samplingBadCount} invalid`, tone: "err" }).el);
      if (custCount > 0) badges.push(ui.StatusPill.create({ label: `${custCount} customized`, tone: "accent" }).el);
    }
    badgesHost.replaceChildren(...badges);
  }

  const resetBtn = $("chatOptionsReset");
  if (resetBtn) resetBtn.disabled = custCount === 0 && totalBadCount === 0;

  if (head) head.dataset.customizedCount = String(custCount);
  if (stageCustomHost && ui?.StatusPill && stageCustomHost.dataset.sig !== String(custCount)) {
    stageCustomHost.dataset.sig = String(custCount);
    if (custCount > 0) {
      stageCustomHost.replaceChildren(ui.StatusPill.create({
        tag: "button",
        label: `${custCount} custom`,
        tone: "accent",
        title: "Custom generation settings active · Click to open Chat settings",
        onClick: () => {
          setChatAside("right", true);
          openChatDetails(pane);
          $("optMaxTokens")?.focus();
        },
      }).el);
    } else {
      stageCustomHost.replaceChildren();
    }
  }
}
function syncPrefixCacheChrome(meter) {
  const sum = $("chatCacheDomainSum");
  const badges = $("chatCacheDomainBadges");
  const meterEl = $("prefixCacheMeter");
  const barEl = $("prefixCacheBar");
  const wrapEl = $("prefixCacheMeterWrap");
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  if (!meter) {
    if (sum) sum.textContent = "—";
    if (badges) {
      badges.replaceChildren();
      chatCachePctPill = null;
    }
    return;
  }
  const pct = Math.min(100, Math.max(0, Math.round(meter.percent)));
  const tone = pct >= 85 ? "warn" : "info";
  const entriesText = `${meter.entries} ${meter.entries === 1 ? "entry" : "entries"}`;
  if (sum) sum.textContent = `${meter.text} · ${entriesText}`;
  if (badges && ui?.StatusPill) {
    if (!chatCachePctPill) {
      chatCachePctPill = ui.StatusPill.create({ label: `${pct}%`, tone });
      badges.replaceChildren(chatCachePctPill.el);
    } else {
      chatCachePctPill.update({ label: `${pct}%`, tone });
    }
  }
  if (ui?.MeterBar && meterEl && barEl) {
    ui.MeterBar.sync(meterEl, barEl, { value: pct, max: 100, tone });
  }
  if (wrapEl?.dataset) {
    wrapEl.dataset.tone = tone;
    wrapEl.dataset.pct = String(pct);
    wrapEl.dataset.value = String(pct);
    wrapEl.dataset.max = "100";
  }
}
function syncTelemetryDomain({ status = "idle", decodeRate = 0, prefillRate = 0, tokens = 0 } = {}) {
  const sum = $("chatTelemetryDomainSum");
  const badges = $("chatTelemetryDomainBadges");
  const kpiGen = $("perfKpiGen");
  const kpiPre = $("perfKpiPre");
  const ui = typeof window !== "undefined" ? window.SushiUI : null;
  const tone = status === "streaming" ? "accent" : status === "interrupted" ? "err" : "neutral";
  const dot = status === "streaming" ? "ok" : status === "interrupted" ? "err" : null;
  if (badges && ui?.StatusPill) {
    if (!chatTelemetryStatusPill) {
      chatTelemetryStatusPill = ui.StatusPill.create({ label: status, tone, dot });
      badges.replaceChildren(chatTelemetryStatusPill.el);
    } else {
      chatTelemetryStatusPill.update({ label: status, tone, dot });
    }
  }
  const hasGen = Number.isFinite(decodeRate) && decodeRate > 0;
  const hasPre = Number.isFinite(prefillRate) && prefillRate > 0;
  const hasTok = Number.isFinite(tokens) && tokens > 0;
  if (sum) {
    if (status === "streaming") sum.textContent = hasGen ? `${decodeRate.toFixed(1)} tok/s · streaming` : "Streaming live…";
    else if (hasGen || hasTok) sum.textContent = `${hasGen ? `${decodeRate.toFixed(1)} tok/s` : "—"} · ${hasTok ? `${fmtInt(tokens)} tok` : "—"}`;
    else sum.textContent = status === "interrupted" ? "Interrupted" : "Idle";
  }
  if (kpiGen) kpiGen.textContent = hasGen ? `${decodeRate.toFixed(1)} tok/s` : "—";
  if (kpiPre) {
    if (status === "streaming" && !hasPre) kpiPre.textContent = "…";
    else kpiPre.textContent = hasPre ? `${prefillRate.toFixed(1)} tok/s` : "—";
  }
}
function syncComposerChipTones() {
  const editBtn = $("editButton");
  if (editBtn?.dataset) editBtn.dataset.tone = editBtn.getAttribute("aria-pressed") === "true" ? "warn" : "neutral";
  const allowBtn = $("alwaysAllowButton");
  if (allowBtn?.dataset) allowBtn.dataset.tone = allowBtn.getAttribute("aria-pressed") === "true" ? "ok" : "neutral";
}
function initChatRedesignChrome() {
  for (const det of document.querySelectorAll("#chatRightbar details.ui-domain-pane")) {
    det.dataset.state = det.open ? "open" : "closed";
    det.addEventListener("toggle", () => { det.dataset.state = det.open ? "open" : "closed"; });
  }
  const filterInput = $("chatConvFilter");
  if (filterInput) {
    filterInput.addEventListener("input", () => {
      chatFilterText = filterInput.value.trim();
      applyConversationFilter();
    });
    filterInput.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && filterInput.value) {
        event.preventDefault();
        event.stopPropagation();
        filterInput.value = "";
        chatFilterText = "";
        applyConversationFilter();
      }
    });
  }
  const clearBtn = $("chatConvFilterClear");
  if (clearBtn) {
    clearBtn.onclick = () => {
      if (filterInput) filterInput.value = "";
      chatFilterText = "";
      applyConversationFilter();
      filterInput?.focus();
    };
  }
  const advBtn = $("chatSwitchAdvBtn");
  if (advBtn) {
    advBtn.onclick = () => $("modeToggle")?.querySelector('[data-mode="advanced"]')?.click();
  }
  if (typeof MutationObserver === "function") {
    const chipObs = new MutationObserver(() => {
      syncComposerChipTones();
      syncChatEmptyState();
    });
    for (const id of ["toolsButton", "editButton", "alwaysAllowButton"]) {
      const node = $(id);
      if (node) chipObs.observe(node, { attributes: true, attributeFilter: ["aria-pressed"] });
    }
    const dirName = $("directoryName");
    if (dirName) {
      const dirObs = new MutationObserver(() => syncChatEmptyState());
      dirObs.observe(dirName, { childList: true, characterData: true, subtree: true });
    }
  }
  getEditBanner();
  syncComposerChipTones();
  syncTelemetryDomain({ status: "idle" });
  syncChatStageTitle();
  syncChatEmptyState();
}
initChatRedesignChrome();
