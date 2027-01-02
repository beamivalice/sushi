/* ------------------------------------------------------------
   Streaming: POST /v1/chat/completions with stream: true
   ------------------------------------------------------------ */
let toolsEnabled = readStore("sushi-tools") === "on";
function renderToolsButton() {
  $("toolsName").textContent = toolsEnabled ? "Tools on" : "Tools off";
  $("toolsButton").setAttribute("aria-label", toolsEnabled ? "Tools on" : "Tools off");
  $("toolsButton").setAttribute("aria-pressed", String(toolsEnabled));
}
$("toolsButton").onclick = () => {
  toolsEnabled = !toolsEnabled;
  if (!toolsEnabled && typeof resetToolSessionApproval === "function") resetToolSessionApproval();
  writeStore("sushi-tools", toolsEnabled ? "on" : "off");
  renderToolsButton();
  renderEditButton();
};
renderToolsButton();
renderEditButton();
async function callResearchTools(body, signal, opts = {}) {
  const response = await api("/v1/tools", {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify(body), signal, silentAuth: !!opts.silentAuth,
  });
  const result = await response.json();
  if (!response.ok) throw Object.assign(new Error(result.error?.message ?? `Tools: ${response.status}`), { status: response.status });
  return result;
}
function chatDirectory() {
  return currentChat ? currentChat.directory || "" : draftDirectory;
}
function chatEdit() {
  return currentChat ? !!currentChat.edit : draftEdit;
}
function toolApprovalScope(directory = chatDirectory(), edit = chatEdit()) {
  return `${directory || ""}|${edit ? "w" : "r"}`;
}
function isAlwaysAllowed(directory = chatDirectory(), edit = chatEdit()) {
  return typeof toolSession !== "undefined" && !!toolSession && toolSession.alwaysScope === toolApprovalScope(directory, edit);
}
function setAlwaysAllow(on) {
  if (typeof toolSession === "undefined" || !toolSession) return;
  toolSession.alwaysScope = on ? toolApprovalScope() : "";
  renderAlwaysAllowButton();
}
// Write access is granted to one folder: choosing another one starts editing over from the default.
function setChatDirectory(root) {
  if (typeof resetToolSessionApproval === "function") resetToolSessionApproval();
  if (currentChat) {
    currentChat.directory = root;
    currentChat.edit = editDefault;
    touchChat(currentChat);
  } else {
    draftDirectory = root;
    draftEdit = editDefault;
  }
  renderDirectoryButton();
}
function setChatEdit(on) {
  if (typeof resetToolSessionApproval === "function") resetToolSessionApproval();
  if (currentChat) {
    currentChat.edit = on;
    touchChat(currentChat);
  } else draftEdit = on;
  renderEditButton();
}
function renderDirectoryButton() {
  const path = chatDirectory();
  $("directoryName").textContent = path ? path.split("/").filter(Boolean).pop() || "/" : "Folder";
  $("directoryButton").title = path || "Choose the folder for this chat's file tools";
  $("toolsButton").title = path ? `Web search, page fetching and files under ${path}` : "Enable web search, page fetching and file tools in the server folder";
  renderEditButton();
}
// Editing works through the file tools, so the chip shows only while Tools is on.
function renderEditButton() {
  const on = chatEdit();
  $("editButton").hidden = !toolsEnabled;
  $("editButton").disabled = !!chatAbort;
  $("editName").textContent = on ? "Edit on" : "Edit off";
  $("editButton").setAttribute("aria-pressed", String(on));
  $("editButton").title = on ? `The model can write and edit files under ${chatDirectory() || "this chat's folder"}`
    : "Let the model write and edit files in this chat's folder";
  renderAlwaysAllowButton();
}
// Session-scoped auto-approval mirrors the approval modal's "Allow always (session)" choice and stays synced with (folder, edit).
function renderAlwaysAllowButton() {
  const button = $("alwaysAllowButton");
  if (!button) return;
  const on = isAlwaysAllowed();
  const scopeDesc = `${chatDirectory() || "this chat's folder"} (${chatEdit() ? "read/write" : "read-only"})`;
  button.hidden = !toolsEnabled;
  button.disabled = !!chatAbort;
  button.setAttribute("aria-pressed", String(on));
  button.title = on
    ? `Auto-approving tool calls for ${scopeDesc} this session. Outbound requests to non-allowlisted external hosts after reading local files still require explicit approval.`
    : `Auto-approve tool calls for ${scopeDesc} this session. Outbound requests to non-allowlisted external hosts after reading local files still require explicit approval.`;
}
async function loadEditDefault() {
  try {
    // Background startup probe: must stay silent on 401 so --admin-key never locks keyless Chat/Dashboard
    // or wipes an inference-only --api-key stored in localStorage.
    editDefault = (await callResearchTools({}, undefined, { silentAuth: true })).edit_default === true;
  } catch {
    return;
  }
  if (!currentChat) draftEdit = editDefault;
  renderEditButton();
}
$("editButton").onclick = () => setChatEdit(!chatEdit());
$("alwaysAllowButton").onclick = () => setAlwaysAllow(!isAlwaysAllowed());
// One folder picker for the chat's file tools and the models folder: the server lists subfolders (`/v1/tools` browse,
// this Mac's page only), and `choose` saves the pick; a throw keeps the dialog open with its message.
let folderSelection = null;
let folderAbort = null;
let folderOpts = null;
// `opening`: the folder came from a setting, so one that is gone (a 404) falls back to its nearest parent that exists.
let folderMissing = "";
async function browseFolder(directory, opening = false) {
  folderAbort?.abort();
  const controller = folderAbort = new AbortController();
  folderSelection = null;
  $("folderChoose").disabled = true;
  $("folderUp").disabled = true;
  $("folderError").hidden = true;
  if (!opening) folderMissing = "";
  $("folderList").textContent = "Loading folders…";
  try {
    const listing = await callResearchTools({ browse: true, ...(directory ? { directory } : {}) }, controller.signal);
    if (controller.signal.aborted) return;
    $("folderNote").textContent = folderMissing ? `${folderMissing} does not exist yet. Showing the nearest folder that does.` : "";
    $("folderNote").hidden = !folderMissing;
    folderMissing = "";
    folderSelection = listing;
    $("folderPath").value = listing.root;
    $("folderUp").disabled = listing.parent === listing.root;
    $("folderChoose").disabled = false;
    $("folderList").textContent = "";
    for (const name of listing.directories) {
      const button = el("button", "btn", name);
      button.type = "button";
      button.title = name;
      button.onclick = () => browseFolder(`${listing.root.replace(/\/$/, "")}/${name}`);
      $("folderList").appendChild(button);
    }
    if (!listing.directories.length) $("folderList").textContent = "No subfolders";
    if (listing.truncated) $("folderList").appendChild(el("p", null, "More folders exist. Enter a path above to go directly."));
  } catch (error) {
    if (controller.signal.aborted) return;
    const cut = directory?.lastIndexOf("/") ?? -1;
    if (opening && error.status === 404 && cut >= 0 && directory !== "/") {
      folderMissing ||= directory;
      return browseFolder(directory.slice(0, cut) || "/", true);
    }
    folderMissing = "";
    $("folderNote").hidden = true;
    $("folderList").textContent = "";
    // Only a refused browse (403, a server beyond this Mac) leaves a typed path to try; a folder the server named bad is not offered.
    folderError(folderOpts?.typed && error.status === 403 ? `${error.message}. Type the folder's full path above to use it.` : folderSentence(error.message));
    typedChoice(error.status === 403);
  }
}
const folderSentence = (why) => {
  const text = String(why ?? "").trim();
  if (!text) return "";
  return /[.!?]$/.test(text) ? text : `${text[0].toUpperCase()}${text.slice(1)}.`;
};
function folderError(message) {
  $("folderError").textContent = message;
  $("folderError").hidden = !message;
}
// Where browsing is refused (a server bound beyond loopback), a `typed` picker still takes an absolute path as typed.
function typedChoice(refused = folderTypedOk) {
  folderTypedOk = refused;
  if (folderOpts?.typed && !folderSelection) $("folderChoose").disabled = !refused || !$("folderPath").value.trim().startsWith("/");
}
let folderTypedOk = false;
function openFolderPicker(opts) {
  folderOpts = opts;
  $("folderTitle").textContent = opts.title;
  $("folderText").textContent = opts.text;
  $("folderChoose").textContent = opts.chooseLabel ?? "Use this folder";
  $("folderAlt").hidden = !opts.alt;
  if (opts.alt) $("folderAlt").textContent = opts.alt.label;
  $("folderPath").value = opts.start ?? "";
  $("folderNote").hidden = true;
  folderTypedOk = false;
  $("folderPicker").showModal();
  browseFolder(opts.start, true);
}
async function finishFolder(pick) {
  const opts = folderOpts, buttons = [$("folderChoose"), $("folderAlt")];
  if (buttons.some((b) => b.getAttribute("aria-busy"))) return;
  for (const b of buttons) { b.disabled = true; b.setAttribute("aria-busy", "true"); }
  try {
    await opts.choose(pick);
    if (folderOpts === opts) $("folderPicker").close();
  } catch (error) {
    folderError(error.message);
  } finally {
    for (const b of buttons) { b.disabled = false; b.removeAttribute("aria-busy"); }
  }
}
$("directoryButton").onclick = () => {
  if (chatAbort) return;
  openFolderPicker({
    title: "Chat folder",
    text: "Choose the folder this chat's file tools work in. Editing stays off until you turn it on for this chat. Web search works independently of this folder.",
    start: chatDirectory(),
    choose: (path) => { if (!chatAbort) setChatDirectory(path); },
  });
};
$("folderForm").onsubmit = (event) => {
  event.preventDefault();
  const path = $("folderPath").value.trim();
  if (path) browseFolder(path);
};
$("folderPath").oninput = () => { folderSelection = null; $("folderChoose").disabled = true; typedChoice(); };
$("folderUp").onclick = () => { if (folderSelection) browseFolder(folderSelection.parent); };
$("folderCancel").onclick = () => $("folderPicker").close();
$("folderPicker").addEventListener("close", () => { folderAbort?.abort(); folderOpts = null; });
$("folderChoose").onclick = () => {
  const path = folderSelection?.root ?? $("folderPath").value.trim();
  if (folderOpts && path) finishFolder(path);
};
$("folderAlt").onclick = () => { if (folderOpts?.alt) finishFolder(null); };
function wireMessages(history) {
  const out = [];
  const system = $("optSystem").value.trim();
  if (system) out.push({ role: "system", content: system });
  for (const message of history) {
    if (message.role === "user") {
      const images = typeof safeChatImage === "function" ? (message.images ?? []).filter(safeChatImage) : (message.images ?? []);
      if (!images.length) {
        // Images are not kept across a reload; the model is told, instead of getting an empty message.
        const gone = message.droppedImages ? `[${message.droppedImages === 1 ? "an attached image is" : `${message.droppedImages} attached images are`} no longer available]` : "";
        out.push({ role: "user", content: [message.content, gone].filter(Boolean).join("\n") });
        continue;
      }
      const parts = images.map((url) => ({ type: "image_url", image_url: { url } }));
      if (message.content) parts.push({ type: "text", text: message.content });
      out.push({ role: "user", content: parts });
    } else if (message.role === "tool") {
      out.push({ role: "tool", content: message.content, tool_call_id: message.tool_call_id });
    } else if (message.role === "assistant" && (message.content || message.tool_calls?.length)) {
      const entry = { role: "assistant", content: message.content || null };
      if (message.tool_calls?.length) entry.tool_calls = message.tool_calls;
      if (message.reasoning) entry.reasoning_content = message.reasoning;
      out.push(entry);
    }
  }
  return out;
}
// A numeric setting as typed: { value } (null when empty) or { problem } when the request could not carry it.
function chatNumber(id) {
  const input = $(id), raw = input.value.trim();
  const badInput = Boolean(input.validity?.badInput);
  if (!badInput && raw === "") return { value: null };
  const whole = input.step === "1";
  const min = input.min ? +input.min : -Infinity, max = input.max ? +input.max : Infinity;
  if (!badInput) {
    const n = Number(raw);
    if (Number.isFinite(n) && (!whole || Number.isInteger(n)) && n >= min && n <= max) return { value: n };
  }
  const noun = whole ? "a whole number" : "a number";
  return { problem: max === Infinity ? `Enter ${noun} of ${min} or more` : `Enter ${noun} from ${min} to ${max}` };
}
function buildRequest(model, history, tools = null) {
  const body = { model, messages: wireMessages(history), stream: true, stream_options: { include_usage: true }, return_progress: true };
  // With no tools offered, the server bans call markup, so earlier calls cannot leak as text.
  if (tools?.length) body.tools = tools;
  else body.tool_choice = "none";
  const effort = $("effortSelect").value;
  if (effort) body.reasoning_effort = effort;
  const budget = chatNumber("optThinkBudget").value;
  if (effort !== "off" && budget > 0) body.reasoning_budget_tokens = budget;
  for (const [fieldId, key] of [["optMaxTokens", "max_tokens"], ["optTemperature", "temperature"], ["optTopP", "top_p"], ["optTopK", "top_k"], ["optMinP", "min_p"]]) {
    const { value } = chatNumber(fieldId);
    if (value !== null && value !== undefined) body[key] = value;
  }
  return body;
}
// Seconds left in a prompt read: the tokens still to read at the rate the server has read since the cache, rounded
// up; known only once it has read past the cache and spent time doing it.
function readEta(total, cache, processed, time_ms) {
  const fresh = processed - cache;
  if (!(fresh > 0) || !(time_ms > 0)) return null;
  const left = Math.ceil((total - processed) * time_ms / fresh / 1000);
  return left > 0 ? left : null;
}
// A read between the server's reports, which land once a chunk: its last report moved on at the report's own rate
// for the time since, never past where the next report can land (one step on) or the prompt's end.
function carriedRead(a, now) {
  const p = { total: a.total, cache: a.cache, processed: a.processed, time_ms: a.time_ms };
  const fresh = a.processed - a.cache;
  if (!(a.time_ms > 0) || !(fresh > 0) || !(a.step > 0) || !(now > a.at)) return p;
  const since = now - a.at;
  const cap = Math.min(a.total, a.processed + a.step);
  p.processed = Math.max(a.processed, Math.min(cap, a.processed + Math.floor(fresh * since / a.time_ms)));
  p.time_ms = a.time_ms + since;
  return p;
}
// The anchor a report gives: a report that moved re-anchors and sizes the next step; the same numbers again keep it.
function reanchorRead(old, p, now) {
  if (old && old.processed === p.processed && old.time_ms === p.time_ms) return old;
  const step = old ? Math.max(0, p.processed - old.processed) : Math.max(0, p.processed - p.cache);
  return { ...p, at: now, step };
}
// The share of a prompt read's work done, measured: the tokens forwarded since the restored prefix over the tokens to
// forward, floored, 0..100 (a prompt wholly restored is 100); null for an empty prompt. Never extrapolated.
function readPercent(total, cache, processed) {
  if (!(total > 0)) return null;
  const work = total - cache;
  if (!(work > 0)) return 100;
  const done = Math.min(Math.max(processed, cache), total) - cache;
  return Math.min(100, Math.max(0, Math.floor(100 * done / work)));
}
// The read meter's text: the reported percentage, then the time left at the carried rate when one is known:
// `4% (est. 26 s)`, `4% (est. 3:10)`, `4% (est. > 1 h)`, or just `4%`.
function readMeterText(reported, carried) {
  const pct = readPercent(reported.total, reported.cache, reported.processed);
  if (pct == null) return "";
  const left = readEta(carried.total, carried.cache, carried.processed, carried.time_ms);
  if (left == null) return `${pct}%`;
  const t = left >= 3600 ? "> 1 h" : left >= 60 ? `${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}` : `${left} s`;
  return `${pct}% (est. ${t})`;
}
function createStreamingView() {
  $("chatEmpty").hidden = true;
  const scroller = $("chatScroll");
  const followOnCreate = isChatAtBottom(scroller);
  const node = el("div", "msg assistant last");
  const state = { node, text: "", reasoning: "", thinkingEl: null, thinkingBody: null, contentEl: null, raf: 0, progress: null, anchor: null, bar: null, barFill: null, barMeter: null, barEta: null, barTimer: 0, barTick: 0 };
  let thinkingTextNode = null;
  let reasoningLen = 0;
  let committedPos = 0;
  let scanPos = 0;
  let fenceChar = "";
  let fenceLen = 0;
  let fenceIndent = 0;
  let fenceEpoch = 0;
  // Block context for the commit scan: a blank line only freezes text when the block above cannot resume after it.
  const blk = { pending: -1, inList: false, inCode: false, inPara: false, prevBlank: true };
  const resetBlk = () => { blk.pending = -1; blk.inList = false; blk.inCode = false; blk.inPara = false; blk.prevBlank = true; };
  const NOT_PARA = /^(?:#{1,6}\s|>|\s*([-*_])\s*\1\s*\1[\s\-*_]*$)/;
  let openCodeTextNode = null;
  let openFenceAppendedPos = 0;
  let renderedTextLen = 0;
  let tailNodes = [];
  const isFenceCloserLine = (rawLine, ch, len) => {
    if (!ch) return false;
    let p = 0;
    while (p < rawLine.length && (rawLine.charCodeAt(p) === 32 || rawLine.charCodeAt(p) === 9)) p += 1;
    let run = 0;
    const fc = ch.charCodeAt(0);
    while (p + run < rawLine.length && rawLine.charCodeAt(p + run) === fc) run += 1;
    let q = p + run;
    while (q < rawLine.length && (rawLine.charCodeAt(q) === 32 || rawLine.charCodeAt(q) === 9)) q += 1;
    return run >= len && q === rawLine.length;
  };
  const trailingPartialLine = (text) => {
    const end = text.length > scanPos && text.charCodeAt(text.length - 1) === 13 ? text.length - 1 : text.length;
    return text.slice(scanPos, end);
  };
  const advanceMarkdownCommit = (text) => {
    let commitEnd = committedPos;
    let nl;
    while ((nl = text.indexOf("\n", scanPos)) !== -1) {
      const rawLine = nl > scanPos && text.charCodeAt(nl - 1) === 13 ? text.slice(scanPos, nl - 1) : text.slice(scanPos, nl);
      scanPos = nl + 1;
      if (fenceChar) {
        if (isFenceCloserLine(rawLine, fenceChar, fenceLen)) {
          fenceChar = "";
          fenceLen = 0;
          fenceIndent = 0;
          fenceEpoch += 1;
        }
      } else if (!rawLine.trim()) {
        blk.prevBlank = true;
        blk.inPara = false;
        if (!rawLine) {
          if (blk.inList || blk.inCode) blk.pending = scanPos;
          else commitEnd = scanPos;
        }
      } else {
        const indent = indentOf(rawLine);
        const deep = isDeep(rawLine);
        const open = rawLine.match(FENCE_OPEN);
        const isList = LIST_ITEM.test(rawLine);
        // Mirrors readList: after a gap only a nested fence or list resumes the item.
        const listCont = blk.inList && indent >= 2 && (!blk.prevBlank || Boolean(open) || isList);
        if (blk.pending >= 0) {
          if (!(listCont || (blk.inCode && deep))) commitEnd = blk.pending;
          blk.pending = -1;
        }
        if (deep && !listCont && (!open || blk.inCode)) {
          // Indented code opens outside a paragraph; a fence-like line inside it is plain code.
          blk.inList = false;
          blk.inCode = blk.inCode || !blk.inPara;
        } else {
          blk.inCode = false;
          if (open) {
            fenceChar = open[2][0];
            fenceLen = open[2].length;
            fenceIndent = open[1].length;
            fenceEpoch += 1;
            if (!listCont) blk.inList = false;
            blk.inPara = false;
          } else if (isList && (listCont || !deep)) {
            blk.inList = true;
            blk.inPara = false;
          } else if (listCont) {
            blk.inPara = false;
          } else {
            blk.inList = false;
            blk.inPara = !NOT_PARA.test(rawLine);
          }
        }
        blk.prevBlank = false;
      }
    }
    return commitEnd;
  };
  const flush = () => {
    state.raf = 0;
    // Batch all layout reads before DOM writes so we never force synchronous layout mid-frame.
    const followChat = isChatAtBottom(scroller);
    const hasNewReasoning = state.reasoning.length !== reasoningLen;
    const hasNewText = state.text.length !== renderedTextLen;
    const followThinking = state.thinkingBody && hasNewReasoning
      ? state.thinkingBody.scrollHeight - state.thinkingBody.scrollTop - state.thinkingBody.clientHeight < 24
      : true;
    // The first thinking or content token ends the read: the bar gives way to the streaming text.
    if (state.bar && (state.text || state.reasoning)) {
      if (state.barTimer) { clearTimeout(state.barTimer); state.barTimer = 0; }
      state.bar.remove();
      state.bar = null;
    }
    if (state.reasoning && !state.thinkingEl) {
      state.thinkingEl = el("details", "thinking streaming");
      const summary = el("summary");
      summary.setAttribute("aria-label", "Thinking; expand to watch the thought process");
      const spinner = el("span", "spin");
      spinner.setAttribute("aria-hidden", "true");
      spinner.appendChild(icon("spark", 13));
      summary.append(spinner, document.createTextNode("Thinking…"));
      state.thinkingBody = el("div", "t-body");
      thinkingTextNode = document.createTextNode("");
      state.thinkingBody.appendChild(thinkingTextNode);
      state.thinkingEl.append(summary, state.thinkingBody);
      node.prepend(state.thinkingEl);
    }
    if (state.thinkingBody && hasNewReasoning) {
      if (thinkingTextNode && state.reasoning.length >= reasoningLen) {
        thinkingTextNode.appendData(state.reasoning.slice(reasoningLen));
      } else {
        thinkingTextNode = document.createTextNode(state.reasoning);
        state.thinkingBody.replaceChildren(thinkingTextNode);
      }
      reasoningLen = state.reasoning.length;
    }
    if (hasNewText) {
      const text = state.text;
      if (!text) {
        committedPos = 0;
        scanPos = 0;
        fenceChar = "";
        fenceLen = 0;
        fenceIndent = 0;
        fenceEpoch += 1;
        resetBlk();
        openCodeTextNode = null;
        openFenceAppendedPos = 0;
        tailNodes = [];
        if (state.contentEl) state.contentEl.textContent = "";
        renderedTextLen = 0;
      } else {
        if (!state.contentEl) {
          state.contentEl = el("div", "content");
          node.appendChild(state.contentEl);
        }
        if (text.length < scanPos) {
          committedPos = 0;
          scanPos = 0;
          fenceChar = "";
          fenceLen = 0;
          fenceIndent = 0;
          fenceEpoch += 1;
          resetBlk();
          openCodeTextNode = null;
          openFenceAppendedPos = 0;
          tailNodes = [];
          state.contentEl.textContent = "";
        }
        try {
          const prevEpoch = fenceEpoch;
          const commitEnd = advanceMarkdownCommit(text);
          const partialCloser = fenceChar ? isFenceCloserLine(trailingPartialLine(text), fenceChar, fenceLen) : false;
          if (openCodeTextNode && fenceChar && !partialCloser && fenceEpoch === prevEpoch && commitEnd === committedPos && text.length >= openFenceAppendedPos) {
            const delta = text.slice(openFenceAppendedPos);
            if (delta) openCodeTextNode.appendData(delta);
            openFenceAppendedPos = text.length;
          } else {
            openCodeTextNode = null;
            openFenceAppendedPos = 0;
            for (const oldNode of tailNodes) oldNode.remove();
            tailNodes = [];
            if (commitEnd > committedPos) {
              state.contentEl.appendChild(renderMarkdown(text.slice(committedPos, commitEnd)));
              committedPos = commitEnd;
            }
            const tailText = text.slice(committedPos);
            if (tailText) {
              const frag = renderMarkdown(tailText);
              tailNodes = [...frag.childNodes];
              state.contentEl.appendChild(frag);
              if (fenceChar && !partialCloser && fenceIndent === 0 && tailNodes.length) {
                const lastTail = tailNodes[tailNodes.length - 1];
                if (lastTail?.classList?.contains("code-block")) {
                  const codeEl = lastTail.querySelector("pre code");
                  if (codeEl) {
                    if (codeEl.firstChild && codeEl.firstChild.nodeType === 3) {
                      openCodeTextNode = codeEl.firstChild;
                    } else {
                      openCodeTextNode = document.createTextNode(codeEl.textContent || "");
                      codeEl.replaceChildren(openCodeTextNode);
                    }
                    openFenceAppendedPos = text.length;
                  }
                }
              }
            }
          }
        } catch {
          committedPos = 0;
          scanPos = 0;
          fenceChar = "";
          fenceLen = 0;
          fenceIndent = 0;
          fenceEpoch += 1;
          resetBlk();
          openCodeTextNode = null;
          openFenceAppendedPos = 0;
          tailNodes = [];
          state.contentEl.textContent = String(text ?? "");
        }
        renderedTextLen = text.length;
      }
    }
    if (hasNewReasoning && state.thinkingBody && followThinking) state.thinkingBody.scrollTop = state.thinkingBody.scrollHeight;
    if (followChat) scrollChat(true);
  };
  state.schedule = () => {
    if (!state.raf) state.raf = requestAnimationFrame(flush);
  };
  // The prompt read before the first token: a thin bar and its percentage with the estimate, shown only once the read has
  // outlasted 2 s, so a short prompt never flashes one.
  state.promptProgress = (raw) => {
    if (state.text || state.reasoning) return;
    const total = Math.max(0, Number(raw?.total) || 0);
    if (!total) return;
    state.progress = {
      total, cache: Math.max(0, Number(raw.cache) || 0),
      processed: Math.min(total, Math.max(0, Number(raw.processed) || 0)),
      time_ms: Math.max(0, Number(raw.time_ms) || 0),
    };
    if (!state.bar) {
      state.bar = el("div", "read-progress");
      state.bar.hidden = true;
      state.barMeter = el("div", "meter");
      state.barMeter.setAttribute("role", "progressbar");
      state.barMeter.setAttribute("aria-label", "Prompt progress");
      state.barMeter.setAttribute("aria-valuemin", "0");
      state.barMeter.setAttribute("aria-valuemax", "100");
      state.barFill = el("span");
      state.barEta = el("span", "read-eta");
      state.barMeter.appendChild(state.barFill);
      state.bar.append(state.barMeter, state.barEta);
      node.appendChild(state.bar);
    }
    state.anchor = reanchorRead(state.anchor, state.progress, performance.now());
    drawRead();
    if (!state.barTick) state.barTick = setInterval(drawRead, 250);
    if (!state.barTimer) state.barTimer = setTimeout(() => {
      state.barTimer = 0;
      if (state.bar && state.progress.processed < state.progress.total && !state.text && !state.reasoning) {
        const follow = isChatAtBottom(scroller);
        state.bar.hidden = false;
        if (follow) scrollChat(true);
      }
    }, 2000);
  };
  // The bar between reports: carried on at the read's rate, until the first token ends the read.
  const drawRead = () => {
    if (state.text || state.reasoning) {
      clearInterval(state.barTick);
      state.barTick = 0;
      return;
    }
    const p = carriedRead(state.anchor, performance.now());
    const work = p.total - p.cache;
    const pct = work > 0 ? Math.max(0, Math.min(100, 100 * (p.processed - p.cache) / work)) : 100;
    state.barFill.style.width = pct.toFixed(1) + "%";
    state.barMeter.setAttribute("aria-valuenow", String(readPercent(state.progress.total, state.progress.cache, state.progress.processed)));
    state.barEta.textContent = readMeterText(state.progress, p);
  };
  state.finalize = () => {
    if (state.raf) cancelAnimationFrame(state.raf);
    if (state.barTimer) clearTimeout(state.barTimer);
    if (state.barTick) clearInterval(state.barTick);
    const scroll = node.isConnected ? captureChatScroll() : null;
    node.remove();
    return scroll;
  };
  $("chatMessages").appendChild(node);
  if (followOnCreate) scrollChat(true);
  return state;
}
function replyMeta(usage, timings, finishReason, aborted, clientRate, effortNotice) {
  const parts = [];
  const tokens = Number(usage?.completion_tokens ?? 0);
  if (tokens > 0) parts.push(`${fmtInt(tokens)} tokens`);
  const rate = Number(timings?.predicted_per_second ?? 0) || clientRate;
  if (rate > 0) parts.push(`${rate.toFixed(1)} tokens/s`);
  if (aborted) parts.push("stopped");
  else if (finishReason === "length") parts.push("hit the token limit");
  if (typeof effortNotice === "string" && effortNotice) parts.push(effortNotice);
  return parts.join(" · ") || null;
}
// The server's reason for a refused request, then what the user can do about it.
// A server message of several lines carries its own actions; one line gets the status's.
// A 400 or 503 is a refusal whose text carries the actions for its own bound, so it is shown as the server wrote it.
function refusalText(status, detail) {
  const why = String(detail ?? "").trim();
  if (why.includes("\n")) return why;
  const sentence = why && (/[.!?]$/.test(why) ? why : `${why}.`);
  if ((status === 400 || status === 503) && sentence) return sentence;
  const next = { 404: "Pick another model in Chat settings.", 409: "Wait a moment, then Retry.", 429: "Wait a moment, then Retry." }[status] ?? (status >= 500 ? "Retry; if it happens again, check the server log." : `The server answered with error ${status}.`);
  return [sentence, next].filter(Boolean).join(" ");
}
/* keep */ // A reply that breaks off keeps what already reached the screen, so the turn can save it.
function interrupted(error, view) {
  if (view.text || view.reasoning) error.partial = { text: view.text, reasoning: view.reasoning };
  return error;
}
async function streamReply(model, history, signal, tools = null) {
  const reqBody = buildRequest(model, history, tools);
  const view = createStreamingView();
  perfMon.begin(reqBody.tools ?? null);
  const toolCalls = [];
  let usage = null;
  let timings = null;
  let effortNotice = null;
  let finishReason = null;
  let streamError = null;
  let completed = false;
  let firstAt = 0;
  let deltas = 0;
  let scroll = null;
  try {
    const response = await api("/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      signal,
      body: JSON.stringify(reqBody),
    }).catch((error) => { throw error.name === "AbortError" ? error : new Error("Can't reach the sushi server. Check that it is running, then Retry."); });
    if (!response.ok) {
      const raw = await response.text().catch((error) => {
        if (signal.aborted && error?.name === "AbortError") throw error;
        return "";
      });
      let detail = raw.slice(0, 240);
      try {
        detail = JSON.parse(raw).error?.message ?? detail;
      } catch {}
      throw new Error(refusalText(response.status, detail));
    }
    effortNotice = response.headers.get("x-sushi-effort-notice") || null;
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let done = false;
    let sawDone = false;
    while (!done) {
      const chunk = await reader.read().catch((error) => {
        if (signal.aborted && error?.name === "AbortError") throw error;
        if (completed && !streamError) return { done: true, value: undefined };
        throw new Error("Lost connection to the sushi server before the reply finished. Check that it is running, then Retry.");
      });
      done = chunk.done;
      let deltaText = decoder.decode(chunk.value ?? new Uint8Array(), { stream: !done });
      if (deltaText.includes("\r")) deltaText = deltaText.replace(/\r\n/g, "\n");
      if (buffer.endsWith("\r") && deltaText.startsWith("\n")) buffer = buffer.slice(0, -1);
      buffer += deltaText;
      buffer = readSsePayloads(buffer, (payload) => {
        if (payload === "[DONE]") {
          completed = true;
          sawDone = true;
          return;
        }
        let json;
        try {
          json = JSON.parse(payload);
        } catch {
          return;
        }
        if (json.error) {
          streamError = json.error.message ?? JSON.stringify(json.error);
          return;
        }
        if (json.usage) usage = json.usage;
        if (json.timings) timings = json.timings;
        if (json.prompt_progress) view.promptProgress(json.prompt_progress);
        if (typeof json.effort_notice === "string" && json.effort_notice) effortNotice = json.effort_notice;
        const choice = json.choices?.[0];
        if (!choice) return;
        if (choice.finish_reason) {
          finishReason = choice.finish_reason;
          completed = true;
        }
        const delta = choice.delta ?? {};
        for (const part of delta.tool_calls ?? []) {
          if (!Number.isInteger(part.index) || part.index < 0 || part.index >= 64) throw new Error("Invalid tool call index");
          const call = toolCalls[part.index] ??= { id: "", type: "function", function: { name: "", arguments: "" } };
          if (part.id) call.id += part.id;
          if (part.function?.name) call.function.name += part.function.name;
          if (part.function?.arguments) call.function.arguments += part.function.arguments;
        }
        for (const [key, field] of [["reasoning_content", "reasoning"], ["content", "text"]]) {
          if (typeof delta[key] !== "string" || !delta[key]) continue;
          view[field] += delta[key];
          if (!firstAt) firstAt = performance.now();
          deltas += 1;
          view.schedule();
          perfMon.delta();
        }
      }, done, true);
      if (sawDone) {
        if (!done) {
          try { reader.cancel?.()?.catch?.(() => {}); } catch {}
        }
        break;
      }
    }
  } catch (error) {
    if (!(signal.aborted && error.name === "AbortError")) {
      scroll = view.finalize() ?? null;
      perfMon.finish(null, null, true);
      const err = interrupted(error, view);
      if (scroll) err.scroll = scroll;
      throw err;
    }
  }
  perfMon.finish(usage, timings, !!streamError || (!completed && !signal.aborted));
  refreshPrefixCache();
  scroll = view.finalize() ?? null;
  if (!streamError && !completed && !signal.aborted) streamError = "The connection closed before the reply was finished";
  if (streamError) {
    const err = interrupted(new Error(streamError), view);
    if (scroll) err.scroll = scroll;
    throw err;
  }
  const seconds = firstAt ? (performance.now() - firstAt) / 1000 : 0;
  const clientRate = deltas > 1 && seconds > 0.05 ? deltas / seconds : 0;
  return {
    tool_calls: finishReason === "tool_calls" && !signal.aborted ? toolCalls.filter(Boolean) : [],
    text: view.text,
    reasoning: view.reasoning,
    aborted: signal.aborted,
    meta: replyMeta(usage, timings, finishReason, signal.aborted, clientRate, effortNotice),
    scroll,
  };
}
function setChatBusy(busy) {
  $("toolsButton").disabled = busy;
  $("directoryButton").disabled = busy;
  $("sendButton").hidden = busy;
  $("stopButton").hidden = !busy;
  renderEditButton();
}
const WEB_FILE_TOOLS = new Set(["read_file", "list_dir", "search_files", "view_image", "write_file", "edit_file"]);
const WEB_WRITE_TOOLS = new Set(["write_file", "edit_file"]);
var toolSession = { alwaysScope: "", fileContentSeen: false };
function resetToolSessionApproval() {
  toolSession.alwaysScope = "";
  toolSession.fileContentSeen = false;
  if (typeof renderAlwaysAllowButton === "function") renderAlwaysAllowButton();
}
function chatHasFileContent(messages = typeof currentChat !== "undefined" ? currentChat?.messages : null) {
  if (toolSession.fileContentSeen) return true;
  return Array.isArray(messages) && messages.some(
    (m) => m.role === "tool" && WEB_FILE_TOOLS.has(m.name) && !(m.name === "view_image" && m.outboundUrl),
  );
}
function outboundToolUrl(name, argsJson) {
  if (name !== "fetch_url" && name !== "view_image" && name !== "web_search") return "";
  try {
    const parsed = JSON.parse(argsJson || "{}");
    if (!parsed || typeof parsed !== "object") return "";
    if (name === "web_search") {
      return typeof parsed.query === "string"
        ? `https://html.duckduckgo.com/html/?q=${encodeURIComponent(parsed.query).replace(/%20/g, "+")}`
        : "";
    }
    if (name === "fetch_url") return typeof parsed.url === "string" ? parsed.url : "";
    return isOutboundUrl(parsed.path_or_url) ? parsed.path_or_url : "";
  } catch {
    return "";
  }
}
function formatToolArgsSummary(argsJson) {
  const raw = String(argsJson || "{}").trim();
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      const parts = Object.entries(parsed).map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`);
      const text = parts.join(", ") || "(no arguments)";
      return text.length > 260 ? `${text.slice(0, 259)}…` : text;
    }
  } catch {}
  return raw.length > 260 ? `${raw.slice(0, 259)}…` : raw;
}
async function approveToolCall(call, { directory, write, exfilUrl, signal } = {}) {
  if (typeof confirmChoice !== "function") return "deny";
  const name = call.function?.name || "tool";
  const isWrite = WEB_WRITE_TOOLS.has(name);
  const rows = [["Tool", name], ["Arguments", formatToolArgsSummary(call.function?.arguments)]];
  if (directory && WEB_FILE_TOOLS.has(name)) rows.push(["Folder", directory]);
  if (exfilUrl) rows.push(["Outbound URL", exfilUrl.length > 200 ? `${exfilUrl.slice(0, 199)}…` : exfilUrl]);
  const choice = await confirmChoice({
    title: exfilUrl ? `Allow outbound ${name}?` : `Allow tool ${name}?`,
    body: exfilUrl
      ? "Local file contents are in this session and this request contacts a non-allowlisted external host."
      : isWrite
        ? "The model wants to create or modify a file inside your selected folder."
        : write
          ? "The model wants to run a tool in this session."
          : "The model wants to run a tool on your Mac.",
    rows,
    confirm: "Allow",
    alt: exfilUrl ? "" : "Allow always (session)",
    cancel: "Deny",
    danger: !!exfilUrl || isWrite,
    signal,
  });
  return choice === "ok" ? "allow" : choice === "alt" ? "always" : "deny";
}
async function runResearchTurn(model, messages, signal, tools, vision, directory, edit) {
  const nudge = { role: "user", content: "You have used every tool round for this question. Answer now from the results above, without calling tools." };
  const appendTurnMessage = (message, index, { scroll = null, toolCall = null } = {}) => {
    if (typeof appendMessageNode !== "function" || typeof currentChat === "undefined" || !currentChat || currentChat.messages !== messages) {
      renderTranscript(false, scroll);
      return;
    }
    const scroller = $("chatScroll");
    const keepTop = scroll ? scroll.scrollTop : scroller.scrollTop;
    const toBottom = scroll ? scroll.atBottom : isChatAtBottom(scroller);
    try {
      $("chatMessages").querySelector(".msg.last")?.classList.remove("last");
      const node = appendMessageNode(message, { last: message.role === "assistant", toolCall });
      if (node) node.dataset.mi = String(index);
    } catch {
      renderTranscript(false, scroll);
      return;
    }
    if (toBottom) scrollChat(true);
    else scroller.scrollTop = keepTop;
  };
  let lastScroll = null;
  for (let round = 0; round <= 8; round++) {
    if (signal.aborted) return lastScroll;
    const final = round === 8 && tools?.length;
    let result;
    try {
      result = await streamReply(model, final ? [...messages, nudge] : messages, signal, round < 8 ? tools : null);
    } catch (error) {
      if (error.partial) messages.push({ role: "assistant", content: error.partial.text, reasoning: error.partial.reasoning || null, meta: "interrupted" });
      throw error;
    }
    lastScroll = result.scroll ?? null;
    const calls = result.tool_calls ?? [];
    const unusable = calls.length && (!tools?.length || round === 8) ? "The model tried to use a tool while tools are off. Retry, or turn Tools on." : calls.some((call) => !call.id || !call.function?.name) ? "The model sent an incomplete tool request. Retry the reply." : "";
    if (unusable) {
      if (result.text || result.reasoning) messages.push({ role: "assistant", content: result.text, reasoning: result.reasoning || null, meta: "interrupted" });
      const err = new Error(unusable);
      if (lastScroll) err.scroll = lastScroll;
      throw err;
    }
    if (result.text || result.reasoning || calls.length) {
      messages.push({ role: "assistant", content: result.text, reasoning: result.reasoning || null, meta: result.meta,
        ...(calls.length ? { tool_calls: calls } : {}) });
    }
    if (!calls.length || result.aborted) return lastScroll;
    appendTurnMessage(messages[messages.length - 1], messages.length - 1, { scroll: lastScroll });
    lastScroll = null;
    const images = [];
    const approvalScope = typeof toolApprovalScope === "function" ? toolApprovalScope(directory, edit) : `${directory || ""}|${edit ? "w" : "r"}`;
    for (const call of calls) {
      let output = { text: "Tool call cancelled" };
      const outUrl = outboundToolUrl(call.function.name, call.function.arguments);
      if (!signal.aborted) {
        try {
          if (!tools.some((tool) => tool.function.name === call.function.name)) throw new Error("Tool is not in the enabled pack");
          const exfilUrl = chatHasFileContent(messages) && outUrl && webOutboundNeedsApproval(outUrl) ? outUrl : "";
          const sessionOk = !exfilUrl && toolSession.alwaysScope === approvalScope;
          let decision = sessionOk ? "allow" : "deny";
          if (!sessionOk) {
            decision = await approveToolCall(call, { directory, write: !!edit, exfilUrl, signal });
            if (decision === "always" && !exfilUrl) {
              toolSession.alwaysScope = approvalScope;
              if (typeof renderAlwaysAllowButton === "function") renderAlwaysAllowButton();
            }
          }
          if (signal.aborted) {
            output = { text: "Tool call cancelled" };
          } else if (decision !== "allow" && decision !== "always") {
            output = { text: exfilUrl ? "Tool call denied by user: outbound URL could carry local file contents" : "Tool call denied by user" };
          } else {
            if (WEB_FILE_TOOLS.has(call.function.name) && !(call.function.name === "view_image" && outUrl)) toolSession.fileContentSeen = true;
            output = await callResearchTools({ name: call.function.name, arguments: call.function.arguments, vision, directory, write: edit }, signal);
          }
        } catch (error) {
          output = { text: signal.aborted ? "Tool call cancelled" : `Tool error: ${error.message}` };
        }
      }
      const isRemoteViewImage = call.function.name === "view_image" && !!outUrl;
      const image = output.image && safeChatImage(output.image) ? output.image : null;
      const toolMsg = {
        role: "tool",
        tool_call_id: call.id,
        name: call.function.name,
        content: output.text,
        ...(isRemoteViewImage ? { outboundUrl: true } : {}),
        ...(image ? { images: [image] } : {}),
      };
      messages.push(toolMsg);
      if (image) images.push(image);
      appendTurnMessage(toolMsg, messages.length - 1, { toolCall: call });
    }
    if (images.length) messages.push({ role: "user", content: "Images returned by the tools:", images, toolImages: true });
  }
  return lastScroll;
}
async function runTurn(chat) {
  const model = $("modelSelect").value;
  if (!model) {
    noChatModel();
    return;
  }
  chatAbort = new AbortController();
  lastTurnError = null;
  setChatBusy(true);
  renderTranscript(true);
  let turnScroll = null;
  try {
    const vision = modelSeesImages(selectedModel());
    const prevDir = chat.directory || "";
    const pack = toolsEnabled ? await callResearchTools({ vision, write: !!chat.edit, ...(chat.directory ? { directory: chat.directory } : {}) }, chatAbort.signal) : null;
    if (pack) {
      chat.directory = pack.root;
      if (!prevDir && toolSession.alwaysScope === toolApprovalScope("", !!chat.edit)) {
        toolSession.alwaysScope = toolApprovalScope(pack.root, !!chat.edit);
      }
      renderDirectoryButton();
      $("toolsButton").title = `Web search, page fetching and files under ${pack.root}`;
    }
    turnScroll = (await runResearchTurn(model, chat.messages, chatAbort.signal, pack?.tools, vision, pack?.root, !!chat.edit)) ?? null;
    if (chatAbort.signal.aborted && chat.id === currentChat?.id && !deletedChatIds.has(chat.id)) toast("Stopped", "ok");
  } catch (error) {
    turnScroll = error?.scroll ?? null;
    const active = chat.id === currentChat?.id && !deletedChatIds.has(chat.id);
    if (chatAbort.signal.aborted) {
      if (active) toast("Stopped", "ok");
    } else if (active) {
      lastTurnError = String(error.message ?? error).slice(0, 2400);
    }
  } finally {
    const active = chat.id === currentChat?.id && !deletedChatIds.has(chat.id);
    if (active && chatAbort.signal.aborted && chat.messages.at(-1)?.role === "user") {
      lastTurnError = "Stopped before the reply started.";
    }
    chatAbort = null;
    setChatBusy(false);
    if (!deletedChatIds.has(chat.id)) touchChat(chat);
    if (chat.id === currentChat?.id) renderTranscript(false, turnScroll);
    refreshModels();
  }
}
async function sendChat(text) {
  const content = text.trim();
  const images = pendingImages.filter(safeChatImage);
  if (!content && !images.length) return;
  if (!$("modelSelect").value) {
    noChatModel();
    return;
  }
  if (editing && editing.chatId === currentChat?.id) currentChat.messages.splice(editing.index);
  endEdit(false);
  if (!currentChat) currentChat = { id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`, title: "", messages: [], directory: draftDirectory, edit: draftEdit };
  pendingImages = [];
  renderComposerAttachments();
  currentChat.messages.push({ role: "user", content, images });
  touchChat(currentChat);
  await runTurn(currentChat);
}
async function regenerateLast() {
  if (chatAbort || !currentChat || !chatSettingsOk()) return;
  const messages = currentChat.messages;
  let lastUser = -1;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].role === "user" && !messages[i].toolImages) {
      lastUser = i;
      break;
    }
  }
  if (lastUser === -1) return;
  if (messages[lastUser].droppedImages && !messages[lastUser].toolImages && !messages[lastUser].images?.length) {
    toast("The image of that message was not kept after a reload. Attach it and send it again.", "err");
    return;
  }
  refreshModels();
  messages.splice(lastUser + 1);
  await runTurn(currentChat);
}

/* ------------------------------------------------------------
   Composer
   ------------------------------------------------------------ */
let autosizeRaf = 0;
let lastAutosizeSig = "";
function applyAutosizePrompt() {
  autosizeRaf = 0;
  const input = $("promptInput");
  if (!input) return;
  const val = input.value;
  if (!val) {
    if (lastAutosizeSig !== "0:0") {
      lastAutosizeSig = "0:0";
      input.style.height = "";
    }
    return;
  }
  let nl = 0;
  for (let i = 0; i < val.length; i += 1) if (val.charCodeAt(i) === 10) nl += 1;
  const sig = `${val.length}:${nl}:${input.clientWidth || 0}`;
  if (sig === lastAutosizeSig) return;
  lastAutosizeSig = sig;
  input.style.height = "auto";
  input.style.height = `${Math.min(200, input.scrollHeight)}px`;
}
function autosizePrompt() {
  if (typeof requestAnimationFrame !== "function") { applyAutosizePrompt(); return; }
  if (!autosizeRaf) autosizeRaf = requestAnimationFrame(applyAutosizePrompt);
}
$("sendButton").onclick = () => {
  const text = $("promptInput").value;
  if ((!text.trim() && !pendingImages.length) || chatAbort) return;
  if (!$("modelSelect").value) {
    noChatModel();
    return;
  }
  if (!chatSettingsOk()) return;
  $("promptInput").value = "";
  autosizePrompt();
  $("promptInput").focus();
  sendChat(text);
};
$("stopButton").onclick = () => {
  chatAbort?.abort();
  $("promptInput").focus();
};
$("attachButton").onclick = () => $("attachInput").click();
$("attachInput").addEventListener("change", (event) => {
  addComposerFiles(event.target.files ?? []).catch(() => toast("Could not read that file", "err"));
  event.target.value = "";
});
$("promptInput").addEventListener("paste", (event) => {
  const files = [...(event.clipboardData?.files ?? [])];
  if (!files.length && event.clipboardData?.items) {
    for (const item of event.clipboardData.items) {
      if (item.kind === "file") {
        const file = item.getAsFile?.();
        if (file) files.push(file);
      }
    }
  }
  if (!files.length || !modelSeesImages(selectedModel())) return;
  event.preventDefault();
  const text = event.clipboardData?.getData?.("text/plain") ?? "";
  if (text) {
    const input = $("promptInput");
    const start = input.selectionStart ?? input.value.length;
    const end = input.selectionEnd ?? input.value.length;
    if (typeof input.setRangeText === "function") input.setRangeText(text, start, end, "end");
    else input.value = input.value.slice(0, start) + text + input.value.slice(end);
    autosizePrompt();
  }
  addComposerFiles(files).catch(() => toast("Could not read that file", "err"));
});
$("composer").addEventListener("dragover", (event) => {
  if (modelSeesImages(selectedModel())) event.preventDefault();
});
$("composer").addEventListener("drop", (event) => {
  if (!modelSeesImages(selectedModel())) return;
  event.preventDefault();
  addComposerFiles(event.dataTransfer?.files ?? []).catch(() => toast("Could not read that file", "err"));
});
const isPromptImeEvent = (typeof createImeGuard === "function" ? createImeGuard : _chatImeGuard)($("promptInput"));
$("promptInput").addEventListener("keydown", (event) => {
  if (isPromptImeEvent(event)) return;
  if (event.key === "Escape" && editing) {
    event.preventDefault();
    endEdit(true);
    return;
  }
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("sendButton").click();
  }
});
$("promptInput").addEventListener("input", autosizePrompt);
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || event.defaultPrevented || !isMobileViewport() || document.querySelector("dialog[open]")) return;
  if ($("appMain").dataset.view !== "chat") return;
  for (const side of Object.keys(chatAsideSides)) if ($("chatPanel").classList.contains(chatAsideSides[side].class)) setChatAside(side, false);
});

/* ------------------------------------------------------------
   Start
   ------------------------------------------------------------ */
async function init() {
  for (const img of document.querySelectorAll("img.mark")) img.src = LOGO;
  $("favicon").href = LOGO;
  setupTips();
  setupThemeMode();
  const phoneHint = matchMedia("(max-width: 880px)");
  const setPromptHint = () => { $("promptInput").placeholder = phoneHint.matches ? "Message sushi" : "Message sushi (Enter to send, Shift+Enter for a new line)"; };
  setPromptHint();
  phoneHint.addEventListener("change", setPromptHint);
  loadChatOptions();
  checkChatNumbers();
  applyChatAsideDefaults();
  renderForgetKey();
  // One damaged saved chat must not keep the models from loading.
  try {
    renderConversationList();
    renderTranscript(true);
  } catch (error) {
    console.error(error);
  }
  await refreshModels();
  loadEditDefault();
  loadVersion();
  setInterval(() => { if (!document.hidden) loadVersion(); }, 300_000);
  if ($("keyOverlay").hidden && location.pathname === "/chat") $("promptInput").focus();
}
init();
