/* ------------------------------------------------------------
   Standalone SVG Trace Mode & safe SVG preview (Unlimited-SVG)
   ------------------------------------------------------------ */
const SVG_FORBIDDEN_TAGS = new Set([
  "script", "foreignobject", "iframe", "object", "embed", "style",
  "image", "feimage", "a", "base", "link", "meta", "discard",
  "audio", "video", "animate", "animatemotion", "animatetransform", "set", "handler",
]);

/**
 * Single-pass DOMParser + recursive sanitizer for previewing model-generated SVG inside a
 * sandboxed `<img src="blob:...">`. Strips active, external, and CSS-injection vectors while
 * preserving safe inline presentation attributes and `#id` fragment references.
 */
function sanitizeSvgForPreview(svgText) {
  const raw = String(svgText ?? "").trim();
  const start = raw.indexOf("<svg");
  if (start < 0) return { ok: false, error: "Output does not contain a complete <svg>…</svg> document", svg: "" };
  const closeIdx = raw.lastIndexOf("</svg>");
  let slice = "";
  if (closeIdx >= start) {
    slice = raw.slice(start, closeIdx + 6);
  } else {
    // Allow self-closing `<svg .../>`
    const gt = raw.indexOf(">", start);
    if (gt > start && raw[gt - 1] === "/") {
      slice = raw.slice(start, gt + 1);
    } else {
      return { ok: false, error: "Output does not contain a complete <svg>…</svg> document", svg: "" };
    }
  }
  if (/<!DOCTYPE|<!ENTITY/i.test(slice)) return { ok: false, error: "DOCTYPE/ENTITY declarations are forbidden", svg: "" };

  const parser = new DOMParser();
  const doc = parser.parseFromString(slice, "image/svg+xml");
  if (doc.querySelector("parsererror")) return { ok: false, error: "SVG XML is not well-formed", svg: "" };
  const root = doc.documentElement;
  if (!root || (root.localName || "").toLowerCase() !== "svg") return { ok: false, error: "Root element is not <svg>", svg: "" };
  if (!root.getAttribute("xmlns")) root.setAttribute("xmlns", "http://www.w3.org/2000/svg");

  let elementCount = 0;
  const unsafeValueRe = /expression\s*\(|javascript\s*:|vbscript\s*:|data\s*:|\x40import|url\s*\(\s*['"]?(?!#)/i;

  function sanitizeNode(node) {
    const tag = (node.localName || node.nodeName || "").toLowerCase();
    if (SVG_FORBIDDEN_TAGS.has(tag)) {
      node.remove();
      return;
    }
    elementCount += 1;
    const attrs = [...node.attributes];
    for (const attr of attrs) {
      const fullName = attr.name.toLowerCase();
      const localName = (attr.localName || attr.name).toLowerCase();
      const val = attr.value || "";
      if (fullName.startsWith("on") || localName.startsWith("on")) {
        node.removeAttribute(attr.name);
        continue;
      }
      if (localName === "href" || fullName === "href" || fullName.endsWith(":href")) {
        // Allow only local `#id` fragment references (e.g. gradients/clipPaths).
        if (!val.trim().startsWith("#")) node.removeAttribute(attr.name);
        continue;
      }
      if (localName === "style") {
        // Reject CSS backslash escapes (which can hide `url(...)`/`expression(...)`) and unsafe rules.
        if (val.includes("\\") || unsafeValueRe.test(val)) {
          node.removeAttribute(attr.name);
        }
        continue;
      }
      if (unsafeValueRe.test(val)) {
        node.removeAttribute(attr.name);
      }
    }
    for (const child of [...node.children]) {
      sanitizeNode(child);
    }
  }
  sanitizeNode(root);

  const viewBox = root.getAttribute("viewBox") || "";
  const cleanSvg = new XMLSerializer().serializeToString(root);
  return { ok: true, svg: cleanSvg, rawSvg: slice, viewBox, elementCount };
}

const svgTraceState = {
  sourceDataUrl: "",
  sourceName: "image.png",
  sourceWidth: 0,
  sourceHeight: 0,
  sourceGen: 0,
  mode: "exact",
  view: "split",
  bg: "checker",
  zoom: "fit",
  abort: null,
  lastRawSvg: "",
  lastCleanSvg: "",
  blobUrl: "",
  xmlRendered: false,
};

function revokeSvgBlob() {
  if (svgTraceState.blobUrl) {
    URL.revokeObjectURL(svgTraceState.blobUrl);
    svgTraceState.blobUrl = "";
  }
  if ($("svgTraceOutImg")) $("svgTraceOutImg").removeAttribute("src");
}

function abortActiveSvgTrace() {
  const prev = svgTraceState.abort;
  if (!prev) return;
  svgTraceState.abort = null;
  prev.abort();
  $("svgTraceProgress").hidden = true;
  $("svgTraceRunBtn").hidden = false;
  $("svgTraceStopBtn").hidden = true;
  $("svgTraceRunBtn").disabled = !svgTraceState.sourceDataUrl;
}

function syncTraceModeUI() {
  const model = selectedModel();
  const traceActive = isSvgTraceModel(model);
  if (!traceActive && svgTraceState.abort) {
    abortActiveSvgTrace();
  }
  $("chatPanel").classList.toggle("trace-mode", traceActive);
  $("svgTraceWorkspace").hidden = !traceActive;
  if (traceActive && model) {
    $("svgTraceModelBadge").textContent = model.id;
  }
  if ($("svgTraceRunBtn")) {
    $("svgTraceRunBtn").disabled = !svgTraceState.sourceDataUrl || Boolean(svgTraceState.abort);
  }
}

function setSvgTraceSource(dataUrl, name = "image.png") {
  abortActiveSvgTrace();
  const gen = ++svgTraceState.sourceGen;
  svgTraceState.sourceDataUrl = dataUrl;
  svgTraceState.sourceName = name || "image.png";
  svgTraceState.sourceWidth = 0;
  svgTraceState.sourceHeight = 0;
  svgTraceState.lastRawSvg = "";
  svgTraceState.lastCleanSvg = "";
  svgTraceState.xmlRendered = false;
  revokeSvgBlob();
  $("svgTraceEmptyPrompt").hidden = true;
  $("svgTraceSourceBar").hidden = false;
  $("svgTraceSourceThumb").src = dataUrl;
  $("svgTraceSourceName").textContent = svgTraceState.sourceName;
  $("svgTraceSourceInfo").textContent = "Loading dimensions…";
  $("svgTraceOrigImg").src = dataUrl;
  $("svgTraceResult").hidden = true;
  $("svgTraceXmlCode").textContent = "";
  $("svgTraceRunBtn").disabled = false;
  $("svgTraceError").hidden = true;

  const probe = new Image();
  probe.onload = () => {
    if (svgTraceState.sourceGen !== gen) return;
    svgTraceState.sourceWidth = probe.naturalWidth;
    svgTraceState.sourceHeight = probe.naturalHeight;
    $("svgTraceSourceInfo").textContent = `${probe.naturalWidth} × ${probe.naturalHeight} px`;
  };
  probe.onerror = () => {
    if (svgTraceState.sourceGen !== gen) return;
    $("svgTraceSourceInfo").textContent = "Unable to decode image preview";
  };
  probe.src = dataUrl;
}

function clearSvgTraceSource() {
  abortActiveSvgTrace();
  svgTraceState.sourceGen += 1;
  svgTraceState.sourceDataUrl = "";
  svgTraceState.sourceName = "image.png";
  svgTraceState.sourceWidth = 0;
  svgTraceState.sourceHeight = 0;
  svgTraceState.lastRawSvg = "";
  svgTraceState.lastCleanSvg = "";
  svgTraceState.xmlRendered = false;
  revokeSvgBlob();
  $("svgTraceEmptyPrompt").hidden = false;
  $("svgTraceSourceBar").hidden = true;
  $("svgTraceResult").hidden = true;
  $("svgTraceProgress").hidden = true;
  $("svgTraceError").hidden = true;
  $("svgTraceRunBtn").disabled = true;
  $("svgTraceXmlCode").textContent = "";
}

async function handleSvgTraceFile(file) {
  if (!file) return;
  if (!IMAGE_TYPES.includes(file.type)) {
    toast("Pick a PNG, JPEG, WebP, GIF, or BMP image", "err");
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    toast("Image is larger than 16 MB", "err");
    return;
  }
  const dataUrl = await readFileAsDataUrl(file);
  setSvgTraceSource(dataUrl, file.name || "pasted-image.png");
}

function applySvgTraceView() {
  const cmp = $("svgTraceCompare");
  const xmlWrap = $("svgTraceXmlWrap");
  cmp.dataset.view = svgTraceState.view;
  cmp.dataset.bg = svgTraceState.bg;
  cmp.dataset.zoom = svgTraceState.zoom;
  const isXml = svgTraceState.view === "xml";
  cmp.hidden = isXml;
  xmlWrap.hidden = !isXml;
  if (isXml && !svgTraceState.xmlRendered && svgTraceState.lastRawSvg) {
    $("svgTraceXmlCode").textContent = svgTraceState.lastRawSvg;
    svgTraceState.xmlRendered = true;
  }
  for (const btn of $("svgTraceViewSeg").querySelectorAll("button")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.svgView === svgTraceState.view));
  }
  for (const btn of $("svgTraceBgSeg").querySelectorAll("button")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.svgBg === svgTraceState.bg));
  }
  for (const btn of $("svgTraceZoomSeg").querySelectorAll("button")) {
    btn.setAttribute("aria-pressed", String(btn.dataset.svgZoom === svgTraceState.zoom));
  }
}

async function runSvgTrace() {
  const model = selectedModel();
  if (!model || !isSvgTraceModel(model)) {
    toast("Select an SVG trace model (Unlimited-SVG) first.", "err");
    return;
  }
  if (!svgTraceState.sourceDataUrl || svgTraceState.abort) return;

  const controller = new AbortController();
  const isCurrent = () => svgTraceState.abort === controller;
  svgTraceState.abort = controller;
  svgTraceState.lastRawSvg = "";
  svgTraceState.lastCleanSvg = "";
  svgTraceState.xmlRendered = false;
  revokeSvgBlob();
  $("svgTraceXmlCode").textContent = "";
  $("svgTraceError").hidden = true;
  $("svgTraceResult").hidden = true;
  $("svgTraceProgress").hidden = false;
  $("svgTraceProgLabel").textContent = "Encoding image (DeepEncoder)…";
  $("svgTraceProgStats").textContent = "0 tokens · 0 paths · 0.0 s";
  $("svgTraceRunBtn").hidden = true;
  $("svgTraceStopBtn").hidden = false;
  perfMon.begin();

  const maxTokens = Number($("svgTraceMaxTokens").value) || 16384;
  const temperature = svgTraceState.mode === "photo" ? 0.6 : 0.0;
  const startedAt = performance.now();
  let firstAt = 0;
  let deltas = 0;
  let pathCount = 0;
  let usage = null;
  let timings = null;
  let finishReason = null;
  const chunks = [];
  let rafId = 0;

  const paintProgress = () => {
    rafId = 0;
    if (!isCurrent()) return;
    const elapsed = ((performance.now() - startedAt) / 1000).toFixed(1);
    const rate = firstAt && deltas > 1 ? ` · ${(deltas / ((performance.now() - firstAt) / 1000)).toFixed(1)} tok/s` : "";
    $("svgTraceProgLabel").textContent = firstAt ? "Tracing SVG paths…" : "Encoding image (DeepEncoder)…";
    $("svgTraceProgStats").textContent = `${fmtInt(deltas)} tokens · ${fmtInt(pathCount)} paths · ${elapsed} s${rate}`;
  };
  const scheduleProgress = () => {
    if (!rafId && isCurrent()) rafId = requestAnimationFrame(paintProgress);
  };
  const liveTimer = setInterval(paintProgress, 250);

  try {
    const body = {
      model: model.id,
      messages: [
        {
          role: "user",
          content: [
            { type: "image_url", image_url: { url: svgTraceState.sourceDataUrl } },
            { type: "text", text: "SVG:" },
          ],
        },
      ],
      temperature,
      top_p: 1.0,
      top_k: 0,
      max_tokens: maxTokens,
      stream: true,
      stream_options: { include_usage: true },
    };
    const response = await api("/v1/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      const raw = await response.text().catch(() => "");
      let detail = raw.slice(0, 240);
      try { detail = JSON.parse(raw).error?.message ?? detail; } catch {}
      throw new Error(detail || `Server returned ${response.status}`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let done = false;
    while (!done) {
      const chunk = await reader.read();
      if (!isCurrent()) return;
      done = chunk.done;
      buffer += decoder.decode(chunk.value ?? new Uint8Array(), { stream: !done });
      buffer = readSsePayloads(buffer, (payload) => {
        if (payload === "[DONE]") return;
        let json;
        try { json = JSON.parse(payload); } catch { return; }
        if (json.error) throw new Error(json.error.message ?? JSON.stringify(json.error));
        if (json.usage) usage = json.usage;
        if (json.timings) timings = json.timings;
        const choice = json.choices?.[0];
        if (!choice) return;
        if (choice.finish_reason) finishReason = choice.finish_reason;
        const text = choice.delta?.content;
        if (typeof text === "string" && text.length) {
          chunks.push(text);
          if (!firstAt) firstAt = performance.now();
          deltas += 1;
          // O(delta) path/shape counter without reparsing the accumulated string.
          let idx = 0;
          while ((idx = text.indexOf("<path", idx)) !== -1) { pathCount += 1; idx += 5; }
          perfMon.delta();
          scheduleProgress();
        }
      }, done);
    }
    if (!isCurrent()) return;

    const rawOut = chunks.join("");
    const check = sanitizeSvgForPreview(rawOut);
    perfMon.finish(usage, timings, false);
    const totalSec = ((performance.now() - startedAt) / 1000).toFixed(2);
    const outToks = Number(usage?.completion_tokens ?? deltas);
    const tokSec = Number(timings?.predicted_per_second ?? 0) || (firstAt && outToks > 1 ? outToks / ((performance.now() - firstAt) / 1000) : 0);

    if (check.ok) {
      svgTraceState.lastRawSvg = check.rawSvg;
      svgTraceState.lastCleanSvg = check.svg;
      revokeSvgBlob();
      const blob = new Blob([check.svg], { type: "image/svg+xml;charset=utf-8" });
      svgTraceState.blobUrl = URL.createObjectURL(blob);
      $("svgTraceOutImg").src = svgTraceState.blobUrl;
      $("svgTraceMeta").textContent = `${fmtInt(check.elementCount)} elements · ${fmtInt(outToks)} tok · ${tokSec.toFixed(1)} tok/s · ${totalSec} s`;
      $("svgTraceResult").hidden = false;
      applySvgTraceView();
      if (finishReason === "length") {
        $("svgTraceError").textContent = "Trace hit max_tokens limit; increase Max tokens if details look clipped.";
        $("svgTraceError").hidden = false;
      }
    } else {
      svgTraceState.lastRawSvg = rawOut;
      svgTraceState.lastCleanSvg = "";
      revokeSvgBlob();
      $("svgTraceMeta").textContent = `${fmtInt(outToks)} tok · ${totalSec} s · incomplete XML`;
      $("svgTraceError").textContent = finishReason === "length"
        ? `SVG was truncated at max_tokens=${maxTokens}. Increase Max tokens and re-trace.`
        : `Preview unavailable: ${check.error}. Switch to Raw XML to inspect partial output.`;
      $("svgTraceError").hidden = false;
      svgTraceState.view = "xml";
      $("svgTraceResult").hidden = false;
      applySvgTraceView();
    }
  } catch (error) {
    if (!isCurrent()) return;
    perfMon.finish(usage, timings, true);
    if (controller.signal.aborted) {
      toast("SVG trace stopped", "ok");
    } else {
      $("svgTraceError").textContent = String(error.message ?? error);
      $("svgTraceError").hidden = false;
    }
  } finally {
    clearInterval(liveTimer);
    if (rafId) cancelAnimationFrame(rafId);
    if (isCurrent()) {
      svgTraceState.abort = null;
      $("svgTraceProgress").hidden = true;
      $("svgTraceRunBtn").hidden = false;
      $("svgTraceStopBtn").hidden = true;
      $("svgTraceRunBtn").disabled = !svgTraceState.sourceDataUrl;
      refreshModels();
    }
  }
}

/**
 * Called by Chat mode's "Trace to SVG" chip on an attached image: switches `#modelSelect` to the
 * available `svg_trace` model, loads the image into Trace Mode, and starts tracing immediately.
 */
function openTraceModeWithImage(dataUrl, name = "attached.png", autoStart = true) {
  const svgModel = findSvgTraceModel();
  if (!svgModel) {
    toast("No SVG trace model (Unlimited-SVG) is available on this server.", "err");
    return;
  }
  abortActiveSvgTrace();
  pickedModel = svgModel.id;
  $("modelSelect").value = svgModel.id;
  renderEffortOptions();
  renderModelStatus();
  syncPrefixCache();
  setSvgTraceSource(dataUrl, name);
  if (autoStart) runSvgTrace();
}

function setupSvgTraceWorkspace() {
  const dropzone = $("svgTraceDropzone");
  const fileInput = $("svgTraceFileInput");
  if (!dropzone || !fileInput) return;

  dropzone.addEventListener("click", (e) => {
    if (e.target.closest("button")) return;
    fileInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  $("svgTracePickAnother").onclick = () => fileInput.click();
  $("svgTraceClearBtn").onclick = clearSvgTraceSource;
  fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleSvgTraceFile(file).catch((err) => toast(String(err.message ?? err), "err"));
    e.target.value = "";
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleSvgTraceFile(file).catch((err) => toast(String(err.message ?? err), "err"));
  });
  document.addEventListener("paste", (e) => {
    if (!$("chatPanel").classList.contains("trace-mode")) return;
    const files = [...(e.clipboardData?.files ?? [])];
    if (!files.length && e.clipboardData?.items) {
      for (const item of e.clipboardData.items) {
        if (item.kind === "file") {
          const f = item.getAsFile?.();
          if (f) files.push(f);
        }
      }
    }
    if (files.length) {
      e.preventDefault();
      handleSvgTraceFile(files[0]).catch((err) => toast(String(err.message ?? err), "err"));
    }
  });

  $("svgTraceModeSeg").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-svg-mode]");
    if (!btn) return;
    svgTraceState.mode = btn.dataset.svgMode;
    for (const b of $("svgTraceModeSeg").querySelectorAll("button")) {
      b.setAttribute("aria-pressed", String(b.dataset.svgMode === svgTraceState.mode));
    }
  });
  $("svgTraceViewSeg").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-svg-view]");
    if (!btn) return;
    svgTraceState.view = btn.dataset.svgView;
    applySvgTraceView();
  });
  $("svgTraceBgSeg").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-svg-bg]");
    if (!btn) return;
    svgTraceState.bg = btn.dataset.svgBg;
    applySvgTraceView();
  });
  $("svgTraceZoomSeg").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-svg-zoom]");
    if (!btn) return;
    svgTraceState.zoom = btn.dataset.svgZoom;
    applySvgTraceView();
  });

  $("svgTraceRunBtn").onclick = runSvgTrace;
  $("svgTraceStopBtn").onclick = () => svgTraceState.abort?.abort();
  $("svgTraceCopyBtn").onclick = () => {
    const text = svgTraceState.lastRawSvg || svgTraceState.lastCleanSvg;
    if (text) copyText(text);
  };
  $("svgTraceDownloadBtn").onclick = () => {
    const text = svgTraceState.lastRawSvg || svgTraceState.lastCleanSvg;
    if (!text) return;
    const stem = svgTraceState.sourceName.replace(/\.[^.]+$/, "") || "trace";
    const blob = new Blob([text], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${stem}.svg`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
}
