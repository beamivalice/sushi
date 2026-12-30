/* ------------------------------------------------------------
   Markdown rendering (safe: built from DOM nodes, no innerHTML)
   ------------------------------------------------------------ */
function maskCodeSpans(src, codes) {
  // CommonMark code spans: a run of N backticks opens, the next run of exactly N backticks closes.
  // Content may span lines; a single space is stripped from each end when the span is not all spaces.
  let out = "";
  let i = 0;
  let unclosed = null;
  while (i < src.length) {
    if (src[i] !== "`") { out += src[i]; i += 1; continue; }
    let j = i;
    while (j < src.length && src[j] === "`") j += 1;
    const count = j - i;
    const closeAt = unclosed?.has(count) ? -1 : findClosingBackticks(src, j, count);
    if (closeAt === -1) {
      if (!unclosed) unclosed = new Set();
      unclosed.add(count);
      out += src.slice(i, j);
      i = j;
      continue;
    }
    let code = src.slice(j, closeAt);
    if (code.length > 1 && code[0] === " " && code[code.length - 1] === " " && code.trim() !== "") {
      code = code.slice(1, -1);
    }
    out += `\uE000${codes.push(code) - 1}\uE001`;
    i = closeAt + count;
  }
  return out;
}
function findClosingBackticks(src, from, count) {
  let k = from;
  while (k < src.length) {
    const pos = src.indexOf("`", k);
    if (pos === -1) return -1;
    let end = pos + 1;
    while (end < src.length && src[end] === "`") end += 1;
    if (end - pos === count) return pos;
    k = end;
  }
  return -1;
}
function normalizeMarkdownNewlines(text) {
  const s = String(text ?? "");
  // Real CRLF/CR from worker tool arguments and pasted text: normalize so block regexes see LF lines.
  // (A trailing CR otherwise makes `- item` fail LIST_ITEM and `# head` swallow following lines.)
  let out = s.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  // Literal backslash-n escapes (double-escaped JSON tool args, e.g. a worker session posting to
  // the board with escaped newlines) collapse the whole message into one paragraph. Unescape them
  // ONLY when the text carries no real newlines, does not look like a Windows path (`C:\new`),
  // and exhibits multi-line / block-markdown structure (`\n\n`, `\n# `, `\n- `, `\n1. `, `\n``` `),
  // and never inside fenced blocks or inline code spans.
  if (
    !out.includes("\n") &&
    /\\r\\n|\\n(?:\\n|\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s|```|>))/.test(out)
  ) {
    out = out.replace(/[\uE002\uE003]/g, "");
    const parts = [];
    let masked = "";
    let i = 0;
    let unclosed = null;
    while (i < out.length) {
      if (out[i] === "`") {
        let j = i;
        while (j < out.length && out[j] === "`") j += 1;
        const count = j - i;
        const closeAt = unclosed?.has(count) ? -1 : findClosingBackticks(out, j, count);
        if (closeAt !== -1) {
          masked += `\uE002${parts.push(out.slice(i, closeAt + count)) - 1}\uE003`;
          i = closeAt + count;
          continue;
        }
        if (count >= 3) {
          masked += `\uE002${parts.push(out.slice(i)) - 1}\uE003`;
          i = out.length;
          break;
        }
        if (!unclosed) unclosed = new Set();
        unclosed.add(count);
        masked += out.slice(i, j);
        i = j;
        continue;
      }
      const nextTick = out.indexOf("`", i);
      const seg = nextTick === -1 ? out.slice(i) : out.slice(i, nextTick);
      masked += seg.replace(/[A-Za-z]:\\[^\s`'"()]+/g, (m) => `\uE002${parts.push(m) - 1}\uE003`);
      i = nextTick === -1 ? out.length : nextTick;
    }
    out = masked.replace(/\\r\\n/g, "\n").replace(/\\n/g, "\n").replace(/\\r/g, "\n");
    out = out.replace(/\uE002(\d+)\uE003/g, (_, idx) => parts[Number(idx)]);
  }
  return out;
}
function inlineNodes(text, opts = null) {
  const fragment = document.createDocumentFragment();
  // Strip private-use sentinel codepoints before code-span masking so literal U+E000/U+E001 in transcripts
  // can never collide with placeholders or index past `codes`.
  const codes = [];
  const codeMasked = maskCodeSpans(String(text ?? "").replace(/[\uE000\uE001]/g, ""), codes);
  // TeX is shown as written: its backslashes and stars are not markdown.
  const masked = maskTex(codeMasked, codes)
    .replace(/\\([\\*_#+\-.!|>~])/g, (_, mark) => `\uE000${codes.push({ literal: mark }) - 1}\uE001`);
  inlineStyled(masked, fragment, codes, opts);
  return fragment;
}
function maskTex(text, codes) {
  const len = text.length;
  let out = "";
  let cursor = 0;
  let posDollar = text.indexOf("$$");
  let posParen = text.indexOf("\\(");
  let posBracket = text.indexOf("\\[");
  while (cursor < len) {
    if (posDollar !== -1 && posDollar < cursor) posDollar = text.indexOf("$$", cursor);
    if (posParen !== -1 && posParen < cursor) posParen = text.indexOf("\\(", cursor);
    if (posBracket !== -1 && posBracket < cursor) posBracket = text.indexOf("\\[", cursor);
    let next = -1;
    let kind = 0;
    if (posDollar !== -1 && (next === -1 || posDollar < next)) { next = posDollar; kind = 1; }
    if (posParen !== -1 && (next === -1 || posParen < next)) { next = posParen; kind = 2; }
    if (posBracket !== -1 && (next === -1 || posBracket < next)) { next = posBracket; kind = 3; }
    if (next === -1) {
      out += text.slice(cursor);
      break;
    }
    const closer = kind === 1 ? "$$" : kind === 2 ? "\\)" : "\\]";
    const closeAt = text.indexOf(closer, next + 3);
    if (closeAt === -1) {
      if (kind === 1) posDollar = -1;
      else if (kind === 2) posParen = -1;
      else posBracket = -1;
      continue;
    }
    out += text.slice(cursor, next);
    const end = closeAt + 2;
    out += `\uE000${codes.push({ literal: text.slice(next, end) }) - 1}\uE001`;
    cursor = end;
  }
  return out;
}
function unmaskLiteral(text, codes) {
  return text.replace(/\uE000(\d+)\uE001/g, (_, idx) => {
    const entry = codes[Number(idx)];
    if (typeof entry === "string") return "`" + entry + "`";
    if (entry && typeof entry.literal === "string") return entry.literal;
    return "";
  });
}
function isSafeHttpUrl(url) {
  return /^https?:\/\/[^\s\x00-\x1f\x7f]+$/i.test(url);
}
// A bare address becomes a link; sentence punctuation and an unmatched closing parenthesis stay outside it.
function linkedText(text, host) {
  let cursor = 0;
  for (const match of text.matchAll(/https?:\/\/[^\s<>*]+/g)) {
    const raw = match[0];
    let end = raw.length;
    let excessClose = 0;
    for (let i = 0; i < end; i += 1) {
      const ch = raw[i];
      if (ch === "(") excessClose -= 1;
      else if (ch === ")") excessClose += 1;
    }
    while (end > 0) {
      const last = raw[end - 1];
      if (/[.,;:!?'"_~]/.test(last)) {
        end -= 1;
      } else if (last === ")" && excessClose > 0) {
        end -= 1;
        excessClose -= 1;
      } else {
        break;
      }
    }
    const url = raw.slice(0, end);
    if (url.length <= 8) continue;
    if (match.index > cursor) host.appendChild(document.createTextNode(text.slice(cursor, match.index)));
    const anchor = el("a", null, url);
    anchor.href = url;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";
    host.appendChild(anchor);
    cursor = match.index + url.length;
  }
  if (cursor < text.length) host.appendChild(document.createTextNode(text.slice(cursor)));
}
function inlineText(text, host, codes, linkify = true) {
  text.split(/\uE000(\d+)\uE001/).forEach((part, index) => {
    if (index % 2 === 1) {
      const code = codes[Number(part)];
      if (typeof code === "string") host.appendChild(el("code", null, code));
      else if (code && typeof code.literal === "string") host.appendChild(document.createTextNode(code.literal));
    }
    else if (part) linkify ? linkedText(part, host) : host.appendChild(document.createTextNode(part));
  });
}
function inlineStyled(text, host, codes, opts = null) {
  const len = text.length;
  let cursor = 0;
  let scan = 0;
  while (scan < len) {
    let open = text.indexOf("[", scan);
    if (open === -1) break;
    const close = text.indexOf("]", open + 1);
    if (close === -1) break;
    if (text[close + 1] !== "(") {
      scan = close + 1;
      continue;
    }
    const innerOpen = text.lastIndexOf("[", close - 1);
    if (innerOpen > open) open = innerOpen;
    const urlStart = close + 2;
    const scheme = text.slice(urlStart, urlStart + 8).toLowerCase();
    const isHttp = scheme.startsWith("https://") || scheme.startsWith("http://");
    if (!isHttp) {
      scan = close + 2;
      continue;
    }
    let i = urlStart;
    let inParen = false;
    let urlEnd = -1;
    while (i < len) {
      const ch = text[i];
      if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r" || ch === "\f" || ch === "\v") break;
      if (ch === "(") {
        if (inParen) break;
        inParen = true;
      } else if (ch === ")") {
        if (inParen) inParen = false;
        else { urlEnd = i; break; }
      }
      i += 1;
    }
    if (urlEnd === -1) {
      if (i === len) break;
      scan = close + 2;
      continue;
    }
    const rawUrl = text.slice(urlStart, urlEnd);
    const url = unmaskLiteral(rawUrl, codes);
    if (!isSafeHttpUrl(url)) {
      scan = close + 2;
      continue;
    }
    const isImage = open > cursor && text[open - 1] === "!";
    const matchStart = isImage ? open - 1 : open;
    const label = text.slice(open + 1, close);
    if (matchStart > cursor) inlineStrike(text.slice(cursor, matchStart), host, codes);
    if (isImage && opts?.allowImages !== false) host.appendChild(remoteImageNode(url, unmaskLiteral(label, codes)));
    else {
      const anchor = el("a");
      if (label) inlineText(label, anchor, codes, false);
      else anchor.textContent = url;
      anchor.href = url;
      anchor.target = "_blank";
      anchor.rel = "noopener noreferrer";
      host.appendChild(anchor);
    }
    cursor = urlEnd + 1;
    scan = cursor;
  }
  if (cursor < len) inlineStrike(text.slice(cursor), host, codes);
}
function inlineStrike(text, host, codes) {
  const strikeRe = /~~(?=\S)([^~]*[^~\s])~~/g;
  let cursor = 0;
  let match;
  while ((match = strikeRe.exec(text)) !== null) {
    if (match.index > cursor) inlineEmphasis(text.slice(cursor, match.index), host, codes);
    const del = el("del");
    inlineEmphasis(match[1], del, codes);
    host.appendChild(del);
    cursor = match.index + match[0].length;
  }
  if (cursor < text.length) inlineEmphasis(text.slice(cursor), host, codes);
}
const OUTBOUND_HOST_ALLOWLIST = [];
function isOutboundUrl(src) {
  return typeof src === "string" && (/^https?:\/\//i.test(src) || src.includes("://"));
}
/* Outbound-URL exfiltration gate (mirrors repl_tools.outboundUrlNeedsApproval): once local files have been
   read in the session, ANY non-allowlisted outbound host requires explicit per-call confirmation (loopback
   stays clean of the external-exfiltration prompt and is refused by the SSRF check before connecting). */
function outboundUrlHost(url) {
  if (typeof url !== "string" || !url) return "";
  const sent = url.split(/[?#]/, 1)[0];
  const schemeAt = sent.indexOf("://");
  const rest = schemeAt >= 0 ? sent.slice(schemeAt + 3) : sent;
  const slashAt = rest.indexOf("/");
  const authority = slashAt >= 0 ? rest.slice(0, slashAt) : rest;
  if (!authority || /[@\\\x00-\x20\x7f]/.test(authority)) return "";
  let hostRaw;
  if (authority.startsWith("[")) {
    const closeAt = authority.indexOf("]");
    if (closeAt < 0 || (closeAt + 1 < authority.length && authority[closeAt + 1] !== ":")) return "";
    hostRaw = authority.slice(1, closeAt);
  } else {
    if (/[\[\]]/.test(authority)) return "";
    const colonAt = authority.indexOf(":");
    if (colonAt >= 0 && authority.indexOf(":", colonAt + 1) >= 0) return "";
    hostRaw = colonAt >= 0 ? authority.slice(0, colonAt) : authority;
  }
  return hostRaw.replace(/\.+$/, "");
}
function outboundHostAllowlisted(host, allowlist = OUTBOUND_HOST_ALLOWLIST) {
  const h = String(host || "").replace(/\.+$/, "").toLowerCase();
  if (!h) return false;
  if (h === "localhost" || h.endsWith(".localhost")) return true;
  if (/^127(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}$/.test(h)) return true;
  if (h === "::1" || h === "0:0:0:0:0:0:0:1" || /^::ffff:127(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}$/.test(h)) return true;
  return Array.isArray(allowlist) && allowlist.some((e) => String(e || "").replace(/\.+$/, "").toLowerCase() === h);
}
function webOutboundNeedsApproval(url, allowlist = OUTBOUND_HOST_ALLOWLIST) {
  if (typeof url !== "string" || !url) return false;
  const host = outboundUrlHost(url);
  if (!host) return true;
  return !outboundHostAllowlisted(host, allowlist);
}
const imagePreviewCache = new Map();
const IMAGE_PREVIEW_CACHE_MAX = 256;
const IMAGE_PREVIEW_CACHE_MAX_BYTES = 24 * 1024 * 1024;
let imagePreviewCacheBytes = 0;
function evictImagePreviewCache(keepKey = null) {
  if (imagePreviewCache.size === 0) {
    imagePreviewCacheBytes = 0;
    return;
  }
  for (const [k, v] of imagePreviewCache) {
    if (imagePreviewCache.size <= IMAGE_PREVIEW_CACHE_MAX && imagePreviewCacheBytes <= IMAGE_PREVIEW_CACHE_MAX_BYTES) break;
    if (k === keepKey) continue;
    imagePreviewCache.delete(k);
    imagePreviewCacheBytes = Math.max(0, imagePreviewCacheBytes - (v?.bytes || 0));
  }
}
function remoteImageNode(url, alt) {
  const host = el("span", "markdown-image");
  const anchor = el("a", "image-source", alt || "Image source");
  anchor.href = url;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  const image = el("img", "chat-image");
  image.alt = alt || "Online image";
  image.hidden = true;
  host.append(image, anchor);
  let retryBtn = null;
  const showFailed = () => {
    anchor.textContent = `${alt || "Image"} — preview unavailable (open source)`;
    if (!retryBtn) {
      retryBtn = el("button", "btn sm", "Retry preview");
      retryBtn.type = "button";
      retryBtn.onclick = () => {
        retryBtn.remove?.();
        retryBtn = null;
        anchor.textContent = alt || "Image source";
        const cur = imagePreviewCache.get(url);
        if (cur?.failed) {
          imagePreviewCacheBytes = Math.max(0, imagePreviewCacheBytes - (cur.bytes || 0));
          imagePreviewCache.delete(url);
        }
        loadPreview();
      };
      host.append(retryBtn);
    }
  };
  // Fetch through the public-address-checked tool bridge, never a model-selected browser src.
  const loadPreview = () => {
    if (imagePreviewCache.size === 0) imagePreviewCacheBytes = 0;
    let entry = imagePreviewCache.get(url);
    if (entry) {
      // Refresh LRU order on cache hit.
      imagePreviewCache.delete(url);
      imagePreviewCache.set(url, entry);
      if (entry.failed) {
        showFailed();
        return;
      }
      if (typeof entry.data === "string") {
        image.src = entry.data;
        image.hidden = false;
        return;
      }
    } else {
      const inflight = { bytes: 0, promise: null };
      inflight.promise = callResearchTools({ name: "view_image", arguments: JSON.stringify({ path_or_url: url }), vision: true })
        .then((result) => {
          if (!/^data:image\/(png|jpeg|webp|gif|bmp);base64,/.test(result.image || "")) throw new Error(result.text || "Image unavailable");
          const data = result.image;
          if (imagePreviewCache.get(url) === inflight) {
            imagePreviewCache.delete(url);
            const size = data.length;
            if (size <= IMAGE_PREVIEW_CACHE_MAX_BYTES) {
              imagePreviewCache.set(url, { data, bytes: size });
              imagePreviewCacheBytes += size;
              evictImagePreviewCache(url);
            }
          }
          return data;
        })
        .catch((error) => {
          if (imagePreviewCache.get(url) === inflight) {
            imagePreviewCache.delete(url);
            imagePreviewCache.set(url, { failed: true, bytes: 0 });
          }
          throw error;
        });
      entry = inflight;
      imagePreviewCache.set(url, entry);
      evictImagePreviewCache(url);
    }
    entry.promise.then((data) => {
      image.src = data;
      image.hidden = false;
    }).catch(showFailed);
  };
  if (typeof chatHasFileContent === "function" && chatHasFileContent() && webOutboundNeedsApproval(url)) {
    const btn = el("button", "btn sm", "Load preview");
    btn.type = "button";
    btn.onclick = () => { btn.remove(); loadPreview(); };
    host.append(btn);
    return host;
  }
  loadPreview();
  return host;
}
function sanitizedSvgSource(code) {
  if (code.length > 256 * 1024) throw new Error("SVG is too large to preview");
  if (!window.DOMPurify?.isSupported) throw new Error("SVG sanitizer is unavailable");
  const fragment = DOMPurify.sanitize(code, {
    USE_PROFILES: { svg: true, svgFilters: true },
    FORBID_TAGS: ["style", "foreignObject", "image", "feImage", "a", "animate", "animateMotion", "animateTransform", "set"],
    FORBID_ATTR: ["style"], ALLOW_DATA_ATTR: false, RETURN_DOM_FRAGMENT: true,
  });
  const svg = fragment.firstElementChild;
  if (fragment.children.length !== 1 || svg?.localName !== "svg") throw new Error("No SVG to render");
  // DOMPurify removes active content; also forbid external SVG resource references.
  for (const node of [svg, ...svg.querySelectorAll("*")]) {
    for (const attr of [...node.attributes]) {
      if ((/^(href|xlink:href)$/i.test(attr.name) && !/^#[\w:.-]+$/.test(attr.value)) ||
          (/url\s*\(/i.test(attr.value) && !/^url\(\s*["']?#[\w:.-]+["']?\s*\)$/i.test(attr.value))) node.removeAttribute(attr.name);
    }
  }
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(svg))}`;
}
function inlineEmphasis(text, host, codes) {
  // A delimiter opens before a non-space and closes after one, so the stars of `2 * 3 * 4` stay text.
  // Underscore emphasis follows CommonMark intraword rules: `foo_bar_baz` / `MAX_DOM_MESSAGES` stay literal,
  // while `_word_` / `__bold__` at word boundaries emphasize. `*`/`**` may open intraword (e.g. `a**b**c`).
  const boldRe = /\*\*\*(?=\S)([^*]*[^*\s])\*\*\*|\*\*(?=\S)([^*]*[^*\s])\*\*|(?<![A-Za-z0-9_])__(?=\S)([^_]*[^_\s])__(?![A-Za-z0-9_])/g;
  let cursor = 0;
  let match;
  while ((match = boldRe.exec(text)) !== null) {
    if (match.index > cursor) inlineItalic(text.slice(cursor, match.index), host, codes);
    const bold = el("strong");
    inlineItalic(match[1] ?? match[2] ?? match[3], bold, codes);
    if (match[1] === undefined) host.appendChild(bold);
    else host.appendChild(el("em")).appendChild(bold);
    cursor = match.index + match[0].length;
  }
  if (cursor < text.length) inlineItalic(text.slice(cursor), host, codes);
}
function inlineItalic(text, host, codes) {
  const italicRe = /(^|[^*])\*(?=[^\s*])([^*\n]*[^*\s])\*|(?<![A-Za-z0-9_])_(?=\S)([^_\n]*[^_\s])_(?![A-Za-z0-9_])/g;
  let cursor = 0;
  let match;
  while ((match = italicRe.exec(text)) !== null) {
    // Star branch captures a leading guard in group 1; the underscore branch has no guard (lookbehind instead).
    const start = match[1] !== undefined ? match.index + match[1].length : match.index;
    const inner = match[2] ?? match[3];
    const wholeLen = match[0].length - (match[1] !== undefined ? match[1].length : 0);
    if (start > cursor) inlineText(text.slice(cursor, start), host, codes);
    const em = el("em");
    inlineText(inner, em, codes);
    host.appendChild(em);
    cursor = start + wholeLen;
  }
  if (cursor < text.length) inlineText(text.slice(cursor), host, codes);
}
function tableCells(line) {
  const trimmed = line.trim();
  if (!trimmed.includes("|")) return null;
  const bounded = trimmed.startsWith("|") && trimmed.endsWith("|");
  const source = bounded ? trimmed.slice(1, -1) : trimmed;
  // A pipe splits a cell unless it sits in a code span or is written \|.
  const cells = [];
  let cell = "";
  let codeTicks = 0;
  let unclosed = null;
  for (let i = 0; i < source.length; i += 1) {
    const char = source[i];
    if (char === "\\" && source[i + 1] === "|") {
      cell += "|";
      i += 1;
    } else if (char === "|" && codeTicks === 0) {
      cells.push(cell.trim());
      cell = "";
    } else if (char === "`") {
      let end = i + 1;
      while (end < source.length && source[end] === "`") end += 1;
      const runLen = end - i;
      if (codeTicks === 0) {
        if (!unclosed?.has(runLen)) {
          if (findClosingBackticks(source, end, runLen) !== -1) codeTicks = runLen;
          else {
            if (!unclosed) unclosed = new Set();
            unclosed.add(runLen);
          }
        }
      } else if (runLen === codeTicks) {
        codeTicks = 0;
      }
      cell += source.slice(i, end);
      i = end - 1;
    } else {
      cell += char;
    }
  }
  cells.push(cell.trim());
  return cells.length >= 2 ? cells : null;
}
const tableAlign = (cell) => (cell.startsWith(":") ? (cell.endsWith(":") ? "center" : "left") : cell.endsWith(":") ? "right" : "");
function isTableSeparator(line) {
  const cells = tableCells(line);
  return Boolean(cells && cells.every((cell) => /^:?-+:?$/.test(cell)));
}
function codeBlockNode(lang, code) {
  const block = el("div", "code-block");
  const head = el("div", "cb-head");
  head.appendChild(el("span", null, lang || "code"));
  const actions = el("span", "cb-actions");
  const pre = el("pre");
  const codeEl = el("code", null, code);
  pre.appendChild(codeEl);
  const copy = el("button", "icon-btn");
  copy.setAttribute("aria-label", "Copy code");
  copy.title = "Copy";
  copy.appendChild(icon("copy", 13));
  copy.onclick = () => copyText(codeEl.textContent);
  actions.appendChild(copy);
  let preview = null;
  if (/^(svg|xml)$/i.test(lang || "") || /^\s*<svg[\s>]/i.test(code)) {
    preview = el("div", "svg-preview");
    const display = el("button", "btn sm", "Render SVG");
    display.setAttribute("aria-expanded", "false");
    display.onclick = () => {
      if (!preview.firstChild) {
        try {
          const img = el("img");
          img.alt = "Sanitized SVG preview";
          img.src = sanitizedSvgSource(codeEl.textContent);
          preview.appendChild(img);
        } catch (error) {
          preview.appendChild(el("p", "msg-note", error.message));
        }
      }
      const open = preview.classList.toggle("open");
      display.textContent = open ? "Hide SVG" : "Render SVG";
      display.setAttribute("aria-expanded", String(open));
    };
    actions.appendChild(display);
  }
  head.appendChild(actions);
  block.append(head, pre);
  if (preview) block.appendChild(preview);
  return block;
}
// A fence opens with three or more backticks or tildes and an optional info string; it closes on the same mark, at least as long.
const FENCE_OPEN = /^(\s*)(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/;
function readFence(lines, start, open) {
  const [, indent, marks, lang] = open;
  const closer = new RegExp(`^\\s*\\${marks[0]}{${marks.length},}\\s*$`);
  const strip = new RegExp(`^\\s{0,${indent.length}}`);
  const code = [];
  let index = start + 1;
  while (index < lines.length && !closer.test(lines[index])) {
    code.push(lines[index].replace(strip, ""));
    index += 1;
  }
  return { node: codeBlockNode(lang, code.join("\n")), next: index + 1 };
}
const LIST_ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
function indentOf(line) {
  let n = 0;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line.charCodeAt(i);
    if (ch === 32) n += 1;
    else if (ch === 9) n += 4;
    else break;
  }
  return n;
}
const isDeep = (line) => line.startsWith("    ") || line[0] === "\t";
const MAX_LIST_DEPTH = 32;
// A list's items sit at the indent of its first; a deeper item opens a list inside the item above it, up to MAX_LIST_DEPTH.
function readList(lines, start, parentIndent, depth = 0, opts = null) {
  const first = lines[start].match(LIST_ITEM);
  const base = indentOf(lines[start]);
  const ordered = /\d/.test(first[2]);
  const list = el(ordered ? "ol" : "ul");
  if (ordered && parseInt(first[2], 10) > 1) list.start = parseInt(first[2], 10);
  let index = start;
  while (index < lines.length) {
    const itemMatch = lines[index].match(LIST_ITEM);
    const indent = indentOf(lines[index]);
    if (!itemMatch || indent <= parentIndent || indent >= base + 2 || /\d/.test(itemMatch[2]) !== ordered) break;
    const item = el("li");
    const task = itemMatch[3].match(/^\[([ xX])\]\s+(.*)$/);
    if (task) {
      const box = el("input");
      box.type = "checkbox";
      box.disabled = true;
      box.checked = task[1] !== " ";
      box.setAttribute("aria-label", box.checked ? "done" : "not done");
      item.className = "task";
      item.appendChild(box);
    }
    item.appendChild(inlineNodes(task ? task[2] : itemMatch[3], opts));
    index += 1;
    // Blank lines stay inside the item only when a nested fence or list resumes after them; other indented text ends it.
    for (;;) {
      let at = index;
      while (at < lines.length && !lines[at].trim()) at += 1;
      if (at >= lines.length || indentOf(lines[at]) < base + 2) break;
      if (at > index && !FENCE_OPEN.test(lines[at]) && !LIST_ITEM.test(lines[at])) break;
      index = at;
      const next = lines[index];
      const fence = next.match(FENCE_OPEN);
      if (fence) {
        const block = readFence(lines, index, fence);
        item.appendChild(block.node);
        index = block.next;
      } else if (LIST_ITEM.test(next) && depth < MAX_LIST_DEPTH) {
        const block = readList(lines, index, base, depth + 1, opts);
        item.appendChild(block.node);
        index = block.next;
      } else {
        item.appendChild(document.createTextNode(" "));
        item.appendChild(inlineNodes(next.trim(), opts));
        index += 1;
      }
    }
    list.appendChild(item);
  }
  return { node: list, next: index };
}
const MAX_QUOTE_DEPTH = 16;
function renderMarkdown(text, opts = null) {
  const root = document.createDocumentFragment();
  const stack = [{ host: root, lines: normalizeMarkdownNewlines(text).split("\n"), index: 0, quoteDepth: 0 }];
  while (stack.length) {
    const frame = stack[stack.length - 1];
    const { host, lines, quoteDepth } = frame;
    if (frame.index >= lines.length) { stack.pop(); continue; }
    let index = frame.index;
    const line = lines[index];
    const fence = line.match(FENCE_OPEN);
    if (fence) {
      const block = readFence(lines, index, fence);
      host.appendChild(block.node);
      frame.index = block.next;
      continue;
    }
    // Four spaces or a tab open an indented code block; it runs through blank lines until a less-indented line.
    if (isDeep(line) && line.trim()) {
      const code = [];
      let end = index;
      while (index < lines.length) {
        const row = lines[index];
        const deep = isDeep(row);
        if (row.trim() && !deep) break;
        code.push(deep ? row.slice(row[0] === "\t" ? 1 : 4) : "");
        index += 1;
        if (row.trim()) end = index;
      }
      host.appendChild(codeBlockNode("", code.slice(0, end - frame.index).join("\n")));
      frame.index = index;
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const node = el(`h${Math.min(4, heading[1].length)}`);
      node.appendChild(inlineNodes(heading[2], opts));
      host.appendChild(node);
      frame.index = index + 1;
      continue;
    }
    const underline = lines[index + 1]?.match(/^ {0,3}(=+|-+)\s*$/);
    if (underline && line.trim() && !LIST_ITEM.test(line) && !/^>/.test(line) && !tableCells(line)) {
      const node = el(underline[1][0] === "=" ? "h1" : "h2");
      node.appendChild(inlineNodes(line.trim(), opts));
      host.appendChild(node);
      frame.index = index + 2;
      continue;
    }
    if (/^\s*([-*_])\s*\1\s*\1[\s\-*_]*$/.test(line) && line.trim().length >= 3) {
      host.appendChild(el("hr"));
      frame.index = index + 1;
      continue;
    }
    if (/^>\s?/.test(line)) {
      const quoted = [];
      while (index < lines.length && /^>\s?/.test(lines[index])) {
        quoted.push(lines[index].replace(/^>\s?/, ""));
        index += 1;
      }
      frame.index = index;
      if (quoteDepth < MAX_QUOTE_DEPTH) {
        const quote = el("blockquote");
        host.appendChild(quote);
        stack.push({ host: quote, lines: quoted, index: 0, quoteDepth: quoteDepth + 1 });
      } else {
        stack.push({ host, lines: quoted.map((q) => q.replace(/^(?:>\s?)+/, "")), index: 0, quoteDepth });
      }
      continue;
    }
    const headerCells = tableCells(line);
    const sepCells = headerCells && index + 1 < lines.length ? tableCells(lines[index + 1]) : null;
    if (headerCells && sepCells && sepCells.every((cell) => /^:?-+:?$/.test(cell))) {
      const aligns = sepCells.map(tableAlign);
      index += 2;
      const rows = [];
      while (index < lines.length) {
        const rowCells = tableCells(lines[index]);
        if (!rowCells) break;
        rows.push(rowCells);
        index += 1;
      }
      const wrap = el("div", "table-wrap");
      const table = el("table");
      const thead = el("thead");
      const headRow = el("tr");
      for (const cell of headerCells) {
        const th = el("th");
        th.style.textAlign = aligns[headRow.children.length];
        th.appendChild(inlineNodes(cell, opts));
        headRow.appendChild(th);
      }
      thead.appendChild(headRow);
      const tbody = el("tbody");
      for (const cells of rows) {
        const tr = el("tr");
        for (let cellIndex = 0; cellIndex < headerCells.length; cellIndex += 1) {
          const td = el("td");
          td.style.textAlign = aligns[cellIndex];
          td.appendChild(inlineNodes(cells[cellIndex] ?? "", opts));
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      table.append(thead, tbody);
      wrap.appendChild(table);
      host.appendChild(wrap);
      frame.index = index;
      continue;
    }
    if (LIST_ITEM.test(line)) {
      const block = readList(lines, index, -1, 0, opts);
      host.appendChild(block.node);
      frame.index = block.next;
      continue;
    }
    if (!line.trim()) {
      frame.index = index + 1;
      continue;
    }
    const paragraph = [];
    while (
      index < lines.length &&
      lines[index].trim() &&
      !FENCE_OPEN.test(lines[index]) &&
      !/^#{1,6}\s/.test(lines[index]) &&
      !/^>\s?/.test(lines[index]) &&
      // Four-space indented lists and tables continue the paragraph instead of interrupting it.
      (isDeep(lines[index]) || (!lines[index].match(/^(\s*)([-*+]|\d+[.)])\s+/) &&
      !(index + 1 < lines.length && lines[index].includes("|") && lines[index + 1].includes("|") && tableCells(lines[index]) && isTableSeparator(lines[index + 1]))))
    ) {
      paragraph.push(lines[index]);
      index += 1;
    }
    if (paragraph.length > 0) {
      const node = el("p");
      node.appendChild(inlineNodes(paragraph.join("\n"), opts));
      host.appendChild(node);
    } else {
      index += 1;
    }
    frame.index = index;
  }
  return root;
}
