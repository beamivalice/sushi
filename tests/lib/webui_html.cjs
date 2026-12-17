// sushi-test: tier=lib
'use strict';
// Assemble the single-page Web UI HTML from src/webui/manifest.json.
// Matches build/webui_gen.zig's build-time assembly byte-for-byte (verified by tests/test_webui.sh).
const fs = require('node:fs');
const path = require('node:path');

const WEBUI_DIR = path.resolve(__dirname, '../../src/webui');
const MANIFEST_PATH = path.join(WEBUI_DIR, 'manifest.json');

function readWebuiManifest() {
  return JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));
}

function isAsciiSpace(ch) {
  return ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n';
}

function trimSpacesEnds(line) {
  let s = 0;
  let e = line.length;
  while (s < e && (line[s] === ' ' || line[s] === '\t' || line[s] === '\r')) s += 1;
  while (e > s && (line[e - 1] === ' ' || line[e - 1] === '\t' || line[e - 1] === '\r')) e -= 1;
  return line.slice(s, e);
}

function trimStartSpaces(line) {
  let s = 0;
  while (s < line.length && (line[s] === ' ' || line[s] === '\t' || line[s] === '\r')) s += 1;
  return line.slice(s);
}

// Lossless CSS trimmer — must match `trimCss` in `build/webui_gen.zig` byte-for-byte.
function trimCss(src) {
  const parts = [];
  let quote = '';
  let i = 0;
  let lastCh = '';
  const push = (s) => {
    if (!s) return;
    parts.push(s);
    lastCh = s[s.length - 1];
  };
  while (i < src.length) {
    const c = src[i];
    if (quote) {
      if (c === '\\' && i + 1 < src.length) {
        push(src.slice(i, i + 2));
        i += 2;
        continue;
      }
      push(c);
      if (c === quote) quote = '';
      i += 1;
      continue;
    }
    if (c === '"' || c === "'") {
      quote = c;
      push(c);
      i += 1;
      continue;
    }
    if (c === '/' && i + 1 < src.length && src[i + 1] === '*') {
      let hadNl = false;
      const prevNonWs = lastCh !== '' && !isAsciiSpace(lastCh);
      let j = i + 2;
      while (j + 1 < src.length && !(src[j] === '*' && src[j + 1] === '/')) {
        if (src[j] === '\n') hadNl = true;
        j += 1;
      }
      i = j + 1 < src.length ? j + 2 : src.length;
      if (hadNl) {
        push('\n');
      } else if (prevNonWs && i < src.length && !isAsciiSpace(src[i])) {
        push(' ');
      }
      continue;
    }
    push(c);
    i += 1;
  }
  const stripped = parts.join('');
  const out = [];
  for (const line of stripped.split('\n')) {
    const trimmed = trimSpacesEnds(line);
    if (!trimmed) continue;
    const lineOut = [];
    let lq = '';
    let pendingSpace = false;
    let afterPunct = false;
    let k = 0;
    while (k < trimmed.length) {
      const c = trimmed[k];
      if (lq) {
        if (c === '\\' && k + 1 < trimmed.length) {
          lineOut.push(trimmed.slice(k, k + 2));
          k += 2;
          continue;
        }
        lineOut.push(c);
        if (c === lq) lq = '';
        k += 1;
        continue;
      }
      if (c === ' ' || c === '\t') {
        if (!afterPunct && lineOut.length > 0) pendingSpace = true;
        k += 1;
        continue;
      }
      if (c === '{' || c === '}' || c === ';' || c === ',') {
        pendingSpace = false;
        if (c === '}' && lineOut.length > 0 && lineOut[lineOut.length - 1] === ';') {
          lineOut.pop();
        }
        lineOut.push(c);
        afterPunct = true;
        k += 1;
        continue;
      }
      if (pendingSpace && !afterPunct && lineOut.length > 0) lineOut.push(' ');
      pendingSpace = false;
      afterPunct = false;
      if (c === '"' || c === "'") lq = c;
      lineOut.push(c);
      k += 1;
    }
    out.push(lineOut.join(''), '\n');
  }
  return out.join('');
}

const RAW_HTML_TAGS = ['script', 'style', 'pre', 'textarea'];

function startsWithIgnoreCaseAt(src, pos, needle) {
  if (pos + needle.length > src.length) return false;
  return src.slice(pos, pos + needle.length).toLowerCase() === needle;
}

function matchOpenRawTag(src, pos) {
  if (pos + 2 >= src.length || src[pos] !== '<') return null;
  for (const tag of RAW_HTML_TAGS) {
    if (!startsWithIgnoreCaseAt(src, pos + 1, tag)) continue;
    const after = pos + 1 + tag.length;
    if (after >= src.length) continue;
    const ch = src[after];
    if (!isAsciiSpace(ch) && ch !== '>' && ch !== '/') continue;
    let j = after;
    let q = '';
    while (j < src.length) {
      const c = src[j];
      if (q) {
        if (c === q) q = '';
      } else if (c === '"' || c === "'") {
        q = c;
      } else if (c === '>') {
        break;
      }
      j += 1;
    }
    if (j >= src.length) return null;
    let k = j;
    while (k > after && isAsciiSpace(src[k - 1])) k -= 1;
    if (k > after && src[k - 1] === '/') return null;
    return { tag, end: j + 1 };
  }
  return null;
}

function findCloseRawTag(src, start, tag) {
  for (let i = start; i + 2 + tag.length < src.length; i += 1) {
    if (src[i] === '<' && src[i + 1] === '/' && startsWithIgnoreCaseAt(src, i + 2, tag)) {
      let after = i + 2 + tag.length;
      while (after < src.length && isAsciiSpace(src[after])) after += 1;
      if (after < src.length && src[after] === '>') return after + 1;
    }
  }
  return null;
}

// Lossless HTML trimmer — must match `trimHtml` in `build/webui_gen.zig` byte-for-byte.
function trimHtml(src) {
  const out = [];
  let lineBuf = '';
  let i = 0;
  while (i < src.length) {
    if (src.startsWith('<!--', i)) {
      const end = src.indexOf('-->', i + 4);
      i = end >= 0 ? end + 3 : src.length;
      continue;
    }
    if (src[i] === '<') {
      const open = matchOpenRawTag(src, i);
      if (open) {
        const closeEnd = findCloseRawTag(src, open.end, open.tag) ?? src.length;
        const block = src.slice(i, closeEnd);
        if (block.includes('\n')) {
          if (trimSpacesEnds(lineBuf).length > 0) {
            out.push(trimStartSpaces(lineBuf));
          }
          lineBuf = '';
          out.push(block);
          if (closeEnd < src.length && src[closeEnd] === '\n') {
            out.push('\n');
            i = closeEnd + 1;
          } else if (closeEnd + 1 < src.length && src[closeEnd] === '\r' && src[closeEnd + 1] === '\n') {
            out.push('\n');
            i = closeEnd + 2;
          } else {
            i = closeEnd;
          }
          continue;
        }
        lineBuf += block;
        i = closeEnd;
        continue;
      }
    }
    if (src[i] === '\n') {
      const trimmed = trimSpacesEnds(lineBuf);
      if (trimmed.length > 0) out.push(trimmed, '\n');
      lineBuf = '';
      i += 1;
      continue;
    }
    lineBuf += src[i];
    i += 1;
  }
  const tail = trimSpacesEnds(lineBuf);
  if (tail.length > 0) out.push(tail, '\n');
  return out.join('');
}

const REGEX_PREFIX_KEYWORDS = new Set([
  'return', 'case', 'throw', 'in', 'of', 'typeof', 'void',
  'delete', 'new', 'else', 'do', 'yield', 'await',
]);

function isJsIdentStart(c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c === '_' || c === '$';
}

function isJsIdentCont(c) {
  return isJsIdentStart(c) || (c >= '0' && c <= '9');
}

// Lossless JS trimmer — must match `trimJs` in `build/webui_gen.zig` byte-for-byte.
function trimJs(src) {
  const out = [];
  const tmplBraces = [];
  let inBlock = false;
  let inTmpl = false;
  let quote = '';
  let prevIsExprStart = true;

  let pos = 0;
  while (pos < src.length) {
    const nl = src.indexOf('\n', pos);
    const lineEnd = nl >= 0 ? nl + 1 : src.length;

    let emitPos = pos;
    if (!inBlock && !inTmpl && !quote) {
      let s = pos;
      while (s < lineEnd && (src[s] === ' ' || src[s] === '\t')) s += 1;
      if (s === lineEnd || src[s] === '\n' || (src[s] === '\r' && s + 1 < lineEnd && src[s + 1] === '\n')) {
        pos = lineEnd;
        continue;
      }
      if (s + 1 < lineEnd && src[s] === '/' && src[s + 1] === '/') {
        pos = lineEnd;
        continue;
      }
      emitPos = s;
    }

    out.push(src.slice(emitPos, lineEnd));

    let i = pos;
    while (i < lineEnd) {
      const c = src[i];
      if (inBlock) {
        if (c === '*' && i + 1 < lineEnd && src[i + 1] === '/') {
          inBlock = false;
          i += 2;
        } else {
          i += 1;
        }
        continue;
      }
      if (quote) {
        if (c === '\\') {
          if (i + 1 < lineEnd) {
            if (src[i + 1] === '\r' && i + 2 < lineEnd && src[i + 2] === '\n') i += 3;
            else i += 2;
          } else {
            i += 1;
          }
          continue;
        }
        if (c === quote) {
          quote = '';
          prevIsExprStart = false;
          i += 1;
          continue;
        }
        if (c === '\n') {
          quote = '';
          i += 1;
          continue;
        }
        i += 1;
        continue;
      }
      if (inTmpl) {
        if (c === '\\') {
          if (i + 1 < lineEnd) {
            if (src[i + 1] === '\r' && i + 2 < lineEnd && src[i + 2] === '\n') i += 3;
            else i += 2;
          } else {
            i += 1;
          }
          continue;
        }
        if (c === '`') {
          inTmpl = false;
          prevIsExprStart = false;
          i += 1;
          continue;
        }
        if (c === '$' && i + 1 < lineEnd && src[i + 1] === '{') {
          tmplBraces.push(0);
          inTmpl = false;
          prevIsExprStart = true;
          i += 2;
          continue;
        }
        i += 1;
        continue;
      }

      if (c === ' ' || c === '\t' || c === '\r' || c === '\n') {
        i += 1;
        continue;
      }
      if (c === '/' && i + 1 < lineEnd && src[i + 1] === '/') {
        break;
      }
      if (c === '/' && i + 1 < lineEnd && src[i + 1] === '*') {
        inBlock = true;
        i += 2;
        continue;
      }
      if (c === '"' || c === "'") {
        quote = c;
        i += 1;
        continue;
      }
      if (c === '`') {
        inTmpl = true;
        i += 1;
        continue;
      }
      if (c === '/') {
        if (prevIsExprStart) {
          i += 1;
          let inClass = false;
          while (i < lineEnd) {
            const rc = src[i];
            if (rc === '\n' || rc === '\r') break;
            if (rc === '\\' && i + 1 < lineEnd && src[i + 1] !== '\n' && src[i + 1] !== '\r') {
              i += 2;
              continue;
            }
            if (rc === '[') inClass = true;
            else if (rc === ']' && inClass) inClass = false;
            else if (rc === '/' && !inClass) { i += 1; break; }
            i += 1;
          }
          prevIsExprStart = false;
          continue;
        } else {
          prevIsExprStart = true;
          i += 1;
          continue;
        }
      }
      if (c === '{') {
        if (tmplBraces.length > 0) tmplBraces[tmplBraces.length - 1] += 1;
        prevIsExprStart = true;
        i += 1;
        continue;
      }
      if (c === '}') {
        if (tmplBraces.length > 0) {
          const last = tmplBraces.length - 1;
          if (tmplBraces[last] === 0) {
            tmplBraces.pop();
            inTmpl = true;
          } else {
            tmplBraces[last] -= 1;
          }
        }
        prevIsExprStart = true;
        i += 1;
        continue;
      }
      if (c === ')' || c === ']') {
        prevIsExprStart = false;
        i += 1;
        continue;
      }
      if (isJsIdentStart(c)) {
        const start = i;
        i += 1;
        while (i < lineEnd && isJsIdentCont(src[i])) i += 1;
        prevIsExprStart = REGEX_PREFIX_KEYWORDS.has(src.slice(start, i));
        continue;
      }
      if (c >= '0' && c <= '9') {
        i += 1;
        while (i < lineEnd && (isJsIdentCont(src[i]) || src[i] === '.')) i += 1;
        prevIsExprStart = false;
        continue;
      }
      prevIsExprStart = true;
      i += 1;
    }

    pos = lineEnd;
  }

  return out.join('');
}

function assembleWebuiBuffer() {
  const manifest = readWebuiManifest();
  const chunks = [];
  for (const part of manifest) {
    if (typeof part.file === 'string' && part.text === undefined) {
      const raw = fs.readFileSync(path.join(WEBUI_DIR, part.file));
      if (part.file.endsWith('.css')) {
        chunks.push(Buffer.from(trimCss(raw.toString('utf8')), 'utf8'));
      } else if (part.file.endsWith('.html')) {
        chunks.push(Buffer.from(trimHtml(raw.toString('utf8')), 'utf8'));
      } else if (part.file.endsWith('.js') && !part.file.endsWith('.min.js')) {
        chunks.push(Buffer.from(trimJs(raw.toString('utf8')), 'utf8'));
      } else {
        chunks.push(raw);
      }
    } else if (typeof part.text === 'string' && part.file === undefined) {
      chunks.push(Buffer.from(part.text, 'utf8'));
    } else {
      throw new Error(`Invalid src/webui/manifest.json entry: ${JSON.stringify(part)}`);
    }
  }
  return Buffer.concat(chunks);
}

function assembleWebuiHtml() {
  return assembleWebuiBuffer().toString('utf8');
}

module.exports = {
  WEBUI_DIR,
  MANIFEST_PATH,
  readWebuiManifest,
  assembleWebuiBuffer,
  assembleWebuiHtml,
};

if (require.main === module) {
  process.stdout.write(assembleWebuiBuffer());
}
