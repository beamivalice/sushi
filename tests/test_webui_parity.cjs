// sushi-test: tier=hermetic needs=node
// Verify 1:1 parity between src/webui.zig's comptime assembly table, src/webui/manifest.json,
// the files under src/webui/, and tests/lib/webui_html.cjs.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const {
  WEBUI_DIR,
  readWebuiManifest,
  assembleWebuiBuffer,
  assembleWebuiHtml,
} = require('./lib/webui_html.cjs');

const REPO_ROOT = path.resolve(__dirname, '..');
const ZIG_SRC = fs.readFileSync(path.join(REPO_ROOT, 'src/webui.zig'), 'utf8');

function parseZigParts(src) {
  const match = src.match(/pub const parts = \[_\]Part\{([\s\S]*?)\n\};/);
  assert.ok(match, 'src/webui.zig must declare `pub const parts = [_]Part{ ... };`');
  const body = match[1];
  const entries = [];
  const lineRe = /\.\{\s*\.(file|text)\s*=\s*"((?:[^"\\]|\\.)*)"\s*\},/g;
  let m;
  while ((m = lineRe.exec(body)) !== null) {
    const kind = m[1];
    // Zig string literal escapes here are standard JSON escapes (\", \\, \n, \r, \t).
    const value = JSON.parse(`"${m[2]}"`);
    entries.push({ [kind]: value });
  }
  assert.ok(entries.length > 0, 'parsed zero entries from src/webui.zig');
  return entries;
}

function listFilesRecursive(dir, base = dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...listFilesRecursive(full, base));
    else out.push(path.relative(base, full).split(path.sep).join('/'));
  }
  return out.sort();
}

// 1. Zig parts table and manifest.json match 1:1 in exact order and content.
const manifest = readWebuiManifest();
const zigParts = parseZigParts(ZIG_SRC);
assert.deepEqual(
  zigParts,
  manifest,
  'src/webui.zig parts table and src/webui/manifest.json must match 1:1'
);

// 2. Every source file under src/webui/ is accounted for (no stale index.html or orphan files).
const IGNORED = new Set(['manifest.json', 'DOMPurify.LICENSE']);
const diskFiles = listFilesRecursive(WEBUI_DIR).filter((f) => !IGNORED.has(f));
const manifestFiles = manifest.filter((p) => p.file !== undefined).map((p) => p.file).sort();
assert.deepEqual(
  diskFiles,
  manifestFiles,
  'src/webui/ files must match manifest.json exactly (no orphan or missing files)'
);
assert.ok(
  !fs.existsSync(path.join(WEBUI_DIR, 'index.html')),
  'legacy monolithic src/webui/index.html must not exist'
);
assert.ok(
  fs.existsSync(path.join(WEBUI_DIR, 'DOMPurify.LICENSE')),
  'src/webui/DOMPurify.LICENSE must remain intact'
);

// 3. CLI output of tests/lib/webui_html.cjs matches assembleWebuiBuffer() byte-for-byte.
const assembledBuf = assembleWebuiBuffer();
const cliBuf = execFileSync(process.execPath, [path.join(__dirname, 'lib/webui_html.cjs')], {
  maxBuffer: 4 * 1024 * 1024,
});
assert.equal(Buffer.compare(assembledBuf, cliBuf), 0, 'CLI output must match assembleWebuiBuffer()');

// 4. Self-contained and structural invariants.
const html = assembleWebuiHtml();
assert.ok(html.startsWith('<!DOCTYPE html>\n'), 'must start with <!DOCTYPE html>');
assert.ok(html.endsWith('</html>\n'), 'must end with </html>\\n');
assert.ok(assembledBuf.length < 1048576, `assembled HTML must stay under 1 MiB (got ${assembledBuf.length})`);
assert.ok(
  !/(?:src="https?:\/\/|<link[^>]*href="https?:\/\/|@import|fetch\("https?:\/\/)/.test(html),
  'assembled HTML must not reference external http(s) assets or CDNs'
);
for (const marker of [
  '<style>\n',
  '</style>\n</head>\n',
  '<script id="dompurify">\n',
  '<script id="primitivesScript">\n',
  '</script>\n<script>\n',
  '<script id="adminScript">\n',
  '<script id="boardScript">\n',
  '<script id="dashboardScript">\n',
]) {
  assert.ok(html.includes(marker), `assembled HTML missing expected marker: ${JSON.stringify(marker)}`);
}

console.log(`Web UI parity: passed (${manifestFiles.length} parts, ${assembledBuf.length} bytes)`);
