#!/usr/bin/env node
/**
 * Unit & browser-sandbox tests for WebUI Standalone SVG Trace Mode + Chat "Trace to SVG" chip.
 */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'src/webui/manifest.json'), 'utf8'));
const html = manifest.map((p) => (p.file ? fs.readFileSync(path.join(root, 'src/webui', p.file), 'utf8') : p.text)).join('');

// 1. Structural assertions on assembled single-page HTML
assert.ok(html.includes('id="svgTraceWorkspace"'), 'svgTraceWorkspace missing from assembled HTML');
assert.ok(html.includes('id="svgTraceDropzone"'), 'svgTraceDropzone missing');
assert.ok(html.includes('id="svgTraceModeSeg"'), 'svgTraceModeSeg missing');
assert.ok(html.includes('id="svgTraceCompare"'), 'svgTraceCompare missing');
assert.ok(html.includes('function sanitizeSvgForPreview('), 'sanitizeSvgForPreview missing');
assert.ok(html.includes('function isSvgTraceModel('), 'isSvgTraceModel missing');
assert.ok(html.includes('function openTraceModeWithImage('), 'openTraceModeWithImage missing');
assert.ok(html.includes('.attach-trace'), 'attach-trace CSS missing');
assert.ok(html.includes('#chatPanel.trace-mode'), 'trace-mode CSS missing');

// 2. Model capability selection logic (standalone vs co-resident)
const chatJs = fs.readFileSync(path.join(root, 'src/webui/js/chat.js'), 'utf8');
const fnExtract = chatJs.match(/function isSvgTraceModel[\s\S]*?function findSvgTraceModel[\s\S]*?\n\}/);
assert.ok(fnExtract, 'failed to locate SVG capability helpers in chat.js');
const ctx = {
  modelStore: {
    list: [
      { id: 'Qwen4-35B', capabilities: ['chat', 'vision', 'streaming'] },
      { id: 'Unlimited-SVG', capabilities: ['svg_trace', 'vision', 'streaming'] },
    ],
  },
};
vm.runInNewContext(fnExtract[0], ctx);
assert.equal(ctx.isSvgTraceModel(ctx.modelStore.list[0]), false);
assert.equal(ctx.isSvgTraceModel(ctx.modelStore.list[1]), true);
assert.equal(ctx.isChatModel(ctx.modelStore.list[0]), true);
assert.equal(ctx.isChatModel(ctx.modelStore.list[1]), true);
assert.equal(ctx.findSvgTraceModel().id, 'Unlimited-SVG');

// Standalone Unlimited-SVG only:
ctx.modelStore.list = [{ id: 'Unlimited-SVG', capabilities: ['svg_trace', 'vision', 'streaming'] }];
assert.equal(ctx.isChatModel(ctx.modelStore.list[0]), true);
assert.equal(ctx.isSvgTraceModel(ctx.modelStore.list[0]), true);
assert.equal(ctx.findSvgTraceModel().id, 'Unlimited-SVG');

// 3. Static security assertions on sanitizeSvgForPreview
const svgTraceJs = fs.readFileSync(path.join(root, 'src/webui/js/svg_trace.js'), 'utf8');
for (const tag of ['"script"', '"foreignobject"', '"style"', '"image"', '"feimage"', '"a"', '"base"', '"link"', '"meta"', '"discard"']) {
  assert.ok(svgTraceJs.includes(tag), `SVG_FORBIDDEN_TAGS missing ${tag}`);
}
assert.ok(svgTraceJs.includes('localName === "href"'), 'sanitizeSvgForPreview must check attr.localName for href');
assert.ok(svgTraceJs.includes('val.includes("\\\\")'), 'sanitizeSvgForPreview must reject CSS backslash escapes');
assert.ok(svgTraceJs.includes('svgTraceState.abort === controller'), 'runSvgTrace must guard against stale abort races');

console.log('Web UI SVG Trace Mode: passed');
