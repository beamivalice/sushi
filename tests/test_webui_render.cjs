// sushi-test: tier=tool
// Generate a real-browser renderer regression page. Open the output HTML and expect all PASS.
// No model, network image, npm dependency or private conversation data is needed.
const fs = require('node:fs');
const path = require('node:path');
const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const html = assembleWebuiHtml();
const app = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const purifier = html.match(/<script id="dompurify">([\s\S]*?)<\/script>/)?.[1] || '';
const helpers = app.slice(app.indexOf('function icon('), app.indexOf('async function copyText('));
const renderer = app.slice(app.indexOf('function maskCodeSpans('), app.indexOf('function readSsePayloads('));
// Node-level checks for the Board Workers "Active" time formatters (pure functions, no DOM).
{
  const vm = require('node:vm');
  const sandbox = { window: {} };
  vm.runInNewContext(fs.readFileSync(path.resolve(__dirname, '../src/webui/js/board_workers.js'), 'utf8'), sandbox);
  const { formatActiveTime, formatActiveTooltip } = sandbox.window.SushiBoardModules;
  const cases = [
    [undefined, '—'], [null, '—'], ['', '—'], [NaN, '—'], [-1, '—'], ['45', '45s'],
    [0, '0s'], [5, '5s'], [45, '45s'], [59, '59s'], [60, '1m0s'], [65, '1m5s'], [230, '3m50s'],
    [3599, '59m59s'], [3600, '1h 0m'], [3660, '1h 1m'], [3900, '1h 5m'], [45000, '12h 30m'],
    [86399, '23h 59m'], [86400, '1d 0h'], [169200, '1d 23h'],
    [8553599, '98d 23h'], [8553600, '99d'], [200 * 86400, '99d'],
  ];
  for (const [input, want] of cases) {
    const got = formatActiveTime(input);
    if (got !== want) throw new Error(`formatActiveTime(${String(input)}) = ${got}, want ${want}`);
  }
  const tips = [
    [undefined, 'Active time unavailable'], [0, 'Active time: 0s'], [45, 'Active time: 45s'],
    [230, 'Active time: 3m50s'], [3599, 'Active time: 59m59s'], [3660, 'Active time: 1h 1m'],
    [4980, 'Active time: 1h 23m'], [169200, 'Active time: 1d 23h'],
    [120 * 86400 + 5 * 3600, 'Active time: 120d 5h (capped at 99d)'],
  ];
  for (const [input, want] of tips) {
    const got = formatActiveTooltip(input);
    if (got !== want) throw new Error(`formatActiveTooltip(${String(input)}) = ${got}, want ${want}`);
  }
}
const checks = async function () {
  const results = document.getElementById('results');
  let failures = 0;
  const assert = (condition, message) => { if (!condition) throw new Error(message); };
  async function test(name, fn) {
    try { await fn(); results.appendChild(el('p', null, `PASS ${name}`)); }
    catch (error) { failures++; results.appendChild(el('p', null, `FAIL ${name}: ${error.message}`)); }
  }
  await test('SVG is rendered only on click and sanitized', async () => {
    const code = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60" onload="alert(1)"><script>alert(1)</script><foreignObject><div>unsafe</div></foreignObject><style>rect{fill:red}</style><rect width="120" height="60" fill="orange" style="filter:url(https://invalid.test/x)"/><use href="https://invalid.test/x.svg#x"/><image href="https://invalid.test/x.png"/><circle cx="30" cy="30" r="12" fill="url(https://invalid.test/fill)"/><text x="50" y="35">SVG</text></svg>';
    const block = codeBlockNode('svg', code);
    document.getElementById('examples').appendChild(block);
    assert(!block.querySelector('.svg-preview img[src]'), 'eager SVG loading');
    const button = [...block.querySelectorAll('button')].find((b) => /render svg/i.test(b.textContent));
    assert(button, 'missing Render SVG button');
    button.click();
    const image = block.querySelector('.svg-preview img');
    assert(image?.src.startsWith('data:image/svg+xml'), 'missing sanitized image');
    await image.decode();
    assert(image.naturalWidth > 0, 'SVG did not decode');
    const clean = decodeURIComponent(image.src.split(',').slice(1).join(','));
    assert(!/script|foreignObject|onload|invalid\.test|<style|style=/i.test(clean), 'unsafe SVG survived');
    assert(/rect/.test(clean) && /orange/.test(clean), 'geometry lost');
    assert(!document.querySelector('#examples svg rect'), 'SVG inserted into live DOM');
    assert(block.querySelector('code').textContent === code, 'source was modified');
    button.click();
    assert(!block.querySelector('.svg-preview').classList.contains('open'), 'hide failed');
  });
  await test('SVG preserves local paint references', () => {
    const source = sanitizedSvgSource('<svg xmlns="http://www.w3.org/2000/svg"><defs><linearGradient id="paint"><stop offset="0" stop-color="red"/></linearGradient></defs><rect width="10" height="10" fill="url(#paint)"/></svg>');
    assert(decodeURIComponent(source).includes('url(#paint)'), 'local paint reference lost');
  });
  await test('invalid SVG fails closed', () => {
    assert(typeof sanitizedSvgSource === 'function', 'missing sanitizer');
    let rejected = false;
    try { sanitizedSvgSource('<div>not SVG</div>'); } catch { rejected = true; }
    assert(rejected, 'non-SVG accepted');
  });
  await test('Markdown image uses the checked image loader and cache', async () => {
    const row = el('div');
    row.appendChild(inlineNodes('![Demo](https://example.com/photo.png)'));
    document.getElementById('examples').appendChild(row);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const image = row.querySelector('img');
    assert(image?.src.startsWith('data:image/png;base64,'), 'image not loaded through tools');
    await image.decode();
    assert(image.naturalWidth === 1, 'PNG did not decode');
    assert(image.alt === 'Demo', 'alt lost');
    assert(row.querySelector('a').href === 'https://example.com/photo.png', 'source link lost');
    inlineNodes('![Again](https://example.com/photo.png)');
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert(imageRequests === 1, 'duplicate image fetch');
    const bad = inlineNodes('![Bad](javascript:alert%281%29)');
    assert(!bad.querySelector('img'), 'unsafe image URL accepted');
  });
  await test('L-109 + Hunt3-2: imagePreviewCache holds > 32 URLs with LRU, caches failed sentinel, and supports explicit retry', async () => {
    assert(IMAGE_PREVIEW_CACHE_MAX >= 128, `expected cap >= 128, got ${IMAGE_PREVIEW_CACHE_MAX}`);
    const beforeFail = imageRequests;
    const failRow = el('div');
    failRow.appendChild(inlineNodes('![Flaky](https://example.com/flaky.png)'));
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert(failRow.querySelector('a').textContent.includes('preview unavailable'), 'first attempt shows fallback');
    assert(imagePreviewCache.get('https://example.com/flaky.png')?.failed === true, 'failed sentinel cached');
    const repeatRow = el('div');
    repeatRow.appendChild(inlineNodes('![Flaky](https://example.com/flaky.png)'));
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert(imageRequests - beforeFail === 1, 'repeated render does not re-fetch failed URL');
    repeatRow.querySelector('button').click();
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert(repeatRow.querySelector('img').src.startsWith('data:image/png;base64,'), 'explicit retry succeeds');
    const before = imageRequests;
    for (let i = 0; i < 40; i++) inlineNodes(`![U${i}](https://example.com/bulk-${i}.png)`);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert(imageRequests - before === 40, '40 distinct URLs fetched once');
    for (let i = 0; i < 40; i++) inlineNodes(`![U${i}](https://example.com/bulk-${i}.png)`);
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert(imageRequests - before === 40, '40 distinct URLs stay cached without thrashing');
  });
  await test('Markdown fences: info strings, longer and tilde marks, fences in list items', () => {
    const host = el('div');
    host.appendChild(renderMarkdown('``` python\nprint(1)\n```\n\n```js title="a.js"\nx\n```\n\n````md\n```js\ny\n```\n````\n\n~~~\nt\n~~~\n\n1. step\n   ```sh\n   ls\n   ```\n2. next\n\nAfter'));
    document.getElementById('examples').appendChild(host);
    const blocks = [...host.querySelectorAll('.code-block')].map((b) => `${b.querySelector('.cb-head span').textContent}:${b.querySelector('pre').textContent}`);
    assert(JSON.stringify(blocks) === JSON.stringify(['python:print(1)', 'js:x', 'md:```js\ny\n```', 'code:t', 'sh:ls']), `blocks were ${JSON.stringify(blocks)}`);
    assert(host.querySelectorAll(':scope > ol > li').length === 2, 'the list lost an item');
    assert(host.lastElementChild.textContent === 'After', 'text after the fences was swallowed');
  });
  await test('Markdown inline: a paren in a link, a pipe in a code span, an escaped star', () => {
    const host = el('div');
    host.appendChild(renderMarkdown('[Foo](https://en.wikipedia.org/wiki/Foo_(bar)) \\* x\n\n| a | b |\n|---|---|\n| `x|y` | 2 |'));
    document.getElementById('examples').appendChild(host);
    assert(host.querySelector('a').href.endsWith('Foo_(bar)'), 'link cut at the parenthesis');
    assert(host.querySelector('p').textContent.endsWith(' * x') && !host.querySelector('em'), 'escaped star');
    assert([...host.querySelectorAll('td')].map((c) => c.textContent).join('/') === 'x|y/2', 'code span split the cell');
  });
  await test('Markdown lists nest by indentation, keep a nested start, and *** is emphasis around strong', () => {
    const host = el('div');
    host.appendChild(renderMarkdown('- a\n  - b\n    - c\n      - d\n- e\n\n1. one\n   5. five\n   6. six\n\n***both*** and **bold** and *it*'));
    document.getElementById('examples').appendChild(host);
    assert(host.querySelectorAll('ul ul ul ul').length === 1, 'the fourth level was flattened');
    assert(host.querySelectorAll(':scope > ul > li').length === 2, 'the outer list lost an item');
    assert(host.querySelector('ol ol').start === 5, 'the nested numbered list lost its start');
    const last = host.lastElementChild;
    assert(last.querySelectorAll('em > strong').length === 1 && last.querySelectorAll('strong').length === 2 && last.querySelectorAll('em').length === 2, 'triple stars');
    assert(last.textContent === 'both and bold and it', `stray stars: ${last.textContent}`);
  });
  await test('L-36: literal U+E000/U+E001 sentinels and 3500 nested blockquotes render without crashing', () => {
    const sentinelHost = el('div');
    sentinelHost.appendChild(renderMarkdown('before \uE0005\uE001 `code` \uE0000\uE001 after'));
    assert(sentinelHost.querySelector('code')?.textContent === 'code', 'real code span survived');
    assert(sentinelHost.textContent.includes('before') && sentinelHost.textContent.includes('after'), 'surrounding text survived');
    const quoteHost = el('div');
    quoteHost.appendChild(renderMarkdown('>'.repeat(3500) + ' deep'));
    assert(quoteHost.querySelectorAll('blockquote').length >= 1 && quoteHost.querySelectorAll('blockquote').length <= 32, 'deep blockquote is depth-capped');
    assert(quoteHost.textContent.includes('deep'), 'deep blockquote text survived');
  });
  await test('R3W-01: renderMarkdown stays linear on unclosed TeX, brackets, and trailing URL parens', () => {
    for (const [label, input] of [
      ['40k unclosed \\[', '\\['.repeat(40000)],
      ['40k unclosed [', '['.repeat(40000)],
      ['10k trailing URL )', 'https://example.com/' + ')'.repeat(10000)],
    ]) {
      const t0 = performance.now();
      renderMarkdown(input);
      const ms = performance.now() - t0;
      assert(ms <= 100, `${label} took ${ms.toFixed(1)}ms (> 100ms)`);
    }
    const valid = el('div');
    valid.appendChild(renderMarkdown('$$a * b$$ and \\(c * d\\) and \\[e * f\\] and (https://en.wikipedia.org/wiki/Foo_(bar))'));
    assert(!valid.querySelector('em'), 'TeX stars stayed literal');
    assert(valid.querySelector('a')?.href === 'https://en.wikipedia.org/wiki/Foo_(bar)', 'balanced paren URL preserved');
  });
  await test('R3W-06: escaped chars in link and image URLs unmask cleanly while blocking XSS schemes', async () => {
    const host = el('div');
    host.appendChild(renderMarkdown('[C#](https://en.wikipedia.org/wiki/C\\_sharp\\-v1\\.0) ![pic](https://example.com/my\\_pic.png)'));
    await new Promise((resolve) => setTimeout(resolve, 0));
    const link = host.querySelector('a:not(.image-source)');
    assert(link?.href === 'https://en.wikipedia.org/wiki/C_sharp-v1.0', `unexpected href: ${link?.href}`);
    assert(lastImageUrl === 'https://example.com/my_pic.png', `unexpected view_image url: ${lastImageUrl}`);
    const xss = el('div');
    xss.appendChild(renderMarkdown('[a](javascript:alert(1)) [b](java\\-script:alert(1)) [c](data:text/html,hi) [d](vbscript:msgbox(1)) ![e](javascript:alert(1))'));
    assert(!xss.querySelector('a') && !xss.querySelector('img'), 'unsafe URL schemes blocked');
  });
  document.title = failures ? `${failures} FAILED` : 'All renderer checks passed';
  results.prepend(el('h2', null, document.title));
};
const stubs = `let imageRequests = 0;
let flakyFailed = false;
let lastImageUrl = '';
function copyText() {}
async function callResearchTools(body) {
  const url = body.name === 'view_image' ? JSON.parse(body.arguments).path_or_url : '';
  lastImageUrl = url;
  if (body.name !== 'view_image' || !/^https:\\/\\/example\\.com\\/(photo|flaky|my_pic|bulk-\\d+)\\.png$/.test(url)) throw new Error('Unexpected image request');
  imageRequests++;
  if (url === 'https://example.com/flaky.png' && !flakyFailed) { flakyFailed = true; throw new Error('Transient failure'); }
  return { image: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=' };
}`;
const escapeScript = (s) => s.replace(/<\/script/gi, '<\\/script');
const output = process.argv[2];
if (!output) throw new Error('Usage: node tests/test_webui_render.cjs /tmp/sushi-render-tests/index.html');
fs.mkdirSync(path.dirname(output), { recursive: true });
fs.writeFileSync(output, `<!doctype html><meta charset="utf-8"><title>Renderer checks</title><style>${html.match(/<style>([\s\S]*?)<\/style>/)[1]} body{padding:24px;overflow:auto} #examples{max-width:720px}</style><h1>Chat renderer regression checks</h1><div id="results"></div><div id="examples"></div><script>${escapeScript(purifier)}</script><script>${escapeScript(helpers + renderer + stubs + '(' + checks.toString() + ')();')}</script>`);
console.log(output);
