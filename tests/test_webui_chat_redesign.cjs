// sushi-test: tier=hermetic needs=node
// Pure-Node headless contract tests for the Chat Page Redesign (`src/webui/body.html`,
// `src/webui/styles.css`, `src/webui/js/chat.js`, `src/webui/js/primitives.js`).
// Verifies the anchored 44px stage header, searchable sidebar + N/50 count + folder badge + 4s inline delete,
// upgraded #chatEmpty readiness banner + caps + starters, Thinking & Read/Write Tool-result blocks,
// semantic #editBanner & composer chip tones, and all 4 right-inspector domain panes with ZERO browser required.
'use strict';

const vm = require('node:vm');
const assert = require('node:assert/strict');
const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const { createMiniDocument } = require('./lib/mini_dom.cjs');

const html = assembleWebuiHtml();
const primSrc = html.match(/<script id="primitivesScript">([\s\S]*?)<\/script>/)[1];
const mainScript = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const chatStart = mainScript.indexOf('function readSsePayloads(');
const chatEnd = mainScript.indexOf('let toolsEnabled = readStore("sushi-tools") === "on";');
assert.ok(chatStart > 0 && chatEnd > chatStart, 'must locate chat.js inside main script');
const chatSrc = mainScript.slice(chatStart, chatEnd);

const chatSectionMatch = html.match(/<section id="chatPanel">[\s\S]*?<\/section>/);
assert.ok(chatSectionMatch, 'assembled HTML must contain <section id="chatPanel">');

function bootChatHarness() {
  const docHtml = `
    <div id="updateBanner" hidden><span id="updateText"></span><a id="updateNotes"></a><button id="updateButton"></button></div>
    <a id="navModels" href="/models">Models</a>
    <div id="modeToggle"><button type="button" data-mode="compact"></button><button type="button" data-mode="advanced"></button></div>
    <div id="toastHost"></div>
    ${chatSectionMatch[0]}
  `;
  const document = createMiniDocument(docHtml);
  const store = new Map();
  const timers = [];
  const toasts = [];
  const acts = [];
  const navClicks = { models: 0, advanced: 0 };

  document.getElementById('navModels').addEventListener('click', () => { navClicks.models += 1; });
  document.querySelector('#modeToggle [data-mode="advanced"]').addEventListener('click', () => { navClicks.advanced += 1; });

  // MiniDOM helpers missing on native DOM elements that chat.js uses
  const origCreate = document.createElement.bind(document);
  const observers = [];
  class MiniMutationObserver {
    constructor(cb) { this.cb = cb; this.targets = []; }
    observe(target, opts) { this.targets.push({ target, opts }); observers.push(this); }
    disconnect() { this.targets = []; }
  }
  function notifyAttrMutation(target, attrName) {
    for (const obs of observers) {
      for (const entry of obs.targets) {
        if (entry.target === target && entry.opts?.attributes) {
          const filter = entry.opts.attributeFilter;
          if (!filter || filter.includes(attrName)) obs.cb([{ type: 'attributes', target, attributeName: attrName }]);
        }
      }
    }
  }

  function patchEl(node) {
    if (!node || node.__chatPatched) return node;
    node.__chatPatched = true;
    const origSetAttr = node.setAttribute.bind(node);
    node.setAttribute = (name, value) => {
      origSetAttr(name, value);
      notifyAttrMutation(node, name);
    };
    if (!('parentElement' in node)) {
      Object.defineProperty(node, 'parentElement', {
        get() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; },
        configurable: true,
      });
    }
    let curOnClick = null;
    Object.defineProperty(node, 'onclick', {
      get() { return curOnClick; },
      set(fn) {
        if (curOnClick) this.removeEventListener('click', curOnClick);
        curOnClick = typeof fn === 'function' ? fn : null;
        if (curOnClick) this.addEventListener('click', curOnClick);
      },
      configurable: true,
    });
    if (node.tagName === 'INPUT' || node.tagName === 'TEXTAREA' || node.tagName === 'SELECT') {
      if (node.value === undefined) node.value = '';
      if (node.disabled === undefined) node.disabled = false;
      if (node.placeholder === undefined) node.placeholder = '';
      node.select = () => {};
    }
    if (node.tagName === 'DETAILS' && node.hasAttribute('open')) {
      node.open = true;
    }
    if (!node.after) {
      node.after = (...nodes) => {
        if (!node.parentNode) return;
        const idx = node.parentNode.childNodes.indexOf(node);
        const ref = idx >= 0 ? node.parentNode.childNodes[idx + 1] || null : null;
        for (const n of nodes) node.parentNode.insertBefore(n, ref);
      };
    }
    if (!node.prepend) {
      node.prepend = (...nodes) => {
        const first = node.childNodes[0] || null;
        for (const n of nodes) node.insertBefore(n, first);
      };
    }
    return node;
  }
  document.createElement = (tag) => patchEl(origCreate(tag));
  const walkPatch = (root) => {
    patchEl(root);
    for (const child of root.children) walkPatch(child);
  };
  walkPatch(document.body);

  let nowMs = 10_000;
  let propsResp = { settings: {} };
  const modelStore = {
    list: [],
    pending: new Map(),
    subs: new Set(),
    lastLoaded() { return ''; },
    subscribe(fn) { this.subs.add(fn); return () => this.subs.delete(fn); },
    emit() { for (const fn of this.subs) fn(this); },
    refresh() { this.emit(); return Promise.resolve(); },
    act(id, kind) { acts.push({ id, kind }); return Promise.resolve(); },
  };

  function chatNumber(id) {
    const inp = document.getElementById(id);
    const raw = String(inp?.value ?? '').trim();
    if (!inp || inp.disabled || raw === '') return { value: null };
    const whole = inp.getAttribute('step') === '1';
    const minAttr = inp.getAttribute('min');
    const maxAttr = inp.getAttribute('max');
    const min = minAttr != null && minAttr !== '' ? Number(minAttr) : -Infinity;
    const max = maxAttr != null && maxAttr !== '' ? Number(maxAttr) : Infinity;
    const n = Number(raw);
    if (Number.isFinite(n) && (!whole || Number.isInteger(n)) && n >= min && n <= max) return { value: n };
    const noun = whole ? 'a whole number' : 'a number';
    return { problem: max === Infinity ? `Enter ${noun} of ${min} or more` : `Enter ${noun} from ${min} to ${max}` };
  }

  const win = {
    document,
    localStorage: {
      getItem: (k) => (store.has(k) ? store.get(k) : null),
      setItem: (k, v) => store.set(k, String(v)),
      removeItem: (k) => store.delete(k),
    },
    addEventListener() {},
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    performance: { now: () => nowMs },
    Date,
    Set,
    Map,
    Array,
    Number,
    String,
    Boolean,
    Object,
    Math,
    JSON,
    Promise,
    encodeURIComponent,
    queueMicrotask,
    MutationObserver: MiniMutationObserver,
    setTimeout(fn, ms) {
      const id = timers.length + 1;
      timers.push({ id, fn, ms, cleared: false });
      return id;
    },
    clearTimeout(id) {
      const t = timers.find((x) => x.id === id);
      if (t) t.cleared = true;
    },
    setInterval() { return 1; },
    clearInterval() {},
    $: (id) => document.getElementById(id),
    el: (tag, cls, text) => {
      const n = document.createElement(tag);
      if (cls) n.className = cls;
      if (text !== undefined) n.textContent = String(text);
      return n;
    },
    icon: (name, size = 16) => {
      const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      svg.setAttribute('width', size);
      svg.setAttribute('height', size);
      const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
      use.setAttribute('href', `#i-${name}`);
      svg.appendChild(use);
      return svg;
    },
    fmtInt: (n) => Number(n ?? 0).toLocaleString('en-US'),
    fmtTokens: (n) => {
      const num = Number(n ?? 0);
      if (num >= 1e6) return `${+(num / 1e6).toFixed(1)}M`;
      if (num >= 1e4) return `${+(num / 1e3).toFixed(1)}k`;
      return num.toLocaleString('en-US');
    },
    relativeTime: () => 'just now',
    readStore: (k) => (store.has(k) ? store.get(k) : null),
    writeStore: (k, v) => { store.set(k, String(v)); return true; },
    dropStore: (k) => store.delete(k),
    toast: (msg, tone) => toasts.push({ msg, tone }),
    copyText: () => {},
    apiJson: async () => propsResp,
    api: async () => ({ ok: true, status: 200, json: async () => ({}) }),
    modelStore,
    chatNumber,
    renderDirectoryButton: () => {},
    autosizePrompt: () => {},
    regenerateLast: () => {},
    renderMarkdown: (text) => {
      const p = document.createElement('p');
      p.textContent = text;
      return p;
    },
  };
  win.window = win;
  win.globalThis = win;

  const ctx = vm.createContext(win);
  vm.runInContext(primSrc, ctx);
  vm.runInContext(chatSrc, ctx);
  vm.runInContext(`
    this.perfMon = perfMon;
    this.__get = () => ({ chats, currentChat, chatFilterText, editing });
    this.__setChats = (list, cur = null) => { chats = list; currentChat = cur; };
  `, ctx);

  return {
    ctx,
    document,
    modelStore,
    timers,
    toasts,
    acts,
    navClicks,
    setNow: (ms) => { nowMs = ms; },
    setProps: (p) => { propsResp = p; },
  };
}

function main() {
  const { ctx, document, modelStore, timers, acts, navClicks, setNow } = bootChatHarness();
  const $ = (id) => document.getElementById(id);

  // 1. Anchored 44px Stage Header & Zero Floating Toggles
  {
    const head = $('chatStageHead');
    assert.ok(head, '#chatStageHead exists');
    assert.equal(head.dataset.ui, 'chat-stage-head');
    assert.ok(head.contains($('sidebarToggle')), '#sidebarToggle is anchored inside #chatStageHead');
    assert.ok(head.contains($('rightbarToggle')), '#rightbarToggle is anchored inside #chatStageHead');
    assert.equal(document.querySelectorAll('.aside-toggle').length, 0, 'floating .aside-toggle buttons removed');

    // Empty catalog state
    modelStore.list = [];
    modelStore.emit();
    assert.equal(head.dataset.modelState, 'none');
    const emptyBanner = document.querySelector('#chatEmptyReady [data-banner="chat-model-ready"]');
    assert.ok(emptyBanner, 'empty readiness banner renders');
    assert.equal(emptyBanner.dataset.ui, 'banner');
    assert.equal(emptyBanner.dataset.tone, 'info');
    assert.match(emptyBanner.textContent, /No chat model yet/);
    emptyBanner.querySelector('button').click();
    assert.equal(navClicks.models, 1, 'Models CTA navigates to Models');

    // Unloaded model -> stage header + empty banner show warn & 1-click Load now
    modelStore.list = [
      { id: 'DS4.1-2.7bpw', state: 'unloaded', loaded: false, capabilities: ['chat'], context_length: 131072, reasoning_efforts: ['off', 'low', 'medium', 'high'], default_reasoning_effort: 'high', reasoning_effort_budgets: { low: 2048, medium: 8192 } },
    ];
    modelStore.emit();
    // Pick unloaded model explicitly
    $('modelSelect').value = 'DS4.1-2.7bpw';
    $('modelSelect').dispatchEvent({ type: 'change' });
    assert.equal(head.dataset.modelState, 'idle');
    const loadBtnStage = $('chatStagePills').querySelector('button[data-ui="action-button"]');
    assert.ok(loadBtnStage, 'stage header shows 1-click Load now button when unloaded');
    assert.equal(loadBtnStage.textContent.trim(), 'Load now');
    loadBtnStage.click();
    assert.deepEqual(acts.at(-1), { id: 'DS4.1-2.7bpw', kind: 'load' }, 'stage Load now calls modelStore.act');

    const warnBanner = document.querySelector('#chatEmptyReady [data-banner="chat-model-ready"]');
    assert.equal(warnBanner.dataset.tone, 'warn');
    assert.match(warnBanner.textContent, /not loaded yet/);

    // Pending load on unloaded model -> modelState="loading", single Loading… pill (no duplicate button)
    modelStore.pending.set('DS4.1-2.7bpw', 'load');
    modelStore.emit();
    assert.equal(head.dataset.modelState, 'loading', 'pending load reflects modelState=loading');
    assert.equal($('chatStagePills').querySelector('button[data-ui="action-button"]'), null, 'no duplicate Load button while pending');
    assert.match($('chatStagePills').textContent, /Loading…/);
    assert.match($('chatEmptyReady').textContent, /is loading…/);
    modelStore.pending.delete('DS4.1-2.7bpw');

    // loading -> evicting transitions #chatEmptyReady copy cleanly via readySig
    modelStore.list = [
      { id: 'DS4.1-2.7bpw', state: 'loading', loaded: false, capabilities: ['chat'], context_length: 131072, reasoning_efforts: ['off', 'high'], default_reasoning_effort: 'high' },
    ];
    modelStore.emit();
    assert.match($('chatEmptyReady').textContent, /is loading…/);
    modelStore.list = [
      { id: 'DS4.1-2.7bpw', state: 'evicting', loaded: false, capabilities: ['chat'], context_length: 131072, reasoning_efforts: ['off', 'high'], default_reasoning_effort: 'high' },
    ];
    modelStore.emit();
    assert.match($('chatEmptyReady').textContent, /is unloading…/, 'loading -> evicting updates empty banner text');

    // Error state -> err tone + Retry load
    modelStore.list = [
      { id: 'DS4.1-2.7bpw', state: 'error', loaded: false, capabilities: ['chat'], context_length: 131072, reasoning_efforts: ['off', 'high'], default_reasoning_effort: 'high' },
    ];
    modelStore.emit();
    assert.equal(head.dataset.modelState, 'error');
    const errBanner = document.querySelector('#chatEmptyReady [data-banner="chat-model-ready"]');
    assert.equal(errBanner.dataset.tone, 'err');
    assert.equal(errBanner.getAttribute('role'), 'alert');
    assert.match(errBanner.querySelector('button').textContent, /Retry load/);

    // Ready + Vision model -> ok tone, no Load now button, Vision pill + caps + starters
    modelStore.list = [
      { id: 'Qwen-VL', state: 'ready', loaded: true, capabilities: ['chat', 'vision'], context_length: 262144, reasoning_efforts: ['off', 'medium', 'high'], default_reasoning_effort: 'high', reasoning_effort_budgets: { medium: 4096 } },
    ];
    modelStore.emit();
    assert.equal(head.dataset.modelState, 'ready');
    assert.equal($('chatStagePills').querySelector('button[data-ui="action-button"]'), null, 'no Load now button when ready');
    assert.match($('chatStagePills').textContent, /Vision/, 'stage header shows Vision pill for ready vision model');
    const okBanner = document.querySelector('#chatEmptyReady [data-banner="chat-model-ready"]');
    assert.equal(okBanner.dataset.tone, 'ok');
    assert.match(okBanner.textContent, /loaded and ready/);
    assert.match($('chatEmptyCaps').textContent, /Sees images/);
    assert.match($('chatEmptyCaps').textContent, /262\.1k-token context/);
    assert.match($('chatEmptyCaps').textContent, /Tools off/);

    // Toggling #toolsButton aria-pressed updates #chatEmptyCaps in the matching direction (no inversion)
    $('toolsButton').setAttribute('aria-pressed', 'true');
    assert.match($('chatEmptyCaps').textContent, /Tools: workspace/, 'Tools on updates #chatEmptyCaps via MutationObserver');
    $('toolsButton').setAttribute('aria-pressed', 'false');
    assert.match($('chatEmptyCaps').textContent, /Tools off/, 'Tools off updates #chatEmptyCaps via MutationObserver');

    const starters = document.querySelectorAll('#chatEmptyStarters .starter-btn');
    assert.equal(starters.length, 4, '4 quick starters rendered');
    starters[0].click();
    assert.ok($('promptInput').value.length > 10, 'clicking a starter populates #promptInput');
    $('promptInput').value = '';
  }

  // 2. Searchable #chatSidebar: filter, N/50 count pill, folder badge, active title, 4s inline Delete?
  {
    const sampleChats = [
      { id: 'c1', title: 'Rate limit audit', directory: '/Users/dev/acme-api', updated: Date.now(), messages: [{ role: 'user', content: 'hi' }] },
      { id: 'c2', title: 'Metal kernel notes', directory: '/Users/dev/sushi', updated: Date.now() - 1000, messages: [{ role: 'user', content: 'hello' }] },
      { id: 'c3', title: 'Weekend recipe ideas', directory: '', updated: Date.now() - 2000, messages: [{ role: 'user', content: 'pasta' }] },
    ];
    ctx.__setChats(sampleChats, sampleChats[0]);
    ctx.renderConversationList();

    assert.equal($('chatActiveTitle').textContent, 'Rate limit audit', 'stage title matches active chat');
    assert.equal($('chatConvFilter').dataset.visibleCount, '3');
    assert.equal($('chatConvFilter').dataset.totalCount, '3');
    assert.equal($('chatConvCountHost').textContent.trim(), '3 / 50');
    assert.equal($('chatConvFilterClear').hidden, true);
    const rowNodesBefore = [...document.querySelectorAll('#conversationList .conv-item')];
    assert.equal(rowNodesBefore.length, 3);
    assert.equal(document.querySelector('.conv-item[data-chat="c1"] .c-folder').textContent, 'acme-api');
    assert.equal(document.querySelector('.conv-item[data-chat="c3"] .c-folder'), null);

    // Filter by directory substring (case-insensitive) toggles .hidden with zero DOM teardown
    $('chatConvFilter').value = 'SUSHI';
    $('chatConvFilter').dispatchEvent({ type: 'input' });
    assert.equal($('chatConvFilter').dataset.visibleCount, '1');
    assert.equal($('chatConvFilter').dataset.totalCount, '3');
    assert.equal($('chatConvCountHost').textContent.trim(), '1 of 3');
    assert.equal($('chatConvFilterClear').hidden, false);
    const visibleFiltered = [...document.querySelectorAll('#conversationList .conv-item')].filter((n) => !n.hidden);
    assert.equal(visibleFiltered.length, 1);
    assert.equal(visibleFiltered[0].dataset.chat, 'c2');
    assert.equal(visibleFiltered[0], rowNodesBefore[1], 'filtering preserves existing row DOM node without teardown');
    assert.equal(rowNodesBefore[0].hidden, true);
    assert.equal(rowNodesBefore[2].hidden, true);
    assert.equal(ctx.__get().chats.length, 3, 'filtering never mutates stored chats');

    // No match state
    $('chatConvFilter').value = 'nonexistent-xyz';
    $('chatConvFilter').dispatchEvent({ type: 'input' });
    assert.equal($('chatConvFilter').dataset.visibleCount, '0');
    assert.equal([...document.querySelectorAll('#conversationList .conv-item')].filter((n) => !n.hidden).length, 0);
    assert.match($('conversationList').textContent, /No matching conversations/);

    // Escape clears filter & stops propagation, restoring exact preserved row nodes
    let stopped = false;
    $('chatConvFilter').dispatchEvent({ type: 'keydown', key: 'Escape', preventDefault() {}, stopPropagation() { stopped = true; } });
    assert.equal(stopped, true, 'Escape on non-empty filter stops propagation');
    assert.equal($('chatConvFilter').value, '');
    const restoredRows = [...document.querySelectorAll('#conversationList .conv-item')].filter((n) => !n.hidden);
    assert.equal(restoredRows.length, 3);
    assert.deepEqual(restoredRows, rowNodesBefore, 'clearing filter keeps the exact original row DOM nodes');

    // 4-second inline Delete? confirmation
    const findByAria = (root, label) => root.querySelectorAll('button').find((b) => b.getAttribute('aria-label') === label) || null;
    const rowC2 = () => document.querySelector('.conv-item[data-chat="c2"]');
    const delBtn = findByAria(rowC2(), 'Delete conversation');
    assert.ok(delBtn, 'delete button present on c2 row');
    delBtn.click();
    const confirmBtn = rowC2().querySelector('.btn.danger');
    assert.ok(confirmBtn && confirmBtn.textContent === 'Delete?', 'clicking trash morphs into inline Delete?');
    const resetTimer = timers.findLast((t) => t.ms === 4000);
    assert.ok(resetTimer, '4s confirmation timeout registered');
    resetTimer.fn();
    assert.equal(rowC2().querySelector('.btn.danger'), null, '4s expiry reverts Delete? button');

    // Clicking Delete? deletes the chat
    findByAria(rowC2(), 'Delete conversation').click();
    rowC2().querySelector('.btn.danger').click();
    assert.equal(ctx.__get().chats.length, 2);
    assert.equal($('chatConvCountHost').textContent.trim(), '2 / 50');
  }

  // 3. Thinking, Read vs Write Tool-result blocks, Semantic #editBanner & Composer Chip Tones
  {
    $('chatMessages').textContent = '';
    const asst = ctx.appendMessageNode({ role: 'assistant', reasoning: 'Checking bounds', content: 'Done.' }, { last: true });
    assert.equal(asst.querySelector('details.thinking use')?.getAttribute('href'), '#i-spark', 'Thinking block has #i-spark icon');
    assert.equal(asst.querySelector('details.thinking .t-body').textContent, 'Checking bounds');

    const readTool = ctx.appendMessageNode(
      { role: 'tool', name: 'read_file', content: 'const x = 1;' },
      { toolCall: { function: { name: 'read_file', arguments: '{"path":"src/a.js"}' } } }
    );
    assert.equal(readTool.classList.contains('tool-result'), true);
    assert.equal(readTool.classList.contains('tool-write'), false);
    assert.equal(readTool.dataset.toolName, 'read_file');
    assert.equal(readTool.dataset.toolKind, 'read');
    assert.equal(readTool.dataset.toolStatus, 'ok');

    const writeTool = ctx.appendMessageNode(
      { role: 'tool', name: 'edit_file', content: 'edited src/a.js: 1 replacement' },
      { toolCall: { function: { name: 'edit_file', arguments: '{"path":"src/a.js"}' } } }
    );
    assert.equal(writeTool.classList.contains('tool-write'), true);
    assert.equal(writeTool.dataset.toolKind, 'write');
    assert.equal(writeTool.dataset.toolStatus, 'ok');

    const deniedTool = ctx.appendMessageNode(
      { role: 'tool', name: 'write_file', content: 'refused: writing files is off' },
      { toolCall: { function: { name: 'write_file', arguments: '{"path":"out.txt"}' } } }
    );
    assert.equal(deniedTool.dataset.toolStatus, 'denied');

    // Real stream.js denied / errored / cancelled tool outputs + no false positive on read_file prose
    const userDenied = ctx.appendMessageNode(
      { role: 'tool', name: 'fetch_url', content: 'Tool call denied by user: outbound URL to evil.example blocked' },
      { toolCall: { function: { name: 'fetch_url', arguments: '{"url":"https://evil.example"}' } } }
    );
    assert.equal(userDenied.dataset.toolStatus, 'denied', 'real stream.js user denial maps to denied');

    const streamErr = ctx.appendMessageNode(
      { role: 'tool', name: 'read_file', content: 'Tool error: ENOENT' },
      { toolCall: { function: { name: 'read_file', arguments: '{"path":"missing.txt"}' } } }
    );
    assert.equal(streamErr.dataset.toolStatus, 'error', 'real stream.js Tool error maps to error');

    const streamCancel = ctx.appendMessageNode(
      { role: 'tool', name: 'web_search', content: 'Tool call cancelled' },
      { toolCall: { function: { name: 'web_search', arguments: '{"query":"zig"}' } } }
    );
    assert.equal(streamCancel.dataset.toolStatus, 'error', 'real stream.js Tool call cancelled maps to error');

    const proseOk = ctx.appendMessageNode(
      { role: 'tool', name: 'read_file', content: 'Error handling guide for API callers\nDetails follow.' },
      { toolCall: { function: { name: 'read_file', arguments: '{"path":"docs/errors.md"}' } } }
    );
    assert.equal(proseOk.dataset.toolStatus, 'ok', 'read_file prose starting with "Error " does not false-positive as error');

    // Semantic #editBanner (bound cleanly via SushiUI.Banner adopting #editText)
    ctx.beginEdit(0, null);
    assert.equal($('editBanner').hidden, false);
    assert.equal($('editBanner').dataset.ui, 'banner');
    assert.equal($('editBanner').dataset.tone, 'info');
    assert.equal($('editBanner').dataset.visible, 'true');
    assert.equal($('editText').classList.contains('ui-banner-msg'), true, '#editText adopted as Banner msgEl');
    assert.match($('editText').textContent, /Editing your message/);
    assert.equal($('editBanner').querySelectorAll('.ui-banner-msg').length, 1, 'no duplicate .ui-banner-msg span created');
    ctx.endEdit(true);
    assert.equal($('editBanner').hidden, true);
    assert.equal($('editBanner').dataset.visible, 'false');
    assert.equal($('editText').textContent, '');

    // Composer divider & semantic chip tones
    const rowChildren = [...document.querySelector('.composer-row').children];
    const modelIdx = rowChildren.indexOf($('composerModelLabel'));
    const sepIdx = rowChildren.findIndex((n) => n.classList.contains('composer-sep'));
    const dirIdx = rowChildren.indexOf($('directoryButton'));
    assert.ok(modelIdx >= 0 && sepIdx === modelIdx + 1 && dirIdx === sepIdx + 1, '.composer-sep divides Model chip from Workspace/Tools chips');

    $('editButton').setAttribute('aria-pressed', 'true');
    $('alwaysAllowButton').setAttribute('aria-pressed', 'true');
    ctx.syncComposerChipTones();
    assert.equal($('editButton').dataset.tone, 'warn');
    assert.equal($('alwaysAllowButton').dataset.tone, 'ok');
    $('editButton').setAttribute('aria-pressed', 'false');
    $('alwaysAllowButton').setAttribute('aria-pressed', 'false');
    ctx.syncComposerChipTones();
    assert.equal($('editButton').dataset.tone, 'neutral');
    assert.equal($('alwaysAllowButton').dataset.tone, 'neutral');
  }

  // 4. All 4 Right-Inspector Domain Panes
  {
    const panes = [...document.querySelectorAll('#chatRightbar details.ui-domain-pane')];
    assert.equal(panes.length, 4, '4 domain panes in #chatRightbar');
    assert.deepEqual(
      panes.map((p) => p.dataset.domain),
      ['model-thinking', 'sampling', 'telemetry', 'prompt-cache'],
      'all 4 expected domain keys present in exact DOM order'
    );
    for (const p of panes) {
      assert.equal(p.dataset.ui, 'collapsible-pane');
      assert.equal(p.dataset.state, 'open');
    }
    panes[0].open = false;
    panes[0].dispatchEvent({ type: 'toggle' });
    assert.equal(panes[0].dataset.state, 'closed', 'details toggle keeps data-state synced');
    panes[0].open = true;
    panes[0].dispatchEvent({ type: 'toggle' });
    assert.equal(panes[0].dataset.state, 'open');

    // Domain 1: Model / Thinking summary
    assert.equal($('chatModelDomainSum').textContent, 'Qwen-VL · high');
    assert.ok($('chatModelDomainBadges').querySelector('.dot.ok'));

    // Domain 2: Generation — customized count, invalid count, hand-edited thinking budget, Reset
    assert.equal(ctx.chatCustomizedCount(), 0);
    assert.equal($('chatSamplingDomainSum').textContent, 'Model defaults');
    assert.equal($('chatOptionsReset').disabled, true);

    $('optTemperature').value = '0.7';
    $('optSystem').value = 'Be concise.';
    $('optThinkBudget').value = '3000';
    ctx.checkChatNumbers();
    assert.equal(ctx.chatCustomizedCount(), 3);
    assert.equal($('chatDomainSampling').dataset.customizedCount, '3');
    assert.equal($('chatDomainSampling').dataset.invalidCount, '0');
    assert.match($('chatSamplingDomainBadges').textContent, /3 customized/);
    assert.equal($('chatStageHead').dataset.customizedCount, '3');
    assert.match($('chatStageCustomHost').textContent, /3 custom/);
    assert.equal($('chatOptionsReset').disabled, false);

    // Invalid number in Generation sets invalid badge on Generation only; collapsed pane auto-opens on chatSettingsOk()
    $('optTemperature').value = '9.9';
    ctx.checkChatNumbers();
    assert.equal($('chatDomainSampling').dataset.invalidCount, '1');
    assert.equal($('chatDomainModel').dataset.invalidCount, '0');
    assert.match($('chatSamplingDomainBadges').textContent, /1 invalid/);
    $('chatDomainSampling').open = false;
    $('chatDomainSampling').dataset.state = 'closed';
    assert.equal(ctx.chatSettingsOk(), false, 'chatSettingsOk blocks invalid settings');
    assert.equal($('chatDomainSampling').open, true, 'chatSettingsOk auto-opens collapsed Generation pane');
    assert.equal($('chatDomainSampling').dataset.state, 'open', 'chatSettingsOk syncs data-state="open" immediately');

    // Stage custom pill click also syncs data-state="open" synchronously
    $('chatDomainSampling').open = false;
    $('chatDomainSampling').dataset.state = 'closed';
    $('chatStageCustomHost').querySelector('button').click();
    assert.equal($('chatDomainSampling').open, true);
    assert.equal($('chatDomainSampling').dataset.state, 'open', 'stage custom pill syncs data-state="open" immediately');

    // Invalid Thinking budget flags Model / Thinking domain (not Generation)
    $('optTemperature').value = '';
    $('optThinkBudget').value = '0';
    ctx.checkChatNumbers();
    assert.equal($('chatDomainModel').dataset.invalidCount, '1');
    assert.equal($('chatDomainSampling').dataset.invalidCount, '0');
    assert.match($('chatModelDomainBadges').textContent, /1 invalid/);
    assert.equal($('chatOptionsReset').disabled, false, 'Reset stays enabled when Thinking budget is invalid');

    // Reset clears all customized + invalid counts back to 0
    $('chatOptionsReset').click();
    assert.equal(ctx.chatCustomizedCount(), 0);
    assert.equal($('chatDomainModel').dataset.invalidCount, '0');
    assert.equal($('chatDomainSampling').dataset.customizedCount, '0');
    assert.equal($('chatDomainSampling').dataset.invalidCount, '0');
    assert.equal($('chatSamplingDomainSum').textContent, 'Model defaults');
    assert.equal($('chatStageCustomHost').textContent.trim(), '');
    assert.equal($('chatOptionsReset').disabled, true);

    // Domain 3: Prompt cache (SSD) with MeterBar (reuses StatusPill node across updates)
    const GiB = 1024 ** 3;
    ctx.renderPrefixCache({ disk_bytes: 20 * GiB, disk_used_bytes: 5 * GiB, disk_entries: 4 });
    assert.equal($('prefixCacheSection').hidden, false);
    assert.equal($('chatCacheDomainSum').textContent, '5.00 / 20.0 GiB · 4 entries');
    assert.equal($('chatCacheDomainBadges').textContent.trim(), '25%');
    const cachePillNode = $('chatCacheDomainBadges').firstElementChild;
    assert.equal($('prefixCacheMeterWrap').dataset.tone, 'info');
    assert.equal($('prefixCacheMeterWrap').dataset.pct, '25');
    assert.equal($('prefixCacheMeter').getAttribute('aria-valuenow'), '25');

    // Warn escalation >= 85% updates pill in-place
    ctx.renderPrefixCache({ disk_bytes: 20 * GiB, disk_used_bytes: 18 * GiB, disk_entries: 12 });
    assert.equal($('chatCacheDomainBadges').textContent.trim(), '90%');
    assert.equal($('chatCacheDomainBadges').firstElementChild, cachePillNode, 'cache % pill updates in-place without DOM churn');
    assert.equal($('prefixCacheMeterWrap').dataset.tone, 'warn');

    // Domain 4: Last request (.adv, 2-up KPIs + all 8 exact .perf-row rows, pill updated in-place)
    const telemetryPane = $('chatDomainTelemetry');
    assert.equal(telemetryPane.classList.contains('adv'), true, 'Last request preserves .adv class for Compact/Advanced toggle');
    assert.equal(telemetryPane.querySelectorAll('.perf-row').length, 8, 'all 8 exact .perf-row rows preserved');
    const telPillNode = $('chatTelemetryDomainBadges').firstElementChild;
    setNow(20_000);
    ctx.perfMon.begin([{ function: { name: 'read_file' } }]);
    assert.equal($('perfStatus').textContent, 'streaming');
    assert.match($('chatTelemetryDomainBadges').textContent, /streaming/);
    assert.equal($('chatTelemetryDomainBadges').firstElementChild, telPillNode, 'telemetry status pill updates in-place');
    setNow(20_250);
    ctx.perfMon.delta();
    setNow(21_250);
    ctx.perfMon.finish({ prompt_tokens: 1200, completion_tokens: 140, prompt_tokens_details: { cached_tokens: 800 } }, { prompt_per_second: 1420.5, predicted_per_second: 72.4 }, false);
    assert.equal($('perfKpiGen').textContent, '72.4 tok/s');
    assert.equal($('perfKpiPre').textContent, '1420.5 tok/s');
    assert.equal($('chatTelemetryDomainSum').textContent, '72.4 tok/s · 140 tok');
    assert.match($('chatTelemetryDomainBadges').textContent, /idle/);
    assert.equal($('chatTelemetryDomainBadges').firstElementChild, telPillNode, 'telemetry status pill stays reused after finish');

    // Compact mode hint button triggers Advanced mode
    $('chatSwitchAdvBtn').click();
    assert.equal(navClicks.advanced, 1, 'Compact hint Advanced button switches to Advanced mode');
  }

  // 5. Regression tests: noChatModel() opens collapsed desktop rightbar + #chatDomainModel (#196 #15)
  //    & data-busy sync alongside aria-busy (#195 #5)
  {
    // Collapse right sidebar & #chatDomainModel on desktop (matchMedia returns matches: false)
    $('chatPanel').classList.remove('right-open');
    $('chatDomainModel').open = false;
    $('chatDomainModel').dataset.state = 'closed';
    let selectFocused = 0;
    $('modelSelect').focus = () => { selectFocused += 1; };

    ctx.noChatModel();
    assert.equal($('chatPanel').classList.contains('right-open'), true, 'noChatModel() opens collapsed desktop right sidebar');
    assert.equal($('chatDomainModel').open, true, 'noChatModel() expands collapsed #chatDomainModel details');
    assert.equal($('chatDomainModel').dataset.state, 'open', 'noChatModel() syncs #chatDomainModel data-state="open"');
    assert.equal(selectFocused, 1, 'noChatModel() focuses #modelSelect after revealing it');

    // Verify data-busy stays synced with aria-busy on Load / Retry load buttons
    modelStore.list = [
      { id: 'DS4.1-unloaded', state: 'unloaded', loaded: false, capabilities: ['chat'], context_length: 65536, reasoning_efforts: ['off', 'high'], default_reasoning_effort: 'high' },
    ];
    modelStore.emit();
    $('modelSelect').value = 'DS4.1-unloaded';
    $('modelSelect').dispatchEvent({ type: 'change' });
    const idleBannerBtn = $('chatEmptyReady').querySelector('button[data-ui="action-button"]');
    assert.ok(idleBannerBtn, 'unloaded model empty banner has Load now button');
    assert.equal(idleBannerBtn.dataset.busy, 'false', 'idle banner Load now has data-busy="false"');
    const idleStatusBtn = $('modelStatus').querySelector('button');
    assert.ok(idleStatusBtn, 'unloaded modelStatus has Load now button');
    assert.equal(idleStatusBtn.dataset.busy, 'false', 'idle modelStatus Load now has data-busy="false"');

    modelStore.pending.set('DS4.1-unloaded', 'load');
    ctx.renderModelStatus();
    const busyStatusBtn = $('modelStatus').querySelector('button');
    assert.ok(busyStatusBtn, 'pending modelStatus still renders disabled Loading… button');
    assert.equal(busyStatusBtn.getAttribute('aria-busy'), 'true');
    assert.equal(busyStatusBtn.dataset.busy, 'true', 'data-busy syncs with aria-busy="true" when pending');
    modelStore.pending.delete('DS4.1-unloaded');
  }

  // 6. Streaming incremental block freezing + thinkingBody Text.appendData + markdown indentOf/tableCells
  {
    const mdStart = mainScript.indexOf('function maskCodeSpans(');
    const mdEnd = mainScript.indexOf('function readSsePayloads(');
    const svStart = mainScript.indexOf('function createStreamingView(');
    const svEnd = mainScript.indexOf('function replyMeta(');
    assert.ok(mdStart > 0 && mdEnd > mdStart && svStart > 0 && svEnd > svStart, 'must locate markdown.js and createStreamingView');

    const streamDoc = createMiniDocument('<div id="chatEmpty"></div><div id="chatScroll"><div id="chatMessages"></div></div>');
    const origText = streamDoc.createTextNode.bind(streamDoc);
    let appendDataCalls = 0;
    streamDoc.createTextNode = (val) => {
      const t = origText(val);
      t.appendData = (delta) => { appendDataCalls += 1; t.nodeValue += String(delta); };
      return t;
    };
    const origCreateEl = streamDoc.createElement.bind(streamDoc);
    const patchNode = (n) => {
      if (!n.prepend) {
        n.prepend = (...nodes) => {
          const first = n.childNodes[0] || null;
          for (const ch of nodes) n.insertBefore(ch, first);
        };
      }
      return n;
    };
    streamDoc.createElement = (tag) => patchNode(origCreateEl(tag));
    patchNode(streamDoc.getElementById('chatMessages'));
    let rafQueue = [];
    const sWin = {
      document: streamDoc,
      window: null,
      $: (id) => streamDoc.getElementById(id),
      el: (tag, cls, text) => {
        const n = streamDoc.createElement(tag);
        if (cls) n.className = cls;
        if (text !== undefined) n.textContent = String(text);
        return n;
      },
      icon: (name, size = 13) => {
        const svg = streamDoc.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('width', size);
        return svg;
      },
      isChatAtBottom: () => true,
      scrollChat: () => {},
      captureChatScroll: () => ({ atBottom: true, scrollTop: 0 }),
      requestAnimationFrame: (fn) => { rafQueue.push(fn); return rafQueue.length; },
      cancelAnimationFrame: () => {},
      setTimeout: () => 1,
      clearTimeout: () => {},
      setInterval: () => 1,
      clearInterval: () => {},
      performance: { now: () => 100 },
      copyText: () => {},
    };
    sWin.window = sWin;
    const sCtx = vm.createContext(sWin);
    vm.runInContext(mainScript.slice(mdStart, mdEnd), sCtx);
    vm.runInContext(mainScript.slice(svStart, svEnd), sCtx);

    // Verify fast indentOf with spaces & tabs
    assert.equal(sCtx.indentOf('  - a'), 2);
    assert.equal(sCtx.indentOf('\t  - a'), 6);
    assert.equal(sCtx.indentOf('plain'), 0);

    // Verify table rendering with cached tableCells
    const tblHost = sWin.el('div');
    tblHost.appendChild(sCtx.renderMarkdown('| A | B |\n|:---|---:|\n| 1 | 2 |\n| 3 | 4 |'));
    assert.equal(tblHost.querySelectorAll('th').length, 2);
    assert.equal(tblHost.querySelectorAll('td').length, 4);
    assert.equal(tblHost.querySelectorAll('td')[3].textContent, '4');

    // Indented code blocks: 4 spaces / tab, blank lines kept inside, trailing blanks trimmed, prefix stripped
    const mdHost = (src) => { const h = sWin.el('div'); h.appendChild(sCtx.renderMarkdown(src)); return h; };

    // V1-08: CommonMark exact-N backtick code spans in maskCodeSpans, normalizeMarkdownNewlines, and tableCells
    {
      const unclosed1 = mdHost('`a``');
      assert.equal(unclosed1.querySelectorAll('code').length, 0, 'V1-08: `a`` has no exact-1 closing run');
      assert.equal(unclosed1.textContent, '`a``');

      const unclosed2 = mdHost('``a```');
      assert.equal(unclosed2.querySelectorAll('code').length, 0, 'V1-08: ``a``` has no exact-2 closing run');
      assert.equal(unclosed2.textContent, '``a```');

      const nestedTicks = mdHost('``use ```js``');
      assert.equal(nestedTicks.querySelectorAll('code').length, 1, 'V1-08: ``use ```js`` closes on exact-2 backticks');
      assert.equal(nestedTicks.querySelector('code').textContent, 'use ```js');

      const tblCode = mdHost('| ``a | b`` | c |\n| --- | --- |\n| ``x | y`` | z |');
      assert.deepEqual([...tblCode.querySelectorAll('th')].map((n) => n.textContent), ['a | b', 'c'], 'V1-08: even-backtick pipe in table header');
      assert.deepEqual([...tblCode.querySelectorAll('td')].map((n) => n.textContent), ['x | y', 'z'], 'V1-08: even-backtick pipe in table body');
      assert.equal(tblCode.querySelector('th code')?.textContent, 'a | b');
      assert.equal(tblCode.querySelector('td code')?.textContent, 'x | y');

      const unclosedTbl = mdHost('| `a | b |\n| --- | --- |\n| `x`` | y |');
      assert.deepEqual([...unclosedTbl.querySelectorAll('th')].map((n) => n.textContent), ['`a', 'b'], 'V1-08: unclosed backtick does not swallow table pipe');
      assert.deepEqual([...unclosedTbl.querySelectorAll('td')].map((n) => n.textContent), ['`x``', 'y']);

      const norm = sCtx.normalizeMarkdownNewlines('See ``a\\n\\nb`` and ``use ```js\\n\\nfoo``\\n\\n- item');
      assert.equal(norm, 'See ``a\\n\\nb`` and ``use ```js\\n\\nfoo``\n\n- item', 'V1-08: normalizeMarkdownNewlines preserves exact-N multi-backtick spans');

      const sentinel = sCtx.normalizeMarkdownNewlines('`code` \\uE0020\\uE003\\n\\n- item'.replace('\\uE002', '\uE002').replace('\\uE003', '\uE003'));
      assert.equal(sentinel, '`code` 0\n\n- item', 'normalizeMarkdownNewlines strips literal PUA sentinels instead of injecting masked spans or undefined');
      const sentinelOob = sCtx.normalizeMarkdownNewlines('`code` \uE0029\uE003\\n\\n- item');
      assert.equal(sentinelOob, '`code` 9\n\n- item', 'normalizeMarkdownNewlines strips out-of-range PUA sentinels without emitting undefined');
    }

    // V1-26: stray [ must not hijack subsequent markdown link; http(s) scheme check is case-insensitive
    {
      const stray = mdHost('Note [1 [docs](https://example.com)');
      const links = stray.querySelectorAll('a');
      assert.equal(links.length, 1, 'V1-26: stray [ keeps following link intact');
      assert.equal(links[0].textContent, 'docs', 'V1-26: link text is not hijacked by stray [');
      assert.equal(links[0].href, 'https://example.com');
      assert.equal(stray.textContent, 'Note [1 docs');

      const upperHttps = mdHost('[docs](HTTPS://example.com/Path)');
      assert.equal(upperHttps.querySelectorAll('a').length, 1, 'V1-26: uppercase HTTPS:// links render');
      assert.equal(upperHttps.querySelector('a').textContent, 'docs');
      assert.equal(upperHttps.querySelector('a').href, 'HTTPS://example.com/Path');

      const mixedHttp = mdHost('[plain](Http://example.com)');
      assert.equal(mixedHttp.querySelectorAll('a').length, 1, 'V1-26: mixed-case Http:// links render');
      assert.equal(mixedHttp.querySelector('a').href, 'Http://example.com');

      const strayImg = sWin.el('div');
      strayImg.appendChild(sCtx.inlineNodes('Note [1 ![pic](HTTPS://example.com/a.png)', { allowImages: false }));
      assert.equal(strayImg.querySelectorAll('a').length, 1, 'V1-26: stray [ before image does not hijack alt/text');
      assert.equal(strayImg.querySelector('a').textContent, 'pic', 'V1-26: image label is not hijacked by stray [');
      assert.equal(strayImg.querySelector('a').href, 'HTTPS://example.com/a.png');
      assert.equal(strayImg.textContent, 'Note [1 pic', 'V1-26: text before ![ stays plain text');
    }
    const indented = mdHost('Intro\n\n    const a = 1;\n\n      const b = 2;\n\n\nAfter');
    assert.equal(indented.querySelectorAll('pre code').length, 1, '4-space indented lines render one code block');
    assert.equal(indented.querySelector('pre code').textContent, 'const a = 1;\n\n  const b = 2;', 'prefix stripped, inner blanks kept, trailing blanks trimmed');
    assert.equal(indented.querySelectorAll('p').length, 2, 'text before and after stays paragraphs');
    assert.equal(mdHost('\tfoo()\n\t\tbar()').querySelector('pre code').textContent, 'foo()\n\tbar()', 'tab-indented lines render a code block');
    assert.equal(mdHost('para\n    still para').querySelectorAll('pre').length, 0, 'indented line continuing a paragraph is not code');
    assert.equal(mdHost('- a\n    - b').querySelectorAll('pre').length, 0, 'nested list item is not indented code');

    // Fenced code nested in list items renders a real code block inside the <li>, keeping text before and after
    for (const [tag, marker] of [['ul', '-'], ['ol', '1.']]) {
      const pad = ' '.repeat(marker.length + 1);
      const nested = mdHost(`${marker} Before text\n${pad}\`\`\`js\n${pad}let x = 1;\n${pad}\`\`\`\n${pad}After text\n${marker === '-' ? '-' : '2.'} Second`);
      assert.equal(nested.querySelectorAll(tag).length, 1, `${tag}: one list`);
      const items = nested.querySelectorAll('li');
      assert.equal(items.length, 2, `${tag}: two items`);
      assert.equal(items[0].querySelector('pre code').textContent, 'let x = 1;', `${tag}: fence is a code block inside the li`);
      assert.ok(items[0].textContent.includes('Before text') && items[0].textContent.includes('After text'), `${tag}: text around the fence is preserved`);
      assert.equal(items[1].querySelectorAll('pre').length, 0);
    }
    // A blank line before the nested fence keeps the item (and numbering) in one list
    const gap = mdHost('1. First\n\n   ```\n   code\n\n   more\n   ```\n2. Second');
    assert.equal(gap.querySelectorAll('ol').length, 1, 'blank line before nested fence does not split the list');
    assert.equal(gap.querySelectorAll('li').length, 2);
    assert.equal(gap.querySelectorAll('li')[0].querySelector('pre code').textContent, 'code\n\nmore');
    // Unclosed nested fence at EOF terminates and renders what it has
    const unclosed = mdHost('- item\n  ```py\n  print(1)\n\n  print(2)');
    assert.equal(unclosed.querySelector('li pre code').textContent, 'print(1)\n\nprint(2)', 'unclosed nested fence runs to EOF');
    assert.equal(mdHost('- item\n  ```').querySelectorAll('li pre').length, 1, 'fence opener as last line terminates');
    // Blank-separated indented code or prose after a list item must not be flattened into the <li>
    const afterList = mdHost('- a\n\n    function foo() {\n      return 42;\n    }');
    assert.equal(afterList.querySelector('li').textContent, 'a', 'indented code after a list is not folded into the item');
    assert.equal(afterList.querySelector('li pre'), null);
    assert.equal(afterList.querySelector('pre code').textContent, 'function foo() {\n  return 42;\n}', 'it stays a separate code block with formatting intact');
    const loose = mdHost('- p1\n\n  p2');
    assert.equal(loose.querySelector('li').textContent, 'p1', 'blank-separated prose is not glued to the item');
    assert.equal(loose.querySelectorAll('p').length, 1);
    // A four-space indented list or table continues the paragraph rather than interrupting it
    const lazyList = mdHost('para\n    - item');
    assert.equal(lazyList.querySelectorAll('li').length + lazyList.querySelectorAll('pre').length, 0, 'indented list does not interrupt a paragraph');
    assert.equal(lazyList.querySelectorAll('p').length, 1);
    const lazyTable = mdHost('para\n    | A | B |\n    |---|---|');
    assert.equal(lazyTable.querySelectorAll('table').length + lazyTable.querySelectorAll('pre').length, 0, 'indented table does not interrupt a paragraph');
    assert.equal(lazyTable.querySelectorAll('p').length, 1);
    assert.equal(mdHost('para\n  - item').querySelectorAll('li').length, 1, 'a list indented under four spaces still interrupts');
    const manyBlank = mdHost('- a' + '\n'.repeat(20000) + 'tail');
    assert.equal(manyBlank.querySelectorAll('li').length, 1, 'long blank runs after a list item stay linear');

    // Verify incremental createStreamingView: frozen blocks stay identical across frames, open fences never split
    const view = sCtx.createStreamingView();
    const flushRaf = () => { const q = rafQueue; rafQueue = []; for (const fn of q) fn(); };
    view.reasoning += 'Step 1. ';
    view.schedule();
    flushRaf();
    const thinkTextNode = view.thinkingBody.firstChild;
    view.reasoning += 'Step 2.';
    view.schedule();
    flushRaf();
    assert.equal(view.thinkingBody.firstChild, thinkTextNode, 'thinkingBody keeps same Text node across frames');
    assert.equal(view.thinkingBody.textContent, 'Step 1. Step 2.');
    assert.equal(appendDataCalls, 2, 'thinkingBody uses Text.appendData for deltas');

    view.text += 'First paragraph.\n\n```js\nconst a = 1;\n\nconst b = 2;';
    view.schedule();
    flushRaf();
    const firstP = view.contentEl.children[0];
    assert.equal(firstP.tagName, 'P');
    assert.equal(firstP.textContent, 'First paragraph.');
    // Blank line inside open code fence must NOT split the code block!
    assert.equal(view.contentEl.querySelectorAll('.code-block').length, 1);
    const liveCodeBlock = view.contentEl.querySelector('.code-block');
    const liveCodeText = liveCodeBlock.querySelector('pre code').firstChild;
    const liveCopyBtn = liveCodeBlock.querySelector('button[aria-label="Copy code"]');
    const appendBeforeCodeDelta = appendDataCalls;

    // Streaming more tokens inside the open fence appends in O(1) to the live Text node without rebuilding .code-block or Copy DOM
    view.text += '\nconst c = 3;';
    view.schedule();
    flushRaf();
    assert.strictEqual(view.contentEl.querySelector('.code-block'), liveCodeBlock, 'open fence keeps exact .code-block DOM node');
    assert.strictEqual(liveCodeBlock.querySelector('pre code').firstChild, liveCodeText, 'open fence keeps exact <code> Text node');
    assert.strictEqual(liveCodeBlock.querySelector('button[aria-label="Copy code"]'), liveCopyBtn, 'open fence preserves Copy button DOM mid-stream');
    assert.equal(appendDataCalls, appendBeforeCodeDelta + 1, 'open fence delta uses Text.appendData');
    assert.equal(liveCodeText.textContent, 'const a = 1;\n\nconst b = 2;\nconst c = 3;');

    // Close fence + add trailing paragraph -> firstP remains exact same frozen DOM node!
    view.text += '\n```\n\nTrailing para';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.children[0], firstP, 'frozen first paragraph node is preserved without DOM rebuild');
    const frozenCode = view.contentEl.children[1];
    assert.ok(frozenCode.classList.contains('code-block'), 'closed code block is frozen');
    assert.equal(frozenCode.querySelector('pre code').textContent, 'const a = 1;\n\nconst b = 2;\nconst c = 3;');
    assert.equal(view.contentEl.children[2].textContent, 'Trailing para');

    // Verify chatTitle() WeakMap cache invalidates when chat.messages is replaced with a same-length array
    const replaceableChat = { id: 'rep1', title: '', messages: [{ role: 'assistant', content: 'only asst' }] };
    assert.equal(ctx.chatTitle(replaceableChat), 'New chat');
    replaceableChat.messages = [{ role: 'user', content: 'Fresh user message' }];
    assert.equal(ctx.chatTitle(replaceableChat), 'Fresh user message', 'chatTitle invalidates on same-length messages array replacement');

    // Stream more tokens into trailing paragraph -> BOTH firstP and frozenCode stay exact same DOM nodes!
    view.text += ' continues!';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.children[0], firstP, 'firstP stays frozen');
    assert.equal(view.contentEl.children[1], frozenCode, 'closed code block stays frozen');
    assert.equal(view.contentEl.children[2].textContent, 'Trailing para continues!');

    // Resetting state.text to empty or shorter than scanPos clears contentEl cleanly without stale cursors
    view.text = '';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.textContent, '', 'clearing state.text empties contentEl');
    view.text = 'Short reset';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.textContent, 'Short reset', 'streaming recovers cleanly after reset');

    // Partial closing fence without trailing \n must neither leak ``` into live <code> nor corrupt ```extra\n
    view.text = '```js\nconst a = 1;\n';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.querySelector('pre code').textContent, 'const a = 1;\n');
    // Case A: closing backticks arrive before \n
    view.text += '```';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.querySelector('pre code').textContent, 'const a = 1;', 'partial closing fence without \\n must not leak backticks into live <code>');
    // Case B: turns out not to be a closer (```extra\n) — literal ``` line is preserved, not dropped
    view.text += 'extra\n';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.querySelector('pre code').textContent, 'const a = 1;\n```extra\n', 'non-closing ```extra\\n preserves literal backticks cleanly');
    // Subsequent code line resumes O(1) appendData cleanly
    const resumedCodeText = view.contentEl.querySelector('pre code').firstChild;
    const appendBeforeResume = appendDataCalls;
    view.text += 'const b = 2;\n';
    view.schedule();
    flushRaf();
    assert.strictEqual(view.contentEl.querySelector('pre code').firstChild, resumedCodeText, 'O(1) openCodeTextNode resumes cleanly after non-closer line');
    assert.equal(appendDataCalls, appendBeforeResume + 1);
    assert.equal(resumedCodeText.textContent, 'const a = 1;\n```extra\nconst b = 2;\n');
    // Final close
    view.text += '```\n';
    view.schedule();
    flushRaf();
    assert.equal(view.contentEl.querySelector('pre code').textContent, 'const a = 1;\n```extra\nconst b = 2;');
    view.finalize();

    // Streaming commit scan vs indented code and blank-separated list content
    const streamFlow = (steps) => {
      const v = sCtx.createStreamingView();
      const seen = [];
      for (const chunk of steps) {
        v.text += chunk;
        v.schedule();
        flushRaf();
        seen.push([...v.contentEl.children]);
      }
      v.finalize();
      return { v, seen };
    };
    // (a) a fence-like line inside indented code must not trap the scan: later paragraphs still freeze
    const trap = streamFlow(['    # ex\n    ```js\n    x = 1\n\npara one\n\n', 'para two\n\n', 'para three\n\n']);
    assert.equal(trap.seen[2].length, 4, 'code block + three paragraphs');
    assert.equal(trap.seen[2][1], trap.seen[1][1], 'paragraph committed after indented code stays the same frozen node');
    assert.equal(trap.seen[2][2], trap.seen[1][2], 'later paragraphs freeze too');
    assert.equal(trap.seen[2][0].querySelector('pre code').textContent, '# ex\n```js\nx = 1');
    // The same trap must not open when indented code follows a list gap, a heading, or a closed fence
    for (const head of ['- a\n\n', '# H\n', '```js\na = 1\n```\n', '> q\n']) {
      const flow = streamFlow([`${head}    # ex\n    \`\`\`js\n    x = 1\n\npara one\n\n`, 'para two\n\n', 'para three\n\n']);
      const paras = (kids) => kids.filter((n) => n.tagName === 'P');
      assert.equal(paras(flow.seen[2]).length, 3, `${JSON.stringify(head)}: all paragraphs render`);
      assert.equal(paras(flow.seen[2])[0], paras(flow.seen[1])[0], `${JSON.stringify(head)}: paragraph after indented code freezes`);
      assert.equal(paras(flow.seen[2])[1], paras(flow.seen[1])[1], `${JSON.stringify(head)}: later paragraph freezes`);
      assert.ok(flow.seen[2].some((n) => n.querySelector && n.querySelector('pre code')?.textContent === '# ex\n```js\nx = 1'), `${JSON.stringify(head)}: indented block keeps its fence-like line as code`);
    }
    // (b) blank lines inside streamed indented code and list-nested fences do not split the block
    const codeFlow = streamFlow(['    a\n\n', '    b\n\nafter\n\n']);
    const codeKids = codeFlow.seen[1];
    assert.equal(codeKids.filter((n) => n.classList.contains('code-block')).length, 1, 'indented code with a blank line stays one block while streaming');
    assert.equal(codeKids[0].querySelector('pre code').textContent, 'a\n\nb');
    const listFlow = streamFlow(['1. First\n\n', '   ```js\n   x\n   ```\n2. Second\n\nTail\n\n']);
    const listKids = listFlow.seen[1];
    assert.equal(listKids.filter((n) => n.tagName === 'OL').length, 1, 'list with a blank-separated nested fence stays one <ol> while streaming');
    assert.equal(listKids[0].querySelector('li pre code').textContent, 'x');
    assert.equal(listKids[0].querySelectorAll('li').length, 2);
    // Plain paragraphs still freeze at each blank line
    const plain = streamFlow(['one\n\n', 'two\n\n']);
    assert.equal(plain.seen[1][0], plain.seen[0][0], 'ordinary paragraph freezes at its blank line');

    // Verify runResearchTurn appends assistant & tool nodes incrementally (zero full transcript rebuilds)
    const loopStart = mainScript.indexOf('const WEB_FILE_TOOLS =');
    const loopEnd = mainScript.indexOf('async function runTurn(', loopStart);
    const outStart = mainScript.indexOf('const OUTBOUND_HOST_ALLOWLIST =');
    const outEnd = mainScript.indexOf('const imagePreviewCache =', outStart);
    const appended = [];
    let fullRebuilds = 0;
    const turnChat = { id: 't1', messages: [{ role: 'user', content: 'hi' }] };
    const msgsHost = streamDoc.getElementById('chatMessages');
    msgsHost.replaceChildren();
    const rWin = {
      document: streamDoc,
      $: (id) => streamDoc.getElementById(id),
      currentChat: turnChat,
      isChatAtBottom: () => true,
      scrollChat: () => {},
      renderTranscript: () => { fullRebuilds += 1; },
      appendMessageNode: (msg, opts) => {
        const node = sWin.el('div', msg.role === 'assistant' ? 'msg assistant last' : 'thinking tool-result');
        msgsHost.appendChild(node);
        appended.push({ role: msg.role, node, toolCall: opts?.toolCall });
        return node;
      },
      approveToolCall: async () => 'allow',
      callResearchTools: async () => ({ text: 'file contents' }),
      streamReply: (() => {
        let round = 0;
        return async () => {
          round += 1;
          if (round === 1) return { text: 'Checking', reasoning: '', meta: null, tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'read_file', arguments: '{"path":"a.txt"}' } }] };
          return { text: 'Done', reasoning: '', meta: null, tool_calls: [] };
        };
      })(),
    };
    const rCtx = vm.createContext(rWin);
    vm.runInContext(mainScript.slice(outStart, outEnd), rCtx);
    vm.runInContext(mainScript.slice(loopStart, loopEnd), rCtx);
    return rCtx.runResearchTurn('m', turnChat.messages, { aborted: false }, [{ type: 'function', function: { name: 'read_file' } }], false, '/tmp', false).then(async () => {
      assert.equal(fullRebuilds, 0, 'runResearchTurn must not rebuild full transcript per tool call');
      assert.equal(appended.length, 2, 'assistant + tool nodes appended incrementally');
      assert.equal(appended[0].role, 'assistant');
      assert.equal(appended[0].node.dataset.mi, '1', 'assistant node.dataset.mi matches index 1');
      assert.equal(appended[1].role, 'tool');
      assert.equal(appended[1].node.dataset.mi, '2', 'tool node.dataset.mi matches index 2');
      assert.equal(appended[1].toolCall?.id, 'tc1');

      // .msg.last must never go stale: assistant -> tool -> assistant -> tool leaves it only on the newest assistant, and none after a tool
      const lastChat = { id: 't2', messages: [{ role: 'user', content: 'hi' }] };
      const lastHost = streamDoc.getElementById('chatMessages');
      lastHost.replaceChildren();
      const lastCounts = [];
      const lWin = {
        ...rWin,
        currentChat: lastChat,
        appendMessageNode: (msg, opts) => {
          const node = sWin.el('div', `msg ${msg.role}${opts?.last ? ' last' : ''}`);
          lastHost.appendChild(node);
          lastCounts.push({ role: msg.role, last: lastHost.querySelectorAll('.msg.last').length, onNew: node.classList.contains('last') });
          return node;
        },
        streamReply: (() => {
          let round = 0;
          return async () => {
            round += 1;
            if (round <= 2) return { text: `Step ${round}`, reasoning: '', meta: null, tool_calls: [{ id: `tc${round}`, type: 'function', function: { name: 'read_file', arguments: '{}' } }] };
            return { text: 'Done', reasoning: '', meta: null, tool_calls: [] };
          };
        })(),
      };
      lWin.window = lWin;
      const lCtx = vm.createContext(lWin);
      vm.runInContext(mainScript.slice(outStart, outEnd), lCtx);
      vm.runInContext(mainScript.slice(loopStart, loopEnd), lCtx);
      await lCtx.runResearchTurn('m', lastChat.messages, { aborted: false }, [{ type: 'function', function: { name: 'read_file' } }], false, '/tmp', false);
      assert.deepEqual(lastCounts.map((c) => c.role), ['assistant', 'tool', 'assistant', 'tool']);
      assert.deepEqual(lastCounts.map((c) => c.last), [1, 0, 1, 0], 'at most one .msg.last, never left on an intermediate assistant after a tool message');
      assert.deepEqual(lastCounts.map((c) => c.onNew), [true, false, true, false], 'only assistant nodes are created as last');
      assert.equal(lastHost.querySelectorAll('.msg.last').length, 0, 'no stale .msg.last after a tool round');

      // 7. Verify imagePreviewCache 24 MiB byte-capped LRU & promise-ref drop on settle
      const imgStart = mainScript.indexOf('const imagePreviewCache =');
      const imgEnd = mainScript.indexOf('function sanitizedSvgSource(', imgStart);
      assert.ok(imgStart > 0 && imgEnd > imgStart);
      const big10M = 'data:image/png;base64,' + 'A'.repeat(10 * 1024 * 1024);
      const imgCtx = vm.createContext({
        el: (tag, cls, text) => ({ tag, className: cls || '', textContent: text ?? '', hidden: false, src: '', alt: '', href: '', target: '', rel: '', children: [], append(...k) { this.children.push(...k); }, remove() {} }),
        callResearchTools: async () => ({ image: big10M }),
      });
      vm.runInContext(mainScript.slice(imgStart, imgEnd) + '\nthis.imagePreviewCache = imagePreviewCache; this.IMAGE_PREVIEW_CACHE_MAX_BYTES = IMAGE_PREVIEW_CACHE_MAX_BYTES;', imgCtx);
      assert.equal(imgCtx.IMAGE_PREVIEW_CACHE_MAX_BYTES, 24 * 1024 * 1024, 'imagePreviewCache byte cap is 24 MiB');

      imgCtx.remoteImageNode('https://example.test/big1.png', 'b1');
      await new Promise((r) => setImmediate(r));
      const e1 = imgCtx.imagePreviewCache.get('https://example.test/big1.png');
      assert.ok(e1 && typeof e1.data === 'string' && !('promise' in e1), 'settled entry stores data string and drops loading promise ref');

      imgCtx.remoteImageNode('https://example.test/big2.png', 'b2');
      await new Promise((r) => setImmediate(r));
      assert.equal(imgCtx.imagePreviewCache.size, 2, '20 MiB fits within 24 MiB byte cap');

      // Touch big1 so big2 becomes LRU, then load big3 (10 MiB) -> big2 must be evicted to stay <= 24 MiB
      imgCtx.remoteImageNode('https://example.test/big1.png', 'b1');
      imgCtx.remoteImageNode('https://example.test/big3.png', 'b3');
      await new Promise((r) => setImmediate(r));
      assert.equal(imgCtx.imagePreviewCache.size, 2, '30 MiB evicts LRU down to <= 24 MiB');
      assert.equal(imgCtx.imagePreviewCache.has('https://example.test/big1.png'), true, 'recently touched 10 MiB entry survives byte-cap eviction');
      assert.equal(imgCtx.imagePreviewCache.has('https://example.test/big2.png'), false, 'LRU 10 MiB entry evicted under 24 MiB byte cap');
      assert.equal(imgCtx.imagePreviewCache.has('https://example.test/big3.png'), true, 'newest 10 MiB entry cached');
    });
  }
}

Promise.resolve(main()).then(() => {
  console.log('Web UI chat redesign: passed (stage header, searchable sidebar, empty banner, tool blocks, 4 inspector panes)');
}).catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
