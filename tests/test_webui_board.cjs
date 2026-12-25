// sushi-test: tier=hermetic needs=node
// Pure-Node headless contract tests for the modular 1.10 Board UI
// (`board_settings.js`, `board_create.js`, `board_workers.js`, `board_log.js`, `board.js`),
// project-agnostic presets/copy, graceful 404 degradation, and CSS token discipline.
// Runs in pure Node with MiniDOM — ZERO browser required.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const { createMiniDocument } = require('./lib/mini_dom.cjs');

const REPO_ROOT = path.resolve(__dirname, '..');
const html = assembleWebuiHtml();
const primitivesCode = html.match(/<script id="primitivesScript">([\s\S]*?)<\/script>/)[1];
const boardCode = html.match(/<script id="boardScript">([\s\S]*?)<\/script>/)[1];
const markdownCode = require('node:fs').readFileSync(path.join(REPO_ROOT, 'src/webui/js/markdown.js'), 'utf8');
const coreHelpersCode = `
function el(tag, className, text) {
  const n = document.createElement(tag);
  if (className) n.className = className;
  if (text !== undefined) n.textContent = text;
  return n;
}
function icon(name, size) { return window.SushiUI.icon(name, size); }
function chatHasFileContent() { return false; }
function callResearchTools() { return Promise.reject(new Error('no tools in board harness')); }
`;
const bodyHtml = fs.readFileSync(path.join(REPO_ROOT, 'src/webui/body.html'), 'utf8');
const stylesCss = fs.readFileSync(path.join(REPO_ROOT, 'src/webui/styles.css'), 'utf8');

const boardStart = bodyHtml.indexOf('<section id="boardPanel"');
const boardEnd = bodyHtml.indexOf('</main>', boardStart);
assert.ok(boardStart >= 0 && boardEnd > boardStart, 'body.html must contain #boardPanel inside <main>');
const boardPanelHtml = bodyHtml.slice(boardStart, boardEnd);

function makeResp(status, body) {
  const raw = typeof body === 'string' ? body : JSON.stringify(body);
  return {
    status,
    ok: status >= 200 && status < 300,
    async text() { return raw; },
    async json() { return JSON.parse(raw); },
  };
}

function flushMicrotasks() {
  return new Promise((r) => setImmediate(r));
}

function bootBoardHarness({ models = [], handlers = {} } = {}) {
  const document = createMiniDocument(
    '<div id="toastHost"></div><button id="navSettings" type="button"></button>' + boardPanelHtml
  );
  const requests = [];
  const toasts = [];
  const winListeners = Object.create(null);
  const subs = new Set();
  const modelStore = {
    list: models.slice(),
    answered: true,
    subscribe(fn) { subs.add(fn); return () => subs.delete(fn); },
    emit() { for (const fn of subs) fn(this); },
  };

  async function api(url, opts = {}) {
    const method = (opts.method || 'GET').toUpperCase();
    const parsedBody = opts.body ? JSON.parse(opts.body) : null;
    requests.push({ method, url, body: parsedBody });
    const pathname = String(url).split('?')[0];
    if (handlers[`${method} ${pathname}`]) {
      return handlers[`${method} ${pathname}`]({ url, method, body: parsedBody, opts });
    }
    if (handlers[pathname]) {
      return handlers[pathname]({ url, method, body: parsedBody, opts });
    }
    if (pathname === '/api/board/messages') return makeResp(200, { head: 0, messages: [] });
    if (pathname === '/api/board/wait') {
      return new Promise((resolve) => {
        if (opts.signal) {
          opts.signal.addEventListener('abort', () => {
            const err = new Error('aborted');
            err.name = 'AbortError';
            resolve(Promise.reject(err));
          }, { once: true });
        }
      });
    }
    if (pathname === '/api/board/workers') return makeResp(200, { workers: [] });
    if (pathname === '/props') return makeResp(200, {});
    if (pathname === '/v1/settings') return makeResp(200, { server: {} });
    return makeResp(404, { error: 'not found' });
  }

  const timers = new Map();
  let nextTimerId = 1;
  const win = {
    document,
    AbortController,
    navigator: { clipboard: { writeText: async () => {} } },
    URL,
    Date,
    Math,
    Number,
    String,
    Array,
    Object,
    Set,
    Map,
    JSON,
    Promise,
    localStorage: (() => { const m = new Map(); return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)) }; })(),
    setTimeout: (fn, ms) => {
      const id = nextTimerId++;
      timers.set(id, { fn, ms });
      return id;
    },
    clearTimeout: (id) => { timers.delete(id); },
    setInterval: () => 1,
    clearInterval: () => {},
    addEventListener: (t, fn) => { (winListeners[t] ||= new Set()).add(fn); },
    removeEventListener: (t, fn) => { winListeners[t]?.delete(fn); },
    dispatchEvent: (ev) => { for (const fn of [...(winListeners[ev.type] || [])]) fn(ev); },
    api,
    modelStore,
    toast: (msg, tone) => toasts.push({ msg, tone }),
    confirmAction: async () => true,
  };
  win.window = win;
  const ctx = vm.createContext(win);
  vm.runInContext(primitivesCode, ctx);
  vm.runInContext(coreHelpersCode, ctx);
  vm.runInContext(markdownCode, ctx);
  vm.runInContext(boardCode, ctx);
  assert.ok(ctx.sushiBoard, 'boardScript must expose window.sushiBoard');
  return { ctx, win, document, requests, toasts, modelStore, timers };
}

async function main() {
  // 1. Mutually exclusive inline Create & Board Settings panes + zero-model Create guard + presets
  {
    const { win, document, requests, modelStore } = bootBoardHarness({
      models: [
        { id: 'Model-Primary-70B', state: 'ready', max_model_len: 131072 },
        { id: 'Model-Fast-8B', state: 'unloaded', max_model_len: 65536 },
      ],
      handlers: {
        'GET /api/board/namer/suggest': () => makeResp(200, { name: 'honey-bee-2' }),
        'POST /api/board/workers/spawn': ({ body }) => makeResp(200, { worker_id: 'w9', name: body.name }),
        'GET /api/board/workers': () => makeResp(200, {
          workspace_root: '/workspace/my-project',
          fast_model: { configured: 'Model-Fast-8B', active: 'Model-Fast-8B', mode: 'explicit_autoloaded' },
          workers: [],
        }),
        'GET /v1/settings': () => makeResp(200, {
          server: {
            board: {
              mcp_root: '/workspace/my-project',
              fast_model: { file: 'Model-Fast-8B', locked: false },
              default_compact_pct: { file: 88, default: 90 },
              default_max_turns: { file: 80, default: 96 },
              thinking_watchdog_chars: { file: 131072, default: 64000 },
              default_access: { file: 'read_only', default: 'read_only' },
            },
          },
        }),
        'POST /v1/settings': () => makeResp(200, { ok: true }),
      },
    });

    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    // Fast Model chip reflects explicit_autoloaded + workspace_root
    const chip = document.getElementById('boardFastModelChip');
    assert.equal(chip.dataset.tone, 'ok');
    assert.match(chip.textContent, /auto-load/);
    assert.equal(document.getElementById('boardRootReadout').textContent, '/workspace/my-project');
    assert.equal(document.getElementById('boardCompactSummary').textContent, '88%');

    // Open Create pane -> fills defaults from Board Settings & fetches namer suggest
    const createBtn = document.getElementById('boardCreateBtn');
    const settingsBtn = document.getElementById('boardSettingsBtn');
    const createPane = document.getElementById('boardCreatePane');
    const settingsPane = document.getElementById('boardSettingsPane');
    assert.equal(createBtn.disabled, false);

    // Worker controls live at the top-left of the Workers table, Board controls in .page-head
    const workersHead = document.querySelector('.board-workers-head');
    const headLeft = workersHead.querySelector('.board-workers-head-left');
    assert.ok(headLeft.contains(createBtn), '#boardCreateBtn sits in .board-workers-head-left');
    assert.equal(createBtn.textContent.trim(), 'Create Worker', 'trigger label unified to "Create Worker"');
    const abortAllBtn = document.getElementById('boardAbortAll');
    assert.ok(headLeft.contains(abortAllBtn), '#boardAbortAll sits in .board-workers-head-left');
    assert.equal(abortAllBtn.textContent.trim(), 'Abort all');
    assert.equal(createPane.parentNode?.id, 'boardWorkersCard', '#boardCreatePane is a direct child of #boardWorkersCard');
    assert.equal(workersHead.contains(createPane), false, '#boardCreatePane is outside .board-workers-head (full-bleed, no .card-h font-weight inheritance)');
    assert.equal(workersHead.contains(document.getElementById('boardSettingsPane')), false, 'Board Settings stays out of the workers head');
    assert.equal(workersHead.contains(document.getElementById('boardClearConfirm')), false, 'Clear confirm stays out of the workers head');
    assert.equal(workersHead.querySelector('.board-workers-head-right #boardCompactSummary') !== null, true, 'Auto-compact stays right-aligned');
    const pageHead = document.querySelector('#boardPanel .page-head');
    assert.ok(pageHead.contains(document.getElementById('boardSettingsBtn')), 'Board Settings stays in the top header');
    assert.ok(pageHead.contains(document.getElementById('boardClear')), 'Clear board stays in the top header');
    assert.ok(!pageHead.contains(createBtn), 'Create Worker is no longer a Board-level control');
    assert.equal(document.getElementById('boardCreateSubmit').textContent.trim(), 'Create Worker', 'submit CTA unified');
    assert.equal(document.querySelector('#boardCreateAdvanced'), null, 'no collapsible Advanced options <details>');
    for (const id of ['boardCreateCwd', 'boardCreateMaxTurns', 'boardCreateCompactAt', 'boardCreateThinking']) {
      assert.ok(document.getElementById(id), `${id} rendered`);
    }
    assert.equal(document.getElementById('boardCreateAdvGrid').children.length, 4, 'all 4 tuning fields always visible');
    assert.deepEqual(
      [...document.getElementById('boardCreateAccess').querySelectorAll('button')].map((b) => b.textContent.trim()),
      ['Read Only', 'Full Access'],
      'access control uses Full Access / Read Only',
    );
    assert.deepEqual(
      ['preset-coder', 'preset-reviewer', 'preset-researcher'].map(
        (a) => createPane.querySelector(`button[data-action="${a}"]`).textContent.trim(),
      ),
      ['Coder (Full Access)', 'Reviewer (Read Only)', 'Researcher (Read Only)'],
      'preset chips unified to Full Access / Read Only',
    );
    assert.deepEqual(
      [...document.getElementById('boardSettingDefaultAccess').options].map((o) => o.textContent.trim()),
      ['Read Only', 'Full Access'],
      'Board Settings default access options unified',
    );

    createBtn.click();
    await flushMicrotasks();
    assert.equal(createPane.hidden, false);
    assert.equal(createBtn.getAttribute('aria-expanded'), 'true');
    assert.equal(settingsPane.hidden, true);
    assert.equal(document.getElementById('boardCreateName').value, 'honey-bee-2');
    assert.equal(document.getElementById('boardCreateMaxTurns').value, '80');
    assert.equal(document.getElementById('boardCreateCompactAt').value, '88');
    // Live PixelAvatar preview reflects honey-bee mascot
    const preview = createPane.querySelector('[data-ui="pixel-avatar"]');
    assert.equal(preview.dataset.seed, 'honey-bee');
    assert.equal(preview.dataset.kind, 'mascot');

    // Access starts read_only -> git worktree checkbox stays hidden
    assert.equal(document.getElementById('boardCreateWorktreeRow').hidden, true);

    // Clicking Coder (Full Access) preset switches to full_access, shows worktree, sets project-agnostic prompt
    const coderBtn = createPane.querySelector('button[data-action="preset-coder"]');
    coderBtn.click();
    assert.equal(document.getElementById('boardCreateAccess').dataset.value, 'full_access');
    assert.equal(document.getElementById('boardCreateWorktreeRow').hidden, false);
    const coderPrompt = document.getElementById('boardCreatePrompt').value;
    assert.ok(coderPrompt.length > 20);
    assert.doesNotMatch(coderPrompt, /zig|sushi|metal|matmul/i, 'preset prompts must be 100% project-agnostic');

    // Check Reviewer & Researcher presets are also project-agnostic & read_only
    createPane.querySelector('button[data-action="preset-reviewer"]').click();
    assert.equal(document.getElementById('boardCreateAccess').dataset.value, 'read_only');
    assert.equal(document.getElementById('boardCreateWorktreeRow').hidden, true);
    assert.doesNotMatch(document.getElementById('boardCreatePrompt').value, /zig|sushi|metal|matmul/i);

    createPane.querySelector('button[data-action="preset-researcher"]').click();
    assert.equal(document.getElementById('boardCreateAccess').dataset.value, 'read_only');
    assert.doesNotMatch(document.getElementById('boardCreatePrompt').value, /zig|sushi|metal|matmul/i);

    // Path traversal in cwd is rejected before hitting network
    coderBtn.click();
    document.getElementById('boardCreateCwd').value = '../escape';
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.url === '/api/board/workers/spawn'), false, 'traversal cwd must not submit');
    assert.equal(document.getElementById('boardCreateCwd').getAttribute('aria-invalid'), 'true');

    // V1-07: empty or badInput compact_threshold_pct / max_turns must not coerce "" -> 0 or submit
    document.getElementById('boardCreateCwd').value = 'packages/api';
    const createCompact = document.getElementById('boardCreateCompactAt');
    const createTurns = document.getElementById('boardCreateMaxTurns');
    createCompact.value = '';
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.url === '/api/board/workers/spawn'), false, 'empty compact_threshold_pct must not submit 0');
    assert.equal(createCompact.getAttribute('aria-invalid'), 'true');

    createCompact.value = '';
    createCompact.validity = { badInput: true };
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.url === '/api/board/workers/spawn'), false, 'badInput compact_threshold_pct must not submit');
    assert.equal(createCompact.getAttribute('aria-invalid'), 'true');
    delete createCompact.validity;

    createCompact.value = '88';
    createTurns.validity = { badInput: true };
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.url === '/api/board/workers/spawn'), false, 'badInput max_turns must not submit');
    assert.equal(createTurns.getAttribute('aria-invalid'), 'true');
    delete createTurns.validity;

    // Valid spawn submits exact 1.10 payload
    document.getElementById('boardCreateWorktree').checked = true;
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    const spawnReq = requests.find((r) => r.method === 'POST' && r.url === '/api/board/workers/spawn');
    assert.ok(spawnReq, 'valid form submits POST /api/board/workers/spawn');
    assert.deepEqual(spawnReq.body, {
      name: 'honey-bee-2',
      prompt: coderPrompt,
      access: 'full_access',
      max_turns: 80,
      compact_threshold_pct: 88,
      model: 'Model-Primary-70B',
      cwd: 'packages/api',
      worktree: true,
      preset: 'coder',
    });
    assert.equal(createPane.hidden, true, 'pane closes after successful spawn');

    // Explicit "0" (off) remains valid for Create Worker compact_threshold_pct
    createBtn.click();
    document.getElementById('boardCreateName').value = 'zero-compact-1';
    document.getElementById('boardCreatePrompt').value = 'Explicit off check';
    createCompact.value = '0';
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    const zeroSpawnReq = requests.filter((r) => r.method === 'POST' && r.url === '/api/board/workers/spawn').at(-1);
    assert.equal(zeroSpawnReq?.body?.compact_threshold_pct, 0, 'explicit "0" still submits compact_threshold_pct: 0');
    assert.equal(createPane.hidden, true);

    // Mutually exclusive panes: opening Create then clicking Fast Model chip closes Create & opens Settings
    createBtn.click();
    assert.equal(createPane.hidden, false);
    chip.click();
    assert.equal(createPane.hidden, true);
    assert.equal(createBtn.getAttribute('aria-expanded'), 'false');
    assert.equal(settingsPane.hidden, false);
    assert.equal(settingsBtn.getAttribute('aria-expanded'), 'true');

    // Saving Board Settings posts server.board payload
    const watchdog = document.getElementById('boardSettingThinkingWatchdogChars');
    assert.equal(watchdog.value, '131072');
    assert.equal(watchdog.getAttribute('placeholder'), '64000 (0 = off)');
    assert.equal(document.getElementById(watchdog.getAttribute('aria-describedby')).textContent,
      'Default 64000 (nudge at 50%, cancel at 100%, 0 = off)');

    // V1-07: empty or badInput default_compact_pct / default_max_turns must not coerce "" -> 0 or submit
    const settingCompact = document.getElementById('boardSettingCompactPct');
    const settingTurns = document.getElementById('boardSettingMaxTurns');
    settingCompact.value = '';
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.method === 'POST' && r.url === '/v1/settings'), false, 'empty default_compact_pct must not submit 0');
    assert.equal(settingCompact.getAttribute('aria-invalid'), 'true');

    settingCompact.value = '';
    settingCompact.validity = { badInput: true };
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.method === 'POST' && r.url === '/v1/settings'), false, 'badInput default_compact_pct must not submit');
    assert.equal(settingCompact.getAttribute('aria-invalid'), 'true');
    delete settingCompact.validity;

    settingCompact.value = '85';
    settingTurns.validity = { badInput: true };
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.method === 'POST' && r.url === '/v1/settings'), false, 'badInput default_max_turns must not submit');
    assert.equal(settingTurns.getAttribute('aria-invalid'), 'true');
    delete settingTurns.validity;

    watchdog.value = '0';
    settingCompact.value = '85';
    settingTurns.value = '64';
    document.getElementById('boardSettingDefaultAccess').value = 'full_access';
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    const saveReq = requests.find((r) => r.method === 'POST' && r.url === '/v1/settings');
    assert.ok(saveReq);
    assert.deepEqual(saveReq.body, {
      server: {
        board: {
          fast_model: 'Model-Fast-8B',
          default_compact_pct: 85,
          default_max_turns: 64,
          thinking_watchdog_chars: 0,
          default_access: 'full_access',
        },
      },
    });
    assert.equal(settingsPane.hidden, true);

    // Explicit "0" (off) remains valid for Board Settings default_compact_pct
    settingsBtn.click();
    settingCompact.value = '0';
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    const zeroSaveReq = requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings').at(-1);
    assert.equal(zeroSaveReq?.body?.server?.board?.default_compact_pct, 0, 'explicit "0" still submits default_compact_pct: 0');
    assert.equal(settingsPane.hidden, true);

    // 0 loaded models disables + Create button with clear tooltip
    modelStore.list = [{ id: 'Model-Fast-8B', state: 'unloaded' }];
    modelStore.emit();
    assert.equal(createBtn.disabled, true);
    assert.match(createBtn.title, /load a model/i);

    win.sushiBoard.show('dashboard');
  }

  // 2. Workers Table (Table-Only): PixelAvatar, Full Access/Read Only, stall badge, Context Meter + Compact,
  //    preserved inline budget edit, Pause/Resume/Abort/Delete/Clear Ended/Abort All
  {
    const workerData = [
      {
        worker_id: 'w1',
        name: 'lightning-maggot-1',
        model: 'DeepSeek-V4.1-Flash-Sushi-STQ-2.7bpw',
        access_mode: 'full_access',
        cwd_rel: 'services/auth',
        stall_sec: 185,
        state: 'running',
        active_tool: 'bash',
        context_tokens: 42000,
        prompt_tokens: 600000,
        max_context_tokens: 128000,
        ctx_pct: 33,
        compactions: 2,
        turns: 28,
        burst_turns: 28,
        turn_budget: 96,
      },
      {
        worker_id: 'w2',
        name: 'cobalt-otter-3',
        model: 'Qwen4-35B-A3B-STQ-4bpw',
        access_mode: 'read_only',
        cwd_rel: 'docs/',
        state: 'paused',
        context_tokens: 118000,
        prompt_tokens: 210000,
        max_context_tokens: 131072,
        ctx_pct: 90,
        compactions: 0,
        turns: 12,
        turn_budget: 96,
      },
      {
        worker_id: 'w3',
        name: 'salmon-sushi-0',
        model: 'Qwen4-35B-A3B-STQ-4bpw',
        access_mode: 'read_only',
        cwd_rel: '.',
        state: 'done',
        prompt_tokens: 20000,
        max_context_tokens: 131072,
        ctx_pct: 15,
        compactions: 0,
        turns: 8,
        turn_budget: 96,
      },
    ];

    const { win, document, requests } = bootBoardHarness({
      models: [{ id: 'Qwen4-35B-A3B-STQ-4bpw', state: 'ready' }],
      handlers: {
        'GET /api/board/workers': () => makeResp(200, {
          coordinator_online: true,
          fast_model: { configured: 'Qwen4-35B-A3B-STQ-4bpw', active: 'Primary', mode: 'fallback_no_headroom' },
          workers: workerData,
        }),
        'POST /api/board/workers/compact': () => makeResp(200, { ok: true }),
        'POST /api/board/workers/pause': () => makeResp(200, { ok: true }),
        'POST /api/board/workers/resume': () => makeResp(200, { ok: true }),
        'POST /api/board/workers/abort': () => makeResp(200, { ok: true }),
        'POST /api/board/workers/abort-all': () => makeResp(200, { ok: true }),
        'POST /api/board/workers/delete': () => makeResp(200, { ok: true }),
        'GET /api/board/workers/w1/log': ({ url }) => {
          assert.doesNotMatch(url, /category=compaction/, 'must never send unsupported ?category=compaction to backend');
          const isLifecycle = /category=lifecycle/.test(url);
          const allEntries = [
            { seq: 1, ts_ms: 1700000000500, turn: 1, category: 'lifecycle', kind: 'spawn', summary: 'Worker started' },
            { seq: 2, ts_ms: 1700000001000, turn: 27, category: 'lifecycle', kind: 'compaction', before_tokens: 118000, after_tokens: 24000, model_used: 'Qwen4-35B-A3B-STQ-4bpw', elapsed_ms: 1420 },
            { seq: 3, ts_ms: 1700000002000, turn: 28, category: 'tool', kind: 'tool_end', tool: 'bash', is_error: false, summary: 'pytest -q' },
          ];
          const entries = isLifecycle ? allEntries.filter((e) => e.category === 'lifecycle') : allEntries;
          return makeResp(200, {
            worker_id: 'w1',
            name: 'lightning-maggot-1',
            state: 'running',
            access_mode: 'full_access',
            model: 'DeepSeek-V4.1-Flash-Sushi-STQ-2.7bpw',
            head: 3,
            counts: { lifecycle: 2, tool: 1 },
            entries,
          });
        },
      },
    });

    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    // No old compact toggle exists; Table-only view renders all 3 rows
    assert.equal(document.getElementById('boardWorkersViewToggle'), null, 'old compact toggle must be removed');
    assert.equal(document.getElementById('boardWorkerCount').textContent, '2 active · 1 ended');
    assert.equal(document.getElementById('boardClearEnded').hidden, false);
    assert.equal(document.getElementById('boardClearEnded').textContent, 'Clear Ended (1)');
    assert.equal(document.getElementById('boardAbortAll').hidden, false);
    assert.equal(document.getElementById('boardFastModelChip').dataset.tone, 'warn', 'fallback_no_headroom shows warn chip');

    const rows = document.querySelectorAll('#boardWorkers tr.bw-row');
    assert.equal(rows.length, 3);

    // Row 1: prefers active context_tokens (42k / 128k · 33% -> ok) over cumulative prompt_tokens (600k)!
    // Row 2: context_tokens 118k / 131k · 90% -> err tone.
    assert.equal(rows[0].querySelector('[data-ui="pixel-avatar"]').dataset.seed, 'lightning-maggot');
    // Single-line worker cell: Full Access pill inline, cwd moved into the tooltip (no 2nd line)
    assert.ok(rows[0].textContent.includes('Full Access'), 'full_access renders "Full Access" pill');
    assert.ok(!rows[0].textContent.includes('RW'), 'no RW abbreviation remains');
    assert.ok(!rows[0].textContent.includes('services/auth'), 'cwd must not occupy a 2nd row line');
    assert.equal(rows[0].querySelector('.bw-worker-sub'), null, 'worker cell is a crisp single line');
    assert.match(rows[0].querySelector('.bw-worker-btn').getAttribute('title'), /cwd: services\/auth/, 'cwd lives in the worker tooltip');
    assert.equal(rows[0].querySelector('.bw-worker-cell').dataset.cwd, 'services/auth', 'data-cwd preserved on the worker cell');
    assert.equal(rows[0].querySelector('[data-ui="pixel-avatar"]').style.width, '22px', 'compact 22px avatar');
    assert.equal(rows[0].querySelector('[data-ui="status-pill"][data-tone="rw"]').textContent.trim(), 'Full Access');
    assert.equal(rows[1].querySelector('[data-ui="status-pill"][data-tone="ro"]').textContent.trim(), 'Read Only');
    assert.ok(rows[0].textContent.includes('stalled 3m'));
    const ctxMeter = rows[0].querySelector('[data-ui="meter-bar"]');
    assert.equal(ctxMeter.dataset.tone, 'ok');
    assert.equal(ctxMeter.dataset.pct, '33');
    assert.ok(rows[0].textContent.includes('42k / 128k'), 'context cell must display active context_tokens, not cumulative prompt_tokens');
    assert.ok(!rows[0].textContent.includes('600k'), 'context cell must not print cumulative prompt_tokens as active context');
    assert.ok(rows[0].textContent.includes('C:2'));
    const w2Meter = rows[1].querySelector('[data-ui="meter-bar"]');
    assert.equal(w2Meter.dataset.tone, 'err');
    assert.equal(w2Meter.dataset.pct, '90');

    // Click Compact -> POST /api/board/workers/compact
    rows[0].querySelector('button[data-action="compact"]').click();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.method === 'POST' && r.url === '/api/board/workers/compact' && r.body.worker_id === 'w1'));

    // Click Pause on running w1 -> POST /api/board/workers/pause
    rows[0].querySelector('button[data-action="pause"]').click();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.method === 'POST' && r.url === '/api/board/workers/pause' && r.body.worker_id === 'w1'));

    // Click Resume on paused w2 -> POST /api/board/workers/resume
    const w2Row = document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w2"]');
    w2Row.querySelector('button[data-action="resume"]').click();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.method === 'POST' && r.url === '/api/board/workers/resume' && r.body.worker_id === 'w2'));

    // Ended row w3 shows Delete (not Pause/Abort) -> POST /api/board/workers/delete
    const w3Row = document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w3"]');
    assert.equal(w3Row.querySelector('button[data-action="pause"]'), null);
    assert.equal(w3Row.querySelector('button[data-action="abort"]'), null);
    w3Row.querySelector('button[data-action="delete"]').click();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.method === 'POST' && r.url === '/api/board/workers/delete' && r.body.wid === 'w3'));

    // Live inline budget editor survives re-render without losing input node (preserveKey)
    const editBtn = document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w1"] button[data-focus-role="edit"]');
    editBtn.click();
    const budgetInp = document.querySelector('#boardWorkers .bw-budget-input');
    assert.ok(budgetInp);
    budgetInp.value = '128';
    win.sushiBoard._modules.workers.render(workerData, true);
    assert.strictEqual(document.querySelector('#boardWorkers .bw-budget-input'), budgetInp, 'poll re-render must preserve live budget input');

    // Opening live log drawer renders 24px PixelAvatar, Full Access badge, model chip, and real backend
    // `{ category: 'lifecycle', kind: 'compaction' }` entry styled as `.entry-compaction`!
    document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w1"] .bw-worker-btn').click();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(document.getElementById('boardLogDrawer').hidden, false);
    assert.equal(document.getElementById('boardLogAvatar').querySelector('[data-ui="pixel-avatar"]').dataset.seed, 'lightning-maggot');
    assert.equal(document.getElementById('boardLogAccessHost').textContent, 'Full Access');
    const compEntry = document.querySelector('#boardLogList .entry-compaction');
    assert.ok(compEntry, 'lifecycle+kind=compaction log entry renders with .entry-compaction');
    assert.match(compEntry.textContent, /118k → 24k tok/);
    assert.match(compEntry.textContent, /1420ms/);

    // Clicking Compaction filter chip queries ?category=lifecycle and filters client-side to compaction entries only
    const compFilterBtn = document.querySelector('#boardLogFilters button[data-category="compaction"]');
    compFilterBtn.click();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.url.includes('/api/board/workers/w1/log?category=lifecycle&since=0')), 'Compaction filter must query ?category=lifecycle');
    assert.equal(document.querySelectorAll('#boardLogList .board-log-entry').length, 1, 'Compaction filter shows only compaction entries');
    assert.ok(document.querySelector('#boardLogList .entry-compaction'));

    // Clear Ended & Abort All endpoints
    win.sushiBoard._modules.workers.render(workerData, true);
    document.getElementById('boardClearEnded').click();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.method === 'POST' && r.url === '/api/board/workers/delete' && r.body.target === 'ended'));

    document.getElementById('boardAbortAll').click();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.method === 'POST' && r.url === '/api/board/workers/abort-all'));

    win.sushiBoard.show('dashboard');
  }

  // 2b. Active time: <60s -> `45s`, <1h -> `3m50s`/`59m59s`, >=1h -> `1h 1m` (never `MM:SS`),
  //     with live tick re-renders patching the same cell node in place.
  {
    const mkWorker = (id, state, activeSec) => ({
      worker_id: id, name: id, state, turns: 1, prompt_tokens: 1000, ...(activeSec === undefined ? {} : { active_sec: activeSec }),
    });
    const tickWorkers = [
      mkWorker('tick-sec', 'running', 0),
      mkWorker('tick-min', 'running', 230),
      mkWorker('tick-hour', 'running', 3599),
      mkWorker('tick-long', 'running', 45000),
      mkWorker('tick-dead', 'done', 3660),
      mkWorker('tick-none', 'running', undefined),
    ];
    const { win, document } = bootBoardHarness({
      models: [{ id: 'Model-A', state: 'ready' }],
      handlers: {
        'GET /api/board/workers': () => makeResp(200, { workers: tickWorkers }),
      },
    });
    const { formatActiveTime, formatActiveTooltip } = win.SushiBoardModules;
    const fmtCases = [
      [undefined, '—'], [null, '—'], ['', '—'], [NaN, '—'], [-1, '—'],
      [0, '0s'], [5, '5s'], [45, '45s'], [59, '59s'], [60, '1m0s'], [65, '1m5s'],
      [230, '3m50s'], [3599, '59m59s'], [3600, '1h 0m'], [3660, '1h 1m'], [45000, '12h 30m'],
      [86399, '23h 59m'], [86400, '1d 0h'], [8553600, '99d'],
    ];
    for (const [input, want] of fmtCases) {
      assert.equal(formatActiveTime(input), want, `formatActiveTime(${String(input)})`);
      assert.doesNotMatch(formatActiveTime(input), /^\d{2}:\d{2}$/, 'Active time must never render MM:SS/HH:MM');
    }
    assert.equal(formatActiveTooltip(230), 'Active time: 3m50s');
    assert.equal(formatActiveTooltip(3599), 'Active time: 59m59s');
    assert.equal(formatActiveTooltip(3660), 'Active time: 1h 1m');
    assert.equal(formatActiveTooltip(undefined), 'Active time unavailable');

    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    const activeCell = (wid) => document.querySelector(`#boardWorkers tr.bw-row[data-worker-id="${wid}"] .bw-active`);
    assert.equal(activeCell('tick-sec').textContent, '0s');
    assert.equal(activeCell('tick-min').textContent, '3m50s');
    assert.equal(activeCell('tick-min').getAttribute('title'), 'Active time: 3m50s');
    assert.equal(activeCell('tick-hour').textContent, '59m59s');
    assert.equal(activeCell('tick-long').textContent, '12h 30m');
    assert.equal(activeCell('tick-dead').textContent, '1h 1m');
    assert.ok(activeCell('tick-dead').className.includes('is-muted'), 'ended worker active time is muted');
    assert.equal(activeCell('tick-none').textContent, '—');
    assert.ok(activeCell('tick-none').className.includes('is-muted'), 'missing active_sec renders muted dash');

    // Live tick: re-render with incremented active_sec patches the same span node.
    const propsMod = win.SushiBoardModules;
    assert.equal(propsMod.formatActiveTime(3599), '59m59s', 'tick boundary precondition');
    const hourSpan = activeCell('tick-hour');
    const bumped = tickWorkers.map((w) => (w.worker_id === 'tick-hour' ? { ...w, active_sec: 3600 } : w));
    win.sushiBoard._modules.workers.render(bumped, true);
    assert.strictEqual(activeCell('tick-hour'), hourSpan, 'active tick patches the same span node');
    assert.equal(hourSpan.textContent, '1h 0m', '59m59s -> 1h 0m at 3600s');
    assert.equal(hourSpan.getAttribute('title'), 'Active time: 1h 0m');

    const secSpan = activeCell('tick-sec');
    const bumped2 = bumped.map((w) => (w.worker_id === 'tick-sec' ? { ...w, active_sec: 45 } : w));
    win.sushiBoard._modules.workers.render(bumped2, true);
    assert.strictEqual(activeCell('tick-sec'), secSpan, 'sub-minute tick patches the same span node');
    assert.equal(secSpan.textContent, '45s');

    // CSS keeps the widest values (`59m59s`, `12h 30m`) on one line, right-aligned, tabular.
    assert.match(stylesCss, /#boardPanel \.bw-table \.bw-active \{[^}]*font-variant-numeric: tabular-nums/, 'active time uses tabular nums');
    assert.match(stylesCss, /#boardPanel \.bw-table \.bw-active \{[^}]*white-space: nowrap/, 'active time never wraps');
    assert.match(stylesCss, /#boardPanel \.bw-table td\.bw-active-td \{[^}]*text-align: right/, 'active column stays right-aligned');

    win.sushiBoard.show('dashboard');
  }

  // 3. Graceful degradation when 1.10 endpoints return 404 (pre-1.10 server)
  {
    const { win, document, requests, toasts } = bootBoardHarness({
      models: [{ id: 'Local-Model', state: 'ready' }],
      handlers: {
        'GET /api/board/namer/suggest': () => makeResp(404, 'not found'),
        'POST /api/board/workers/spawn': () => makeResp(404, 'not found'),
        'POST /api/board/workers/pause': () => makeResp(404, 'not found'),
        'POST /api/board/workers/abort': () => makeResp(200, { ok: true }),
        'GET /api/board/workers': () => makeResp(200, {
          workers: [{ worker_id: 'w1', name: 'alice', flavor: 'sushi', state: 'running', turns: 3, prompt_tokens: 10000, cached_tokens: 8000 }],
        }),
      },
    });
    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    // Pause falls back to non-terminating /abort { terminate: false } on 404
    document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w1"] button[data-action="pause"]').click();
    await flushMicrotasks();
    assert.ok(requests.some((r) => r.url === '/api/board/workers/abort' && r.body.terminate === false));

    // Create pane falls back to local curated name when /namer/suggest returns 404, and shows warning banner on spawn 404
    document.getElementById('boardCreateBtn').click();
    await flushMicrotasks();
    assert.match(document.getElementById('boardCreateName').value, /^[a-z]+-[a-z]+-\d+$/);
    document.getElementById('boardCreatePrompt').value = 'Inspect logs';
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(document.getElementById('boardCreateError').hidden, false);
    assert.equal(document.getElementById('boardCreateError').dataset.tone, 'warn');
    assert.ok(toasts.length >= 1);

    win.sushiBoard.show('dashboard');
  }

  // 3b. WorkerNotFound 404 on 1.10 endpoints must NOT cascade to fallback routes or claim unsupported build;
  //     Board Settings locked --fast-model is omitted on save, real 400 validation errors do not mutate state,
  //     and open Settings pane refreshes when applyServerSnapshot resolves while clean.
  {
    const workerNotFound = () => makeResp(404, { error: { type: 'not_found_error', message: 'worker not found' } });
    let settingsPostCount = 0;
    const { win, document, requests, toasts } = bootBoardHarness({
      models: [{ id: 'Model-Primary', state: 'ready' }, { id: 'Model-Fast', state: 'ready' }],
      handlers: {
        'GET /api/board/workers': () => makeResp(200, {
          workers: [
            { worker_id: 'w_gone_pause', name: 'ghost-1', state: 'paused', turns: 1 },
            { worker_id: 'w_gone_run', name: 'ghost-2', state: 'running', turns: 1 },
            { worker_id: 'w_gone_done', name: 'ghost-3', state: 'done', turns: 1 },
          ],
        }),
        'POST /api/board/workers/resume': workerNotFound,
        'POST /api/board/workers/pause': workerNotFound,
        'POST /api/board/workers/compact': workerNotFound,
        'POST /api/board/workers/delete': workerNotFound,
        'GET /v1/settings': () => makeResp(200, {
          server: {
            board: {
              mcp_root: '/workspace/app',
              fast_model: { flag: 'Model-Fast', locked: true },
              default_compact_pct: { file: 82, default: 90 },
              default_max_turns: { file: 72, default: 96 },
              default_access: { file: 'full_access', default: 'read_only' },
            },
          },
        }),
        'POST /v1/settings': ({ body }) => {
          settingsPostCount += 1;
          if (settingsPostCount === 1) {
            return makeResp(400, { error: { type: 'invalid_request_error', message: 'default_max_turns invalid' } });
          }
          return makeResp(200, { ok: true, echoed: body });
        },
      },
    });

    // Open Settings pane BEFORE async settings fetch finishes (simulates Settings -> Board link)
    win.sushiBoard.show('board');
    win.sushiBoard.openSettings();
    await flushMicrotasks();
    await flushMicrotasks();

    // Open clean Settings pane populated with fetched values & locked fast_model
    assert.equal(document.getElementById('boardSettingsPane').hidden, false);
    assert.equal(document.getElementById('boardSettingCompactPct').value, '82');
    assert.equal(document.getElementById('boardSettingMaxTurns').value, '72');
    assert.equal(document.getElementById('boardSettingFastModel').disabled, true);

    const watchdogInput = document.getElementById('boardSettingThinkingWatchdogChars');
    assert.equal(watchdogInput.value, '');
    assert.equal(win.sushiBoard._modules.settings.getDefaults().thinkingWatchdogChars, null);
    // Reject out-of-range, non-digit, scientific, and browser validity.badInput values without posting
    for (const badVal of ['524289', '-1', '-0', '1.5', '1e3']) {
      watchdogInput.value = badVal;
      document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
      await flushMicrotasks();
      assert.equal(requests.some((r) => r.method === 'POST' && r.url === '/v1/settings'), false, `bad watchdog value ${badVal} must not POST`);
    }
    watchdogInput.value = '';
    watchdogInput.validity = { badInput: true };
    watchdogInput.dispatchEvent({ type: 'input' });
    // While validity.badInput is true, external snapshots must NOT clobber the dirty open form
    win.sushiBoard._modules.settings.applyServerSnapshot({ server: { board: { thinking_watchdog_chars: { file: 99999 } } } });
    assert.equal(watchdogInput.value, '', 'dirty badInput form must not be clobbered by background snapshot');
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.method === 'POST' && r.url === '/v1/settings'), false, 'validity.badInput must block POST');
    watchdogInput.validity = { badInput: false };
    watchdogInput.dispatchEvent({ type: 'input' });
    // Malformed snapshots must not corrupt thinkingWatchdogChars
    win.sushiBoard._modules.settings.applyServerSnapshot({ server: { board: { thinking_watchdog_chars: { file: 999999 } } } });
    assert.equal(win.sushiBoard._modules.settings.getDefaults().thinkingWatchdogChars, 99999);
    win.sushiBoard._modules.settings.applyServerSnapshot({ server: { board: { thinking_watchdog_chars: { file: null } } } });
    assert.equal(win.sushiBoard._modules.settings.getDefaults().thinkingWatchdogChars, null);
    watchdogInput.value = '';
    watchdogInput.dispatchEvent({ type: 'input' });

    // Real 400 validation error shows tone="err" and does NOT mutate saved defaults
    document.getElementById('boardSettingMaxTurns').value = '50';
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    assert.equal(document.getElementById('boardSettingsError').dataset.tone, 'err');
    assert.equal(win.sushiBoard._modules.settings.getDefaults().defaultMaxTurns, 72, 'real 400 validation error must not mutate state');

    // Second submit succeeds and omits locked fast_model from POST /v1/settings
    document.getElementById('boardSettingMaxTurns').value = '60';
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    const postReqs = requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings');
    assert.equal(postReqs.length, 2);
    assert.equal(postReqs[1].body.server.board.thinking_watchdog_chars, null);
    assert.equal('fast_model' in postReqs[1].body.server.board, false, 'locked fast_model must be omitted from save payload');

    // Resume on pruned worker (404 not_found_error) must NOT cascade to /pause or /api/board/post
    document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w_gone_pause"] button[data-action="resume"]').click();
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.url === '/api/board/post'), false, 'WorkerNotFound 404 must not fall back to /api/board/post');
    assert.equal(requests.some((r) => r.url === '/api/board/workers/pause'), false, 'WorkerNotFound 404 on /resume must not cascade to /pause');
    assert.ok(toasts.some((t) => t.tone === 'err' && /worker not found/i.test(t.msg)));

    // Compact & Delete on pruned workers show real error toast, never "not supported by this server build"
    document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w_gone_run"] button[data-action="compact"]').click();
    document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w_gone_done"] button[data-action="delete"]').click();
    await flushMicrotasks();
    assert.equal(toasts.some((t) => /not supported by this server build/i.test(t.msg)), false, 'WorkerNotFound 404 must not claim server build lacks endpoint');

    win.sushiBoard.show('dashboard');
  }

  // 4. DeepHunter Regressions: Auto Fast Model "", stale settings fetch seq, custom Create name preservation,
  //    post-await worker lookup, whitespace stateSlug, missing log_path sync, tr._sig avatar reuse,
  //    Compact busy attrs, DataTable selectedKey sync, log 500-entry eviction, compaction count, stopWorkerTurn 503,
  //    and clearing Escape guard.
  {
    let resolveStaleSettings = null;
    let resolveNamer = null;
    let resolvePause = null;
    let resolveCompact = null;
    let resolveClear = null;
    let settingsFetchCalls = 0;
    let currentWorkers = [
      {
        worker_id: 'w1',
        name: 'alpha-bee-1',
        model: 'Model-A',
        access_mode: 'read_only',
        state: 'running',
        max_context_tokens: 100000,
        context_tokens: 25000,
        turns: 3,
        turn_budget: 64,
      },
      {
        worker_id: 'w2',
        name: 'weird-state-2',
        model: 'Model-A',
        access_mode: 'full_access',
        state: 'warm boot',
        turns: 1,
        turn_budget: 32,
      },
    ];

    const bigLogEntries = [];
    for (let i = 1; i <= 515; i += 1) {
      bigLogEntries.push({ seq: i, ts_ms: 1700000000000 + i * 10, turn: 1, category: 'tool', kind: 'tool_end', tool: 'bash', is_error: false, summary: `cmd-${i}` });
    }

    let deferWorkerGet = false;
    let stopStatus = 503;
    const { win, document, requests, modelStore } = bootBoardHarness({
      models: [
        { id: 'Model-A', state: 'ready', context_length: 131072 },
        { id: 'Model-Fast-8B', state: 'ready', context_length: 32768 },
      ],
      handlers: {
        'GET /api/board/workers': () => (deferWorkerGet
          ? new Promise(() => {})
          : makeResp(200, {
            coordinator_online: true,
            fast_model: { configured: 'Model-Fast-8B', active: 'Model-Fast-8B', mode: 'explicit_loaded' },
            workers: currentWorkers.map((w) => ({ ...w })),
          })),
        'GET /v1/settings': () => {
          settingsFetchCalls += 1;
          if (settingsFetchCalls === 1) {
            return new Promise((resolve) => {
              resolveStaleSettings = () => resolve(makeResp(200, {
                server: { board: { fast_model: { file: 'Model-Fast-8B' }, default_compact_pct: { file: 90 }, default_max_turns: { file: 96 }, default_access: { file: 'read_only' } } },
              }));
            });
          }
          return makeResp(200, {
            server: { board: { fast_model: { file: null }, default_compact_pct: { file: 77 }, default_max_turns: { file: 96 }, default_access: { file: 'read_only' } } },
          });
        },
        'POST /v1/settings': () => makeResp(200, { ok: true }),
        'GET /api/board/namer/suggest': ({ opts } = {}) => new Promise((resolve, reject) => {
          const onAbort = () => reject(Object.assign(new Error('Aborted'), { name: 'AbortError' }));
          if (opts?.signal?.aborted) { onAbort(); return; }
          opts?.signal?.addEventListener?.('abort', onAbort, { once: true });
          resolveNamer = (name) => resolve(makeResp(200, { name }));
        }),
        'POST /api/board/workers/pause': () => new Promise((resolve) => {
          resolvePause = () => resolve(makeResp(200, { ok: true }));
        }),
        'POST /api/board/workers/compact': () => new Promise((resolve) => {
          resolveCompact = () => resolve(makeResp(200, { ok: true }));
        }),
        'POST /api/board/workers/abort': () => makeResp(stopStatus, { error: 'MCP offline' }),
        'POST /api/board/clear': () => new Promise((resolve) => {
          resolveClear = () => resolve(makeResp(200, { ok: true }));
        }),
        'GET /api/board/workers/w1/log': () => makeResp(200, {
          worker_id: 'w1',
          name: 'alpha-bee-1',
          state: 'running',
          head: 515,
          counts: { lifecycle: 2, tool: 515, thinking: 0, assistant: 0, board: 0, usage: 0, compaction: 2 },
          live: {
            turn: 3,
            thinking_text: '```inline```\n\n```\ncode line 1\n\ncode line 2\n```\n',
            thinking_chars: 46,
            assistant_text: '',
            streaming_chars: 0,
          },
          entries: bigLogEntries,
        }),
      },
    });

    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    // Whitespace stateSlug ("warm boot" -> "state-warm-boot") never throws DOMException
    const w2Row = document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w2"]');
    assert.ok(w2Row, 'worker with whitespace state renders without throwing');
    assert.ok(w2Row.classList.contains('state-warm-boot'));
    assert.ok(w2Row.querySelector('.bw-state-pill').classList.contains('state-warm-boot'));

    // tr._sig + persistent tr._ui preserves PixelAvatar SVG node across identical polls
    const w1Row = document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w1"]');
    const avatarSvgBefore = w1Row.querySelector('[data-ui="pixel-avatar"] svg');
    win.sushiBoard._modules.workers.render(currentWorkers.map((w) => ({ ...w })), true);
    assert.strictEqual(w1Row.querySelector('[data-ui="pixel-avatar"] svg'), avatarSvgBefore, 'unchanged worker row must reuse exact PixelAvatar SVG');

    // Compact button syncs aria-busy & data-busy while in pendingCompactWorkers
    const compactBtn = w1Row.querySelector('button[data-action="compact"]');
    compactBtn.click();
    assert.equal(compactBtn.getAttribute('aria-busy'), 'true');
    assert.equal(compactBtn.dataset.busy, 'true');
    resolveCompact();
    await flushMicrotasks();
    assert.equal(compactBtn.getAttribute('aria-busy'), null);
    assert.equal(compactBtn.dataset.busy, 'false');

    // Post-await worker lookup: poll replaces worker objects during Pause POST; fresh object gets state="paused"
    deferWorkerGet = true;
    w1Row.querySelector('button[data-action="pause"]').click();
    // Simulate 4s poll replacing lastWorkers with brand-new objects while Pause POST is in flight
    win.sushiBoard._modules.workers.render(currentWorkers.map((w) => ({ ...w })), true);
    resolvePause();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(w1Row.querySelector('button[data-action="resume"]')?.textContent, 'Resume', 'pause must mutate current worker object after poll replacement');
    deferWorkerGet = false;

    // Auto Fast Model "" stays "" across modelStore poll + stale fetchSettings #1 cannot overwrite saved 77%
    win.sushiBoard.openSettings();
    const fastSel = document.getElementById('boardSettingFastModel');
    assert.equal(fastSel.value, 'Model-Fast-8B');
    fastSel.value = '';
    fastSel.dispatchEvent({ type: 'change', bubbles: true });
    modelStore.emit();
    assert.equal(fastSel.value, '', 'Auto "" selection must not revert on modelStore poll');
    document.getElementById('boardSettingCompactPct').value = '77';
    document.getElementById('boardSettingCompactPct').dispatchEvent({ type: 'input', bubbles: true });
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit' });
    await flushMicrotasks();
    await flushMicrotasks();
    const savedPost = requests.find((r) => r.method === 'POST' && r.url === '/v1/settings');
    assert.equal(savedPost.body.server.board.fast_model, null, 'Auto selection saves fast_model: null');
    assert.equal(win.sushiBoard._modules.settings.getDefaults().defaultCompactPct, 77);
    // Now resolve stale fetch #1 (which carried old 90% and Model-Fast-8B)
    resolveStaleSettings();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(win.sushiBoard._modules.settings.getDefaults().defaultCompactPct, 77, 'stale /v1/settings must not overwrite freshly saved Board Settings');
    assert.equal(win.sushiBoard._modules.settings.getDefaults().fastModel, '', 'stale /v1/settings must not restore old Fast Model');

    // Create Worker: custom name preserved across in-flight namer response & pane reopen; Reroll overrides
    win.sushiBoard.openCreate();
    const nameInput = document.getElementById('boardCreateName');
    nameInput.value = 'audit-gpu';
    nameInput.dispatchEvent({ type: 'input', bubbles: true });
    resolveNamer('random-otter-9');
    await flushMicrotasks();
    assert.equal(nameInput.value, 'audit-gpu', 'in-flight namer response must not clobber user-typed name');
    win.sushiBoard.openSettings(); // closes Create via group
    win.sushiBoard.openCreate();   // reopens Create
    assert.equal(nameInput.value, 'audit-gpu', 'reopening Create must preserve user-typed name');
    document.getElementById('boardCreateReroll').click();
    resolveNamer('fresh-falcon-7');
    await flushMicrotasks();
    assert.equal(nameInput.value, 'fresh-falcon-7', 'explicit Reroll updates worker name');

    // Closing Create while a reroll namer request is in flight must NOT fall back to localSuggestName()
    document.getElementById('boardCreateReroll').click();
    const beforeCloseName = nameInput.value;
    win.sushiBoard._modules.create.close();
    resolveNamer('late-ignored-9');
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(nameInput.value, beforeCloseName, 'aborted suggestName on pane close must not overwrite fName via localSuggestName');

    // Open log drawer on worker WITHOUT log_path: DataTable selectedKey syncs, 500-entry eviction caps DOM,
    // Compaction chip shows (2) without double-counting All, and worker poll syncs header meta without log_path!
    w1Row.querySelector('.bw-worker-btn').click();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(document.getElementById('boardWorkersTable').dataset.selectedKey, 'w1');
    assert.equal(document.querySelectorAll('#boardLogList .board-log-entry').length, 500, 'domEntryCount eviction caps log DOM at 500');
    assert.equal(document.querySelector('#boardLogList .board-log-entry').dataset.seq, '16', 'oldest 15 entries evicted');
    const allChip = document.querySelector('#boardLogFilters button[data-category="all"]');
    const compChip = document.querySelector('#boardLogFilters button[data-category="compaction"]');
    assert.equal(allChip.textContent, 'All (517)', 'All sums only the 6 server categories (2+515), never double-counting compaction');
    assert.equal(compChip.textContent, 'Compaction (2)', 'Compaction chip displays counts.compaction badge');

    // Worker poll with NO log_path still updates open log drawer metadata (model & access)
    win.sushiBoard._modules.workers.render([
      { ...currentWorkers[0], model: 'Model-B-Updated', access_mode: 'full_access', state: 'running' },
      currentWorkers[1],
    ], true);
    assert.equal(document.getElementById('boardLogModelChip').textContent, 'Model-B-Updated');
    assert.equal(document.getElementById('boardLogAccessHost').textContent, 'Full Access');

    // Live streaming markdown with inline triple-backticks followed by a real fenced code block containing blank lines
    const liveMd = document.querySelector('#boardSessionLive .live-thinking .board-live-md');
    assert.ok(liveMd, 'live thinking card rendered');
    const liveTail = liveMd.querySelector('.board-live-tail');
    assert.ok(liveTail, 'live thinking tail block present');
    assert.ok(liveTail.textContent.includes('code line 1') && liveTail.textContent.includes('code line 2'),
      'inline triple-backticks must not fool fence tracker into splitting a real fenced code block across frozen/tail');

    // Escape on #boardClearConfirm while clearing === true does NOT close pane
    document.getElementById('boardClear').click();
    assert.equal(document.getElementById('boardClearConfirm').hidden, false);
    document.getElementById('boardClearYes').click();
    document.getElementById('boardClearConfirm').dispatchEvent({ type: 'keydown', key: 'Escape', bubbles: true, cancelable: true });
    assert.equal(document.getElementById('boardClearConfirm').hidden, false, 'Escape must not close clearConfirm while clearing is in flight');
    resolveClear();
    await flushMicrotasks();
    assert.equal(document.getElementById('boardClearConfirm').hidden, true);

    // stopWorkerTurn 503 calls handleAuthOrOffline and transitions Board offline
    document.getElementById('boardSessionStop').click();
    await flushMicrotasks();
    assert.equal(document.getElementById('boardOffline').hidden, false, 'stopWorkerTurn 503 must transition Board offline');

    win.sushiBoard.show('dashboard');
  }

  // 4B. Verified @bug-03 Regressions: board_settings dirty recompute, board_log live reset & catch retry,
  //     board_create 503 offline handling, board_workers 409 refresh, and #boardCreatePane placement
  {
    let logMode = 'error';
    let workerGetCount = 0;
    const { win, document, requests, timers } = bootBoardHarness({
      models: [{ id: 'Model-A', state: 'ready', context_length: 131072 }],
      handlers: {
        'GET /api/board/workers': () => {
          workerGetCount += 1;
          return makeResp(200, {
            coordinator_online: true,
            workers: [{
              worker_id: 'w1',
              name: 'alpha-bee-1',
              model: 'Model-A',
              access_mode: 'read_only',
              state: 'running',
              max_context_tokens: 100000,
              context_tokens: 12000,
              turns: 2,
              turn_budget: 64,
            }],
          });
        },
        'GET /v1/settings': () => makeResp(200, {
          server: { board: { default_compact_pct: { file: 90 }, default_max_turns: { file: 96 }, default_access: { file: 'read_only' } } },
        }),
        'GET /api/board/namer/suggest': () => makeResp(200, { name: 'cobalt-bee-3' }),
        'POST /api/board/workers/pause': () => makeResp(409, { error: 'already paused' }),
        'POST /api/board/workers/spawn': () => makeResp(503, { error: 'MCP offline' }),
        'GET /api/board/workers/w1/log': () => {
          if (logMode === 'error') return Promise.reject(new Error('transient socket reset'));
          if (logMode === 'live') {
            return makeResp(200, {
              worker_id: 'w1',
              name: 'alpha-bee-1',
              state: 'running',
              head: 1,
              counts: { lifecycle: 1, tool: 0, thinking: 0, assistant: 0, board: 0, usage: 0 },
              live: { turn: 2, thinking_text: 'Frozen paragraph 1\n\nTail fragment', assistant_text: 'Answer p1\n\nAnswer tail' },
              entries: [{ seq: 1, ts_ms: 1700000000000, turn: 2, category: 'lifecycle', kind: 'turn_start', summary: 'started' }],
            });
          }
          return makeResp(200, {
            worker_id: 'w1',
            name: 'alpha-bee-1',
            state: 'running',
            head: 1,
            counts: { lifecycle: 1, tool: 0, thinking: 0, assistant: 0, board: 0, usage: 0 },
            live: null,
            entries: [{ seq: 1, ts_ms: 1700000000000, turn: 2, category: 'lifecycle', kind: 'turn_start', summary: 'started' }],
          });
        },
      },
    });

    // DOM structure: #boardCreatePane is a direct child of #boardWorkersCard (NOT nested inside .card-h)
    const createPane = document.getElementById('boardCreatePane');
    assert.equal(createPane.parentNode?.id, 'boardWorkersCard', '#boardCreatePane must be a direct child of #boardWorkersCard');
    assert.equal(document.querySelector('.board-workers-head #boardCreatePane'), null, '#boardCreatePane must not be nested inside .card-h');
    assert.equal(document.getElementById('boardCreateAdvGrid').classList.contains('board-create-adv-grid'), false, 'dead board-create-adv-grid class removed');

    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    // board_settings: editing then reverting restores dirty=false so external snapshots still sync the open form
    win.sushiBoard.openSettings();
    const pctInp = document.getElementById('boardSettingCompactPct');
    assert.equal(pctInp.value, '90');
    pctInp.value = '75';
    pctInp.dispatchEvent({ type: 'input', bubbles: true });
    pctInp.value = '90';
    pctInp.dispatchEvent({ type: 'input', bubbles: true });
    win.sushiBoard._modules.settings.applyServerSnapshot({ board_settings: { default_compact_pct: 82 } });
    assert.equal(pctInp.value, '82', 'reverting board settings input clears dirty so external snapshot updates the form');
    win.sushiBoard._modules.settings.close();

    // board_workers: 409 conflict on Pause triggers refreshWorkers() to self-heal cached state
    const getsBefore409 = workerGetCount;
    const w1Row = document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w1"]');
    w1Row.querySelector('button[data-action="pause"]').click();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.ok(workerGetCount > getsBefore409, '409 conflict on worker action must trigger refreshWorkers()');

    // board_log: non-abort fetch error shows error notice (never blank) AND schedules retry poll
    timers.clear();
    w1Row.querySelector('.bw-worker-btn').click();
    await flushMicrotasks();
    await flushMicrotasks();
    const errNotice = document.querySelector('#boardLogList .board-log-empty');
    assert.ok(errNotice && /Failed to load session/.test(errNotice.textContent), 'non-abort log fetch failure must show error notice');
    assert.ok(timers.size >= 1, 'non-abort log fetch failure must still schedule next retry poll');

    // Retry poll recovers with live markdown -> then live: null clears _frozenText / _tailEl
    logMode = 'live';
    const retryCallbacks = [...timers.values()];
    timers.clear();
    for (const t of retryCallbacks) t.fn();
    await flushMicrotasks();
    await flushMicrotasks();
    const thinkMd = document.querySelector('#boardSessionLive .live-thinking .board-live-md');
    const asstMd = document.querySelector('#boardSessionLive .live-assistant .board-live-md');
    assert.ok(thinkMd && thinkMd._frozenText && thinkMd._tailEl, 'live thinking body populates _frozenText and _tailEl');
    assert.ok(asstMd && asstMd._frozenText && asstMd._tailEl, 'live assistant body populates _frozenText and _tailEl');

    logMode = 'idle';
    const nextCallbacks = [...timers.values()];
    timers.clear();
    for (const t of nextCallbacks) t.fn();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(document.getElementById('boardSessionLive').hidden, true, 'live container hides when live is null');
    assert.equal(thinkMd._frozenText, '', 'renderSessionLive(null) clears _frozenText on thinking body');
    assert.equal(thinkMd._tailEl, null, 'renderSessionLive(null) clears _tailEl on thinking body');
    assert.equal(asstMd._frozenText, '', 'renderSessionLive(null) clears _frozenText on assistant body');
    assert.equal(asstMd._tailEl, null, 'renderSessionLive(null) clears _tailEl on assistant body');

    // board_create: 503 on /api/board/workers/spawn calls handleAuthOrOffline and transitions Board offline
    win.sushiBoard.openCreate();
    await flushMicrotasks();
    document.getElementById('boardCreateName').value = 'test-bee-1';
    document.getElementById('boardCreatePrompt').value = 'Check layout.';
    document.getElementById('boardCreateForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(document.getElementById('boardOffline').hidden, false, 'board_create 503 must transition Board offline via handleAuthOrOffline');
    assert.equal(document.getElementById('boardCreatePane').hidden, true, 'going offline closes #boardCreatePane');

    win.sushiBoard.show('dashboard');
  }

  // 4b. Board Settings: editable server.board.workspace_root (edit, save, reset, cancel revert,
  //     absolute/`~/` + `..` validation, "Applies at next start" note, 400 refusal, --mcp-root lock)
  {
    let wsFile = '/workspace/custom';
    let wsLocked = false;
    let wsFlag = null;
    let refuseNext = null;
    const { win, document, requests, toasts } = bootBoardHarness({
      models: [{ id: 'Model-A', state: 'ready', max_model_len: 131072 }],
      handlers: {
        'GET /api/board/workers': () => makeResp(200, {
          workspace_root: '/workspace/active-now',
          workers: [],
        }),
        'GET /v1/settings': () => makeResp(200, {
          server: {
            board: {
              mcp_root: '/workspace/active-now',
              fast_model: { file: null, locked: false },
              workspace_root: {
                file: wsFile,
                flag: wsFlag,
                default: '/Users/demo/.sushi/workspace',
                source: wsLocked ? 'flag' : wsFile ? 'file' : 'default',
                locked: wsLocked,
                applies: wsLocked ? 'set by --mcp-root until a start without it' : 'saved; applies at the next start',
              },
              default_compact_pct: { file: 90, default: 90 },
              default_max_turns: { file: 96, default: 96 },
              default_access: { file: 'read_only', default: 'read_only' },
            },
          },
        }),
        'POST /v1/settings': ({ body }) => {
          if (refuseNext) {
            const msg = refuseNext;
            refuseNext = null;
            return makeResp(400, { error: { type: 'invalid_setting', message: msg } });
          }
          if (body?.server?.board && 'workspace_root' in body.server.board) {
            wsFile = body.server.board.workspace_root;
          }
          return makeResp(200, { ok: true, applied: { board: 'saved; applies at the next start' } });
        },
      },
    });

    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    // Active root readout shows active mcp_root; opening Board Settings shows saved workspace_root + Saved/Next start pills
    assert.equal(document.getElementById('boardRootReadout').textContent, '/workspace/active-now');
    win.sushiBoard.openSettings();
    const wsIn = document.getElementById('boardSettingWorkspaceRoot');
    const wsReset = document.getElementById('boardSettingWorkspaceReset');
    const wsField = document.querySelector('#boardSettingsGrid .ui-field[data-name="workspace_root"]');
    assert.ok(wsIn && wsReset && wsField, 'workspace_root FieldRow rendered in #boardSettingsGrid');
    assert.equal(wsIn.value, '/workspace/custom');
    assert.equal(wsIn.placeholder, '/Users/demo/.sushi/workspace');
    assert.equal(wsIn.disabled, false);
    assert.equal(wsReset.hidden, false);
    assert.match(wsField.textContent, /Saved/);
    assert.match(wsField.textContent, /Next start/);

    // Editing shows "Applies at next start" note and marks field dirty; Cancel reverts to saved value
    wsIn.value = '/workspace/draft-change';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsField.dataset.dirty, 'true');
    assert.match(wsField.querySelector('.ui-field-warn').textContent, /Applies at next start/i);
    document.getElementById('boardSettingsCancel').click();
    assert.equal(document.getElementById('boardSettingsPane').hidden, true);
    assert.equal(wsIn.value, '/workspace/custom', 'Cancel reverts unsaved workspace_root edit');

    // Client-side validation rejects relative path and .. traversal before POST
    win.sushiBoard.openSettings();
    wsIn.value = 'relative/dir';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsField.dataset.invalid, 'true');
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.method === 'POST' && r.url === '/v1/settings'), false, 'relative path must not submit');

    wsIn.value = '/workspace/../escape';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsField.dataset.invalid, 'true');
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    assert.equal(requests.some((r) => r.method === 'POST' && r.url === '/v1/settings'), false, '.. traversal must not submit');

    // Server 400 refusal surfaces error cleanly without mutating saved state or closing pane
    refuseNext = 'workspace_root must be an existing directory';
    wsIn.value = '/workspace/does-not-exist';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsField.dataset.invalid, 'false');
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(document.getElementById('boardSettingsPane').hidden, false, '400 refusal keeps Board Settings pane open');
    assert.match(document.getElementById('boardSettingsError').textContent, /must be an existing directory/);
    assert.equal(wsField.dataset.invalid, 'true');
    assert.equal(win.sushiBoard._modules.settings.getDefaults().workspaceRootFile, '/workspace/custom');

    // Saving a valid ~/ path succeeds, posts workspace_root, and notifies "applies at next start"
    wsIn.value = '~/projects/app';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    await flushMicrotasks();
    const savePosts = requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings');
    assert.equal(savePosts.length, 2);
    assert.equal(savePosts[1].body.server.board.workspace_root, '~/projects/app');
    assert.equal(document.getElementById('boardSettingsPane').hidden, true);
    assert.ok(toasts.some((t) => /applies at next start/i.test(t.msg)), 'toast confirms next-start application');

    // Reset button clears input to blank and saving sends workspace_root: null
    win.sushiBoard.openSettings();
    assert.equal(wsIn.value, '~/projects/app');
    wsReset.click();
    assert.equal(wsIn.value, '');
    assert.equal(wsReset.hidden, true);
    assert.equal(wsReset.disabled, true, 'Reset button disabled when already blank/default');
    assert.equal(wsField.dataset.dirty, 'true');
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    await flushMicrotasks();
    const resetPost = requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings')[2];
    assert.equal(resetPost.body.server.board.workspace_root, null, 'Reset + Save sends workspace_root: null');
    assert.equal(win.sushiBoard._modules.settings.getDefaults().workspaceRootFile, '');

    // Should-fix 5: After resetting a custom active root back to default, restart warning remains visible
    win.sushiBoard.openSettings();
    assert.equal(wsReset.hidden, true);
    assert.equal(wsReset.disabled, true);
    assert.match(wsField.querySelector('.ui-field-warn').textContent, /Default path applies at next start/i);

    // Should-fix 3: Bare `~` is accepted by client validation matching backend checkWorkspaceRootSyntax
    wsIn.value = '~';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsField.dataset.invalid, 'false', 'bare ~ must be accepted matching backend');
    assert.equal(wsReset.hidden, false);
    assert.equal(wsReset.disabled, false);
    document.getElementById('boardSettingsCancel').click();

    // Blocker 1: Cross-tab sync while another field is dirty refreshes untouched sWorkspaceRoot
    // and never clobbers newly saved workspace_root when submitting unrelated Board setting
    const adminSynced = [];
    win.sushiAdmin = { syncSettings(snap) { adminSynced.push(snap); } };
    win.sushiBoard.openSettings();
    document.getElementById('boardSettingMaxTurns').value = '55';
    document.getElementById('boardSettingMaxTurns').dispatchEvent({ type: 'input', bubbles: true });
    wsFile = '/workspace/updated-in-settings';
    win.sushiBoard.syncSettings({
      server: {
        board: {
          mcp_root: '/workspace/active-now',
          fast_model: { file: null, locked: false },
          workspace_root: {
            file: '/workspace/updated-in-settings',
            flag: null,
            default: '/Users/demo/.sushi/workspace',
            source: 'file',
            locked: false,
            applies: 'saved; applies at the next start',
          },
          default_compact_pct: { file: 90, default: 90 },
          default_max_turns: { file: 96, default: 96 },
          default_access: { file: 'read_only', default: 'read_only' },
        },
      },
    });
    assert.equal(wsIn.value, '/workspace/updated-in-settings', 'untouched workspace_root refreshes even while another field is dirty');
    assert.equal(document.getElementById('boardSettingMaxTurns').value, '55', 'dirty unrelated field stays intact');
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    await flushMicrotasks();
    const syncSavePost = requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings')[3];
    assert.equal('workspace_root' in syncSavePost.body.server.board, false, 'must not clobber newly synced workspace_root');
    assert.equal(syncSavePost.body.server.board.default_max_turns, 55);
    assert.ok(adminSynced.length >= 1, 'Board settings fetch syncs back to window.sushiAdmin');

    // Locked by --mcp-root disables input, hides Reset, shows pill, and omits workspace_root on save
    wsLocked = true;
    wsFlag = '/cli/pinned-root';
    await win.sushiBoard._modules.settings.fetchSettings();
    await flushMicrotasks();
    win.sushiBoard.openSettings();
    assert.equal(wsIn.disabled, true);
    assert.equal(wsIn.value, '/cli/pinned-root');
    assert.equal(wsReset.hidden, true);
    assert.equal(wsReset.disabled, true);
    assert.equal(wsField.dataset.locked, 'true');
    assert.match(wsField.textContent, /Locked by --mcp-root/);
    document.getElementById('boardSettingMaxTurns').value = '48';
    document.getElementById('boardSettingsForm').dispatchEvent({ type: 'submit', preventDefault() {} });
    await flushMicrotasks();
    const lockedPost = requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings')[4];
    assert.equal('workspace_root' in lockedPost.body.server.board, false, 'locked workspace_root omitted from payload');

    // Should-fix 2: Older server without server.board.workspace_root hides workspaceRow & omits workspace_root
    win.sushiBoard.syncSettings({
      server: {
        board: {
          mcp_root: '/workspace/active-now',
          fast_model: { file: null, locked: false },
          default_compact_pct: { file: 90, default: 90 },
          default_max_turns: { file: 48, default: 96 },
          default_access: { file: 'read_only', default: 'read_only' },
        },
      },
    });
    win.sushiBoard.openSettings();
    assert.equal(wsField.hidden, true, 'workspaceRow hides when server.board lacks workspace_root');
    assert.equal(wsReset.hidden, true);
    assert.equal(wsReset.disabled, true);
    assert.equal(win.sushiBoard._modules.settings.getDefaults().workspaceRootSupported, false);

    win.sushiBoard.show('dashboard');
  }

  // 5. CSS 7-size scale & dark/light token hygiene audit on .ui-* primitives and #boardPanel rules
  {
    const uiSection = stylesCss.slice(
      stylesCss.indexOf('/* Shared SushiUI Primitives'),
      stylesCss.indexOf('/* App shell */'),
    );
    const boardSection = stylesCss.slice(stylesCss.indexOf('/* MCP Message Board tab */'));
    assert.ok(uiSection.length > 200 && boardSection.length > 200);
    assert.doesNotMatch(uiSection, /font-size:\s*(?:10|14|16)px/, 'primitives CSS must strictly respect 7-size type scale');
    assert.doesNotMatch(boardSection, /font-size:\s*(?:10|14|16)px/, 'board CSS must strictly respect 7-size type scale');
    assert.match(stylesCss, /--bg:\s*light-dark\(/, 'light-dark() tokens remain intact');
    assert.match(stylesCss, /\.ui-pane-trigger\[data-state="open"\]/, 'CollapsiblePane trigger open styling present');
    assert.match(stylesCss, /\.ui-meter\[data-tone="err"\]/, 'MeterBar error threshold styling present');
    assert.match(stylesCss, /#boardPanel #boardWorkersCard > \.board-workers-scroll \{[^}]*scrollbar-gutter: stable/, 'workers scroll container reserves scrollbar gutter');
    assert.match(stylesCss, /#boardPanel #boardWorkersCard > \.board-workers-scroll \{[^}]*scrollbar-width: thin/, 'workers scroll container uses thin scrollbar');
    assert.match(stylesCss, /#boardPanel \.board-workers-scroll::-webkit-scrollbar-thumb/, 'workers scroll container styles the webkit scrollbar');
    assert.match(stylesCss, /#boardPanel \.bw-table tbody td \{[^}]*height: 38px/, 'worker rows are compact single-line height');
    assert.match(stylesCss, /#boardPanel \.bw-table thead th \{[^}]*position: sticky/, 'workers thead stays sticky while scrolling');
    assert.match(stylesCss, /#boardPanel #boardWorkers \.ui-table-wrap \{[^}]*overflow: visible/, 'workers table wrapper disables inner overflow so sticky thead works');
    assert.match(stylesCss, /#boardPanel \.board-create-pane/, 'Create Worker drawer styling present');
    assert.doesNotMatch(stylesCss, /#boardPanel #boardWorkersCard > \.card-b \{/, 'dead shadowed #boardWorkersCard > .card-b rule removed');
    assert.doesNotMatch(stylesCss, /\.board-create-adv \{/, 'Advanced options <details> styling removed');
    assert.match(stylesCss, /@container \(max-width: 500px\) \{[^}]*\.vis \.histlabels span/, 'histogram alternate-label container query activates at <= 500px');
    assert.doesNotMatch(stylesCss, /font-size:\s*\d+(?:\.\d+)?px/, 'styles.css strictly uses --fs-* 7-size type scale tokens');
    assert.match(bodyHtml, /id="dashDot"[^>]*aria-hidden="true"/, '#dashDot has aria-hidden="true"');
    assert.match(bodyHtml, /id="dashReqStatusPill"[^>]*><span class="dot off" aria-hidden="true"/, '#dashReqStatusPill .dot has aria-hidden="true"');
    assert.match(stylesCss, /\.ui-field-hint\s*\{[^}]*overflow-wrap:\s*anywhere/, '.ui-field-hint wraps unbreakable path segments');
    assert.match(stylesCss, /\.set \.ctl \.hint\s*\{[^}]*overflow-wrap:\s*anywhere/, '.set .ctl .hint wraps unbreakable path segments');
  }


  // 6. Board Markdown rendering regressions (feed <-> session-log parity):
  //    CRLF worker posts, literal \n escapes, tight lists, code spans/blocks, tables,
  //    @mentions inside Markdown, DOMPurify XSS safety, and board log full-text preference.
  {
    const feedMsgs = [
      // CRLF from a worker tool-call argument: heading + tight list + fence must all survive.
      { seq: 1, ts_ms: 1700000000000, agent: 'alice-1', text: '# Status\r\n\r\n**Done:** fixed rendering.\r\n- one\r\n- two\r\n\r\n```zig\r\nconst x = 1;\r\n```' },
      // Literal \n escapes (double-escaped JSON): unescape to real structure.
      { seq: 2, ts_ms: 1700000001000, agent: 'bob-2', text: '**Result:** ok\\n- literal item\\n- second item' },
      // Mentions inside Markdown: pills in prose/strong/headings; never in code spans, links, or autolinks.
      { seq: 3, ts_ms: 1700000002000, agent: 'carol-3', text: '## Review @alice-1\n\nHi @alice-1 see `code @bob-2 span` and [@dave-3](https://example.com/@erin-4) plus https://example.com/@frank-5 done. **@grace-6** owed.' },
      // XSS: raw HTML-ish text stays text; dangerous schemes never become links (DOMPurify absent in MiniDOM harness).
      { seq: 4, ts_ms: 1700000003000, agent: 'heidi-7', text: '<script>alert(1)</script> **bold** <img src=x onerror=alert(1)> [x](javascript:alert(1)) https://ok.example/p_(a)' },
      // Tight lists after a heading/lead-in, ordered start, nested lists, tables, code spans/blocks.
      { seq: 5, ts_ms: 1700000004000, agent: 'ivan-8', text: '### Steps\n3. third\n4. fourth\n\n- outer\n  - inner\n- back\n\nUse ``a ` b`` and `zig build lint`:\n\n```js\nrenderBoardMarkdown(x);\n```\n\n| File | Fix |\n|:---|---:|\n| `board.js` | tight |' },
      // Underscore emphasis + snake_case + glob prose.
      { seq: 6, ts_ms: 1700000005000, agent: 'judy-9', text: 'This is _italic_ and __bold__; call foo_bar_baz() / MAX_DOM_MESSAGES; match src/**/*.zig computed 3 * 4.' },
    ];
    const { win, document } = bootBoardHarness({
      models: [{ id: 'Model-A', state: 'ready' }],
      handlers: {
        'GET /api/board/messages': () => makeResp(200, { head: feedMsgs.length, clear_gen: 0, messages: feedMsgs }),
        'GET /api/board/wait': () => makeResp(200, { head: feedMsgs.length, clear_gen: 0, timed_out: true, messages: [] }),
        'GET /api/board/workers': () => makeResp(200, {
          workers: [{ worker_id: 'w1', name: 'alice-1', state: 'running', turns: 1 }],
        }),
        'GET /api/board/workers/w1/log': () => makeResp(200, {
          worker_id: 'w1', name: 'alice-1', state: 'running', access_mode: 'full_access', model: 'Model-A',
          head: 2,
          counts: { board: 1, assistant: 1 },
          entries: [
            // Board entries carry a collapsed 240-byte summary lead-in AND the full text.
            // The drawer must render the FULL Markdown (feed parity), not the collapsed preview.
            { seq: 1, ts_ms: 1700000006000, turn: 2, category: 'board', kind: 'board_post', summary: '[delivery=auto notify=true] **Done:** fixed board.js tight lists @bob-2', text: '**Done:** fixed `board.js`.\n\n- tight lists parse\n- CRLF handled\n\n```zig\nconst ok = true;\n```' },
            { seq: 2, ts_ms: 1700000007000, turn: 2, category: 'assistant', kind: 'assistant', text: '## Session reply\n\n1. first\n2. second' },
          ],
        }),
      },
    });
    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    const feedBody = (seq) => document.querySelector(`#boardFeed .board-msg[data-seq="${seq}"] .board-msg-body`);
    const tags = (seq) => [...feedBody(seq).childNodes].map((n) => n.tagName);

    // --- CRLF: heading, tight list (all items), and fenced block survive ---
    assert.deepEqual(tags(1), ['H1', 'P', 'UL', 'DIV'], 'CRLF message: heading/para/list/code-block structure');
    assert.equal(feedBody(1).querySelector('h1').textContent, 'Status');
    assert.equal(feedBody(1).querySelector('strong').textContent, 'Done:');
    const directUlItems = (root) => [...(root.childNodes.find((n) => n.tagName === 'UL')?.childNodes || [])].filter((n) => n.tagName === 'LI');
    const directOlItems = (root) => [...(root.childNodes.find((n) => n.tagName === 'OL')?.childNodes || [])].filter((n) => n.tagName === 'LI');
    assert.equal(directUlItems(feedBody(1)).length, 2, 'CRLF tight list keeps every item');
    assert.equal(feedBody(1).querySelector('.code-block pre').textContent, 'const x = 1;', 'CRLF fence body intact');
    assert.equal(feedBody(1).querySelector('.code-block .cb-head span').textContent, 'zig', 'CRLF fence language intact');

    // --- Literal \n escapes: become a real paragraph + tight list ---
    assert.deepEqual(tags(2), ['P', 'UL'], 'literal-escape message: paragraph then list');
    assert.equal(directUlItems(feedBody(2)).map((li) => li.textContent).join('|'), 'literal item|second item');

    // --- Mentions: prose/heading/strong pills; code/link/autolink untouched ---
    const mentions3 = [...feedBody(3).querySelectorAll('.board-mention')].map((p) => p.textContent);
    assert.deepEqual(mentions3, ['@alice-1', '@alice-1', '@grace-6'], 'mentions pillified in heading/prose/strong only');
    assert.equal(feedBody(3).querySelector('code').textContent, 'code @bob-2 span', 'code span keeps @mention as literal code');
    const links3 = [...feedBody(3).querySelectorAll('a')].map((a) => a.getAttribute('href') || a.href);
    assert.deepEqual(links3, ['https://example.com/@erin-4', 'https://example.com/@frank-5'], 'link and autolink hrefs intact, no mention pill inside');
    assert.equal(feedBody(3).querySelector('h2').textContent.includes('@alice-1'), true);

    // --- XSS safety (MiniDOM has no DOMPurify; renderer builds DOM nodes, never innerHTML) ---
    assert.equal(feedBody(4).querySelectorAll('script').length, 0, 'script text never becomes an element');
    assert.equal(feedBody(4).querySelectorAll('img').length, 0, 'img onerror text never becomes an element');
    assert.equal(feedBody(4).querySelector('strong').textContent, 'bold');
    const safeLink4 = feedBody(4).querySelector('a');
    assert.equal(safeLink4?.getAttribute('href') || safeLink4?.href, 'https://ok.example/p_(a)', 'only the safe autolink becomes a link');
    assert.equal([...feedBody(4).querySelectorAll('*')].some((el) => [...(el._attrs?.keys() || [])].some((a) => /^on/i.test(a))), false, 'no inline event handlers');

    // --- Tight structure: ordered start, nested lists, code spans/blocks, tables ---
    const ol5 = feedBody(5).querySelector('ol');
    assert.equal(ol5.start, 3, 'tight ordered list keeps start=3');
    assert.equal(directUlItems(feedBody(5)).length, 2, 'outer list items');
    assert.equal(feedBody(5).querySelector('ul ul li').textContent, 'inner', 'nested tight list item');
    const codes5 = [...feedBody(5).querySelectorAll('p code')].map((c) => c.textContent);
    assert.deepEqual(codes5, ['a ` b', 'zig build lint'], 'multi-backtick and plain code spans');
    assert.equal(feedBody(5).querySelector('.code-block pre').textContent, 'renderBoardMarkdown(x);');
    assert.deepEqual([...feedBody(5).querySelectorAll('th')].map((c) => c.textContent), ['File', 'Fix'], 'table header');
    assert.equal(feedBody(5).querySelector('td code')?.textContent, 'board.js', 'table cell code span');
    assert.equal(feedBody(5).childNodes.filter((n) => n.tagName === 'H3').length, 1, 'heading before tight list');

    // --- Underscore emphasis vs snake_case/glob ---
    assert.equal(feedBody(6).querySelectorAll('em').length, 1, '_italic_ emphasizes once');
    assert.equal(feedBody(6).querySelectorAll('strong').length, 1, '__bold__ emphasizes once');
    assert.match(feedBody(6).textContent, /foo_bar_baz\(\)/, 'snake_case stays literal');
    assert.match(feedBody(6).textContent, /MAX_DOM_MESSAGES/, 'constant stays literal');
    assert.match(feedBody(6).textContent, /src\/\*\*\/\*\.zig/, 'glob prose stays literal');

    // --- CSS parity: board prose wraps hard lines like chat (.content p pre-wrap) ---
    assert.match(stylesCss, /#boardPanel \.board-md p \{[^}]*pre-wrap/, '.board-md p preserves line breaks');
    assert.match(stylesCss, /#boardPanel \.board-md li \{[^}]*pre-wrap/, '.board-md li preserves continuation breaks');

    // --- Session-log board entries render the FULL text (feed parity), not the collapsed summary ---
    document.querySelector('#boardWorkers tr.bw-row[data-worker-id="w1"] .bw-worker-btn').click();
    await flushMicrotasks();
    await flushMicrotasks();
    const boardEntry = document.querySelector('#boardLogList .entry-board');
    assert.ok(boardEntry, 'board log entry rendered');
    const boardEntryBody = boardEntry.querySelector('.board-log-summary.board-md');
    assert.ok(boardEntryBody, 'board log full-text body rendered inline');
    assert.equal(boardEntryBody.querySelector('code')?.textContent, 'board.js', 'full text code span (not collapsed summary)');
    assert.equal(directUlItems(boardEntryBody).length, 2, 'full text tight list');
    assert.equal(boardEntryBody.querySelector('.code-block pre')?.textContent, 'const ok = true;', 'full text fenced block');
    assert.equal(boardEntry.querySelector('.board-log-detail'), null, 'no duplicate Details when full text renders inline');
    const asstEntry = document.querySelector('#boardLogList .board-log-assistant-body.board-md');
    assert.ok(asstEntry, 'assistant session entry rendered');
    assert.equal(directOlItems(asstEntry).length, 2, 'assistant tight ordered list');

    win.sushiBoard.show('dashboard');
  }

  // 7. Board Workers bottom drag-resize handle (min 2 rows, default 4 rows, max 16 rows)
  {
    const { win, document } = bootBoardHarness({ workers: [], messages: [] });
    win.sushiBoard.show('board');
    await flushMicrotasks();
    const card = document.getElementById('boardWorkersCard');
    const handle = document.getElementById('boardWorkersResizer');
    assert.ok(handle, '#boardWorkersResizer handle exists');
    assert.equal(handle.getAttribute('aria-valuemin'), '2');
    assert.equal(handle.getAttribute('aria-valuemax'), '16');
    assert.equal(handle.getAttribute('aria-valuenow'), '4', 'defaults to 4 rows');
    assert.equal(card.style.getPropertyValue('--bw-scroll-max'), '181px', 'default 4 rows = 29 + 4*38 = 181px');

    // Drag down +114px (+3 rows -> 7 rows = 295px)
    handle.dispatchEvent({ type: 'pointerdown', button: 0, pointerId: 1, clientY: 200, preventDefault() {} });
    win.dispatchEvent({ type: 'pointermove', pointerId: 1, clientY: 314 });
    win.dispatchEvent({ type: 'pointerup', pointerId: 1, clientY: 314 });
    assert.equal(handle.getAttribute('aria-valuenow'), '7', 'drag down expands to 7 rows');
    assert.equal(card.style.getPropertyValue('--bw-scroll-max'), '295px');
    assert.equal(win.localStorage.getItem('sushi-board-workers-rows'), '7');

    // Drag up past min clamps at 2 rows (105px)
    handle.dispatchEvent({ type: 'pointerdown', button: 0, pointerId: 2, clientY: 300, preventDefault() {} });
    win.dispatchEvent({ type: 'pointermove', pointerId: 2, clientY: 0 });
    win.dispatchEvent({ type: 'pointerup', pointerId: 2, clientY: 0 });
    assert.equal(handle.getAttribute('aria-valuenow'), '2', 'clamps at min 2 rows');
    assert.equal(card.style.getPropertyValue('--bw-scroll-max'), '105px');

    // Drag down past max clamps at 16 rows (637px)
    handle.dispatchEvent({ type: 'pointerdown', button: 0, pointerId: 3, clientY: 100, preventDefault() {} });
    win.dispatchEvent({ type: 'pointermove', pointerId: 3, clientY: 1200 });
    win.dispatchEvent({ type: 'pointerup', pointerId: 3, clientY: 1200 });
    assert.equal(handle.getAttribute('aria-valuenow'), '16', 'clamps at max 16 rows');
    assert.equal(card.style.getPropertyValue('--bw-scroll-max'), '637px');

    // Double-click resets to default 4 rows (181px)
    handle.dispatchEvent({ type: 'dblclick' });
    assert.equal(handle.getAttribute('aria-valuenow'), '4', 'dblclick resets to 4 rows');
    assert.equal(card.style.getPropertyValue('--bw-scroll-max'), '181px');

    // Keyboard shortcuts
    handle.dispatchEvent({ type: 'keydown', key: 'ArrowDown', preventDefault() {} });
    assert.equal(handle.getAttribute('aria-valuenow'), '5');
    handle.dispatchEvent({ type: 'keydown', key: 'Home', preventDefault() {} });
    assert.equal(handle.getAttribute('aria-valuenow'), '2');
    handle.dispatchEvent({ type: 'keydown', key: 'End', preventDefault() {} });
    assert.equal(handle.getAttribute('aria-valuenow'), '16');
    handle.dispatchEvent({ type: 'keydown', key: '0', preventDefault() {} });
    assert.equal(handle.getAttribute('aria-valuenow'), '4');

    win.sushiBoard.show('dashboard');
  }

  // 8. Board worker stale error clearing on resume/idle + preserving unrecovered error state
  {
    let workersPayload = [
      {
        worker_id: 'w-rec',
        name: 'recover-bot',
        flavor: 'sushi',
        model: 'Model-A',
        state: 'error',
        turns: 3,
        burst_turns: 3,
        turn_budget: 32,
        max_turns: 32,
        last_error: 'tool call cut before completion: read_file',
      },
      {
        worker_id: 'w-fail',
        name: 'failed-bot',
        flavor: 'sushi',
        model: 'Model-A',
        state: 'error',
        turns: 2,
        burst_turns: 2,
        turn_budget: 32,
        max_turns: 32,
        last_error: 'tool call cut before completion: read_file',
      },
      {
        worker_id: 'w-crash',
        name: 'crashed-bot',
        flavor: 'external',
        model: 'Model-A',
        state: 'exited',
        exit_code: 1,
        turns: 4,
        last_error: 'fatal crash',
      },
    ];
    let holdRefresh = false;
    const { win, document } = bootBoardHarness({
      handlers: {
        'GET /api/board/workers': () => (holdRefresh
          ? new Promise(() => {})
          : makeResp(200, { workers: workersPayload })),
        'POST /api/board/workers/resume': () => makeResp(200, { ok: true, resumed: true }),
        'POST /api/board/workers/max-turns': () => makeResp(200, {
          state: 'running',
          burst_turns: 0,
          turn_budget: 64,
          max_turns: 64,
          turns: 6,
          resumed: true,
        }),
      },
    });
    win.sushiBoard.show('board');
    await flushMicrotasks();
    await flushMicrotasks();

    const rowOf = (id) => document.querySelector(`#boardWorkers tr.bw-row[data-worker-id="${id}"]`);

    // Initially all three rows show error styling and red error snippets.
    {
      const rRec = rowOf('w-rec');
      assert.equal(rRec.classList.contains('has-error'), true, 'errored worker has .has-error');
      const snip = rRec.querySelector('.bw-snippet');
      assert.equal(snip.classList.contains('is-err'), true, 'errored worker snippet has .is-err');
      assert.equal(snip.textContent, 'tool call cut before completion: read_file');
      assert.match(rRec.querySelector('.bw-worker-btn').getAttribute('title'), /Error: tool call cut before completion: read_file/);
    }

    // Worker w-rec resumes cleanly (running, last_error cleared).
    workersPayload = [
      { ...workersPayload[0], state: 'running', turns: 4, burst_turns: 1, last_error: undefined },
      workersPayload[1],
      workersPayload[2],
    ];
    win.sushiBoard._modules.workers.render(workersPayload, true);
    {
      const rRec = rowOf('w-rec');
      assert.equal(rRec.classList.contains('has-error'), false, 'resumed running worker clears .has-error');
      assert.equal(rRec.querySelector('.bw-snippet')?.classList.contains('is-err') || false, false);
      assert.doesNotMatch(rRec.querySelector('.bw-worker-btn').getAttribute('title'), /Error:/);
    }

    // Worker w-rec finishes cleanly (idle, no last_error); unrecovered w-fail & w-crash keep red error state.
    workersPayload = [
      { ...workersPayload[0], state: 'idle', turns: 5, burst_turns: 2, last_error: undefined },
      workersPayload[1],
      workersPayload[2],
    ];
    win.sushiBoard._modules.workers.render(workersPayload, true);
    {
      const rRec = rowOf('w-rec');
      assert.equal(rRec.classList.contains('has-error'), false, 'recovered idle worker has no .has-error');
      assert.equal(rRec.classList.contains('state-idle'), true, 'recovered worker has .state-idle');
      const snip = rRec.querySelector('.bw-snippet');
      assert.equal(snip.classList.contains('is-err'), false, 'recovered idle worker snippet is not .is-err');
      assert.equal(snip.classList.contains('is-muted'), true, 'recovered idle worker snippet is .is-muted');
      assert.equal(snip.textContent, 'ready', 'recovered idle worker shows ready');
      assert.equal(snip.getAttribute('title'), null, 'recovered idle worker clears stale error tooltip on snippet');
      assert.doesNotMatch(rRec.querySelector('.bw-worker-btn').getAttribute('title'), /Error:/);

      const rFail = rowOf('w-fail');
      assert.equal(rFail.classList.contains('has-error'), true, 'unrecovered error worker keeps .has-error');
      assert.equal(rFail.querySelector('.bw-snippet').classList.contains('is-err'), true);
      assert.equal(rFail.querySelector('.bw-snippet').textContent, 'tool call cut before completion: read_file');

      const rCrash = rowOf('w-crash');
      assert.equal(rCrash.classList.contains('has-error'), true, 'crashed exited worker keeps .has-error');
      assert.equal(rCrash.querySelector('.bw-snippet').classList.contains('is-err'), true);
      assert.equal(rCrash.querySelector('.bw-snippet').textContent, 'fatal crash');
    }

    // Client defense-in-depth: even if a payload sends stale last_error alongside state='idle', row stays clean.
    workersPayload = [
      {
        ...workersPayload[0],
        state: 'idle',
        turns: 6,
        last_error: 'tool call cut before completion: read_file',
      },
      workersPayload[1],
      workersPayload[2],
    ];
    win.sushiBoard._modules.workers.render(workersPayload, true);
    {
      const rRec = rowOf('w-rec');
      assert.equal(rRec.classList.contains('has-error'), false, 'idle row suppresses stale last_error .has-error');
      const snip = rRec.querySelector('.bw-snippet');
      assert.equal(snip.classList.contains('is-err'), false, 'idle row suppresses stale .is-err snippet');
      assert.equal(snip.textContent, 'ready', 'idle row with stale last_error renders ready');
      assert.doesNotMatch(rRec.querySelector('.bw-worker-btn').getAttribute('title'), /Error:/);
    }

    // Optimistic resume from paused (with last_error) clears last_error before the next poll arrives.
    holdRefresh = true;
    workersPayload = [
      { ...workersPayload[0], state: 'paused', last_error: 'tool call cut before completion: read_file' },
      workersPayload[1],
      workersPayload[2],
    ];
    win.sushiBoard._modules.workers.render(workersPayload, true);
    assert.equal(rowOf('w-rec').classList.contains('has-error'), true, 'paused worker with last_error shows .has-error');
    rowOf('w-rec').querySelector('.bw-act-btn[data-focus-role="pause"]').click();
    await flushMicrotasks();
    await flushMicrotasks();
    {
      const rRec = rowOf('w-rec');
      assert.equal(rRec.classList.contains('state-running'), true, 'optimistic resume flips row to running');
      assert.equal(rRec.classList.contains('has-error'), false, 'optimistic resume clears .has-error without red flash');
      assert.doesNotMatch(rRec.querySelector('.bw-worker-btn').getAttribute('title'), /Error:/);
    }

    // Optimistic turn-budget resume from capped idle (with stale last_error) deletes target.last_error before poll.
    workersPayload = [
      {
        ...workersPayload[0],
        state: 'idle',
        burst_turns: 32,
        turn_budget: 32,
        max_turns: 32,
        last_error: 'stale idle error',
      },
      workersPayload[1],
      workersPayload[2],
    ];
    win.sushiBoard._modules.workers.render(workersPayload, true);
    rowOf('w-rec').querySelector('.bw-topup-btn[data-focus-role="topup-resume"]').click();
    await flushMicrotasks();
    await flushMicrotasks();
    {
      const rRec = rowOf('w-rec');
      assert.equal(rRec.classList.contains('state-running'), true, 'optimistic budget resume flips row to running');
      assert.equal(rRec.classList.contains('has-error'), false, 'optimistic budget resume clears .has-error without red flash');
      assert.doesNotMatch(rRec.querySelector('.bw-worker-btn').getAttribute('title'), /Error:/);
    }
    holdRefresh = false;

    win.sushiBoard.show('dashboard');
  }

  console.log('Web UI board (headless Node): passed (Create, Settings, Workers Table, Log compaction, 404 fallback, CSS tokens)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
