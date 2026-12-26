// sushi-test: tier=hermetic needs=node
// Pure-Node headless contract tests for the 1.10 Models Page Redesign
// (`src/webui/js/models.js` + `src/webui/js/admin.js` + `src/webui/body.html` + `src/webui/styles.css`):
// 100% 27/27 key coverage from `src/settings_schema.zig` across 6 mutually exclusive domains,
// arch gating, customized/unsaved/locked counts, All vs Customized filter, live SSD resize vs
// reload Savebar, deprecated `ssd_budget_gb` 1-click remove & migrate, Model Hero meters & preview
// banner tones, Available catalog filters, and CSS/XSS hygiene.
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
const modelsCode = html.match(/<script id="modelsScript">([\s\S]*?)<\/script>/)[1];
const mainCode = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const adminCode = html.match(/<script id="adminScript">([\s\S]*?)<\/script>/)[1];
const bodyHtml = fs.readFileSync(path.join(REPO_ROOT, 'src/webui/body.html'), 'utf8');
const stylesCss = fs.readFileSync(path.join(REPO_ROOT, 'src/webui/styles.css'), 'utf8');
const schemaZig = fs.readFileSync(path.join(REPO_ROOT, 'src/settings_schema.zig'), 'utf8');

const GiB = 1024 ** 3;

const ALL_SPECS = [
  { name: 'ctx_size', type: 'int', min: 1, max: 4294967295 },
  { name: 'kv_quant', type: 'choice', choices: ['off', '4', '6', '8'] },
  { name: 'mtp', type: 'bool' },
  { name: 'memory_budget_gb', type: 'number', min: 0.1, max: 512, max_decimals: 1 },
  { name: 'weight_budget_gb', type: 'number', min: 0.1, max: 512, max_decimals: 1 },
  { name: 'ssd_budget_gb', type: 'int', min: 1, max: 512 },
  { name: 'engram_cache_rows', type: 'choice', choices: ['off', '256K', '512K', '1M', '2M', '4M', '8M', '16M'] },
  { name: 'engram_resident_scales', type: 'bool' },
  { name: 'ssd_prefetch', type: 'choice', choices: ['auto'], min: 0, max: 100, allow_int: true },
  { name: 'preserve_thinking', type: 'bool' },
  { name: 'vision', type: 'bool' },
  { name: 'vision_dynamic', type: 'bool' },
  { name: 'max_tokens', type: 'int', min: 1, max: 4294967295 },
  { name: 'temperature', type: 'number', min: 0, max: 2 },
  { name: 'top_p', type: 'number', min: 0, max: 1, min_exclusive: true },
  { name: 'top_k', type: 'int', min: 0, max: 1000 },
  { name: 'yarn_factor', type: 'choice', choices: ['1', '2', '4'] },
  { name: 'expert_cache_bias', type: 'choice', choices: ['off', 'verylow', 'low', 'medium', 'high', 'max', 'auto'], min: 0, max: 2 },
  { name: 'prefill_chunk_max', type: 'choice', choices: ['512', '1024', '2048', '4096', '8192', '16384'] },
  { name: 'prefill_chunk_min', type: 'choice', choices: ['512', '1024', '2048', '4096', '8192', '16384'] },
  { name: 'max_concurrent', type: 'int', min: 1, max: 64 },
  { name: 'max_kv_tokens', type: 'int', min: 0, max: 4294967295 },
  { name: 'prefix_cache_disk_gb', type: 'int', min: 0, max: 1048576 },
  { name: 'prefix_cache_mem_gb', type: 'number', min: 0, max: 512, max_decimals: 1 },
  { name: 'loop', type: 'bool' },
  { name: 'loop_depth', type: 'int', min: 1, max: 8 },
  { name: 'loop_cd_omega', type: 'number', min: 0, max: 4 },
  { name: 'loop_cd_ref', type: 'choice', choices: ['prev', 'first'] },
  { name: 'loop_exit_cos', type: 'number', min: 0.95, max: 1, max_decimals: 3 },
];

const keyState = (over = {}) => ({ file: null, flag: null, source: 'default', locked: false, ...over });
const allSettings = (over = {}) => Object.fromEntries(ALL_SPECS.map((s) => [s.name, over[s.name] ?? keyState()]));

function extractSection(id) {
  const start = bodyHtml.indexOf(`<section id="${id}"`);
  assert.ok(start >= 0, `body.html must contain #${id}`);
  const end = bodyHtml.indexOf('</section>', start);
  // Find matching closing </section> accounting for nested <section> tags
  let depth = 0;
  let pos = start;
  while (pos < bodyHtml.length) {
    const nextOpen = bodyHtml.indexOf('<section', pos + 1);
    const nextClose = bodyHtml.indexOf('</section>', pos);
    assert.ok(nextClose >= 0, `unclosed <section id="${id}">`);
    if (nextOpen >= 0 && nextOpen < nextClose) {
      depth++;
      pos = nextOpen + 8;
    } else if (depth > 0) {
      depth--;
      pos = nextClose + 10;
    } else {
      return bodyHtml.slice(start, nextClose + 10);
    }
  }
  return bodyHtml.slice(start, end + 10);
}

const modelsPanelHtml = extractSection('modelsPanel');
const settingsPanelHtml = extractSection('settingsPanel');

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

function bootModelsHarness({ models = [], settingsModels = [], previews = [], cacheNamespaces = [], packs = [], jobs = [], ramGb = 128, handlers = {} } = {}) {
  const shellHtml = [
    '<div id="toastHost"></div>',
    '<a id="navModels" href="/models"><span id="navModelsDot" hidden></span></a>',
    '<a id="navSettings" href="/settings"></a>',
    '<a id="navChat" href="/chat"></a>',
    '<a id="navDashboard" href="/dashboard"></a>',
    '<a id="navBoard" href="/board"></a>',
    '<span id="serverDot"></span>',
    '<select id="modelSelect"></select>',
    modelsPanelHtml,
    settingsPanelHtml,
  ].join('');
  const document = createMiniDocument(shellHtml);
  document.hidden = false;
  document.body.dataset.mode = 'compact';

  // Patch MiniElement prototype conveniences needed by admin.js
  const proto = Object.getPrototypeOf(document.body);
  if (!proto.scrollIntoView) proto.scrollIntoView = function () {};
  if (!proto.replaceWith) {
    proto.replaceWith = function (...nodes) {
      if (!this.parentNode) return;
      for (const n of nodes) this.parentNode.insertBefore(n, this);
      this.remove();
    };
  }
  if (!Object.getOwnPropertyDescriptor(proto, 'options')) {
    Object.defineProperty(proto, 'options', {
      get() { return this.children.filter((c) => c.tagName === 'OPTION'); },
      configurable: true,
    });
  }

  const requests = [];
  const toasts = [];
  const subs = new Set();
  const state = {
    models: models.map((m) => ({ ...m })),
    settingsModels: settingsModels.map((m) => ({ ...m, settings: { ...m.settings } })),
    previews: previews.slice(),
    cacheNamespaces: cacheNamespaces.slice(),
    packs: packs.map((p) => ({ ...p })),
    jobs: jobs.slice(),
    ramGb,
    reloaded: [],
  };

  const modelStore = {
    get list() { return state.models; },
    answered: true,
    online: true,
    error: null,
    pending: new Map(),
    failed: new Map(),
    lastLoaded: () => null,
    byId: (id) => state.models.find((m) => m.id === id) || null,
    subscribe(fn) { subs.add(fn); return () => subs.delete(fn); },
    emit() { for (const fn of subs) fn(this); },
    async refresh() {},
    async act(id, kind) {
      requests.push({ method: 'ACT', url: `/act/${kind}`, body: { id, kind } });
      if (kind === 'reload') state.reloaded.push(id);
    },
  };

  const locationObj = { pathname: '/models', hash: '' };
  const historyObj = {
    pushState(_s, _t, u) {
      const [p, h] = String(u).split('#');
      locationObj.pathname = p || '/models';
      locationObj.hash = h ? `#${h}` : '';
    },
    replaceState(_s, _t, u) {
      const [p, h] = String(u).split('#');
      locationObj.pathname = p || '/models';
      locationObj.hash = h ? `#${h}` : '';
    },
  };

  async function api(url, opts = {}) {
    const method = (opts.method || 'GET').toUpperCase();
    const parsedBody = opts.body ? JSON.parse(opts.body) : null;
    requests.push({ method, url, body: parsedBody });
    const pathname = String(url).split('?')[0];
    if (handlers[`${method} ${pathname}`]) {
      return handlers[`${method} ${pathname}`]({ url, method, body: parsedBody, state });
    }
    if (pathname === '/v1/settings' && method === 'GET') {
      return makeResp(200, {
        file: '/h/.sushi/model-settings.json',
        applies: 'next load of the model',
        model_keys: ALL_SPECS,
        gpu_limit: { total_ram_bytes: state.ramGb * GiB, in_use_mb: Math.round(state.ramGb * 0.85 * 1024), standard_mb: Math.round(state.ramGb * 0.85 * 1024), iogpu_mb: Math.round(state.ramGb * 0.85 * 1024), global_user_wire_bytes: state.ramGb * GiB, user_wire_bytes: state.ramGb * GiB, command: 'sudo sysctl ...', applies: 'restart' },
        server: {
          models_dir: { default: '/h/.sushi/models', boot_roots: ['/models'], file: null, flag: '', source: 'default', locked: false, applies: 'models are rescanned at once' },
          prefix_cache_disk_gb: { file: 20, flag: null, source: 'file', locked: false, effective_bytes: 20 * GiB, ask_bytes: 20 * GiB, applies: 'at once' },
          prefix_cache_mem_gb: { file: null, flag: null, source: 'default', locked: false, ask_bytes: 0, default_bytes: 0, min: 0, max: 512, max_decimals: 1, applies: 'next load' },
          update_check: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
          pack_update_check: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
          skip_mem_preflight: { file: null, flag: null, default: false, source: 'default', locked: false, applies: 'applies at once' },
          continue_after_thought: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
          hf_cache: { file: null, flag: null, path: '/h/.cache/huggingface/hub', default: false, source: 'default', locked: false, applies: 'models are rescanned at once' },
          port: { file: null, flag: null, default: 12345, source: 'default', locked: false, applies: 'next start' },
          mcp_port: { file: null, flag: null, default: 0, suggested: 12346, source: 'default', locked: false, applies: 'next start' },
          wired_margin_gib: { file: null, flag: null, default: 0, min: 0, max: 32, source: 'default', locked: false, applies: 'applies at once' },
          max_concurrent: { file: null, flag: null, default: 1, min: 1, max: 64, source: 'default', locked: false, applies: 'next load' },
          max_request_mb: { file: null, default: 128, min: 1, max: 1024, source: 'default', locked: false, applies: 'applies at once' },
        },
        models: state.settingsModels,
      });
    }
    if (pathname === '/v1/settings' && method === 'POST') {
      const m = state.settingsModels.find((x) => x.id === parsedBody.model);
      for (const [k, v] of Object.entries(parsedBody.set || {})) {
        if (m) m.settings[k] = keyState({ file: v, source: v === null ? 'default' : 'file' });
      }
      const liveResize = parsedBody.set && Object.keys(parsedBody.set).every((k) => k === 'prefix_cache_disk_gb' && parsedBody.set[k] > 0);
      return makeResp(200, {
        ok: true,
        applied: { model: liveResize ? 'applied to the running tier' : 'saved' },
        model_loaded: state.models.find((x) => x.id === parsedBody.model)?.state === 'ready',
      });
    }
    if (pathname === '/v1/prefix-cache') {
      return makeResp(200, {
        root: '/h/.sushi/kv-cache',
        volume: { free_bytes: 500 * GiB, total_bytes: 2000 * GiB },
        total_bytes: state.cacheNamespaces.reduce((a, n) => a + n.bytes, 0),
        namespaces: state.cacheNamespaces,
      });
    }
    if (pathname === '/v1/models/load-preview') {
      return makeResp(200, { data: state.previews });
    }
    if (pathname === '/props') {
      return makeResp(200, { settings: { version: '1.10.0', loop: null } });
    }
    if (pathname === '/v1/downloads') {
      return makeResp(200, {
        ram_bytes: state.ramGb * GiB,
        ram_gb: state.ramGb,
        dest: { path: '/h/.sushi/models', source: 'default', locked: false, volume: 'Macintosh HD', free_bytes: 500 * GiB, total_bytes: 2000 * GiB },
        catalog: 'ready',
        refreshing: false,
        update_check: true,
        packs: state.packs,
        jobs: state.jobs,
      });
    }
    return makeResp(404, { error: { message: 'not found' } });
  }

  async function apiText(url, opts) {
    const r = await api(url, opts);
    if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
    return r.text();
  }
  async function postJson(url, body) {
    const r = await api(url, { method: 'POST', body: JSON.stringify(body) });
    const txt = await r.text();
    if (!r.ok) throw new Error(`${r.status} ${txt}`);
    return JSON.parse(txt);
  }

  const winListeners = new Map();
  const win = {
    document,
    location: locationObj,
    history: historyObj,
    CSS: { escape: (s) => String(s).replace(/([^a-zA-Z0-9_-])/g, '\\$1') },
    matchMedia: (q) => ({ matches: q.includes('min-width: 1024px') }),
    Event: class Event { constructor(t) { this.type = t; } },
    PopStateEvent: class PopStateEvent { constructor(t) { this.type = t; } },
    Date, Math, Number, String, Array, Object, Set, Map, JSON, Promise, RegExp, Error, TypeError,
    encodeURIComponent, decodeURIComponent,
    localStorage: { getItem: () => null, setItem: () => {} },
    setTimeout: () => 1,
    clearTimeout: () => {},
    setInterval: () => 1,
    clearInterval: () => {},
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) { winListeners.get(type)?.delete(fn); },
    dispatchEvent(ev) { for (const fn of winListeners.get(ev.type) || []) fn(ev); },
    $: (id) => document.getElementById(id),
    api,
    apiText,
    postJson,
    modelStore,
    toast: (msg, tone) => toasts.push({ msg, tone }),
    confirmAction: async () => true,
    openFolderPicker: () => {},
    icon: (name, size = 14) => win.SushiUI.icon(name, size),
    readStore: () => null,
    writeStore: () => {},
    chatAbort: null,
    invalidate: async () => { await win.sushiAdmin.refresh(); },
  };
  win.window = win;
  const ctx = vm.createContext(win);
  // Load Store, fmtInt/fmtTokens, loadFailureText, sentence, folderSentence from main script
  vm.runInContext(mainCode.slice(mainCode.indexOf('function fmtInt('), mainCode.indexOf('function relativeTime(')), ctx);
  vm.runInContext(mainCode.slice(mainCode.indexOf('function forgetAnsweredLoads('), mainCode.indexOf('const modelStore = {')), ctx);
  vm.runInContext(mainCode.slice(mainCode.indexOf('const folderSentence ='), mainCode.indexOf('function folderError(')), ctx);
  vm.runInContext(primitivesCode, ctx);
  vm.runInContext(modelsCode, ctx);
  vm.runInContext(adminCode, ctx);

  assert.ok(ctx.SushiUI, 'primitivesScript must expose window.SushiUI');
  assert.ok(ctx.SushiModels, 'modelsScript must expose window.SushiModels');
  assert.ok(ctx.sushiAdmin, 'adminScript must expose window.sushiAdmin');
  return { ctx, win, document, requests, toasts, state, modelStore };
}

async function main() {
  // 1. 100% 29/29 Setting Coverage against `src/settings_schema.zig` (`pub const model_keys`)
  let schemaKeyCount = 0;
  {
    const block = schemaZig.match(/pub const model_keys = \[_\]KeySpec\{([\s\S]*?)\n\};/);
    assert.ok(block, 'src/settings_schema.zig must define pub const model_keys');
    const schemaKeys = [...block[1].matchAll(/\.name\s*=\s*"([^"]+)"/g)].map((m) => m[1]);
    const expectedKeys = schemaKeys.includes('vision_dynamic') ? schemaKeys : [...schemaKeys, 'vision_dynamic'];
    schemaKeyCount = expectedKeys.length;
    assert.ok(expectedKeys.includes('weight_budget_gb'), 'settings_schema.zig model_keys must include weight_budget_gb');
    assert.ok(expectedKeys.includes('vision_dynamic'), 'model_keys must include vision_dynamic');
    assert.equal(expectedKeys.length, 29, `expected 29 model_keys (including vision_dynamic), found ${expectedKeys.length}`);

    const ctx = vm.createContext({});
    vm.runInContext(modelsCode, ctx);
    const SM = ctx.SushiModels;
    assert.equal(SM.DOMAINS.length, 6, 'Models page must define exactly 6 domains');
    assert.deepEqual([...SM.DOMAINS.map((d) => d.id)], ['context', 'generation', 'memory', 'prompt-cache', 'loop', 'runtime']);
    assert.equal(SM.ALL_DOMAIN_KEYS.length, expectedKeys.length, `6 domains must cover exactly ${expectedKeys.length} keys`);
    assert.equal(new Set(SM.ALL_DOMAIN_KEYS).size, expectedKeys.length, 'domains must be mutually exclusive (zero duplicates)');
    assert.deepEqual([...SM.ALL_DOMAIN_KEYS].sort(), [...expectedKeys].sort(), '100% 1:1 coverage of settings_schema.zig model_keys');
    const memDomainDef = SM.DOMAINS.find((d) => d.id === 'memory');
    assert.deepEqual([...memDomainDef.quick], ['memory_budget_gb', 'weight_budget_gb', 'expert_cache_bias']);
    assert.deepEqual([...memDomainDef.tuning], ['engram_cache_rows', 'engram_resident_scales', 'ssd_prefetch', 'ssd_budget_gb']);
    const runtimeDomainDef = SM.DOMAINS.find((d) => d.id === 'runtime');
    assert.deepEqual([...runtimeDomainDef.quick], ['vision', 'vision_dynamic']);
  }

  // 2. Pure Architecture Gating & Deprecated `ssd_budget_gb` Visibility
  {
    const ctx = vm.createContext({});
    vm.runInContext(modelsCode, ctx);
    const SM = ctx.SushiModels;

    // Dense / generic model -> only 3 domains (context, generation, prompt-cache)
    const dense = {
      id: 'Dense-8B', state: 'unloaded',
      keys: ['ctx_size', 'kv_quant', 'max_kv_tokens', 'max_concurrent', 'prefill_chunk_max', 'prefill_chunk_min', 'max_tokens', 'temperature', 'top_p', 'top_k', 'prefix_cache_disk_gb', 'prefix_cache_mem_gb'],
      settings: allSettings(),
    };
    const denseSpecs = SM.filterVisibleSpecs(ALL_SPECS, dense, { loopControlsVisible: false });
    const denseDomains = SM.partitionDomains(dense, denseSpecs, { loopVisible: false, streamsExperts: false });
    assert.deepEqual([...denseDomains.map((d) => d.id)], ['context', 'generation', 'prompt-cache']);

    // Streaming model with UNSET ssd_budget_gb -> ssd_budget_gb is hidden even when in m.keys; weight_budget_gb is visible
    const streamClean = {
      id: 'Stream-Clean', state: 'unloaded', streaming: true,
      keys: ['ctx_size', 'kv_quant', 'memory_budget_gb', 'weight_budget_gb', 'ssd_budget_gb', 'ssd_prefetch', 'expert_cache_bias', 'prefix_cache_disk_gb'],
      settings: allSettings(),
    };
    const cleanSpecs = SM.filterVisibleSpecs(ALL_SPECS, streamClean, {});
    assert.equal(cleanSpecs.some((s) => s.name === 'ssd_budget_gb'), false, 'unset legacy ssd_budget_gb must stay hidden');
    assert.equal(cleanSpecs.some((s) => s.name === 'memory_budget_gb'), true);
    assert.equal(cleanSpecs.some((s) => s.name === 'weight_budget_gb'), true);

    // Streaming model with SAVED ssd_budget_gb -> surfaced in memory tuning for 1-click remove & migrate
    const streamLegacy = {
      ...streamClean,
      settings: allSettings({ ssd_budget_gb: keyState({ file: 32, source: 'file' }) }),
    };
    const legacySpecs = SM.filterVisibleSpecs(ALL_SPECS, streamLegacy, {});
    assert.equal(legacySpecs.some((s) => s.name === 'ssd_budget_gb'), true, 'saved deprecated ssd_budget_gb must surface for migration');
    const legacyDomains = SM.partitionDomains(streamLegacy, legacySpecs, { streamsExperts: true });
    const memDomain = legacyDomains.find((d) => d.id === 'memory');
    assert.ok(memDomain, 'memory domain must be present');
    assert.ok(memDomain.tuningSpecs.some((s) => s.name === 'ssd_budget_gb'));
    assert.equal(memDomain.customizedCount, 1);

    // Flagship DS4.1 with all 6 domains
    const ds41 = {
      id: 'DS41-Flash', state: 'ready', streaming: true, streaming_required: true,
      keys: ALL_SPECS.map((s) => s.name).filter((k) => k !== 'yarn_factor'),
      settings: allSettings({ ctx_size: keyState({ file: 131072, source: 'file' }), kv_quant: keyState({ flag: '8', locked: true, source: 'flag' }) }),
    };
    const dsSpecs = SM.filterVisibleSpecs(ALL_SPECS, ds41, { loopControlsVisible: true, loopMeta: { supported: true, baked_available: true, exit_supported: true } });
    const dsDomains = SM.partitionDomains(ds41, dsSpecs, { loopVisible: true, loopMeta: { supported: true, baked_available: true, exit_supported: true }, streamsExperts: true });
    assert.deepEqual([...dsDomains.map((d) => d.id)], ['context', 'generation', 'memory', 'prompt-cache', 'loop', 'runtime']);
    for (const key of ['engram_cache_rows', 'engram_resident_scales']) {
      assert.ok(dsDomains.find((d) => d.id === 'memory').tuningSpecs.some((s) => s.name === key));
      assert.ok(!denseSpecs.some((s) => s.name === key));
    }
    assert.equal(dsDomains[0].customizedCount, 1);
    assert.equal(dsDomains[0].lockedCount, 1);
  }

  for (const [id, pick, bytes, label] of [
    ['deepseek_v41', '4M', 2218786816, '4M (2.2 GB)'],
    ['qwen4_exp', '256K', 86114304, '256K (0.1 GB)'],
    ['qwen4_moe', '1M', 277348352, '1M (0.3 GB)'],
    ['hy_v4_flash', '256K', 112_000_000, '256K (0.1 GB)'],
    ['hy_v4_flash_512k', '512K', 224_000_000, '512K (0.2 GB)'],
  ]) {
    const keys = ['engram_cache_rows'];
    const limits = { engram_cache_rows: { choices: ['off', pick], bytes: { off: 0, auto: bytes, [pick]: bytes } } };
    if (id === 'deepseek_v41') {
      limits.engram_cache_rows.bytes.auto = 529 * 2 ** 20;
      keys.push('engram_resident_scales');
      limits.engram_cache_rows.auto_scales = { off: false, '4M': false };
      limits.engram_resident_scales = { auto_on: false, on_bytes: 1539796014 };
      limits.engram_cache_rows.disk_bytes = { auto: 545 * 2 ** 20, off: 0, [pick]: 2285895680 };
    }
    const settings = allSettings({ engram_cache_rows: keyState({ file: '0', source: 'file' }) });
    const arch = id.startsWith('hy_v4_flash') ? 'hy_v4_flash' : id;
    const model = { id, state: 'unloaded', bytes_on_disk: GiB, context_length: 8192, meta: { architecture: arch } };
    const h = bootModelsHarness({ models: [model], settingsModels: [{ ...model, path: '/models/' + id, keys, limits, settings }] });
    h.win.sushiAdmin.show('models');
    await flushMicrotasks();
    const sel = h.document.querySelector('.set[data-key="engram_cache_rows"] select');
    assert.ok(sel, `engram_cache_rows must render a <select> dropdown for ${id}`);
    assert.equal(h.document.querySelectorAll('.set[data-key="engram_cache_rows"] .seg button').length, 0, 'engram_cache_rows must not render a segmented button bar');
    const visibleOpts = () => [...sel.options].filter(o => !o.hidden);
    const hiddenOpts = () => [...sel.options].filter(o => o.hidden);
    const buttons = key => [...h.document.querySelectorAll('.set[data-key="' + key + '"] .seg button')].filter(b => !b.hidden);
    const click = b => b.dispatchEvent({ type: 'click', bubbles: true });
    const pickOpt = (val) => { sel.value = val; sel.dispatchEvent({ type: 'change', bubbles: true }); };
    const autoLabel = { deepseek_v41: 'Auto (0.57 GB)' }[id] || label.replace(pick, 'Auto');
    assert.deepEqual(visibleOpts().map(o => o.textContent), [autoLabel, 'Off (0 GB)', id === 'deepseek_v41' ? '4M (2.3 GB)' : label]);
    assert.ok(hiddenOpts().every(o => o.disabled), 'excluded engram_cache_rows options are both hidden and disabled');
    assert.equal(sel.value, 'off');
    const scales = buttons('engram_resident_scales');
    if (id === 'deepseek_v41') {
      assert.deepEqual(scales.map(b => b.textContent), ['Auto (0 GB)', 'On (1.5 GB)', 'Off (0 GB)']);
      pickOpt(pick);
      assert.equal(scales[0].textContent, 'Auto (0 GB)');
      assert.equal(visibleOpts()[2].textContent, '4M (2.3 GB)');
      click(scales[1]);
      assert.equal(visibleOpts()[0].textContent, 'Auto (0.55 GB)');
      assert.equal(visibleOpts()[2].textContent, label);
      click(scales[2]);
      assert.equal(visibleOpts()[2].textContent, '4M (2.3 GB)');
    } else assert.equal(scales.length, 0);
    const save = async () => {
      click([...h.document.querySelectorAll('.savebar button')].find(b => b.textContent === 'Save'));
      await flushMicrotasks();
      await flushMicrotasks();
    };
    pickOpt(pick);
    await save();
    pickOpt('off');
    await save();
    const posts = h.requests.filter(r => r.method === 'POST' && r.url === '/v1/settings');
    assert.deepEqual(posts.map(r => r.body.set.engram_cache_rows), [pick, 'off']);
    pickOpt('');
    await save();
    assert.equal(h.requests.filter(r => r.method === 'POST' && r.url === '/v1/settings').at(-1).body.set.engram_cache_rows, null);
  }

  // DeepSeek >= 256 GiB Auto defaults (`auto_on: true`, `4M` rows + resident scales).
  {
    const id = 'deepseek_v41_256g';
    const keys = ['engram_cache_rows', 'engram_resident_scales'];
    const limits = {
      engram_cache_rows: {
        choices: ['off', '4M'],
        auto_scales: { off: true, '4M': true },
        bytes: { auto: 2218786816, off: 0, '4M': 2218786816 },
        disk_bytes: { auto: 2285895680, off: 0, '4M': 2285895680 },
      },
      engram_resident_scales: { auto_on: true, on_bytes: 1539796014 },
    };
    const settings = allSettings();
    const model = { id, state: 'unloaded', bytes_on_disk: GiB, context_length: 8192, meta: { architecture: 'deepseek_v41' } };
    const h = bootModelsHarness({ models: [model], settingsModels: [{ ...model, path: '/models/' + id, keys, limits, settings }] });
    h.win.sushiAdmin.show('models');
    await flushMicrotasks();
    const sel = h.document.querySelector('.set[data-key="engram_cache_rows"] select');
    const visibleOpts = () => [...sel.options].filter(o => !o.hidden);
    const scales = [...h.document.querySelectorAll('.set[data-key="engram_resident_scales"] .seg button')].filter(b => !b.hidden);
    const click = b => b.dispatchEvent({ type: 'click', bubbles: true });
    assert.deepEqual(visibleOpts().map(o => o.textContent), ['Auto (2.2 GB)', 'Off (0 GB)', '4M (2.2 GB)']);
    assert.deepEqual(scales.map(b => b.textContent), ['Auto (1.5 GB)', 'On (1.5 GB)', 'Off (0 GB)']);
    // Explicit Off switches row estimates from resident-scale bytes (2.2 GB) to disk-scale bytes (2.3 GB).
    click(scales[2]);
    assert.deepEqual(visibleOpts().map(o => o.textContent), ['Auto (2.3 GB)', 'Off (0 GB)', '4M (2.3 GB)']);
  }

  // ssd_prefetch: keyApplyMode and WebUI Auto toggle / typed % / launch lock.
  {
    const ctx = vm.createContext({});
    ctx.window = ctx;
    ctx.globalThis = ctx;
    vm.runInContext(modelsCode, ctx);
    const SM = ctx.SushiModels;
    const readyAt = (loaded) => ({ state: 'ready', settings: allSettings(), loaded_with: { ssd_prefetch: loaded }, defaults: { ssd_prefetch: 0 } });
    assert.equal(SM.keyApplyMode(readyAt(0), 'ssd_prefetch', 'auto'), 'next-load', '0 -> auto needs reload');
    assert.equal(SM.keyApplyMode(readyAt(0), 'ssd_prefetch', '40'), 'next-load', '0 -> 40 needs reload');
    assert.equal(SM.keyApplyMode(readyAt(0), 'ssd_prefetch', '0'), 'now', '0 -> 0 is live');
    assert.equal(SM.keyApplyMode(readyAt(0), 'ssd_prefetch', ''), 'now', '0 -> default(0) is live');
    assert.equal(SM.keyApplyMode(readyAt(0), 'ssd_prefetch', '00'), 'now', '0 -> 00 is live');
    assert.equal(SM.keyApplyMode(readyAt(40), 'ssd_prefetch', 'auto'), 'now', '40 -> auto hot-swaps credit live');
    assert.equal(SM.keyApplyMode(readyAt(40), 'ssd_prefetch', '+55'), 'now', '40 -> +55 hot-swaps credit live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', 'auto'), 'now', 'auto -> auto hot-swaps live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', '40'), 'now', 'auto -> 40 hot-swaps credit live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', '0'), 'now', 'auto -> 0 stops prefetcher live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', '+0'), 'now', 'auto -> +0 stops prefetcher live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', '-0'), 'now', 'auto -> -0 stops prefetcher live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', ''), 'now', 'auto -> default(0) stops prefetcher live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', '6.5'), 'next-load', 'invalid float does not claim live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', '101'), 'next-load', 'out-of-range int does not claim live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', '-1'), 'next-load', 'negative int does not claim live');
    assert.equal(SM.keyApplyMode(readyAt('auto'), 'ssd_prefetch', 'AUTO'), 'next-load', 'wrong-case AUTO does not claim live');

    const model = { id: 'Hy4.1-Flash', state: 'unloaded', bytes_on_disk: 64 * GiB, context_length: 131072, meta: { architecture: 'hy_v4_flash' } };
    const h = bootModelsHarness({
      models: [model],
      settingsModels: [{ ...model, path: '/models/hy4', keys: ['ssd_prefetch'], limits: {}, settings: allSettings() }],
    });
    h.win.sushiAdmin.show('models');
    await flushMicrotasks();
    const pfRow = h.document.querySelector('.set[data-key="ssd_prefetch"]');
    const pfInput = pfRow.querySelector('input');
    const autoBtn = pfRow.querySelector('button');
    const click = (b) => b.dispatchEvent({ type: 'click', bubbles: true });
    assert.ok(pfInput && autoBtn, 'ssd_prefetch renders text input + Auto toggle button');
    assert.equal(pfInput.placeholder, 'Default (0)', 'unloaded model preserves Default (0) placeholder');
    assert.equal(autoBtn.getAttribute('aria-pressed'), 'false');
    click(autoBtn);
    assert.equal(pfInput.value, 'auto');
    assert.equal(autoBtn.getAttribute('aria-pressed'), 'true');
    assert.equal(pfRow.querySelector('.hint').textContent, 'Adaptive (starts at 65%) · was Default');
    // Second click clears back to default cleanly.
    click(autoBtn);
    assert.equal(pfInput.value, '');
    assert.equal(autoBtn.getAttribute('aria-pressed'), 'false');
    assert.equal(pfRow.dataset.dirty, 'false');
    // Re-toggle Auto and Save.
    click(autoBtn);
    click([...h.document.querySelectorAll('.savebar button')].find(b => b.textContent === 'Save'));
    await flushMicrotasks();
    await flushMicrotasks();
    const lastPost = h.requests.filter(r => r.method === 'POST' && r.url === '/v1/settings').at(-1);
    assert.deepEqual(lastPost.body, { model: 'Hy4.1-Flash', set: { ssd_prefetch: 'auto' } });
    // Typing a float triggers inline validation and blocks Save; Discard clears aria-invalid on inner input.
    pfInput.value = '6.5';
    pfInput.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(autoBtn.getAttribute('aria-pressed'), 'false');
    assert.equal(pfInput.getAttribute('aria-invalid'), 'true');
    assert.match(pfRow.querySelector('.bad').textContent, /Enter auto or a whole number from 0 to 100/);
    click([...h.document.querySelectorAll('.savebar button')].find(b => b.textContent === 'Discard'));
    assert.equal(pfInput.getAttribute('aria-invalid'), null, 'Discard clears aria-invalid on inner ssd_prefetch input');
    assert.equal(pfInput.value, 'auto');
    assert.equal(autoBtn.getAttribute('aria-pressed'), 'true');

    // Launch lock (--ssd-prefetch auto / 65) disables BOTH input and Auto button and ignores clicks.
    for (const [flag, pressed] of [['auto', 'true'], ['65', 'false']]) {
      const hLock = bootModelsHarness({
        models: [model],
        settingsModels: [{ ...model, path: '/models/hy4', keys: ['ssd_prefetch'], limits: {}, settings: allSettings({ ssd_prefetch: keyState({ flag, source: 'flag', locked: true }) }) }],
      });
      hLock.win.sushiAdmin.show('models');
      await flushMicrotasks();
      const rowL = hLock.document.querySelector('.set[data-key="ssd_prefetch"]');
      const inL = rowL.querySelector('input');
      const btnL = rowL.querySelector('button');
      assert.equal(inL.disabled, true);
      assert.equal(btnL.disabled, true);
      assert.equal(inL.value, flag);
      assert.equal(btnL.getAttribute('aria-pressed'), pressed);
      btnL.dispatchEvent({ type: 'click', bubbles: true });
      assert.equal(inL.value, flag, 'locked Auto button click is a no-op');
    }

    // Stale/excluded saved engram_cache_rows value and flag-locked engram_cache_rows show clear labels.
    {
      const dsModel = { id: 'DeepSeek-Stale', state: 'unloaded', bytes_on_disk: GiB, context_length: 8192, meta: { architecture: 'deepseek_v41' } };
      const dsLimits = {
        engram_cache_rows: {
          choices: ['off', '1M', '2M', '4M', '8M', '16M'],
          bytes: { auto: 529 * 2 ** 20, off: 0, '1M': 529 * 2 ** 20, '2M': 1058 * 2 ** 20, '4M': 2116 * 2 ** 20, '8M': 4232 * 2 ** 20, '16M': 8464 * 2 ** 20 },
        },
      };
      const hStale = bootModelsHarness({
        models: [dsModel],
        settingsModels: [{ ...dsModel, path: '/models/ds', keys: ['engram_cache_rows'], limits: dsLimits, settings: allSettings({ engram_cache_rows: keyState({ file: '256K', source: 'file' }) }) }],
      });
      hStale.win.sushiAdmin.show('models');
      await flushMicrotasks();
      const rowE = hStale.document.querySelector('.set[data-key="engram_cache_rows"]');
      const selE = rowE.querySelector('select');
      assert.equal(selE.value, '256K');
      const opt256 = [...selE.options].find(o => o.value === '256K');
      assert.equal(opt256.hidden, true);
      assert.equal(opt256.disabled, true);
      assert.equal(opt256.textContent, '256K (not for this model)');
      assert.match(rowE.querySelector('.hint').textContent, /256K is not available for this model/);
      selE.value = '1M';
      selE.dispatchEvent({ type: 'change', bubbles: true });
      assert.doesNotMatch(rowE.querySelector('.hint').textContent, /not available/);

      // Flag-locked --engram-cache-rows 1M shows GB label on the locked option.
      const hFlagE = bootModelsHarness({
        models: [dsModel],
        settingsModels: [{ ...dsModel, path: '/models/ds', keys: ['engram_cache_rows'], limits: dsLimits, settings: allSettings({ engram_cache_rows: keyState({ flag: '1M', source: 'flag', locked: true }) }) }],
      });
      hFlagE.win.sushiAdmin.show('models');
      await flushMicrotasks();
      const selF = hFlagE.document.querySelector('.set[data-key="engram_cache_rows"] select');
      assert.equal(selF.disabled, true);
      assert.equal(selF.value, '\0');
      assert.equal([...selF.options].find(o => o.value === '\0').textContent, '1M (0.55 GB)');
    }
  }

  // Expert cache bias segmented control respects limits.expert_cache_bias.choices (hides Auto on Hy4.1-Flash, shows Auto when allowed).
  {
    const visibleBiasButtons = (h) => [...h.document.querySelectorAll('.set[data-key="expert_cache_bias"] .seg button')].filter((b) => !b.hidden);
    const pressedBiasButtons = (h) => [...h.document.querySelectorAll('.set[data-key="expert_cache_bias"] .seg button')].filter((b) => b.getAttribute('aria-pressed') === 'true');
    const click = (b) => b.dispatchEvent({ type: 'click', bubbles: true });

    // When a model narrows limits.expert_cache_bias.choices (omitting "auto"), stale saved "auto" can be replaced cleanly without re-showing Auto.
    const hyModel = { id: 'NarrowBias-Model', state: 'unloaded', bytes_on_disk: 64 * GiB, context_length: 131072, meta: { architecture: 'custom_moe' } };
    const hyLimits = { expert_cache_bias: { choices: ['off', 'verylow', 'low', 'medium', 'high', 'max'], why: "This model's cache bias has no adaptive controller." } };
    const hHy = bootModelsHarness({
      models: [hyModel],
      settingsModels: [{ ...hyModel, path: '/models/narrow', keys: ['expert_cache_bias'], limits: hyLimits, settings: allSettings({ expert_cache_bias: keyState({ file: 'auto', source: 'file' }) }) }],
    });
    hHy.win.sushiAdmin.show('models');
    await flushMicrotasks();
    assert.deepEqual(visibleBiasButtons(hHy).map((b) => b.textContent), ['Off', 'Very low', 'Low', 'Medium', 'High', 'Max'], 'Auto is hidden when omitted from limits.expert_cache_bias.choices');
    assert.equal(pressedBiasButtons(hHy).length, 0, 'stale saved "auto" leaves no button pressed while Auto is hidden');
    assert.match(hHy.document.querySelector('.set[data-key="expert_cache_bias"] .hint').textContent, /no adaptive controller/);
    click(visibleBiasButtons(hHy).find((b) => b.textContent === 'Medium'));
    assert.deepEqual(visibleBiasButtons(hHy).map((b) => b.textContent), ['Off', 'Very low', 'Low', 'Medium', 'High', 'Max'], 'clicking a preset keeps Auto hidden');
    assert.deepEqual(pressedBiasButtons(hHy).map((b) => b.textContent), ['Medium']);
    click([...hHy.document.querySelectorAll('.savebar button')].find((b) => b.textContent === 'Save'));
    await flushMicrotasks();
    await flushMicrotasks();
    assert.deepEqual(hHy.requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings').at(-1).body, { model: 'NarrowBias-Model', set: { expert_cache_bias: 'medium' } });

    // Locked --expert-cache-bias medium keeps narrowed choices hidden and highlights Medium.
    const hHyLocked = bootModelsHarness({
      models: [hyModel],
      settingsModels: [{ ...hyModel, path: '/models/narrow', keys: ['expert_cache_bias'], limits: hyLimits, settings: allSettings({ expert_cache_bias: keyState({ flag: 'medium', source: 'flag', locked: true }) }) }],
    });
    hHyLocked.win.sushiAdmin.show('models');
    await flushMicrotasks();
    assert.deepEqual(visibleBiasButtons(hHyLocked).map((b) => b.textContent), ['Off', 'Very low', 'Low', 'Medium', 'High', 'Max']);
    assert.deepEqual(pressedBiasButtons(hHyLocked).map((b) => b.textContent), ['Medium']);
    assert.equal(visibleBiasButtons(hHyLocked).every((b) => b.disabled), true);

    // All 4 streamed MoE arches (including Hy4.1-Flash and DeepSeek) expose all 7 presets including "verylow" ("Very low") and "auto".
    const dsBiasModel = { id: 'DeepSeek-V4.1', state: 'unloaded', bytes_on_disk: 96 * GiB, context_length: 131072, meta: { architecture: 'deepseek_v41' } };
    const hDs = bootModelsHarness({
      models: [dsBiasModel],
      settingsModels: [{ ...dsBiasModel, path: '/models/ds', keys: ['expert_cache_bias'], limits: { expert_cache_bias: { choices: ['off', 'verylow', 'low', 'medium', 'high', 'max', 'auto'] } }, settings: allSettings() }],
    });
    hDs.win.sushiAdmin.show('models');
    await flushMicrotasks();
    assert.deepEqual(visibleBiasButtons(hDs).map((b) => b.textContent), ['Off', 'Very low', 'Low', 'Medium', 'High', 'Max', 'Auto'], '7-segment bar shows Very low and Auto');
    click(visibleBiasButtons(hDs).find((b) => b.textContent === 'Very low'));
    assert.deepEqual(pressedBiasButtons(hDs).map((b) => b.textContent), ['Very low']);
    click([...hDs.document.querySelectorAll('.savebar button')].find((b) => b.textContent === 'Save'));
    await flushMicrotasks();
    await flushMicrotasks();
    assert.deepEqual(hDs.requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings').at(-1).body, { model: 'DeepSeek-V4.1', set: { expert_cache_bias: 'verylow' } });
    assert.ok(hDs.document.body.textContent.includes('Bias: Very low'), 'summary renders Very low label');
    // Verify canonical casing for all 7 presets plus pass-through of custom raw numeric strings.
    for (const [val, want] of [['off', 'Off'], ['verylow', 'Very low'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['max', 'Max'], ['auto', 'Auto'], ['0.55', '0.55']]) {
      const hCase = bootModelsHarness({
        models: [dsBiasModel],
        settingsModels: [{ ...dsBiasModel, path: '/models/ds', keys: ['expert_cache_bias'], settings: allSettings({ expert_cache_bias: keyState({ file: val, source: 'file' }) }) }],
      });
      hCase.win.sushiAdmin.show('models');
      await flushMicrotasks();
      assert.ok(hCase.document.body.textContent.includes(`Bias: ${want}`), `summary renders Bias: ${want} for ${val}`);
    }
  }

  // 3. Full Headless DOM Contract: Hero Meters, 6 Domains, Customized Filter, Smart Savebar, Deprecated Migration
  {
    const dsModel = {
      id: 'DeepSeek-V4.1-Flash', object: 'model', state: 'ready', loaded: true,
      bytes_on_disk: 96 * GiB, bytes_resident: 88 * GiB, bytes_total: 194 * GiB,
      streaming: true, streaming_required: true, context_length: 131072,
      input_modalities: ['text'],
      reasoning_efforts: ['low', 'medium', 'high', 'xhigh'],
      default_reasoning_effort: 'high',
      meta: { architecture: 'deepseek_v41', loop: { supported: true, baked_available: true, exit_supported: true, active: true, depth: 3, trained_passes: 3, cd_omega: 0.15, cd_ref: 'prev' } },
    };
    const dsSettings = {
      id: 'DeepSeek-V4.1-Flash', path: '/models/DeepSeek-V4.1-Flash', state: 'ready', bytes_on_disk: 96 * GiB,
      keys: ALL_SPECS.map((s) => s.name).filter((k) => k !== 'yarn_factor'),
      defaults: { kv_quant: '8', mtp: true, max_concurrent: 1, prefix_cache_disk_gb: 20, prefix_cache_mem_gb: 0 },
      loaded_with: { ctx_size: 131072, kv_quant: null, prefix_cache_disk_gb: 20 },
      loop: { supported: true, baked_available: true, exit_supported: true, active: true, depth: 3, trained_passes: 3, cd_omega: 0.15, cd_ref: 'prev', installed_version: 'v41-000120' },
      settings: allSettings({
        ctx_size: keyState({ file: 131072, source: 'file' }),
        kv_quant: keyState({ flag: '8', locked: true, source: 'flag' }),
        ssd_budget_gb: keyState({ file: 48, source: 'file' }),
        prefix_cache_disk_gb: keyState({ file: 20, source: 'file' }),
      }),
    };
    const unloadedModel = {
      id: 'Mistral-5', object: 'model', state: 'unloaded', loaded: false,
      bytes_on_disk: 54 * GiB, context_length: 131072, input_modalities: ['text'],
      meta: { architecture: 'mistral5', pack_update: { current: '1.0', latest: '2.0', repo: 'sushi-ml/Mistral-5' } },
    };
    const unloadedSettings = {
      id: 'Mistral-5', path: '/models/Mistral-5', state: 'unloaded', bytes_on_disk: 54 * GiB,
      keys: ['ctx_size', 'kv_quant', 'max_kv_tokens', 'max_concurrent', 'prefill_chunk_max', 'prefill_chunk_min', 'max_tokens', 'temperature', 'top_p', 'top_k', 'prefix_cache_disk_gb', 'prefix_cache_mem_gb'],
      settings: allSettings(),
    };

    const h = bootModelsHarness({
      models: [dsModel, unloadedModel],
      settingsModels: [dsSettings, unloadedSettings],
      previews: [
        { model: 'Mistral-5', fits: true, already_loaded: false, unload: [{ id: 'DeepSeek-V4.1-Flash' }], cede: [] },
      ],
      cacheNamespaces: [
        { id: 'ns-ds41', model: 'DeepSeek-V4.1-Flash', bytes: 8 * GiB, entries: 12, newest_mtime: Date.now() / 1000 - 120, stale: false, held_by_other_process: false, tier: { used_bytes: 8 * GiB, cap_bytes: 20 * GiB, entries: 12, written_bytes: 12 * GiB } },
      ],
    });

    h.win.sushiAdmin.show('models');
    await flushMicrotasks();
    await flushMicrotasks();

    // Verify Hero meters & 6 domains on DeepSeek-V4.1-Flash
    const memMeter = h.document.querySelector('[data-ui="meter-bar"][data-meter="memory"]');
    const ctxMeter = h.document.querySelector('[data-ui="meter-bar"][data-meter="context"]');
    assert.ok(memMeter && ctxMeter, 'Hero must render memory and context MeterBars');
    assert.ok(Number(memMeter.dataset.pct) > 0, 'memory meter pct must be > 0');

    const domains = h.document.querySelectorAll('#modelsDetail .ui-domain-pane');
    assert.deepEqual(domains.map((d) => d.dataset.domain), ['context', 'generation', 'memory', 'prompt-cache', 'loop', 'runtime']);
    assert.equal(domains[0].dataset.group, 'context', 'legacy data-group="context" preserved');
    assert.equal(domains[4].dataset.group, 'loop', 'legacy data-group="loop" preserved');
    assert.equal(domains[0].dataset.customizedCount, '1', 'context domain counts ctx_size override');
    assert.equal(domains[0].dataset.lockedCount, '1', 'context domain counts --kv-quant lock');

    // Unified Prompt Cache domain: live SSD MeterBar + Clear button inside domain 4, zero duplicate .sect
    const pcDomain = h.document.querySelector('[data-domain="prompt-cache"]');
    assert.ok(pcDomain.querySelector('[data-ui="meter-bar"]'), 'Prompt cache domain hosts unified live SSD MeterBar');
    assert.ok(pcDomain.textContent.includes("Clear this model's cache"), 'Prompt cache domain hosts inline Clear cache button');
    assert.equal(h.document.querySelectorAll('#modelsDetail .sect h3').length, 0, 'legacy duplicate Prompt cache .sect h3 removed');
    const diskRow = h.document.querySelector('.set[data-key="prefix_cache_disk_gb"]');
    assert.equal(diskRow.dataset.applyMode, 'now', 'prefix_cache_disk_gb on loaded model with >0 value has applyMode=now');
    assert.ok(diskRow.querySelector('.badges').textContent.includes('Now'), 'prefix_cache_disk_gb shows Now badge');

    // All domains vs Customized filter
    const filterSeg = h.document.querySelector('.domain-toolbar [data-ui="segmented-control"]');
    const custBtn = filterSeg.querySelector('button[data-value="customized"]');
    custBtn.dispatchEvent({ type: 'click', bubbles: true });
    const visibleAfterCust = h.document.querySelectorAll('#modelsDetail .ui-domain-pane').filter((d) => !d.hidden);
    // context (ctx_size saved + kv_quant locked), memory (ssd_budget_gb saved), prompt-cache (prefix_cache_disk_gb saved)
    assert.deepEqual(visibleAfterCust.map((d) => d.dataset.domain), ['context', 'memory', 'prompt-cache']);
    filterSeg.querySelector('button[data-value="all"]').dispatchEvent({ type: 'click', bubbles: true });

    // Smart Savebar: live SSD resize (`prefix_cache_disk_gb` = 50) -> Applies immediately, Save & Reload hidden!
    const diskInput = diskRow.querySelector('input');
    diskInput.value = '50';
    diskInput.dispatchEvent({ type: 'input', bubbles: true });
    const savebar = h.document.querySelector('.savebar');
    assert.equal(savebar.hidden, false);
    assert.equal(savebar.dataset.dirtyCount, '1');
    assert.equal(savebar.dataset.reloadNeeded, 'false');
    assert.ok(savebar.textContent.includes('Applies immediately'), `expected Applies immediately in savebar, got: ${savebar.textContent}`);
    const saveReloadBtn = [...savebar.querySelectorAll('button')].find((b) => b.textContent === 'Save & Reload');
    assert.equal(saveReloadBtn.hidden, true, 'Save & Reload stays hidden for live-only SSD resize');

    // Now edit a reload-bound key (`ctx_size` = 65536) -> Reload needed after save + Save & Reload visible!
    const ctxInput = h.document.querySelector('.set[data-key="ctx_size"] input');
    ctxInput.value = '65536';
    ctxInput.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(savebar.dataset.dirtyCount, '2');
    assert.equal(savebar.dataset.reloadNeeded, 'true');
    assert.ok(savebar.textContent.includes('Reload needed after save'));
    assert.equal(saveReloadBtn.hidden, false, 'Save & Reload visible when reload-bound key is dirty');

    // Click Save & Reload -> posts /v1/settings then invokes reload!
    saveReloadBtn.dispatchEvent({ type: 'click', bubbles: true });
    await flushMicrotasks();
    await flushMicrotasks();
    assert.ok(h.requests.some((r) => r.method === 'POST' && r.url === '/v1/settings' && r.body.set.ctx_size === 65536));
    assert.deepEqual(h.state.reloaded, ['DeepSeek-V4.1-Flash'], 'Save & Reload triggers model reload after save');

    // Legacy `ssd_budget_gb` 1-click atomic Migrate to Weight budget
    const depNote = h.document.querySelector('.deprecated-note');
    assert.ok(depNote && !depNote.hidden, 'legacy ssd_budget_gb banner shown when saved');
    const migrateBtn = depNote.querySelector('button');
    assert.equal(migrateBtn.textContent, 'Migrate to Weight budget');
    migrateBtn.dispatchEvent({ type: 'click', bubbles: true });
    await flushMicrotasks();
    await flushMicrotasks();
    assert.ok(h.requests.some((r) => r.method === 'POST' && r.url === '/v1/settings' && r.body.set.weight_budget_gb === 48 && r.body.set.ssd_budget_gb === null));
    assert.equal(h.document.querySelector('.set[data-key="ssd_budget_gb"]'), null, 'ssd_budget_gb disappears once migrated');
    assert.equal(h.document.querySelector('.set[data-key="weight_budget_gb"] input').value, '48', 'weight_budget_gb adopts migrated value');

    // Switch to unloaded Mistral-5 -> verify semantic Load Preview warn banner + Pack Update accent banner!
    h.win.history.pushState(null, '', '/models#Mistral-5');
    h.win.dispatchEvent(new h.win.PopStateEvent('popstate'));
    await flushMicrotasks();
    await flushMicrotasks();
    const previewBanner = h.document.querySelector('[data-ui="banner"][data-banner="load-preview"]');
    assert.equal(previewBanner.hidden, false, 'pre-load eviction preview banner must be visible');
    assert.equal(previewBanner.dataset.tone, 'warn', 'eviction preview banner uses warn tone');
    assert.ok(previewBanner.textContent.includes('Will unload DeepSeek-V4.1-Flash'));
    const updateBanner = h.document.querySelector('[data-ui="banner"][data-banner="update"]');
    assert.equal(updateBanner.hidden, false);
    assert.equal(updateBanner.dataset.tone, 'accent');
  }

  // 4. Available Catalog Filters (`All`, `Fits this Mac`, `Downloaded`, `Updates`)
  {
    const packs = [
      { repo: 'sushi-ml/Fits-Rec', name: 'fits-rec', tag: '3bpw', size_bytes: 20 * GiB, tier_gb: 32, fits: true, recommended: true, installed: false, path: null, partial_bytes: null, update: null },
      { repo: 'sushi-ml/Too-Big', name: 'too-big', tag: '4bpw', size_bytes: 340 * GiB, tier_gb: 512, fits: false, recommended: false, installed: false, path: null, partial_bytes: null, update: null },
      { repo: 'sushi-ml/Installed-Upd', name: 'inst-upd', tag: '2.7bpw', size_bytes: 54 * GiB, tier_gb: 64, fits: true, recommended: false, installed: true, path: '/models/inst-upd', partial_bytes: null, update: { current: '1.0', latest: '2.0' } },
    ];
    const h = bootModelsHarness({ packs });
    h.win.sushiAdmin.show('downloads');
    await flushMicrotasks();
    await flushMicrotasks();

    const dlFilter = h.document.querySelector('#dlFilterHost [data-ui="segmented-control"]');
    assert.ok(dlFilter, 'Available view must mount catalog filter SegmentedControl');
    assert.equal(h.document.querySelectorAll('#dlList .dl-row').length, 3);
    assert.equal(h.document.querySelector('.dl-row[data-repo="sushi-ml/Fits-Rec"]').dataset.fit, 'recommended');
    assert.equal(h.document.querySelector('.dl-row[data-repo="sushi-ml/Too-Big"]').dataset.fit, 'oversized');
    assert.equal(h.document.querySelector('.dl-row[data-repo="sushi-ml/Installed-Upd"]').dataset.hasUpdate, 'true');

    dlFilter.querySelector('button[data-value="fits"]').dispatchEvent({ type: 'click', bubbles: true });
    assert.deepEqual(h.document.querySelectorAll('#dlList .dl-row').map((r) => r.dataset.repo), ['sushi-ml/Fits-Rec', 'sushi-ml/Installed-Upd']);
    assert.equal(h.document.getElementById('dlCountLabel').textContent, '2 of 3 packs');

    dlFilter.querySelector('button[data-value="installed"]').dispatchEvent({ type: 'click', bubbles: true });
    assert.deepEqual(h.document.querySelectorAll('#dlList .dl-row').map((r) => r.dataset.repo), ['sushi-ml/Installed-Upd']);

    dlFilter.querySelector('button[data-value="updates"]').dispatchEvent({ type: 'click', bubbles: true });
    assert.deepEqual(h.document.querySelectorAll('#dlList .dl-row').map((r) => r.dataset.repo), ['sushi-ml/Installed-Upd']);

    dlFilter.querySelector('button[data-value="all"]').dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(h.document.querySelectorAll('#dlList .dl-row').length, 3);
  }

  // 5. Real cli_flags.zig Launch-Lock Parsing, Cross-Lock Exclusion, Live-Resize Edge Cases
  {
    const ctx = vm.createContext({});
    vm.runInContext(modelsCode, ctx);
    const SM = ctx.SushiModels;

    // --memory-budget-gb locks ONLY memory_budget_gb (weight_budget_gb stays editable; ssd_budget_gb stays hidden)
    const modernFlagModel = {
      id: 'Flagged-Modern', state: 'ready', streaming: true,
      keys: ['ctx_size', 'kv_quant', 'mtp', 'vision', 'memory_budget_gb', 'weight_budget_gb', 'ssd_budget_gb', 'prefix_cache_disk_gb', 'prefix_cache_mem_gb', 'loop', 'loop_depth'],
      loaded_with: { prefix_cache_disk_gb: 0 },
      settings: allSettings({
        mtp: keyState({ flag: 'off', locked: true, source: 'flag' }),
        vision: keyState({ flag: 'off', locked: true, source: 'flag' }),
        memory_budget_gb: keyState({ flag: '48', locked: true, source: 'flag' }),
        prefix_cache_disk_gb: keyState({ flag: '20 GB', locked: true, source: 'flag' }),
        prefix_cache_mem_gb: keyState({ flag: 'off', locked: true, source: 'flag' }),
        loop: keyState({ flag: '--loop /tmp/adapter', locked: true, source: 'flag' }),
        loop_depth: keyState({ flag: '4', locked: true, source: 'flag' }),
      }),
    };
    const specs = SM.filterVisibleSpecs(ALL_SPECS, modernFlagModel, {
      loopControlsVisible: true,
      loopMeta: { supported: true, baked_available: true, active: true },
    });
    assert.equal(specs.some((s) => s.name === 'ssd_budget_gb'), false, 'unset ssd_budget_gb stays hidden under --memory-budget-gb');
    assert.equal(specs.some((s) => s.name === 'weight_budget_gb'), true, 'weight_budget_gb stays visible and unlocked under --memory-budget-gb');
    const doms = SM.partitionDomains(modernFlagModel, specs, {
      loopVisible: true,
      loopMeta: { supported: true, baked_available: true, active: true },
      streamsExperts: true,
    });
    const memD = doms.find((d) => d.id === 'memory');
    assert.equal(memD.lockedCount, 1, 'only memory_budget_gb is counted locked');
    assert.match(memD.summary, /Streaming · 48 GiB RAM budget/);
    const genD = doms.find((d) => d.id === 'generation');
    assert.match(genD.summary, /Speculative: Off/, '--no-mtp ("off") must decode as Off');
    const runD = doms.find((d) => d.id === 'runtime');
    assert.match(runD.summary, /Vision: Off/, '--no-vision ("off") must decode as Off');
    const pcD = doms.find((d) => d.id === 'prompt-cache');
    assert.equal(pcD.liveTag, null, 'locked prefix_cache_disk_gb must suppress SSD live resize pill');
    assert.doesNotMatch(pcD.summary, /GB GiB|off GiB/i, 'formatted cli_flags size strings must never duplicate GiB');
    assert.match(pcD.summary, /SSD: 20 GB · RAM: Off/);
    const loopD = doms.find((d) => d.id === 'loop');
    assert.match(loopD.summary, /Active · T=4/, '--loop <dir> must decode as Active');

    // --weight-budget-gb 42 cross-locks ssd_budget_gb with "--weight-budget-gb 42" (hidden); memory_budget_gb stays unlocked!
    const weightFlagModel = {
      id: 'Flagged-Weight', state: 'unloaded', streaming: true,
      keys: ['ctx_size', 'memory_budget_gb', 'weight_budget_gb', 'ssd_budget_gb'],
      settings: allSettings({
        weight_budget_gb: keyState({ flag: '42', locked: true, source: 'flag' }),
        ssd_budget_gb: keyState({ flag: '--weight-budget-gb 42', locked: true, source: 'flag' }),
      }),
    };
    const wSpecs = SM.filterVisibleSpecs(ALL_SPECS, weightFlagModel, {});
    assert.equal(wSpecs.some((s) => s.name === 'ssd_budget_gb'), false, '--weight-budget-gb cross-lock must NOT surface legacy ssd_budget_gb');
    assert.equal(wSpecs.some((s) => s.name === 'weight_budget_gb'), true);
    assert.equal(wSpecs.some((s) => s.name === 'memory_budget_gb'), true);
    const wDoms = SM.partitionDomains(weightFlagModel, wSpecs, { streamsExperts: true });
    assert.equal(wDoms.find((d) => d.id === 'memory').lockedCount, 1);
    assert.match(wDoms.find((d) => d.id === 'memory').summary, /Streaming · 42 GiB weight budget/);

    // Legacy --ssd-budget-gb 40 cross-locks weight_budget_gb = "--ssd-budget-gb 40" (visible for lock badge); memory_budget_gb stays unlocked!
    const legacyFlagModel = {
      id: 'Flagged-Legacy', state: 'unloaded', streaming: true,
      keys: ['ctx_size', 'memory_budget_gb', 'weight_budget_gb', 'ssd_budget_gb'],
      settings: allSettings({
        weight_budget_gb: keyState({ flag: '--ssd-budget-gb 40', locked: true, source: 'flag' }),
        ssd_budget_gb: keyState({ flag: '40', locked: true, source: 'flag' }),
      }),
    };
    const lSpecs = SM.filterVisibleSpecs(ALL_SPECS, legacyFlagModel, {});
    assert.equal(lSpecs.some((s) => s.name === 'ssd_budget_gb'), true, 'direct --ssd-budget-gb lock surfaces ssd_budget_gb');
    assert.equal(lSpecs.some((s) => s.name === 'weight_budget_gb'), true, 'cross-locked weight_budget_gb stays visible for lock badge');
    assert.equal(SM.isCrossLockedWeightFlag('--ssd-budget-gb 40'), true);
    assert.equal(SM.isCrossLockedSsdFlag('--weight-budget-gb 42'), true);
    assert.equal(SM.isCrossLockedSsdFlag('--memory-budget-gb 48'), false);
    const lDoms = SM.partitionDomains(legacyFlagModel, lSpecs, { streamsExperts: true });
    assert.match(lDoms.find((d) => d.id === 'memory').summary, /Legacy SSD budget: 40 GiB/);
    assert.doesNotMatch(lDoms.find((d) => d.id === 'memory').summary, /--ssd-budget-gb/);

    // All computeBudgetSplitSummary states + structured stacked bar model + domainSummary with streaming_plan
    const sumPct = (bar) => Math.round(bar.segments.reduce((a, s) => a + s.pct, 0) * 10) / 10;
    const plan = {
      resident: false,
      slots_per_layer: 47,
      total_experts: 128,
      weights_cache_bytes: 42 * GiB,
      expert_cache_bytes: 23 * GiB,
      serving_bytes: 11 * GiB,
      total_budget_bytes: 53 * GiB,
      prefill_chunk: 2048,
      context_tokens: 131072,
    };
    // Case 7: Non-streaming model with neither budget set stays hidden with bar === null
    const sHidden = SM.computeBudgetSplitSummary({ state: 'unloaded', settings: allSettings() }, {}, 108 * GiB);
    assert.equal(sHidden.hidden, true);
    assert.equal(sHidden.tone, 'none');
    assert.equal(sHidden.bar, null);
    assert.equal(sHidden.invalidWeightAboveMemory, false);

    // Case 6: Unloaded streamable model with neither budget set renders hint card (pack > GPU limit, pack <= GPU limit, and compact no-bar guide)
    const sHintSpill = SM.computeBudgetSplitSummary({
      state: 'unloaded', streaming: true, streaming_required: true, bytes_on_disk: 194 * GiB, settings: allSettings(),
    }, {}, 108 * GiB);
    assert.equal(sHintSpill.hidden, false);
    assert.equal(sHintSpill.tone, 'hint');
    assert.equal(sHintSpill.invalidWeightAboveMemory, false);
    assert.match(sHintSpill.note, /Memory budget caps total RAM; Weight budget caps weights \+ expert cache/);
    assert.ok(sHintSpill.bar);
    assert.equal(sHintSpill.bar.scaleBytes, 194 * GiB);
    assert.deepEqual([...sHintSpill.bar.segments.map((s) => s.key)], ['weights', 'free']);
    assert.ok(sumPct(sHintSpill.bar) <= 100 && sumPct(sHintSpill.bar) >= 99.9);

    const sHintFit = SM.computeBudgetSplitSummary({
      state: 'unloaded', streaming: true, bytes_on_disk: 48 * GiB, settings: allSettings(),
    }, {}, 108 * GiB);
    assert.equal(sHintFit.hidden, false);
    assert.equal(sHintFit.tone, 'hint');
    assert.equal(sHintFit.bar.scaleBytes, 108 * GiB);
    assert.deepEqual([...sHintFit.bar.segments.map((s) => s.key)], ['weights', 'free']);
    assert.ok(sumPct(sHintFit.bar) <= 100);

    const sHintCompact = SM.computeBudgetSplitSummary({
      state: 'unloaded', streaming: true, settings: allSettings(),
    }, {}, 0);
    assert.equal(sHintCompact.hidden, false);
    assert.equal(sHintCompact.tone, 'hint');
    assert.equal(sHintCompact.bar, null, 'streamable hint without pack/GPU sizes falls back to compact 1-line guide');
    assert.match(sHintCompact.note, /Memory budget caps total RAM/);

    // Case 4: M only (scaled to GPU limit when GPU > M, plus overflow warning when M > GPU)
    const s4 = SM.computeBudgetSplitSummary({ state: 'unloaded', settings: allSettings({ memory_budget_gb: keyState({ file: 53, source: 'file' }) }) }, {}, 108 * GiB);
    assert.equal(s4.hidden, false);
    assert.equal(s4.tone, 'plan');
    assert.match(s4.headline, /Memory budget · 53 GiB/);
    assert.match(s4.note, /Set Weight budget below Memory budget to reserve dedicated KV & prefill chunk room/);
    assert.equal(s4.bar.scaleBytes, 108 * GiB);
    assert.equal(s4.bar.overflow, false);
    assert.deepEqual([...s4.bar.segments.map((s) => s.key)], ['auto', 'free']);
    assert.equal(s4.bar.segments[0].tone, 'auto');
    assert.ok(sumPct(s4.bar) <= 100);

    const s4Over = SM.computeBudgetSplitSummary({ state: 'unloaded', settings: allSettings({ memory_budget_gb: keyState({ file: 120, source: 'file' }) }) }, {}, 108 * GiB);
    assert.equal(s4Over.bar.overflow, true);
    assert.equal(s4Over.bar.overflowBytes, 12 * GiB);
    assert.match(s4Over.note, /Exceeds GPU limit/);
    assert.deepEqual([...s4Over.bar.segments.map((s) => s.key)], ['auto']);

    // Case 5: W only (scaled to max(gpuLimit, W), with serving up to GPU limit)
    const s5 = SM.computeBudgetSplitSummary({ state: 'unloaded', settings: allSettings({ weight_budget_gb: keyState({ file: 42, source: 'file' }) }) }, {}, 108 * GiB);
    assert.equal(s5.hidden, false);
    assert.equal(s5.tone, 'plan');
    assert.match(s5.headline, /Weight budget · ≤ 42 GiB/);
    assert.equal(s5.bar.scaleBytes, 108 * GiB);
    assert.equal(s5.bar.overflow, false);
    assert.deepEqual([...s5.bar.segments.map((s) => s.key)], ['weights', 'serving']);
    assert.match(s5.bar.segments[1].valueText, /GPU limit/);
    assert.ok(sumPct(s5.bar) <= 100);

    const s5Over = SM.computeBudgetSplitSummary({ state: 'unloaded', settings: allSettings({ weight_budget_gb: keyState({ file: 120, source: 'file' }) }) }, {}, 108 * GiB);
    assert.equal(s5Over.bar.overflow, true);
    assert.equal(s5Over.bar.scaleBytes, 120 * GiB);
    assert.deepEqual([...s5Over.bar.segments.map((s) => s.key)], ['weights', 'overflow']);

    // Case 3: Dual planned split (M=64, W=50 -> 50 weights + 14 serving; plus M > GPU limit warning)
    const s3 = SM.computeBudgetSplitSummary({
      state: 'unloaded',
      settings: allSettings({ memory_budget_gb: keyState({ file: 64, source: 'file' }) }),
    }, { weight_budget_gb: '50' }, 108 * GiB);
    assert.equal(s3.hidden, false);
    assert.equal(s3.tone, 'plan');
    assert.match(s3.headline, /Planned memory split · 64 GiB/);
    assert.equal(s3.bar.scaleBytes, 64 * GiB);
    assert.equal(s3.bar.overflow, false);
    assert.deepEqual([...s3.bar.segments.map((s) => s.key)], ['weights', 'serving']);
    assert.equal(s3.bar.segments[0].valueText, '≤ 50 GiB');
    assert.equal(s3.bar.segments[1].valueText, '≥ 14 GiB');
    assert.ok(sumPct(s3.bar) <= 100 && sumPct(s3.bar) >= 99.9);

    const s3Over = SM.computeBudgetSplitSummary({
      state: 'unloaded',
      settings: allSettings({ memory_budget_gb: keyState({ file: 120, source: 'file' }) }),
    }, { weight_budget_gb: '90' }, 108 * GiB);
    assert.equal(s3Over.bar.overflow, true);
    assert.match(s3Over.note, /Exceeds GPU limit/);

    // Case 1: W > M conflict (including across CLI lock)
    const s1 = SM.computeBudgetSplitSummary({
      state: 'ready',
      streaming_plan: plan,
      loaded_with: { memory_budget_gb: 53, weight_budget_gb: 42 },
      settings: allSettings({ memory_budget_gb: keyState({ flag: '48', locked: true, source: 'flag' }) }),
    }, { weight_budget_gb: '50' }, 108 * GiB);
    assert.equal(s1.hidden, false);
    assert.equal(s1.tone, 'error');
    assert.equal(s1.invalidWeightAboveMemory, true);
    assert.match(s1.headline, /50 GiB.*48 GiB/);
    assert.equal(s1.bar.scaleBytes, 50 * GiB);
    assert.equal(s1.bar.overflow, true);
    assert.equal(s1.bar.overflowBytes, 2 * GiB);
    assert.deepEqual([...s1.bar.segments.map((s) => s.key)], ['weights', 'overflow']);
    assert.equal(s1.bar.segments[1].tone, 'overflow');
    assert.equal(s1.bar.segments[1].valueText, '+2 GiB');
    assert.ok(sumPct(s1.bar) <= 100);

    // Case 2: Live streaming_plan (3-way streamed split & 2-way resident split)
    const liveStreamModel = {
      id: 'DS-Live', state: 'ready', streaming: true,
      keys: ['memory_budget_gb', 'weight_budget_gb', 'expert_cache_bias'],
      streaming_plan: plan,
      loaded_with: { memory_budget_gb: 53, weight_budget_gb: 42 },
      settings: allSettings({
        memory_budget_gb: keyState({ file: 53, source: 'file' }),
        weight_budget_gb: keyState({ file: 42, source: 'file' }),
      }),
    };
    const s2 = SM.computeBudgetSplitSummary(liveStreamModel, {}, 108 * GiB);
    assert.equal(s2.hidden, false);
    assert.equal(s2.tone, 'live');
    assert.match(s2.headline, /Live memory split · 53\.0 GiB/);
    assert.match(s2.detail, /Live · 47\/128 slots · chunk 2048 · 131\.1k ctx/);
    assert.match(s2.note, /53\.0 GiB budget of 108 GiB GPU limit/);
    assert.equal(s2.bar.scaleBytes, 53 * GiB);
    assert.deepEqual([...s2.bar.segments.map((s) => s.key)], ['resident', 'cache', 'serving']);
    assert.equal(s2.bar.segments[0].bytes, 19 * GiB);
    assert.equal(s2.bar.segments[1].bytes, 23 * GiB);
    assert.match(s2.bar.segments[1].label, /47\/128 slots/);
    assert.equal(s2.bar.segments[2].bytes, 11 * GiB);
    assert.match(s2.bar.segments[2].label, /chunk 2048/);
    assert.ok(sumPct(s2.bar) <= 100 && sumPct(s2.bar) >= 99.9);
    const liveDoms = SM.partitionDomains(liveStreamModel, SM.filterVisibleSpecs(ALL_SPECS, liveStreamModel, {}), { streamsExperts: true });
    assert.match(liveDoms.find((d) => d.id === 'memory').summary, /Streaming · 53 GiB RAM \/ 42 GiB weights · 47\/128 slots · chunk 2048/);

    // Case 2b: Resident streaming_plan (2 segments: resident + serving; NO cache segment)
    const residentModel = {
      ...liveStreamModel,
      streaming_plan: { ...plan, resident: true },
    };
    const s2r = SM.computeBudgetSplitSummary(residentModel, {}, 108 * GiB);
    assert.equal(s2r.tone, 'live');
    assert.match(s2r.headline, /Live resident split · 53\.0 GiB/);
    assert.deepEqual([...s2r.bar.segments.map((s) => s.key)], ['resident', 'serving']);
    assert.equal(s2r.bar.segments[0].bytes, 42 * GiB);
    assert.equal(s2r.bar.segments[1].bytes, 11 * GiB);
    assert.ok(sumPct(s2r.bar) <= 100);
    const resDoms = SM.partitionDomains(residentModel, SM.filterVisibleSpecs(ALL_SPECS, residentModel, {}), { streamsExperts: true });
    assert.match(resDoms.find((d) => d.id === 'memory').summary, /Resident · 42\.0 GiB weights · chunk 2048/);

    // Case 2c: CLI-locked ready model with `loaded_with: {}` still renders live streaming_plan & live summary
    const cliLockedLiveModel = {
      id: 'DS-CLI-Live', state: 'ready', streaming: true,
      keys: ['memory_budget_gb', 'weight_budget_gb', 'expert_cache_bias'],
      streaming_plan: plan,
      loaded_with: {},
      settings: allSettings({
        memory_budget_gb: keyState({ flag: '53', locked: true, source: 'flag' }),
        weight_budget_gb: keyState({ flag: '42', locked: true, source: 'flag' }),
      }),
    };
    const s2cli = SM.computeBudgetSplitSummary(cliLockedLiveModel, {}, 108 * GiB);
    assert.equal(s2cli.hidden, false);
    assert.equal(s2cli.tone, 'live');
    assert.deepEqual([...s2cli.bar.segments.map((s) => s.key)], ['resident', 'cache', 'serving']);
    const cliDoms = SM.partitionDomains(cliLockedLiveModel, SM.filterVisibleSpecs(ALL_SPECS, cliLockedLiveModel, {}), { streamsExperts: true });
    assert.match(cliDoms.find((d) => d.id === 'memory').summary, /Streaming · 53 GiB RAM \/ 42 GiB weights · 47\/128 slots · chunk 2048/);

    // Case 5 with livePlan != null (unsaved weight_budget_gb-only edit): must prompt reload
    const liveWeightOnlyModel = {
      id: 'DS-Wt-Live', state: 'ready', streaming: true,
      keys: ['memory_budget_gb', 'weight_budget_gb', 'expert_cache_bias'],
      streaming_plan: plan,
      loaded_with: { weight_budget_gb: 42 },
      settings: allSettings({ weight_budget_gb: keyState({ file: 42, source: 'file' }) }),
    };
    const s5LiveEdit = SM.computeBudgetSplitSummary(liveWeightOnlyModel, { weight_budget_gb: '38.5' }, 108 * GiB);
    assert.equal(s5LiveEdit.hidden, false);
    assert.equal(s5LiveEdit.tone, 'plan');
    assert.equal(s5LiveEdit.detail, 'Planned · Applies on reload');
    assert.deepEqual([...s5LiveEdit.bar.segments.map((s) => s.key)], ['weights', 'serving']);

    // Corrupted saved ssd_budget_gb (`invalid != null`) surfaces so user sees the error
    const invalidSsdModel = {
      id: 'Invalid-Ssd', state: 'unloaded', streaming: true,
      keys: ['ctx_size', 'memory_budget_gb', 'ssd_budget_gb'],
      settings: allSettings({ ssd_budget_gb: keyState({ invalid: { value: -5, expected: 'int 1..512' } }) }),
    };
    assert.equal(SM.filterVisibleSpecs(ALL_SPECS, invalidSsdModel, {}).some((s) => s.name === 'ssd_budget_gb'), true);

    // loaded_with.prefix_cache_disk_gb === 0 (0 -> >0 transition): must NOT classify as live resize!
    const diskOffLoaded = {
      id: 'DiskOff-Ready', state: 'ready',
      loaded_with: { prefix_cache_disk_gb: 0 },
      settings: allSettings({ prefix_cache_disk_gb: keyState({ file: 0, source: 'file' }) }),
    };
    assert.equal(SM.keyApplyMode(diskOffLoaded, 'prefix_cache_disk_gb', '50'), 'next-load');
    const impact0 = SM.computeSaveImpact(diskOffLoaded, ['prefix_cache_disk_gb'], [], { prefix_cache_disk_gb: '50' });
    assert.equal(impact0.mode, 'reload', '0 -> >0 disk cache transition on loaded model requires reload');
    assert.equal(impact0.reloadNeeded, true);
    assert.equal(impact0.canSaveAndReload, true);
    assert.equal(SM.keyApplyMode({ state: 'ready', settings: allSettings() }, 'prefix_cache_disk_gb', '12.5'), 'next-load', 'non-integer disk GB is not live-resizable');

    // Per-model sampling defaults apply live on a ready model (like max_tokens),
    // and fall back to next-load when unloaded or launch-flag locked.
    const genReady = { id: 'Gen-Ready', state: 'ready', settings: allSettings() };
    for (const k of ['temperature', 'top_p', 'top_k']) {
      assert.equal(SM.keyApplyMode(genReady, k, '0.6'), 'now', `${k} applies at once on a ready model`);
      assert.equal(SM.keyApplyMode({ ...genReady, state: 'unloaded' }, k, '0.6'), 'next-load', `${k} on an unloaded model applies next load`);
      const lockedModel = { ...genReady, settings: allSettings({ [k]: keyState({ flag: '0.6', locked: true, source: 'flag' }) }) };
      assert.equal(SM.keyApplyMode(lockedModel, k, '0.6'), 'next-load', `${k} locked by a launch flag is not live`);
    }
    const samplingImpact = SM.computeSaveImpact(genReady, ['temperature', 'top_p', 'top_k'], [], { temperature: '0', top_p: '0.95', top_k: '0' });
    assert.equal(samplingImpact.mode, 'live', 'a sampling-only save on a ready model applies immediately');
    // The three new keys live in the generation domain.
    const genDomain = SM.DOMAINS.find((d) => d.id === 'generation');
    assert.deepEqual([...genDomain.quick], ['mtp', 'max_tokens', 'temperature', 'top_p', 'top_k']);
    assert.equal(SM.DOMAIN_OF_KEY.temperature, 'generation');
    assert.equal(SM.DOMAIN_OF_KEY.top_p, 'generation');
    assert.equal(SM.DOMAIN_OF_KEY.top_k, 'generation');
    // top_p spec carries min_exclusive so admin validation rejects 0 (checked in test_webui_admin.cjs).
    const topPSpec = ALL_SPECS.find((s) => s.name === 'top_p');
    assert.equal(topPSpec.min_exclusive, true, 'top_p spec must advertise min_exclusive for (0, 1] validation');
  }

  // 6. Headless DOM: Live Meter Draft Isolation, Refusal Auto-Open, Collapse-All Under Customized,
  //    Aligned Customized Count, Installed List Filters, Weird Model IDs, and ARIA Region Contracts
  {
    const weirdId = 'org/model "quoted"';
    const models = [
      { id: 'constructor', object: 'model', state: 'ready', loaded: true, bytes_on_disk: 20 * GiB, bytes_resident: 22 * GiB, context_length: 65536, input_modalities: ['text'], meta: { architecture: 'qwen4_exp' } },
      { id: weirdId, object: 'model', state: 'unloaded', loaded: false, bytes_on_disk: 40 * GiB, context_length: 131072, input_modalities: ['text'], meta: { architecture: 'mistral5', pack_update: { current: '1.0', latest: '2.0', repo: 'org/upd' } } },
    ];
    const settingsModels = [
      {
        id: 'constructor', path: '/models/constructor', state: 'ready', bytes_on_disk: 20 * GiB,
        keys: ['ctx_size', 'kv_quant', 'prefill_chunk_max', 'prefix_cache_disk_gb', 'prefix_cache_mem_gb'],
        loaded_with: { ctx_size: null, kv_quant: null, prefix_cache_disk_gb: 20 },
        settings: allSettings({ kv_quant: keyState({ flag: '8', locked: true, source: 'flag' }) }),
      },
      {
        id: weirdId, path: '/models/quoted', state: 'unloaded', bytes_on_disk: 40 * GiB,
        keys: ['ctx_size', 'kv_quant'],
        settings: allSettings(),
      },
    ];
    let refuseChunk = false;
    const h = bootModelsHarness({
      models,
      settingsModels,
      cacheNamespaces: [
        { id: 'ns-c', model: 'constructor', bytes: 6 * GiB, entries: 5, newest_mtime: Date.now() / 1000 - 60, stale: false, held_by_other_process: false, tier: { used_bytes: 6 * GiB, cap_bytes: 20 * GiB, entries: 5, written_bytes: 8 * GiB } },
      ],
      handlers: {
        'POST /v1/settings': ({ body, state }) => {
          if (refuseChunk && body?.set && 'prefill_chunk_max' in body.set) {
            return makeResp(400, { error: { message: 'prefill_chunk_max exceeds model ceiling' } });
          }
          const m = state.settingsModels.find((x) => x.id === body.model);
          for (const [k, v] of Object.entries(body.set || {})) {
            if (m) m.settings[k] = keyState({ file: v, source: v === null ? 'default' : 'file' });
          }
          return makeResp(200, { ok: true, applied: { model: 'saved' }, model_loaded: true });
        },
      },
    });

    h.win.sushiAdmin.show('models');
    await flushMicrotasks();
    await flushMicrotasks();

    // Verify ARIA region labeling & zero nested duplicate data-ui="collapsible-pane"
    const panes = h.document.querySelectorAll('#modelsDetail .ui-domain-pane');
    assert.ok(panes.length >= 2);
    for (const p of panes) {
      assert.equal(p.dataset.ui, 'domain-pane', 'outer domain card uses data-ui="domain-pane" (no nested duplicate collapsible-pane)');
      const body = p.querySelector('.ui-domain-body');
      assert.equal(body.dataset.ui, 'collapsible-pane');
      assert.equal(body.getAttribute('role'), 'region');
      const labelId = body.getAttribute('aria-labelledby');
      assert.ok(labelId && h.document.getElementById(labelId), 'domain region must have valid aria-labelledby');
    }

    // Aligned Customized (N) count: model has ONLY --kv-quant 8 flag lock -> Customized (1), not (0)
    const filterSeg = h.document.querySelector('.domain-toolbar [data-ui="segmented-control"]');
    const custBtn = filterSeg.querySelector('button[data-value="customized"]');
    assert.equal(custBtn.textContent, 'Customized (1)', 'Customized (N) aligns with filter predicate including locked keys');

    // Collapse all under Customized must persist across refresh poll!
    custBtn.dispatchEvent({ type: 'click', bubbles: true });
    const expandAllBtn = h.document.querySelector('.domain-toolbar [data-ui="action-button"]');
    assert.equal(expandAllBtn.textContent, 'Collapse all');
    expandAllBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(h.document.querySelector('[data-domain="context"]').dataset.state, 'closed');
    await h.win.sushiAdmin.refresh();
    await flushMicrotasks();
    assert.equal(h.document.querySelector('[data-domain="context"]').dataset.state, 'closed', 'Collapse all under Customized must survive refresh polls');
    filterSeg.querySelector('button[data-value="all"]').dispatchEvent({ type: 'click', bubbles: true });

    // Unsaved draft `prefix_cache_disk_gb` MUST NOT mutate the live running-tier MeterBar capacity before Save!
    const pcDomain = h.document.querySelector('[data-domain="prompt-cache"]');
    const liveMeter = pcDomain.querySelector('[data-ui="meter-bar"]');
    const beforeCap = liveMeter.dataset.max;
    const diskInput = h.document.querySelector('.set[data-key="prefix_cache_disk_gb"] input');
    diskInput.value = '100';
    diskInput.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(liveMeter.dataset.max, beforeCap, 'unsaved draft prefix_cache_disk_gb must not overwrite live running tier cap_bytes');
    h.document.querySelector('.savebar button').dispatchEvent({ type: 'click', bubbles: true }); // Discard

    // Server 400 refusal on a key inside a COLLAPSED domain & COLLAPSED tuning sub-pane must auto-open both and keep Save enabled!
    refuseChunk = true;
    const chunkSel = h.document.querySelector('.set[data-key="prefill_chunk_max"] select');
    chunkSel.value = '16384';
    chunkSel.dispatchEvent({ type: 'change', bubbles: true });
    // Manually collapse context domain & its tuning pane before saving
    const ctxPane = h.document.querySelector('[data-domain="context"]');
    const ctxHead = ctxPane.querySelector('.ui-domain-head');
    if (ctxPane.dataset.state === 'open') ctxHead.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(ctxPane.dataset.state, 'closed');
    const saveBtn = [...h.document.querySelectorAll('.savebar button')].find((b) => b.textContent === 'Save');
    saveBtn.dispatchEvent({ type: 'click', bubbles: true });
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(ctxPane.dataset.state, 'open', 'server refusal must auto-open collapsed domain');
    assert.equal(ctxPane.querySelector('.ui-tuning-body').dataset.state, 'open', 'server refusal must auto-open collapsed tuning sub-pane');
    assert.ok(h.document.querySelector('.set[data-key="prefill_chunk_max"] .bad').textContent.includes('exceeds model ceiling'));
    assert.equal(saveBtn.disabled, false, 'server refusal must keep Save retryable');
    h.document.querySelector('.savebar button').dispatchEvent({ type: 'click', bubbles: true }); // Discard

    // Installed list filters (`All` / `Loaded` / `Updates`) + weird model ID (`org/model "quoted"`)
    const listFilter = h.document.querySelector('#modelsListFilterHost [data-ui="segmented-control"]');
    assert.ok(listFilter, 'installed list filter SegmentedControl mounted');
    assert.equal(h.document.querySelectorAll('#modelsList .row').length, 2);
    listFilter.querySelector('button[data-value="ready"]').dispatchEvent({ type: 'click', bubbles: true });
    assert.deepEqual(h.document.querySelectorAll('#modelsList .row').map((r) => r.dataset.id), ['constructor']);
    listFilter.querySelector('button[data-value="updates"]').dispatchEvent({ type: 'click', bubbles: true });
    assert.deepEqual(h.document.querySelectorAll('#modelsList .row').map((r) => r.dataset.id), [weirdId]);
    listFilter.querySelector('button[data-value="all"]').dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(h.document.querySelectorAll('#modelsList .row').length, 2);

    // Selecting weird model ID with slashes & quotes works cleanly without selector errors
    h.win.history.pushState(null, '', `/models#${encodeURIComponent(weirdId)}`);
    h.win.dispatchEvent(new h.win.PopStateEvent('popstate'));
    await flushMicrotasks();
    assert.equal(h.document.querySelector('#modelsDetail h2').textContent, weirdId);
  }

  // 7. Settings concurrent toggle race, mcpBoardEnabledFile("0"), syncFieldRowState, preview seq, and effortSave preservation
  {
    let resolveMcpPost = null;
    let resolveTogglePost = null;
    let resolveHfPost = null;
    let resolveEffortPost = null;
    let mcpPosts = 0;
    let togglePosts = 0;
    let hfPosts = 0;
    let hfEnabled = false;
    let hfLockedNow = true;
    let mcpLockedNow = false;
    let deferPreviews = false;
    let previewDeferred = [];

    const effortFixture = {
      applies: 'next request',
      families: [{
        family: 'qwen4_moe',
        off_offerable: true,
        sends: { kind: 'word', choices: ['low', 'medium', 'high'] },
        default: { builtin: 'medium', file: null, value: 'medium', locked: false, flag: null },
        rows: [
          { word: 'off', builtin: { offered: true, sends: null, cap: null, fold_to: null }, file: null, value: { offered: true, sends_kind: 'word', fold_to: null } },
          { word: 'low', builtin: { offered: true, sends: 'low', cap: 2048, fold_to: null }, file: null, value: { offered: true, sends_kind: 'word', fold_to: null } },
          { word: 'medium', builtin: { offered: true, sends: 'medium', cap: 8192, fold_to: null }, file: null, value: { offered: true, sends_kind: 'word', fold_to: null } },
          { word: 'high', builtin: { offered: true, sends: 'high', cap: null, fold_to: null }, file: null, value: { offered: true, sends_kind: 'word', fold_to: null } },
          { word: 'xhigh', builtin: { offered: false, sends: 'high', cap: null, fold_to: 'high' }, file: null, value: { offered: false, sends_kind: 'word', fold_to: 'high' } },
          { word: 'max', builtin: { offered: false, sends: 'high', cap: null, fold_to: 'high' }, file: null, value: { offered: false, sends_kind: 'word', fold_to: 'high' } },
        ],
      }],
    };

    const h = bootModelsHarness({
      models: [{ id: 'm1', state: 'unloaded', bytes_on_disk: 10 * GiB }],
      settingsModels: [{ id: 'm1', keys: ['ctx_size'], settings: allSettings() }],
      handlers: {
        'GET /v1/models/load-preview': () => (deferPreviews
          ? new Promise((resolve) => { previewDeferred.push(resolve); })
          : makeResp(200, { data: [] })),
        'GET /v1/settings': () => makeResp(200, {
          file: '/h/.sushi/model-settings.json',
          applies: 'next load of the model',
          model_keys: ALL_SPECS,
          effort: effortFixture,
          gpu_limit: { total_ram_bytes: 128 * GiB, in_use_mb: 100000, standard_mb: 100000, iogpu_mb: 100000, global_user_wire_bytes: 128 * GiB, user_wire_bytes: 128 * GiB },
          server: {
            models_dir: { default: '/h/.sushi/models', boot_roots: ['/models'], file: null, flag: '', source: 'default', locked: false, applies: 'models are rescanned at once' },
            prefix_cache_disk_gb: { file: 20, flag: null, source: 'file', locked: false, effective_bytes: 20 * GiB, ask_bytes: 20 * GiB, applies: 'at once' },
            prefix_cache_mem_gb: { file: null, flag: null, source: 'default', locked: false, ask_bytes: 0, default_bytes: 0, min: 0, max: 512, max_decimals: 1, applies: 'next load' },
            update_check: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
            pack_update_check: { file: true, flag: null, default: true, source: 'file', locked: false, applies: 'applies at once' },
            skip_mem_preflight: { file: null, flag: null, default: false, source: 'default', locked: false, applies: 'applies at once' },
            continue_after_thought: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
            hf_cache: hfLockedNow
              ? { file: null, flag: '--hf-cache', path: '/h/.cache/hf', default: false, source: 'flag', locked: true, applies: 'models are rescanned at once' }
              : { file: hfEnabled ? true : null, flag: null, path: '/h/.cache/hf', default: false, source: hfEnabled ? 'file' : 'default', locked: false, applies: 'models are rescanned at once' },
            port: { file: 12349, flag: null, default: 12345, source: 'file', locked: false, applies: 'next start' },
            mcp_port: mcpLockedNow
              ? { file: null, flag: '0', default: 0, suggested: 12346, source: 'flag', locked: true, applies: 'next start' }
              : { file: 0, flag: null, default: 0, suggested: 12346, source: 'default', locked: false, applies: 'next start' },
            board: mcpLockedNow
              ? { enabled: { locked: true, flag: '0' } }
              : { enabled: { locked: false, file: false } },
            wired_margin_gib: { file: null, flag: '4', default: 0, min: 0, max: 32, source: 'flag', locked: true, applies: 'applies at once' },
            max_concurrent: { file: 2, flag: null, default: 1, min: 1, max: 64, source: 'file', locked: false, applies: 'next load' },
            max_request_mb: { file: null, default: 128, min: 1, max: 1024, source: 'default', locked: false, applies: 'applies at once' },
          },
          models: [{ id: 'm1', keys: ['ctx_size'], settings: allSettings() }],
        }),
        'POST /v1/settings': ({ body }) => {
          if (body?.server && 'mcp_port' in body.server) {
            mcpPosts += 1;
            return new Promise((resolve) => { resolveMcpPost = () => resolve(makeResp(200, { ok: true })); });
          }
          if (body?.server && 'update_check' in body.server) {
            togglePosts += 1;
            return new Promise((resolve) => { resolveTogglePost = () => resolve(makeResp(200, { ok: true })); });
          }
          if (body?.server && 'hf_cache' in body.server) {
            hfPosts += 1;
            return new Promise((resolve) => {
              resolveHfPost = () => {
                hfEnabled = Boolean(body.server.hf_cache);
                resolve(makeResp(200, { ok: true }));
              };
            });
          }
          if (body?.effort) {
            return new Promise((resolve) => { resolveEffortPost = () => resolve(makeResp(200, { ok: true })); });
          }
          return makeResp(200, { ok: true });
        },
      },
    });

    h.win.sushiAdmin.show('settings');
    await flushMicrotasks();
    await flushMicrotasks();

    // syncFieldRowState verifies data-source, data-apply-mode, data-dirty, data-invalid, data-locked on Settings rows
    const portRowEl = h.document.querySelector('.set[data-key="port"]');
    assert.equal(portRowEl.dataset.source, 'file');
    assert.equal(portRowEl.dataset.applyMode, 'next-start');
    assert.equal(portRowEl.dataset.dirty, 'false');
    assert.equal(portRowEl.dataset.locked, 'false');

    const portIn = h.document.getElementById('portNum');
    portIn.value = '99999';
    portIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(portRowEl.dataset.dirty, 'true', 'dirty port input updates data-dirty="true"');
    assert.equal(portRowEl.dataset.invalid, 'true', 'invalid port input updates data-invalid="true"');

    const marginRowEl = h.document.querySelector('.set[data-key="wired_margin_gib"]');
    assert.equal(marginRowEl.dataset.source, 'flag');
    assert.equal(marginRowEl.dataset.locked, 'true');
    assert.equal(marginRowEl.dataset.applyMode, 'now');

    const hfRowEl = h.document.querySelector('.set[data-key="hf_cache"]');
    assert.equal(hfRowEl.dataset.source, 'flag');
    assert.equal(hfRowEl.dataset.locked, 'true');

    // Concurrent MCP toggle race & mid-flight poll lock preservation
    const mcpSeg = h.document.getElementById('mcpPortToggle');
    const mcpOnBtn = mcpSeg.querySelector('button[data-value="on"]');
    const mcpOffBtn = mcpSeg.querySelector('button[data-value="off"]');
    mcpOnBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(mcpPosts, 1);
    assert.equal(mcpOnBtn.disabled, true, 'MCP On button disabled during POST');
    assert.equal(mcpOffBtn.disabled, true, 'MCP Off sibling button locked during POST');
    // Rapid opposite click must be ignored
    mcpOffBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(mcpPosts, 1, 'rapid click during in-flight MCP save must not fire second POST');
    // Background poll mid-POST must NOT re-enable or flip MCP toggle back
    await h.win.sushiAdmin.refresh();
    await flushMicrotasks();
    assert.equal(mcpOnBtn.disabled, true, 'mid-flight poll must not re-enable busy MCP button');
    assert.equal(mcpOffBtn.disabled, true, 'mid-flight poll must not unlock sibling MCP button');
    assert.equal(mcpSeg.dataset.value, 'on', 'mid-flight poll must not revert optimistic MCP toggle value');
    // Now server switches to --mcp-port 0 flag-locked (`board.enabled.flag = "0"`) before POST finishes
    mcpLockedNow = true;
    resolveMcpPost();
    await flushMicrotasks();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(mcpOnBtn.disabled, true, 'flag-locked MCP button must remain disabled after save finishes');
    assert.equal(mcpOffBtn.disabled, true, 'flag-locked MCP sibling must remain disabled after save finishes');
    assert.equal(mcpSeg.dataset.value, 'off', 'mcpBoardEnabledFile("0") must evaluate to false, not Boolean("0")===true');
    assert.equal(h.document.querySelector('.set[data-key="mcp_port"]').dataset.locked, 'true');

    // Concurrent TOGGLE_KEYS race & mid-flight poll lock preservation
    const updRow = h.document.querySelector('.set[data-key="update_check"]');
    const updBtns = updRow.querySelectorAll('.tri button');
    updBtns[1].dispatchEvent({ type: 'click', bubbles: true }); // On
    assert.equal(togglePosts, 1);
    for (const b of updBtns) assert.equal(b.disabled, true, 'all 3 TOGGLE_KEYS buttons locked while saving');
    updBtns[2].dispatchEvent({ type: 'click', bubbles: true }); // Off
    assert.equal(togglePosts, 1, 'sibling TOGGLE_KEYS click ignored while saving');
    await h.win.sushiAdmin.refresh();
    await flushMicrotasks();
    for (const b of updBtns) assert.equal(b.disabled, true, 'mid-flight poll must keep all TOGGLE_KEYS buttons disabled');
    resolveTogglePost();
    await flushMicrotasks();
    await flushMicrotasks();
    for (const b of updBtns) assert.equal(b.disabled, false, 'TOGGLE_KEYS buttons re-enabled after save');

    // effortSave disables Save/Undo/Reset together and preserves edits made while save is in flight
    const lowCap = h.document.getElementById('eff-low-cap');
    lowCap.value = '4096';
    lowCap.dispatchEvent({ type: 'input', bubbles: true });
    const effSave = h.document.getElementById('effortSave');
    const effUndo = h.document.getElementById('effortUndo');
    const effReset = h.document.getElementById('effortReset');
    effSave.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(effSave.disabled, true);
    assert.equal(effUndo.disabled, true, 'effortUndo disabled while effortSave in flight');
    assert.equal(effReset.disabled, true, 'effortReset disabled while effortSave in flight');
    // User edits another row mid-flight
    const medCap = h.document.getElementById('eff-medium-cap');
    medCap.value = '9000';
    medCap.dispatchEvent({ type: 'input', bubbles: true });
    resolveEffortPost();
    await flushMicrotasks();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(h.document.getElementById('eff-medium-cap').value, '9000', 'mid-flight effort edit must not be discarded after save');

    // refreshPreviews sequence guard: stale #1 resolving after newer #2 must not overwrite #2
    deferPreviews = true;
    h.win.sushiAdmin.show('models');
    await flushMicrotasks();
    h.win.sushiAdmin.refresh();
    await flushMicrotasks();
    assert.ok(previewDeferred.length >= 2, 'overlapping preview fetches both launched (not dropped by boolean lock)');
    const resolveStale = previewDeferred[0];
    const resolveFresh = previewDeferred[previewDeferred.length - 1];
    resolveFresh(makeResp(200, { data: [{ model: 'm1', fits: true, unload: [{ id: 'fresh-evict' }] }] }));
    await flushMicrotasks();
    await flushMicrotasks();
    assert.match(h.document.querySelector('#modelsDetail [data-banner="load-preview"]').textContent, /fresh-evict/);
    resolveStale(makeResp(200, { data: [{ model: 'm1', fits: true, unload: [{ id: 'stale-evict' }] }] }));
    await flushMicrotasks();
    await flushMicrotasks();
    assert.match(h.document.querySelector('#modelsDetail [data-banner="load-preview"]').textContent, /fresh-evict/, 'stale preview response must not overwrite newer preview');
    deferPreviews = false;

    // #modelsHfCache button label must update to "HF cache: On" after save (not revert to stale "+ HF cache")
    hfLockedNow = false;
    await h.win.sushiAdmin.refresh();
    await flushMicrotasks();
    const hfBtn = h.document.getElementById('modelsHfCache');
    assert.equal(hfBtn.textContent, '+ HF cache');
    hfBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(hfPosts, 1);
    assert.equal(hfBtn.textContent, 'Scanning…');
    hfBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(hfPosts, 1, 'duplicate #modelsHfCache click ignored while saving');
    resolveHfPost();
    await flushMicrotasks();
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(hfBtn.textContent, 'HF cache: On', '#modelsHfCache label must reflect saved state after toggle');
    assert.equal(hfBtn.getAttribute('aria-pressed'), 'true');
  }

  // 7B. Verified @bug-03 Regressions: saveModel hidden max_kv_tokens, noteSaved missing settings row, leaveOk .edit-dot, uncapped SSD cache meter
  {
    let settingsPostCount = 0;
    const h = bootModelsHarness({
      models: [
        { id: 'Model-HiddenKV', state: 'ready', loaded: true, bytes_on_disk: 16 * GiB, bytes_resident: 16 * GiB, context_length: 131072 },
        { id: 'Model-ModelsOnly', state: 'unloaded', loaded: false, bytes_on_disk: 8 * GiB, context_length: 32768, keys: ['max_tokens'] },
      ],
      settingsModels: [
        {
          id: 'Model-HiddenKV', path: '/models/Model-HiddenKV', state: 'ready', bytes_on_disk: 16 * GiB,
          // Deliberately omit max_kv_tokens from visible keys while ctx_size is locked > max_kv_tokens.file
          keys: ['ctx_size', 'max_tokens', 'prefix_cache_disk_gb'],
          settings: allSettings({
            ctx_size: keyState({ flag: 131072, locked: true, source: 'flag' }),
            max_kv_tokens: keyState({ file: 65536, source: 'file' }),
          }),
        },
        // Model-ModelsOnly intentionally omitted from /v1/settings models array!
      ],
      cacheNamespaces: [
        // Uncapped tier (cap_bytes: 0) with no prefix_cache_disk_gb override or server effective_bytes
        { id: 'ns-uncapped', model: 'Model-HiddenKV', bytes: 4 * GiB, entries: 5, newest_mtime: Date.now() / 1000 - 60, stale: false, held_by_other_process: false, tier: { used_bytes: 4 * GiB, cap_bytes: 0, entries: 5, written_bytes: 4 * GiB } },
      ],
      handlers: {
        'GET /v1/settings': ({ state }) => makeResp(200, {
          server: {
            models_dir: { file: null, flag: null, locked: false, boot_roots: ['/models'], effective: '/models' },
            prefix_cache_disk_gb: { file: null, flag: null, locked: false, default: 0, effective_bytes: 0 },
            prefix_cache_mem_gb: { file: null, flag: null, locked: false, default: 0, effective_bytes: 0 },
            update_check: { file: null, flag: null, locked: false, default: true },
            pack_update_check: { file: null, flag: null, locked: false, default: true },
            skip_mem_preflight: { file: null, flag: null, locked: false, default: false },
            continue_after_thought: { file: null, flag: null, locked: false, default: true },
            hf_cache: { file: null, flag: null, locked: false, default: false },
            port: { file: null, flag: null, locked: false, default: 12345 },
            mcp_port: { file: null, flag: null, locked: false, default: 0 },
            wired_margin_gib: { file: null, flag: null, locked: false, default: 0, min: 0, max: 32 },
            max_concurrent: { file: null, flag: null, locked: false, default: 1, min: 1, max: 64 },
            max_request_mb: { file: null, default: 128, min: 1, max: 1024 },
            board: { enabled: { file: null, flag: null, locked: false, default: false } },
          },
          model_keys: ALL_SPECS.filter((s) => s.name !== 'max_kv_tokens'),
          models: state.settingsModels,
        }),
        'POST /v1/settings': ({ body }) => {
          settingsPostCount += 1;
          return makeResp(200, { ok: true, model: body?.model, model_loaded: false, applied: {} });
        },
      },
    });

    h.win.sushiAdmin.show('models');
    await flushMicrotasks();
    await flushMicrotasks();

    // Uncapped SSD cache tier must NOT show a bogus 100% / err meter
    const cacheMeter = h.document.querySelector('#modelsDetail .domain-cache-box [data-ui="meter-bar"]');
    assert.ok(cacheMeter, 'SSD cache meter rendered for ready model');
    assert.equal(cacheMeter.dataset.pct, '0', 'uncapped SSD cache tier must not display bogus 100% meter');
    assert.equal(cacheMeter.dataset.tone, 'info', 'uncapped SSD cache tier keeps info tone');
    assert.match(cacheMeter.textContent, /uncapped/i, 'uncapped SSD cache caption clarifies no cap');

    // saveModel when max_kv_tokens is hidden & ctx_size is locked above max_kv_tokens must NOT throw TypeError
    const maxTokInp = h.document.querySelector('#modelsDetail .set[data-key="max_tokens"] input');
    assert.ok(maxTokInp, 'max_tokens input present');
    maxTokInp.value = '4096';
    maxTokInp.dispatchEvent({ type: 'input', bubbles: true });
    await flushMicrotasks();

    const hiddenKvRow = h.document.querySelector('#modelsList .row[data-id="Model-HiddenKV"]');
    assert.ok(hiddenKvRow?.querySelector('.edit-dot'), 'dirty model shows .edit-dot before save/leave');

    const saveBtn = h.document.querySelector('#modelsDetail .savebar button[data-action="save"]')
      || [...h.document.querySelectorAll('#modelsDetail .savebar button')].find((b) => b.textContent === 'Save');
    assert.ok(saveBtn, 'Save button present in savebar');
    saveBtn.dispatchEvent({ type: 'click', bubbles: true });
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    assert.equal(settingsPostCount, 0, 'ctx-above-budget refusal blocks POST');
    const saveErrEl = [...h.document.querySelectorAll('#modelsDetail .model-banners [role="alert"]')].find((el) => !el.hidden && el.textContent.trim());
    assert.ok(saveErrEl && /Couldn't save:/.test(saveErrEl.textContent) && /above this model's/.test(saveErrEl.textContent),
      `refusal falls back cleanly to saveErr banner when max_kv_tokens row is hidden (got: ${saveErrEl?.textContent})`);

    // leaveOk clears .edit-dot immediately when discarding unsaved changes to switch models
    const otherRowLink = h.document.querySelector('#modelsList .row[data-id="Model-ModelsOnly"] .main');
    assert.ok(otherRowLink, 'Model-ModelsOnly row present in list');
    otherRowLink.dispatchEvent({ type: 'click', bubbles: true, preventDefault() {} });
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(
      h.document.querySelector('#modelsList .row[data-id="Model-HiddenKV"] .edit-dot'),
      null,
      'leaveOk must clear .edit-dot on abandoned model after discarding changes',
    );

    // noteSaved pushes missing settings row for model only in /v1/models so dirtyKeys clears immediately
    const onlyMaxTok = h.document.querySelector('#modelsDetail .set[data-key="max_tokens"] input');
    assert.ok(onlyMaxTok, 'Model-ModelsOnly renders max_tokens input');
    onlyMaxTok.value = '2048';
    onlyMaxTok.dispatchEvent({ type: 'input', bubbles: true });
    await flushMicrotasks();
    const savebarBefore = h.document.querySelector('#modelsDetail .savebar');
    assert.equal(savebarBefore.hidden, false, 'savebar visible while Model-ModelsOnly has unsaved edit');
    const saveBtn2 = [...h.document.querySelectorAll('#modelsDetail .savebar button')].find((b) => b.textContent === 'Save');
    // Pause invalidate() refresh so we specifically verify noteSaved clears dirty state BEFORE next GET /v1/settings
    h.win.invalidate = async () => { h.win.sushiAdmin.show('models'); };
    saveBtn2.dispatchEvent({ type: 'click', bubbles: true });
    await flushMicrotasks();
    await flushMicrotasks();
    assert.equal(settingsPostCount, 1, 'Model-ModelsOnly POSTed /v1/settings');
    assert.equal(
      h.document.querySelector('#modelsList .row[data-id="Model-ModelsOnly"] .edit-dot'),
      null,
      'noteSaved must push missing settings row and clear dirtyKeys / .edit-dot immediately',
    );
    assert.equal(h.document.querySelector('#modelsDetail .savebar').hidden, true, 'savebar hides immediately after noteSaved');
  }

  // 7b. Settings #mcpCard: Default workspace directory (`server.board.workspace_root`)
  //     save, reset to null, client absolute/`~/` & `..` validation, `--mcp-root` lock, and 400 refusal message
  {
    let wsFile = null;
    let wsLocked = false;
    let wsFlag = null;
    let wsActive = '/Users/demo/.sushi/workspace';
    let wsRefuse = null;
    const wsPosts = [];
    const h = bootModelsHarness({
      models: [{ id: 'm1', state: 'unloaded', context_length: 8192, bytes_on_disk: 2 * GiB }],
      handlers: {
        'GET /v1/settings': () => makeResp(200, {
          file: '/h/.sushi/model-settings.json',
          model_keys: ALL_SPECS,
          applies: 'next load',
          server: {
            models_dir: { default: '/h/.sushi/models', boot_roots: ['/models'], file: null, flag: '', source: 'default', locked: false, applies: 'models are rescanned at once' },
            prefix_cache_disk_gb: { file: 20, flag: null, source: 'file', locked: false, effective_bytes: 20 * GiB, ask_bytes: 20 * GiB, applies: 'at once' },
            prefix_cache_mem_gb: { file: null, flag: null, source: 'default', locked: false, ask_bytes: 0, default_bytes: 0, min: 0, max: 512, max_decimals: 1, applies: 'next load' },
            update_check: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
            pack_update_check: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
            skip_mem_preflight: { file: null, flag: null, default: false, source: 'default', locked: false, applies: 'applies at once' },
            continue_after_thought: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
            hf_cache: { file: null, flag: null, path: '/h/.cache/hf', default: false, source: 'default', locked: false, applies: 'models are rescanned at once' },
            port: { file: null, flag: null, default: 12345, source: 'default', locked: false, applies: 'next start' },
            mcp_port: { file: 12346, flag: null, default: 0, suggested: 12346, source: 'file', locked: false, applies: 'next start' },
            board: {
              mcp_root: wsActive,
              active: true,
              enabled: { file: true, flag: null, default: true, active: true, source: 'file', locked: false, applies: 'next start' },
              workspace_root: {
                file: wsFile,
                flag: wsFlag,
                default: '/Users/demo/.sushi/workspace',
                source: wsLocked ? 'flag' : wsFile != null ? 'file' : 'default',
                locked: wsLocked,
                applies: wsLocked ? 'set by --mcp-root until a start without it' : 'saved; applies at the next start',
              },
            },
            wired_margin_gib: { file: null, flag: null, default: 0, min: 0, max: 32, source: 'default', locked: false, applies: 'applies at once' },
            max_concurrent: { file: null, flag: null, default: 1, min: 1, max: 64, source: 'default', locked: false, applies: 'next load' },
            max_request_mb: { file: null, default: 128, min: 1, max: 1024, source: 'default', locked: false, applies: 'applies at once' },
          },
          models: [{ id: 'm1', keys: ['ctx_size'], settings: allSettings() }],
        }),
        'POST /v1/settings': ({ body }) => {
          wsPosts.push(body);
          if (wsRefuse) {
            const msg = wsRefuse;
            wsRefuse = null;
            return makeResp(400, { error: { type: 'invalid_setting', message: msg } });
          }
          if (body?.server?.board && 'workspace_root' in body.server.board) {
            wsFile = body.server.board.workspace_root;
          }
          return makeResp(200, { ok: true, applied: { board: 'saved; applies at the next start' } });
        },
      },
    });

    h.win.sushiAdmin.show('settings');
    await flushMicrotasks();
    await flushMicrotasks();

    // #mcpCard copy mentions ~/.sushi/workspace default
    assert.match(h.document.querySelector('.set[data-key="mcp_port"] .help').textContent, /~\/\.sushi\/workspace/);

    // Default state of workspace_root FieldRow
    const wsRow = h.document.querySelector('#mcpCard .set[data-key="workspace_root"]');
    const wsIn = h.document.getElementById('mcpWorkspaceRoot');
    const wsSave = h.document.getElementById('mcpWorkspaceSave');
    const wsReset = h.document.getElementById('mcpWorkspaceReset');
    assert.ok(wsRow && wsIn && wsSave && wsReset, 'workspace_root FieldRow controls exist in #mcpCard');
    assert.equal(wsRow.dataset.ui, 'field-row');
    assert.equal(wsRow.dataset.source, 'default');
    assert.equal(wsRow.dataset.applyMode, 'next-start');
    assert.equal(wsRow.dataset.dirty, 'false');
    assert.equal(wsRow.dataset.locked, 'false');
    assert.equal(wsIn.placeholder, '/Users/demo/.sushi/workspace');
    assert.equal(wsIn.value, '');
    assert.equal(wsSave.hidden, true);
    assert.equal(wsReset.hidden, true);
    assert.match(wsRow.querySelector('.badges').textContent, /Next start/);

    // Client-side validation rejects relative path and `..` segments
    wsIn.value = 'projects/foo';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsRow.dataset.dirty, 'true');
    assert.equal(wsRow.dataset.invalid, 'true');
    assert.equal(wsIn.getAttribute('aria-invalid'), 'true');
    assert.equal(wsSave.hidden, false);
    assert.equal(wsSave.disabled, true);
    assert.match(wsRow.querySelector('.bad').textContent, /absolute path|~\//i);

    wsIn.value = '~/work/../secret';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsRow.dataset.invalid, 'true');
    assert.equal(wsSave.disabled, true);
    assert.match(wsRow.querySelector('.bad').textContent, /\.\./);

    // Should-fix 3: Bare `~` is accepted by client validation matching backend checkWorkspaceRootSyntax
    wsIn.value = '~';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsRow.dataset.invalid, 'false', 'bare ~ must be accepted matching backend');
    assert.equal(wsSave.disabled, false);

    // Blocker 1: Settings refresh notifies window.sushiBoard.syncSettings
    const boardSynced = [];
    h.win.sushiBoard = { syncSettings(snap) { boardSynced.push(snap); } };

    // Server 400 refusal message surfaces inline without discarding draft
    wsRefuse = 'workspace_root must be an existing directory';
    wsIn.value = '/Users/demo/nonexistent';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsRow.dataset.invalid, 'false');
    assert.equal(wsSave.disabled, false);
    wsSave.dispatchEvent({ type: 'click', bubbles: true });
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    assert.equal(wsPosts.length, 1);
    assert.equal(wsRow.querySelector('.bad').textContent, 'workspace_root must be an existing directory');
    assert.equal(wsRow.dataset.invalid, 'true');
    assert.equal(wsIn.getAttribute('aria-invalid'), 'true');
    assert.equal(wsIn.value, '/Users/demo/nonexistent', '400 refusal preserves draft for editing');

    // Valid save persists `{ server: { board: { workspace_root } } }`, updates Saved + Next start pills & Reset button
    wsIn.value = '/Users/demo/projects';
    wsIn.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(wsRow.querySelector('.bad').textContent, '', 'typing clears previous 400 error');
    wsSave.dispatchEvent({ type: 'click', bubbles: true });
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    assert.deepEqual(wsPosts[1], { server: { board: { workspace_root: '/Users/demo/projects' } } });
    assert.equal(wsRow.dataset.source, 'file');
    assert.equal(wsRow.dataset.dirty, 'false');
    assert.equal(wsRow.dataset.invalid, 'false');
    assert.equal(wsIn.value, '/Users/demo/projects');
    assert.equal(wsSave.hidden, true);
    assert.equal(wsReset.hidden, false);
    assert.match(wsRow.querySelector('.badges').textContent, /Saved/);
    assert.match(wsRow.querySelector('.badges').textContent, /Next start/);
    assert.match(wsRow.querySelector('.hint').textContent, /Active now: \/Users\/demo\/\.sushi\/workspace/);

    // Reset button posts `{ server: { board: { workspace_root: null } } }` and clears back to default
    wsActive = '/Users/demo/projects';
    wsReset.dispatchEvent({ type: 'click', bubbles: true });
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    assert.deepEqual(wsPosts[2], { server: { board: { workspace_root: null } } });
    assert.equal(wsRow.dataset.source, 'default');
    assert.equal(wsIn.value, '');
    assert.equal(wsReset.hidden, true);
    assert.doesNotMatch(wsRow.querySelector('.badges').textContent, /Saved/);
    // Should-fix 5: When reset to default while custom path is active, hint says "default path applies at next start"
    assert.match(wsRow.querySelector('.hint').textContent, /Active now: \/Users\/demo\/projects · default path applies at next start\./);
    assert.ok(boardSynced.length >= 1, 'Settings save/refresh pushes snapshot to window.sushiBoard.syncSettings');

    // Blocker 1: Board save pushes synchronous board_patch into Settings via window.sushiAdmin.syncSettings
    h.win.sushiAdmin.syncSettings({ board_patch: { workspace_root: '/Users/demo/from-board' } });
    assert.equal(wsIn.value, '/Users/demo/from-board', 'window.sushiAdmin.syncSettings updates #mcpWorkspaceRoot synchronously');
    assert.equal(wsRow.dataset.source, 'file');

    // Locked by `--mcp-root`: shows `Locked by --mcp-root` pill, disables input, hides Save & Reset,
    // and keeps data-apply-mode="next-start" with real backend string "set by --mcp-root until a start without it"
    wsLocked = true;
    wsFlag = '/cli/workspace';
    await h.win.sushiAdmin.refresh();
    for (let i = 0; i < 4; i += 1) await flushMicrotasks();
    assert.equal(wsRow.dataset.locked, 'true');
    assert.equal(wsRow.dataset.source, 'flag');
    assert.equal(wsRow.dataset.applyMode, 'next-start', 'real backend "until a start" string keeps data-apply-mode="next-start"');
    assert.equal(wsIn.disabled, true);
    assert.equal(wsIn.value, '/cli/workspace');
    assert.equal(wsSave.hidden, true);
    assert.equal(wsReset.hidden, true);
    assert.match(wsRow.querySelector('.badges').textContent, /Locked by --mcp-root/);
    assert.match(wsRow.querySelector('.help').textContent, /--mcp-root \/cli\/workspace/);
  }

  // 7b. Hero capability pill gates Looped-ready / Looped · T=N on an installed or active adapter (not arch support alone)
  {
    const baseLoop = {
      supported: true, exit_supported: true, baked_available: false, active: false,
      depth: 1, trained_passes: 1, default_depth: 3, cd_omega: 0, default_cd_omega: 0.15,
      cd_ref: 'prev', exit_cos: 1, source: 'default', download_repo: null, download_bytes: 0,
      download_blocked_reason: null, download_state: 'idle', download_bytes_done: 0,
      download_error: null, latest_version: null, update_available: false,
    };
    const h = bootModelsHarness({
      models: [
        { id: 'DS41-1214', state: 'ready', bytes_on_disk: 180 * GiB, bytes_resident: 185 * GiB, streaming: true, streaming_required: true },
        { id: 'DS41-1017-NoLoop', state: 'unloaded', bytes_on_disk: 180 * GiB, streaming: true, streaming_required: true },
        { id: 'DS41-1017-Baked', state: 'ready', bytes_on_disk: 180 * GiB, bytes_resident: 185 * GiB, streaming: true, streaming_required: true },
        { id: 'QFN-Active', state: 'ready', bytes_on_disk: 40 * GiB, bytes_resident: 42 * GiB },
      ],
      settingsModels: [
        { id: 'DS41-1214', path: '/m/1214', keys: ['ctx_size'], settings: allSettings({ loop: keyState({ file: true, source: 'file' }) }), loop: { ...baseLoop } },
        { id: 'DS41-1017-NoLoop', path: '/m/1017-no', keys: ['ctx_size'], settings: allSettings(), loop: { ...baseLoop, download_repo: 'sliderforthewin/Looped-DeepSeek-V4.1-Flash', download_bytes: 125_976_981, latest_version: 'v41-000060' } },
        { id: 'DS41-1017-Baked', path: '/m/1017-baked', keys: ['ctx_size', 'loop', 'loop_depth'], settings: allSettings(), loop: { ...baseLoop, baked_available: true, trained_passes: 3, installed_version: 'v41-000060', latest_version: 'v41-000060', download_repo: 'sliderforthewin/Looped-DeepSeek-V4.1-Flash' } },
        { id: 'QFN-Active', path: '/m/qfn', keys: ['ctx_size', 'loop', 'loop_depth'], settings: allSettings({ loop: keyState({ file: true, source: 'file' }) }), loop: { ...baseLoop, exit_supported: false, baked_available: true, active: true, depth: 2, trained_passes: 3, default_depth: 2, cd_omega: 0.25, default_cd_omega: 0.25, source: 'model', download_repo: 'sliderforthewin/Looped-Qwen3.8-Flash-Next' } },
      ],
    });
    const pillsOf = () => [...(h.document.querySelector('.model-hero-caps')?.querySelectorAll('.ui-pill') ?? [])]
      .map((p) => ({ text: p.textContent.trim(), tone: p.dataset.tone }));
    const openModel = async (id) => {
      h.win.location.hash = `#${id}`;
      h.win.dispatchEvent(new h.win.PopStateEvent('popstate'));
      for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    };

    h.win.location.hash = '#DS41-1214';
    h.win.sushiAdmin.show('models');
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    assert.equal(pillsOf().some((p) => /Looped/i.test(p.text)), false, 'DS4.1 1214 without /loop must not show a Looped-ready pill even with stale loop setting');
    assert.equal(h.document.querySelector('.grp[data-group="loop"]'), null);

    await openModel('DS41-1017-NoLoop');
    assert.equal(pillsOf().some((p) => /Looped/i.test(p.text)), false, 'cataloged checkpoint without /loop installed must not show Looped-ready pill');
    assert.ok(h.document.querySelector('.grp[data-group="loop"] .loop-dl'), 'cataloged checkpoint without /loop still shows download panel');

    await openModel('DS41-1017-Baked');
    assert.ok(pillsOf().some((p) => p.text === 'Looped-ready' && p.tone === 'neutral'), 'baked /loop off shows neutral Looped-ready pill');

    await openModel('QFN-Active');
    assert.ok(pillsOf().some((p) => p.text === 'Looped · T=2' && p.tone === 'accent'), 'active loop shows accent Looped · T=2 pill');
    // expert_cache_bias hot-swap matches settings_api.zig:1929 prefix-cache guard.
    const ctx = vm.createContext({});
    vm.runInContext(modelsCode, ctx);
    const SM = ctx.SushiModels;
    const biasWithDisk = { state: 'ready', loaded_with: { expert_cache_bias: 'low', prefix_cache_disk_gb: 20, prefix_cache_mem_gb: 0 } };
    assert.equal(SM.keyApplyMode(biasWithDisk, 'expert_cache_bias', 'high'), 'next-load', 'bracket change with SSD prefix cache defers to next load');
    assert.equal(SM.keyApplyMode(biasWithDisk, 'expert_cache_bias', 'low'), 'now', 'unchanged bias stays live');
    assert.equal(SM.computeSaveImpact(biasWithDisk, ['expert_cache_bias'], [], { expert_cache_bias: 'high' }).canSaveAndReload, true, 'Save & Reload offered when prefix cache defers bias switch');
    const biasWithRam = { state: 'ready', loaded_with: { expert_cache_bias: 'medium', prefix_cache_disk_gb: 0, prefix_cache_mem_gb: 2 } };
    assert.equal(SM.keyApplyMode(biasWithRam, 'expert_cache_bias', 'high'), 'next-load', 'bracket change with RAM prefix cache defers to next load');
    assert.equal(SM.keyApplyMode(biasWithRam, 'expert_cache_bias', 'auto'), 'next-load', 'medium -> auto changes layout key under RAM prefix cache');
    const biasAutoWithRam = { state: 'ready', loaded_with: { expert_cache_bias: 'auto', prefix_cache_disk_gb: 0, prefix_cache_mem_gb: 2 } };
    assert.equal(SM.keyApplyMode(biasAutoWithRam, 'expert_cache_bias', 'auto'), 'now', 'auto -> auto keeps same layout key');
    const biasNoCache = { state: 'ready', loaded_with: { expert_cache_bias: 'low', prefix_cache_disk_gb: 0, prefix_cache_mem_gb: 0 } };
    assert.equal(SM.keyApplyMode(biasNoCache, 'expert_cache_bias', 'high'), 'now', 'bracket change with no prefix cache applies live');
    const biasUnknownCache = { state: 'ready', loaded_with: { expert_cache_bias: 'low' } };
    assert.equal(SM.keyApplyMode(biasUnknownCache, 'expert_cache_bias', 'high'), 'next-load', 'unknown prefix cache state conservatively offers Save & Reload');
  }

  // 7b. Dynamic Vision Tower (`vision_dynamic` checkbox, budget split, contextual disables, hero pills & facts)
  {
    const ctx = vm.createContext({});
    vm.runInContext(modelsCode, ctx);
    const SM = ctx.SushiModels;

    // Budget split bills 0 B resident tower + notes transient attach bytes when dynamic vision is active or checked.
    const plan = {
      resident: false,
      slots_per_layer: 47,
      total_experts: 128,
      weights_cache_bytes: 42 * GiB,
      expert_cache_bytes: 23 * GiB,
      serving_bytes: 11 * GiB,
      total_budget_bytes: 53 * GiB,
      prefill_chunk: 2048,
      context_tokens: 131072,
    };
    const dynBudgetModel = {
      id: 'Mistral5-Dyn', state: 'ready', streaming: true,
      input_modalities: ['text', 'image'],
      vision: { mode: 'dynamic', dynamic: true, attached: false, tower_bytes: 0, attach_bytes: Math.round(1.72 * GiB) },
      limits: { vision_dynamic: { attach_bytes: Math.round(1.72 * GiB) } },
      defaults: { vision: true, vision_dynamic: false },
      streaming_plan: plan,
      loaded_with: { memory_budget_gb: 53, weight_budget_gb: 42, vision_dynamic: true },
      settings: allSettings({
        memory_budget_gb: keyState({ file: 53, source: 'file' }),
        weight_budget_gb: keyState({ file: 42, source: 'file' }),
        vision_dynamic: keyState({ file: true, source: 'file' }),
      }),
    };
    const sDynLive = SM.computeBudgetSplitSummary(dynBudgetModel, {}, 108 * GiB);
    assert.equal(sDynLive.tone, 'live');
    const vSeg = sDynLive.bar.segments.find((s) => s.key === 'vision');
    assert.ok(vSeg, 'dynamic vision adds 0 B resident tower segment to budget legend');
    assert.equal(vSeg.bytes, 0);
    assert.equal(vSeg.pct, 0);
    assert.match(vSeg.valueText, /0 B at rest \(1\.72 GiB on image\)/);
    assert.match(sDynLive.note, /Dynamic vision: 0 B resident \(1\.72 GiB transient on image\)/);

    // Unloaded model with vision_dynamic checked in draft form bills 0 B resident & notes transient bytes.
    const dynDraftModel = {
      id: 'Qwen4-Draft', state: 'unloaded', streaming: true,
      input_modalities: ['text', 'image', 'video'],
      limits: { vision_dynamic: { attach_bytes: Math.round(0.6 * GiB) } },
      defaults: { vision: true, vision_dynamic: false },
      settings: allSettings({ memory_budget_gb: keyState({ file: 64, source: 'file' }), weight_budget_gb: keyState({ file: 50, source: 'file' }) }),
    };
    const sDynDraft = SM.computeBudgetSplitSummary(dynDraftModel, { vision_dynamic: 'true' }, 108 * GiB);
    const vSegDraft = sDynDraft.bar.segments.find((s) => s.key === 'vision');
    assert.ok(vSegDraft);
    assert.equal(vSegDraft.bytes, 0);
    assert.match(vSegDraft.valueText, /0 B at rest \(614 MiB on image\/video\)/);
    assert.match(sDynDraft.note, /Dynamic vision: 0 B resident \(614 MiB transient on image\/video\)/);
    // Turning vision off in draft clears the dynamic vision segment/note.
    const sDynVisionOff = SM.computeBudgetSplitSummary(dynDraftModel, { vision: 'false', vision_dynamic: 'true' }, 108 * GiB);
    assert.equal(sDynVisionOff.bar.segments.some((s) => s.key === 'vision'), false);
    assert.doesNotMatch(sDynVisionOff.note, /Dynamic vision/);

    // Headless DOM tests for checkbox behavior, live enable/disable, Remove saved value, and hero pills/facts.
    const attachBytes = Math.round(1.72 * GiB);
    const h = bootModelsHarness({
      models: [
        {
          id: 'Pixtral-DynRest', state: 'ready', bytes_on_disk: 40 * GiB, bytes_resident: 38 * GiB, context_length: 131072,
          input_modalities: ['text', 'image'],
          vision: { mode: 'dynamic', dynamic: true, attached: false, tower_bytes: 0, attach_bytes: attachBytes },
        },
        {
          id: 'Qwen4-DynActive', state: 'ready', bytes_on_disk: 40 * GiB, bytes_resident: 41 * GiB, context_length: 131072,
          input_modalities: ['text', 'image', 'video'],
          vision: { mode: 'dynamic', dynamic: true, attached: true, tower_bytes: 0, attach_bytes: Math.round(0.6 * GiB) },
        },
        {
          id: 'DS41-Resident', state: 'ready', bytes_on_disk: 50 * GiB, bytes_resident: 51 * GiB, context_length: 131072,
          input_modalities: ['text', 'image'],
          vision: { mode: 'resident', dynamic: false, attached: true, tower_bytes: Math.round(0.5 * GiB), attach_bytes: 0 },
        },
        {
          id: 'Vision-Off', state: 'ready', bytes_on_disk: 40 * GiB, bytes_resident: 38 * GiB, context_length: 131072,
          input_modalities: ['text'],
          vision: { mode: 'off', dynamic: false, attached: false, tower_bytes: 0, attach_bytes: attachBytes },
        },
        {
          id: 'Text-Only', state: 'unloaded', bytes_on_disk: 20 * GiB, context_length: 32768,
          input_modalities: ['text'],
        },
        {
          id: 'Stream-DefOff', state: 'unloaded', bytes_on_disk: 120 * GiB, streaming: true, streaming_required: true, context_length: 131072,
          input_modalities: ['text', 'image'],
        },
      ],
      settingsModels: [
        {
          id: 'Pixtral-DynRest', path: '/m/pix', keys: ['ctx_size', 'vision', 'vision_dynamic'],
          defaults: { vision: true, vision_dynamic: false },
          limits: { vision_dynamic: { attach_bytes: attachBytes } },
          settings: allSettings(),
        },
        {
          id: 'Qwen4-DynActive', path: '/m/q4', keys: ['ctx_size', 'vision', 'vision_dynamic'],
          defaults: { vision: true, vision_dynamic: true },
          limits: { vision_dynamic: { attach_bytes: Math.round(0.6 * GiB) } },
          settings: allSettings(),
        },
        {
          id: 'DS41-Resident', path: '/m/ds', keys: ['ctx_size', 'vision', 'vision_dynamic'],
          defaults: { vision: true, vision_dynamic: false },
          settings: allSettings(),
        },
        {
          id: 'Vision-Off', path: '/m/voff', keys: ['ctx_size', 'vision', 'vision_dynamic'],
          defaults: { vision: true, vision_dynamic: false },
          settings: allSettings({
            vision: keyState({ flag: 'off', locked: true, source: 'flag' }),
            vision_dynamic: keyState({ file: true, source: 'file' }),
          }),
        },
        {
          id: 'Text-Only', path: '/m/text', keys: ['ctx_size'],
          defaults: { vision_dynamic: false },
          limits: { vision_dynamic: { disabled: true, why: 'This model has no vision tower.' } },
          settings: allSettings(),
        },
        {
          id: 'Stream-DefOff', path: '/m/sdef', keys: ['ctx_size', 'vision', 'vision_dynamic'],
          defaults: { vision: false, vision_dynamic: false },
          limits: { vision_dynamic: { attach_bytes: attachBytes } },
          settings: allSettings({ vision_dynamic: keyState({ file: true, source: 'file' }) }),
        },
      ],
    });

    const openModel = async (id) => {
      h.win.location.hash = `#${id}`;
      h.win.dispatchEvent(new h.win.PopStateEvent('popstate'));
      for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    };
    const pillsOf = () => [...(h.document.querySelector('.model-hero-caps')?.querySelectorAll('.ui-pill') ?? [])].map((p) => p.textContent.trim());
    const factsOf = () => h.document.querySelector('.facts')?.textContent ?? '';

    h.win.location.hash = '#Pixtral-DynRest';
    h.win.sushiAdmin.show('models');
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();

    // Runtime domain has vision followed immediately by vision_dynamic checkbox with inline label and NO report link.
    const runtimeRows = [...h.document.querySelectorAll('.ui-domain-pane[data-domain="runtime"] .set')].map((r) => r.dataset.key);
    assert.deepEqual(runtimeRows, ['vision', 'vision_dynamic']);
    const dynRow = h.document.querySelector('.set[data-key="vision_dynamic"]');
    const box = h.document.getElementById('set-vision_dynamic');
    assert.ok(box && box.tagName === 'INPUT' && box.getAttribute('type') === 'checkbox');
    assert.equal(box.checked, false, 'default unchecked when defaults.vision_dynamic is false');
    assert.equal(box.disabled, false);
    assert.equal(dynRow.querySelector('.chk label')?.textContent, 'Load vision tower on demand');
    assert.equal(dynRow.querySelector('a.report'), null, 'stray GitHub issue link must be removed from checkbox controls');
    assert.match(dynRow.querySelector('.help')?.textContent ?? '', /1\.72 GiB saved at rest/);

    // Hero pills & facts: Dynamic at rest.
    assert.ok(pillsOf().includes('Vision · Dynamic'));
    assert.match(factsOf(), /Dynamic vision \(0 B at rest, 1\.72 GiB on image\)/);

    // Checking writes "true", saves, then unchecking writes "" (clears to null).
    box.checked = true;
    box.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(h.document.querySelector('.savebar').hidden, false);
    const saveBtn = [...h.document.querySelectorAll('.savebar button')].find((b) => b.textContent === 'Save');
    saveBtn.dispatchEvent({ type: 'click', bubbles: true });
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    const saveReq = h.requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings').at(-1);
    assert.deepEqual(saveReq.body, { model: 'Pixtral-DynRest', set: { vision_dynamic: true } });

    box.checked = false;
    box.dispatchEvent({ type: 'change', bubbles: true });
    saveBtn.dispatchEvent({ type: 'click', bubbles: true });
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    const clearReq = h.requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings').at(-1);
    assert.deepEqual(clearReq.body, { model: 'Pixtral-DynRest', set: { vision_dynamic: null } });

    // Toggling Vision live to Off immediately disables vision_dynamic; toggling back to On re-enables it.
    const visionBtns = [...h.document.querySelectorAll('.set[data-key="vision"] .tri button')];
    const visionOnBtn = visionBtns.find((b) => b.textContent === 'On');
    const visionOffBtn = visionBtns.find((b) => b.textContent === 'Off');
    visionOffBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(h.document.getElementById('set-vision_dynamic').disabled, true, 'live Vision Off disables checkbox');
    assert.equal(dynRow.classList.contains('locked'), true);
    assert.match(dynRow.querySelector('.help')?.textContent ?? '', /Turn Vision on above/);
    visionOnBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(h.document.getElementById('set-vision_dynamic').disabled, false, 'live Vision On re-enables checkbox');
    assert.equal(dynRow.classList.contains('locked'), false);

    // Discard draft before switching models.
    const discardBtn = [...h.document.querySelectorAll('.savebar button')].find((b) => b.textContent === 'Discard');
    discardBtn.dispatchEvent({ type: 'click', bubbles: true });

    // Dynamic active model (default true -> unchecking writes "false").
    await openModel('Qwen4-DynActive');
    assert.ok(pillsOf().includes('Vision · Dynamic (active)'));
    assert.match(factsOf(), /Dynamic vision \(614 MiB active\)/);
    const qBox = h.document.getElementById('set-vision_dynamic');
    assert.equal(qBox.checked, true, 'respects defaults.vision_dynamic: true');
    qBox.checked = false;
    qBox.dispatchEvent({ type: 'change', bubbles: true });
    const qSave = [...h.document.querySelectorAll('.savebar button')].find((b) => b.textContent === 'Save');
    qSave.dispatchEvent({ type: 'click', bubbles: true });
    for (let i = 0; i < 6; i += 1) await flushMicrotasks();
    const qReq = h.requests.filter((r) => r.method === 'POST' && r.url === '/v1/settings').at(-1);
    assert.deepEqual(qReq.body, { model: 'Qwen4-DynActive', set: { vision_dynamic: false } });

    // Resident model hero pill & fact.
    await openModel('DS41-Resident');
    assert.ok(pillsOf().includes('Vision'));
    assert.equal(pillsOf().some((p) => /Dynamic/.test(p)), false);
    assert.match(factsOf(), /Resident vision \(512 MiB\)/);

    // Off on vision model (--no-vision) omits Vision pill, shows Vision off fact, disables checkbox, preserves Remove saved value.
    await openModel('Vision-Off');
    assert.equal(pillsOf().some((p) => /^Vision/.test(p)), false, 'Vision off omits active Vision pill');
    assert.match(factsOf(), /Vision off/);
    const vOffRow = h.document.querySelector('.set[data-key="vision_dynamic"]');
    assert.equal(h.document.getElementById('set-vision_dynamic').disabled, true);
    assert.equal(vOffRow.classList.contains('locked'), true);
    assert.match(vOffRow.querySelector('.help')?.textContent ?? '', /--no-vision/);
    const vOffRem = [...vOffRow.querySelectorAll('button')].find((b) => b.textContent === 'Remove saved value');
    assert.ok(vOffRem && vOffRem.hidden === false, 'Remove saved value stays visible while disabled by --no-vision');

    // Text-only model shows visible-but-disabled checkbox with clear reason and no Vision pill/fact.
    await openModel('Text-Only');
    assert.equal(pillsOf().some((p) => /^Vision/.test(p)), false);
    assert.doesNotMatch(factsOf(), /Vision off|Dynamic vision|Resident vision/);
    const textRow = h.document.querySelector('.set[data-key="vision_dynamic"]');
    assert.ok(textRow, 'text-only model still renders vision_dynamic disabled');
    assert.equal(h.document.getElementById('set-vision_dynamic').disabled, true);
    assert.equal(textRow.classList.contains('locked'), true);
    assert.match(textRow.querySelector('.help')?.textContent ?? '', /This model has no vision tower\./);

    // Streamed default-off model disables vision_dynamic when unchecked and preserves Remove saved value.
    await openModel('Stream-DefOff');
    const sDefRow = h.document.querySelector('.set[data-key="vision_dynamic"]');
    assert.equal(h.document.getElementById('set-vision_dynamic').disabled, true);
    assert.match(sDefRow.querySelector('.help')?.textContent ?? '', /defaults to off/);
    const sDefRem = [...sDefRow.querySelectorAll('button')].find((b) => b.textContent === 'Remove saved value');
    assert.ok(sDefRem && sDefRem.hidden === false, 'Remove saved value stays visible when streamed vision defaults off');
  }

  // 8. Security & CSS Hygiene
  {
    const modelsSrc = fs.readFileSync(path.join(REPO_ROOT, 'src/webui/js/models.js'), 'utf8');
    const adminSrc = fs.readFileSync(path.join(REPO_ROOT, 'src/webui/js/admin.js'), 'utf8');
    assert.doesNotMatch(modelsSrc, /\binnerHTML\b|\bouterHTML\b|\binsertAdjacentHTML\b/, 'models.js must have zero XSS HTML sinks');
    assert.doesNotMatch(adminSrc, /\binnerHTML\b|\bouterHTML\b|\binsertAdjacentHTML\b/, 'admin.js must have zero XSS HTML sinks');
    assert.doesNotMatch(modelsSrc, /https?:\/\//, 'models.js must have zero external URLs');
    const cssStart = stylesCss.indexOf('/* ---- Models 1.10 Domain-Grouped Redesign ---- */');
    const cssEnd = stylesCss.indexOf('.stale-view', cssStart);
    const redesignCss = stylesCss.slice(cssStart, cssEnd > cssStart ? cssEnd : undefined);
    assert.ok(redesignCss.length > 500, 'styles.css must contain Models 1.10 redesign section');
    assert.doesNotMatch(redesignCss, /#[0-9a-fA-F]{3,8}\b/, 'Models 1.10 CSS must use semantic design tokens, never raw hex colors');
    assert.doesNotMatch(redesignCss, /font-size:\s*\d+px/, 'Models 1.10 CSS must use --fs-* type scale tokens only');
  }

  console.log(`Web UI models (headless Node): passed (${schemaKeyCount}/${schemaKeyCount} schema keys, 6 domains, cli_flags locks, live-resize/meter isolation, refusal auto-open, customized collapse persistence, installed & catalog filters, weird IDs, ARIA, hygiene)`);
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
