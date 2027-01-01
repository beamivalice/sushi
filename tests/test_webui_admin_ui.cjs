// sushi-test: tier=hermetic needs=node,playwright
// The Models and Settings tabs in a real headless browser against a stubbed server: no sushi server, no model.
// Needs Playwright with a Chromium build (global or local install); skips without one.
const fs = require('node:fs');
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

const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const html = assembleWebuiHtml();
const ORIGIN = 'http://sushi.test';
const GiB = 2 ** 30;
const KEYS = [
  { name: 'ctx_size', type: 'int', min: 1, max: 4294967295 }, { name: 'kv_quant', type: 'choice', choices: ['off', '4', '6', '8'] },
  { name: 'engram_cache_rows', type: 'choice', choices: ['off', '256K', '512K', '1M', '2M', '4M', '8M', '16M'] },
  { name: 'engram_resident_scales', type: 'bool' },
  { name: 'mtp', type: 'bool' },
  { name: 'memory_budget_gb', type: 'number', min: 0.1, max: 512, max_decimals: 1 },
  { name: 'weight_budget_gb', type: 'number', min: 0.1, max: 512, max_decimals: 1 },
  { name: 'ssd_budget_gb', type: 'int', min: 1, max: 512 }, { name: 'ssd_prefetch', type: 'choice', choices: ['auto'], min: 0, max: 100, allow_int: true },
  { name: 'preserve_thinking', type: 'bool' }, { name: 'vision', type: 'bool' }, { name: 'vision_dynamic', type: 'bool' },
  { name: 'max_tokens', type: 'int', min: 1, max: 4294967295 },
  { name: 'temperature', type: 'number', min: 0, max: 2, reaches_load: false },
  { name: 'top_p', type: 'number', min: 0, max: 1, min_exclusive: true, reaches_load: false },
  { name: 'top_k', type: 'int', min: 0, max: 1000, reaches_load: false },
  { name: 'yarn_factor', type: 'choice', choices: ['1', '2', '4'] },
  { name: 'expert_cache_bias', type: 'choice', choices: ['off', 'low', 'medium', 'high', 'max', 'auto'], min: 0, max: 2 },
  { name: 'prefill_chunk_max', type: 'choice', choices: ['512', '1024', '2048', '4096', '8192', '16384'] },
  { name: 'prefill_chunk_min', type: 'choice', choices: ['512', '1024', '2048', '4096', '8192', '16384'] },
  { name: 'max_concurrent', type: 'int', min: 1, max: 32 }, { name: 'max_kv_tokens', type: 'int', min: 0, max: 4294967295 },
  { name: 'prefix_cache_disk_gb', type: 'int', min: 0, max: 1048576 },
  { name: 'prefix_cache_mem_gb', type: 'number', min: 0, max: 512, max_decimals: 1 },
  { name: 'loop', type: 'bool' },
  { name: 'loop_depth', type: 'int', min: 1, max: 8 },
  { name: 'loop_cd_omega', type: 'number', min: 0, max: 4 },
  { name: 'loop_cd_ref', type: 'choice', choices: ['prev', 'first'] },
  { name: 'loop_exit_cos', type: 'number', min: 0.95, max: 1, max_decimals: 3 },
];
const keyState = (extra = {}) => ({ file: null, flag: null, source: 'default', locked: false, ...extra });
const BASE_KEYS = ['ctx_size', 'kv_quant', 'mtp', 'preserve_thinking', 'max_tokens', 'max_concurrent'];
const allKeys = (over = {}) => Object.fromEntries(KEYS.map((k) => [k.name, over[k.name] ?? keyState()]));

// A stub server: its state lives here in node, every call is recorded, and a test can hold a response back.
function makeServer(opts = {}) {
  const calls = [];
  const gates = {};
  const state = {
    gpuLimit: { total_ram_bytes: 48 * GiB, iogpu_mb: 40960, global_user_wire_bytes: 40960 * 2 ** 20, user_wire_bytes: 38 * GiB, in_use_mb: 40960, standard_mb: 45056, command: 'sudo sysctl iogpu.wired_limit_mb=45056 vm.global_user_wire_limit=47244640256 vm.user_wire_limit=47244640256', applies: 'run it in Terminal, then restart sushi' },
    folders: { '/h/.sushi/models': ['beamster'], '/h/.sushi': ['models'], '/Volumes/ssd': ['models', 'other'], '/Volumes/ssd/models': [] }, denied: {}, browseRefused: false,
    failSettings: 0, loadDelay: null, settingsDelay: [], loadFails: false, down: false, hooks: {},
    models: [
      { id: 'Qwen-A', state: 'ready', bytes_on_disk: 38 * GiB, bytes_resident: 40 * GiB, context_length: 262144, input_modalities: ['text', 'image'], keys: [...BASE_KEYS, 'vision'], settings: allKeys({ ctx_size: keyState({ file: 65536, source: 'file' }), kv_quant: keyState({ flag: '8', source: 'flag', locked: true }) }) },
      { id: 'GLM-B', state: 'unloaded', bytes_on_disk: 61 * GiB, context_length: 131072, input_modalities: ['text'], keys: BASE_KEYS, settings: allKeys({ kv_quant: keyState({ file: 'off', source: 'file' }) }) },
      { id: 'Deep-C', state: 'unloaded', bytes_on_disk: 96 * GiB, bytes_linked: 40 * GiB, pack_update: { current: '1.0', latest: '2.0', command: 'sushi pull deepseek-v4.1-flash', repo: 'beamster/Deep-Sushi' }, streaming: true, context_length: 131072, input_modalities: ['text'], keys: [...BASE_KEYS, 'memory_budget_gb', 'ssd_budget_gb', 'ssd_prefetch'], settings: allKeys() },
      { id: 'Broke-D', state: 'error_state', bytes_on_disk: 20 * GiB, context_length: 8192, input_modalities: ['text'], keys: BASE_KEYS, settings: allKeys() },
    ],
    server: {
      models_dir: { default: '/h/.sushi/models', boot_roots: ['/models'], file: null, flag: '', source: 'default', locked: !!opts.dirLocked, applies: 'models are rescanned at once' },
      prefix_cache_disk_gb: { file: 100, flag: null, source: 'file', locked: false, effective_bytes: 100 * GiB, ask_bytes: 100 * GiB, applies: 'a running tier takes a new size at once and evicts down to it; 0 (off) and removing the key apply at the next load' },
      prefix_cache_mem_gb: { file: null, flag: null, source: 'default', locked: false, ask_bytes: 0, default_bytes: 0, min: 0, max: 512, max_decimals: 1, applies: "applies at each model's next load; a model's own value outranks it" },
      update_check: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
      pack_update_check: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
      skip_mem_preflight: { file: null, flag: null, default: false, source: 'default', locked: false, applies: 'applies at once' },
      continue_after_thought: { file: null, flag: null, default: true, source: 'default', locked: false, applies: 'applies at once' },
      hf_cache: { file: null, flag: null, path: '/h/.cache/huggingface/hub', default: false, source: 'default', locked: false, applies: 'models are rescanned at once' },
      port: { file: null, flag: null, default: 12345, source: 'default', locked: false, applies: 'the next start; a running server keeps its port' },
      wired_margin_gib: { file: null, flag: null, default: 0, min: 0, max: 32, source: 'default', locked: false, applies: 'applies at once: the next request and the next load use it' },
      max_concurrent: { file: null, flag: null, default: 1, min: 1, max: 32, source: 'default', locked: false, applies: "applies to each model's next load; a model's own value outranks it" },
      ban_script: { file: null, flag: null, default: 'off', choices: ['off', 'cjk'], source: 'default', locked: false, applies: "applies at each model's next load" },
      kv_offload: { file: null, flag: null, default: 'off', choices: ['off', 'on'], source: 'default', locked: false, applies: "applies at each model's next load; a running offload keeps its slab pool and directory" },
      max_request_mb: { file: null, default: 128, min: 1, max: 1024, source: 'default', locked: false, applies: 'applies at once to new requests; uploads already in progress keep their limit' },
    },
    cache: {
      root: '/h/.sushi/kv-cache', volume: { free_bytes: 1399 * GiB, total_bytes: 3722 * GiB }, total_bytes: 71.5 * GiB,
      namespaces: [
        { id: 'aaaaaaaa11111111', bytes: Math.round(41.2 * GiB), entries: 37, newest_mtime: Date.now() / 1000 - 2 * 86400, model: 'Qwen-A', stale: false, held_by_other_process: false, tier: { used_bytes: 41 * GiB, cap_bytes: 100 * GiB, entries: 37, written_bytes: 5 * GiB } },
        { id: 'bbbbbbbb22222222', bytes: Math.round(22.1 * GiB), entries: 9, newest_mtime: Date.now() / 1000 - 3 * 86400, model: null, stale: true, held_by_other_process: false, tier: null },
        { id: 'cccccccc33333333', bytes: Math.round(8.2 * GiB), entries: 3, newest_mtime: Date.now() / 1000 - 7200, model: null, stale: false, held_by_other_process: true, tier: null },
      ],
    },
  };
  const modelsBody = () => ({ data: state.models.map((m) => ({ id: m.id, object: 'model', loaded: m.state === 'ready', state: m.state === 'error_state' ? 'error' : m.state, bytes_resident: m.bytes_resident ?? 0, bytes_on_disk: m.bytes_on_disk, bytes_total: m.bytes_total, bytes_linked: m.bytes_linked ?? 0, streaming: !!m.streaming, streaming_required: !!m.streaming_required, ...(m.error ? { error: m.error } : {}), ...(m.weight_budget_gb != null ? { weight_budget_gb: m.weight_budget_gb } : {}), ssd_budget_gb: m.ssd_budget_gb, context_length: m.context_length, input_modalities: m.input_modalities, ...(m.vision ? { vision: m.vision } : {}), capabilities: ['chat'], meta: { architecture: 'qwen4_exp', quantization: '2.75-bit', ...(m.pack_update ? { pack_update: m.pack_update } : {}), ...(m.loop ? { loop: m.loop } : {}) } })) });
  const settingsBody = () => ({ file: '/h/.sushi/model-settings.json', applies: 'next load of the model', model_keys: KEYS, server: state.server, gpu_limit: state.gpuLimit,
    models: state.models.map((m) => ({ id: m.id, path: `/models/${m.id}`, state: m.state, from_hf_cache: Boolean(m.from_hf_cache), bytes_on_disk: m.bytes_on_disk, settings: m.settings, keys: m.keys, loaded_with: m.loaded_with ?? null, ...(m.streaming_plan ? { streaming_plan: m.streaming_plan } : {}), kv_offload: m.kv_offload, rope: m.rope ?? null, defaults: m.defaults ?? null, ...(m.loop ? { loop: m.loop } : {}), ...(m.limits ? { limits: m.limits } : {}) })) });
  if (opts.limits) {
    state.models[0].limits = { ctx_size: { max: 131072, why: "This model's context window is 131072 tokens." }, kv_quant: { choices: ['off', '8'], why: '4-bit and 6-bit need a different cache layout.' } };
    state.models[2].keys = ['ctx_size', 'mtp', 'memory_budget_gb', 'ssd_budget_gb', 'ssd_prefetch', 'vision'];
    state.models[2].limits = { kv_quant: { disabled: true, why: 'This model keeps no KV cache to quantize.' }, preserve_thinking: { disabled: true, why: 'No preserve-thinking switch in this chat template.' },
      mtp: { unset: ['memory_budget_gb', 'ssd_budget_gb'], why: 'A memory budget makes this model stream its experts, and its MTP head cannot run while they stream.' } };
  }
  const json = (body, status = 200) => ({ status, contentType: 'application/json', body: JSON.stringify(body) });
  const hold = (name) => new Promise((resolve) => { gates[name] = resolve; });
  async function handle(route) {
    const request = route.request(), url = new URL(request.url()), p = url.pathname, method = request.method();
    if (/^\/(chat|dashboard|models|settings|downloads)?$/.test(p)) return route.fulfill({ status: 200, contentType: 'text/html; charset=utf-8', body: html });
    const body = method === 'POST' ? JSON.parse(request.postData() || '{}') : null;
    calls.push({ path: p, method, body, auth: request.headers().authorization, query: url.search });
    if (state.down) return route.abort('failed');
    const hook = state.hooks[p];
    if (hook) { const answer = await hook(body, method, url); if (answer) return route.fulfill(answer); }
    switch (p) {
      case '/v1/models': return route.fulfill(json(modelsBody()));
      case '/v1/settings':
        if (method === 'POST') {
          const m = state.models.find((x) => x.id === body.model);
          if (opts.limits && body.set && 'max_concurrent' in body.set && body.set.max_concurrent !== null) return route.fulfill(json({ error: { message: 'max_concurrent is not supported by this model' } }, 400));
          for (const [k, v] of Object.entries(body.set ?? {})) if (m) m.settings[k] = keyState({ file: v, source: v === null ? 'default' : 'file' });
          if (body.server && 'models_dir' in body.server && body.server.models_dir !== null && !(body.server.models_dir in state.folders)) return route.fulfill(json({ error: { message: 'models_dir: no such folder' } }, 400));
          for (const [k, v] of Object.entries(body.server ?? {})) {
            state.server[k] = { ...state.server[k], file: v, source: v === null ? 'default' : 'file' };
            if (k === 'prefix_cache_disk_gb') state.server[k].effective_bytes = state.server[k].ask_bytes = (v ?? 20) * GiB;
            if (k === 'prefix_cache_mem_gb') state.server[k].ask_bytes = Math.round((v ?? 0) * GiB);
          }
          const cacheNote = body.server?.prefix_cache_disk_gb ? 'applied to the running tiers' : 'saved; applies at the next model load';
          return route.fulfill(json({ applied: Object.fromEntries(Object.keys(body.set ?? body.server ?? {}).map((k) => [k, k === 'prefix_cache_disk_gb' ? cacheNote : 'saved'])), model_loaded: m?.state === 'ready' }));
        }
        if (state.failSettings > 0) { state.failSettings -= 1; return route.fulfill({ status: 500, contentType: 'text/html', body: '<html><body><h1>Bad gateway</h1></body></html>' }); }
        { const answer = json(settingsBody()); if (state.settingsDelay.length) await state.settingsDelay.shift(); return route.fulfill(answer); }
      case '/v1/prefix-cache': return route.fulfill(json(state.cache));
      case '/v1/prefix-cache/clear': {
        if (body.scope === 'namespace') { const n = state.cache.namespaces.find((x) => x.id === body.id); state.cache.namespaces = state.cache.namespaces.filter((x) => x !== n); return route.fulfill(json({ stale_namespaces_removed: 1, stale_freed_bytes: n.bytes, skipped_live_namespaces: 0, refused_symlinks: 0 })); }
        if (body.scope === 'kvp') {
          const freed = state.cache.namespaces.filter((n) => !n.held_by_other_process).reduce((a, n) => a + (n.kvp_bytes || 0), 0);
          for (const n of state.cache.namespaces) {
            if (n.held_by_other_process) continue;
            n.bytes -= (n.kvp_bytes || 0);
            n.kvp_bytes = 0;
          }
          state.cache.total_bytes -= freed;
          state.cache.total_kvp_bytes = (state.cache.total_kvp_bytes || 0) - freed;
          return route.fulfill(json({ freed_bytes: freed }));
        }
        const freed = body.scope === 'stale' ? state.cache.namespaces.filter((n) => n.stale).reduce((a, n) => a + n.bytes, 0) : 123;
        if (body.scope === 'stale') state.cache.namespaces = state.cache.namespaces.filter((n) => !n.stale);
        return route.fulfill(json({ freed_bytes: freed }));
      }
      case '/v1/load-model': {
        if (state.loadDelay) await state.loadDelay;
        const m = state.models.find((x) => x.id === body.model);
        if (state.loadFails) return state.loadFails === 'tag' ? route.fulfill(json({ error: { message: 'Failed to load model: ExpertCacheTooSmall' } }, 500)) : route.fulfill(json({ error: { message: 'out of memory: needs 61 GiB' } }, 503));
        m.state = 'ready'; m.bytes_resident = m.bytes_on_disk;
        return route.fulfill(json({ ok: true }));
      }
      case '/v1/unload-model': { state.models.find((x) => x.id === body.model).state = 'unloaded'; return route.fulfill(json({ ok: true })); }
      case '/v1/models/rescan': return route.fulfill(json({ added: 2 }));
      case '/v1/models/delete': {
        if (state.deleteFails) {
          const msg = typeof state.deleteFails === 'string' ? state.deleteFails : 'The model is currently busy or loading: delete refused';
          return route.fulfill(json({ error: { message: msg } }, 409));
        }
        const idx = state.models.findIndex((x) => x.id === body.model);
        if (idx < 0) return route.fulfill(json({ error: { message: 'Unknown model id' } }, 404));
        const removed = state.models[idx];
        if (removed.from_hf_cache) return route.fulfill(json({ error: { message: 'Models discovered from the Hugging Face Hub cache are read-only and cannot be deleted here' } }, 403));
        state.models.splice(idx, 1);
        return route.fulfill(json({ deleted: true, id: removed.id, freed_bytes: removed.bytes_total ?? removed.bytes_on_disk ?? 0 }));
      }
      case '/props': {
        const mid = url.searchParams.get('model');
        const pm = mid ? state.models.find((x) => x.id === mid) : state.models.find((x) => x.state === 'ready');
        const loopProp = pm?.propsLoop ?? pm?.loop ?? { supported: false, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default' };
        return route.fulfill(json({ settings: { version: '9.9.9', mtp: {}, prefix_cache: {}, loop: loopProp }, memory: { available_bytes: 5e9, total_bytes: 128 * GiB }, batching: {} }));
      }
      case '/v1/tools': {
        if (!body?.browse) return route.fulfill(json({ edit_default: false }));
        if (state.browseRefused) return route.fulfill(json({ error: { message: "Tools require this Mac's chat page Origin and a loopback server bind" } }, 403));
        // As the server's realpath does, a trailing slash names the same folder.
        const root = (body.directory ?? '/h/.sushi/models').replace(/(.)\/+$/, '$1');
        if (root in state.denied) return route.fulfill(json({ error: { message: state.denied[root] } }, 400));
        if (!(root in state.folders)) return route.fulfill(json({ error: { message: 'no such folder' } }, 404));
        return route.fulfill(json({ root, parent: root.replace(/\/[^/]+$/, '') || '/', directories: state.folders[root], truncated: false }));
      }
      case '/v1/models/loop/download': {
        if (method !== 'POST') return route.fulfill(json({}, 405));
        const m = state.models.find((x) => x.id === body?.model);
        if (!m) return route.fulfill(json({ error: { message: 'Unknown model id' } }, 404));
        if (state.onLoopDownload) return route.fulfill(json(state.onLoopDownload(m, body), 202));
        if (m.loop) { m.loop.download_state = 'downloading'; m.loop.download_bytes_done = 0; m.loop.download_error = null; }
        return route.fulfill(json({ ok: true, started: true, update: !!body?.update, state: 'downloading', repo: m.loop?.download_repo ?? null, bytes: m.loop?.download_bytes ?? 0 }, 202));
      }
      case '/v1/models/loop/check': {
        if (method !== 'POST') return route.fulfill(json({}, 405));
        const m = body?.model ? state.models.find((x) => x.id === body.model) : null;
        if (state.onLoopCheck) return route.fulfill(json(state.onLoopCheck(m, body), 200));
        return route.fulfill(json({ ok: true, checked: true, update_available: !!m?.loop?.update_available, latest_version: m?.loop?.latest_version ?? null }, 200));
      }
      case '/metrics.json': case '/metrics': return route.fulfill(json({ error: { message: 'metrics off' } }, 503));
      default: return route.fulfill(json({}, 404));
    }
  }
  return { state, calls, handle, hold, gates, count: (p, method) => calls.filter((c) => c.path === p && (!method || c.method === method)).length };
}

async function open(browser, server, urlPath, { viewport = { width: 1440, height: 900 }, mode = 'compact', clock = true, scheme = 'dark', storage = {} } = {}) {
  const context = await browser.newContext({ viewport, colorScheme: scheme });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('dialog', (dialog) => { errors.push(`native dialog: ${dialog.message()}`); dialog.dismiss(); });
  await page.route(`${ORIGIN}/**`, server.handle);
  await page.addInitScript(([m, extra]) => { try { localStorage.setItem('sushi-ui-mode', m); for (const [k, v] of Object.entries(extra)) localStorage.setItem(k, v); } catch { /* storage off */ } }, [mode, storage]);
  if (clock) await page.clock.install();
  await page.goto(`${ORIGIN}${urlPath}`);
  return { page, context, errors };
}
const settle = async (page, ms = 0) => { if (ms) await page.clock.runFor(ms); await page.waitForTimeout(150); };
const row = (key) => `.set[data-key="${key}"]`;

async function main() {
  const playwright = loadPlaywright();
  if (!playwright) { console.log('Web UI admin views (browser): skipped (Playwright is not installed)'); return; }
  let browser;
  try { browser = await playwright.chromium.launch(); } catch (error) {
    console.log(`Web UI admin views (browser): skipped (no Chromium: ${String(error.message).split('\n')[0]})`);
    return;
  }
  try {
    {
      // Forwarding cookie + X-Requested-With reach /v1/models, /v1/settings, /metrics.json, and /props.
      const server = makeServer();
      const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
      const page = await context.newPage();
      const errors = [];
      const seen = [];
      page.on('pageerror', (error) => errors.push(error.message));
      page.on('dialog', (dialog) => { errors.push(`native dialog: ${dialog.message()}`); dialog.dismiss(); });
      await context.addCookies([{ url: ORIGIN, name: 'forward', value: 'ok', httpOnly: true }]);
      await page.route(`${ORIGIN}/**`, async (route) => {
        const req = route.request();
        const cookie = await req.headerValue('cookie');
        const xrw = await req.headerValue('x-requested-with');
        if (cookie !== 'forward=ok') return route.fulfill({ status: 403 });
        seen.push({ path: new URL(req.url()).pathname, cookie, xrw });
        return server.handle(route);
      });
      await page.goto(`${ORIGIN}/models`);
      await page.waitForSelector('#modelsList .row, #modelsAlert:not([hidden])');
      assert.match(await page.innerText('#modelsList'), /Qwen-A/, 'a forwarding cookie reaches the model list');
      await page.click('#navDashboard');
      await page.waitForFunction(() => document.getElementById('dashPanel') && !document.getElementById('dashPanel').hidden);
      await page.waitForTimeout(300);
      for (const p of ['/v1/models', '/v1/settings', '/metrics.json', '/props']) {
        const hits = seen.filter((s) => s.path === p);
        assert.ok(hits.length >= 1, `expected at least one request to ${p}`);
        for (const h of hits) {
          assert.equal(h.cookie, 'forward=ok', `${p} carries the forwarding cookie`);
          assert.equal(h.xrw, 'XMLHttpRequest', `${p} carries X-Requested-With: XMLHttpRequest`);
        }
      }
      assert.deepEqual(errors, []);
      await context.close();
    }
    {
      // Strict --api-key behind a forwarding cookie: Bearer challenge opens #keyOverlay, submit sends both cookie and Bearer key.
      const server = makeServer();
      const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
      const page = await context.newPage();
      const errors = [];
      const authSeen = [];
      page.on('pageerror', (error) => errors.push(error.message));
      page.on('dialog', (dialog) => { errors.push(`native dialog: ${dialog.message()}`); dialog.dismiss(); });
      await context.addCookies([{ url: ORIGIN, name: 'forward', value: 'ok', httpOnly: true }]);
      await page.route(`${ORIGIN}/**`, async (route) => {
        const req = route.request();
        const url = new URL(req.url());
        const cookie = await req.headerValue('cookie');
        if (cookie !== 'forward=ok') return route.fulfill({ status: 403 });
        if (/^\/(chat|dashboard|models|settings|downloads)?$/.test(url.pathname)) return server.handle(route);
        const xrw = await req.headerValue('x-requested-with');
        const auth = await req.headerValue('authorization');
        authSeen.push({ path: url.pathname, cookie, xrw, auth });
        if (auth !== 'Bearer S') {
          return route.fulfill({
            status: 401,
            contentType: 'application/json',
            headers: { 'WWW-Authenticate': 'Bearer realm="sushi"' },
            body: JSON.stringify({ error: { message: 'missing or invalid API key', type: 'authentication_error', param: null, code: 401 } }),
          });
        }
        return server.handle(route);
      });
      await page.goto(`${ORIGIN}/models`);
      await page.waitForFunction(() => !document.getElementById('keyOverlay').hidden);
      assert.ok(authSeen.some((r) => r.path === '/v1/models' && r.cookie === 'forward=ok' && r.xrw === 'XMLHttpRequest' && !r.auth), 'initial 401 request carried cookie + X-Requested-With');
      await page.fill('#keyInput', 'S');
      await page.press('#keyInput', 'Enter');
      await page.waitForFunction(() => document.getElementById('keyOverlay').hidden);
      await page.waitForSelector('#modelsList .row');
      assert.match(await page.innerText('#modelsList'), /Qwen-A/, 'unlocked request renders the model list');
      assert.ok(authSeen.some((r) => r.path === '/v1/models' && r.cookie === 'forward=ok' && r.xrw === 'XMLHttpRequest' && r.auth === 'Bearer S'), 'retry sends cookie, X-Requested-With, and Bearer key');
      assert.deepEqual(errors, []);
      await context.close();
    }
    {
      // waitForRestart sends the forwarding cookie on /health during self-update restart polling.
      const server = makeServer();
      const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
      const page = await context.newPage();
      const errors = [];
      const healthCookies = [];
      let updateAccepted = false;
      let healthCalls = 0;
      let version = '2.0.0';
      let available = true;
      page.on('pageerror', (error) => errors.push(error.message));
      page.on('dialog', (dialog) => { errors.push(`native dialog: ${dialog.message()}`); dialog.dismiss(); });
      await context.addCookies([{ url: ORIGIN, name: 'forward', value: 'ok', httpOnly: true }]);
      await page.route(`${ORIGIN}/**`, async (route) => {
        const req = route.request();
        const url = new URL(req.url());
        const cookie = await req.headerValue('cookie');
        if (cookie !== 'forward=ok') return route.fulfill({ status: 403 });
        if (url.pathname === '/props') {
          return route.fulfill({
            status: 200,
            contentType: 'application/json',
            body: JSON.stringify({
              settings: { version, mtp: {}, prefix_cache: {} },
              update: { current: version, latest: '2.0.1', available, url: 'https://example.test/notes', error: null, command: null },
              memory: { available_bytes: 5e9, total_bytes: 128 * GiB },
              batching: {},
            }),
          });
        }
        if (url.pathname === '/v1/update' && req.method() === 'POST') {
          assert.equal(await req.headerValue('x-requested-with'), 'XMLHttpRequest', '/v1/update carries X-Requested-With');
          updateAccepted = true;
          return route.fulfill({ status: 202, contentType: 'application/json', body: JSON.stringify({ status: 'updating', from: '2.0.0', to: '2.0.1' }) });
        }
        if (url.pathname === '/health') {
          healthCalls += 1;
          healthCookies.push(cookie);
          if (healthCalls === 1) return route.fulfill({ status: 503, contentType: 'application/json', body: '{"status":"restarting"}' });
          version = '2.0.1';
          available = false;
          return route.fulfill({ status: 200, contentType: 'application/json', body: '{"status":"ok"}' });
        }
        return server.handle(route);
      });
      await page.goto(`${ORIGIN}/chat`);
      await page.waitForSelector('#updateButton:not([hidden])');
      await page.click('#updateButton');
      await page.waitForFunction(() => document.getElementById('brandVersion')?.textContent === 'v2.0.1');
      assert.equal(updateAccepted, true, 'POST /v1/update was sent and accepted');
      assert.ok(healthCookies.length >= 2, 'waitForRestart polled /health down and back up');
      assert.ok(healthCookies.every((c) => c === 'forward=ok'), 'every /health restart probe carried the forwarding cookie');
      assert.deepEqual(errors, []);
      await context.close();
    }
    {
      // An edit in progress survives the polls, keeps focus, and an unchanged answer touches no DOM.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A');
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.evaluate(() => { window.__input = document.querySelector('.set[data-key="ctx_size"] input'); window.__mutations = 0; window.__where = []; new MutationObserver((list) => { for (const m of list.filter((x) => x.type === 'childList')) { window.__mutations += 1; window.__where.push(`${m.target.id || m.target.className || m.target.tagName}`); } }).observe(document.getElementById('modelsPanel'), { subtree: true, childList: true }); });
      await settle(page, 16_000);
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096', 'the typed value survives three polls');
      assert.equal(await page.evaluate(() => document.activeElement === window.__input), true, 'and so does focus');
      assert.equal(await page.evaluate(() => window.__input === document.querySelector('.set[data-key="ctx_size"] input')), true, 'the control is the same element');
      assert.ok(await page.isVisible('.savebar'), 'the save bar shows for a dirty form');
      assert.match(await page.textContent('.savebar'), /1 change/);
      assert.ok(server.count('/v1/settings', 'GET') >= 2, 'the page did poll');
      await page.click('.savebar button:text-is("Discard")');
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '65536', 'Discard restores the saved value');
      assert.equal(await page.isVisible('.savebar'), false);
      await page.evaluate(() => { window.__mutations = 0; window.__where = []; });
      await settle(page, 16_000);
      assert.equal(await page.evaluate(() => window.__mutations), 0, `identical answers cause no childList mutation (${await page.evaluate(() => window.__where)})`);
      assert.deepEqual(errors, []);
      await context.close();
    }

    for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
      // Every Default says what the server would use; a model with no known default keeps the bare word.
      const server = makeServer();
      server.state.models[0].defaults = { kv_quant: '8', mtp: true, preserve_thinking: true, max_concurrent: 1, vision: false, max_tokens: 256000 };
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A', { viewport, mode: 'advanced' });
      await page.waitForSelector(`${row('max_tokens')} input`);
      const first = (key) => page.evaluate((k) => { const r = document.querySelector(`.set[data-key="${k}"]`); const o = r.querySelector('select option'); return o ? o.textContent : r.querySelector('.tri button').textContent; }, key);
      assert.equal(await page.getAttribute(`${row('max_tokens')} input`, 'placeholder'), 'Default (256,000)', 'a number shows its default with separators');
      assert.match(await page.textContent(`${row('max_tokens')} .lab`), /Max generated tokens/);
      assert.equal(await page.getAttribute(`${row('ctx_size')} input`, 'placeholder'), 'Default', 'a default measured at load is not guessed');
      assert.equal(await first('kv_quant'), 'Default (8-bit)', 'a choice shows its label');
      assert.equal(await first('mtp'), 'Default (On)', 'a switch shows On or Off');
      assert.equal(await page.getAttribute(`${row('max_concurrent')} input`, 'placeholder'), 'Default (1)');
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true, 'no horizontal overflow');
      await page.evaluate(() => { window.__mutations = 0; window.__where = []; new MutationObserver((list) => { window.__mutations += list.length; for (const m of list) window.__where.push(`${m.type}:${m.attributeName ?? ''}:${m.target.nodeName}.${m.target.className}`); }).observe(document.querySelector('#modelsDetail .rows'), { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['placeholder'] }); });
      await settle(page, 16_000);
      assert.equal(await page.evaluate(() => window.__mutations), 0, `an unchanged poll writes nothing (${await page.evaluate(() => window.__where.slice(0, 5))})`);
      server.state.models[0].defaults = { ...server.state.models[0].defaults, kv_quant: 'off', max_tokens: 32768, mtp: false };
      await settle(page, 16_000);
      assert.equal(await first('kv_quant'), 'Default (16-bit)');
      assert.equal(await first('mtp'), 'Default (Off)');
      assert.equal(await page.getAttribute(`${row('max_tokens')} input`, 'placeholder'), 'Default (32,768)', 'no cap of its own means the engine default');
      await page.goto(`${ORIGIN}/models#GLM-B`);
      await page.waitForSelector(`${row('max_tokens')} input`);
      assert.equal(await page.getAttribute(`${row('max_tokens')} input`, 'placeholder'), 'Default', 'a model that is not loaded keeps the bare word');
      assert.equal(await first('kv_quant'), 'Default');
      assert.equal(await first('mtp'), 'Default');
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // Save: one POST with only the changed key, a toast that outlives the refresh, then the new source badge.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A');
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForSelector('.toast');
      await settle(page, 1000);
      const posts = server.calls.filter((c) => c.path === '/v1/settings' && c.method === 'POST');
      assert.equal(posts.length, 1);
      assert.deepEqual(posts[0].body, { model: 'Qwen-A', set: { ctx_size: 4096 } });
      assert.match(await page.textContent('#toastHost'), /Saved/, 'the confirmation is still on screen after the refresh');
      assert.equal(await page.isVisible('.savebar'), false, 'the form is clean again');
      assert.match(await page.textContent('.callout'), /Reload now|differ/, 'a loaded model offers a reload');
      await settle(page, 16_000);
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096', 'and the saved value is what the page shows');
      assert.match(await page.textContent(row('ctx_size')), /Saved/);
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // Half a number is a bad value: no request, a visible reason, the key is not deleted.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A');
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '1e');
      assert.equal(await page.getAttribute(`${row('ctx_size')} input`, 'aria-invalid'), 'true');
      assert.ok(await page.isVisible(`${row('ctx_size')} .bad`));
      assert.equal(await page.isDisabled('.savebar button:text-is("Save")'), true, 'Save waits for a valid value');
      await page.evaluate(() => [...document.querySelectorAll('.savebar button')].find((b) => b.textContent === 'Save').click());
      assert.equal(server.count('/v1/settings', 'POST'), 0, 'nothing is sent');
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // A file value stored as the number 0 is shown as "off" and an unrelated Save leaves it alone.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/models#GLM-B');
      await page.waitForSelector(`${row('kv_quant')} select`);
      assert.equal(await page.inputValue(`${row('kv_quant')} select`), 'off');
      await page.click(`${row('mtp')} button:text-is("On")`);
      await page.click('.savebar button:text-is("Save")');
      await page.waitForSelector('.toast');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { model: 'GLM-B', set: { mtp: true } });
      assert.deepEqual(errors, []);
      await context.close();
    }

    for (const [id, choices, perM, pickVal, expected] of [
      ['Deep-C', ['1M', '2M', '4M', '8M', '16M'], 529 * 2 ** 20, '8M', '8M (4.6 GB)'],
      ['Qwen4-exp', ['256K', '512K', '1M', '2M', '4M'], 328.5 * 2 ** 20, '256K', '256K (0.1 GB)'],
      ['Qwen4-moe', ['256K', '512K', '1M', '2M', '4M'], 264.5 * 2 ** 20, '4M', '4M (1.1 GB)'],
      ['Hy4-Flash', ['256K', '512K', '1M', '2M', '4M', '8M'], 448 * 2 ** 20, '256K', '256K (0.1 GB)'],
    ]) {
      const server = makeServer({ limits: true });
      const m = server.state.models[2];
      m.id = id;
      m.keys.push('engram_cache_rows');
      const bytes = { off: 0, auto: perM };
      for (const c of choices) bytes[c] = parseInt(c) * perM / (c.endsWith('K') ? 1024 : 1);
      m.limits.engram_cache_rows = { choices: ['off', ...choices], bytes };
      if (id === 'Deep-C') {
        m.keys.push('engram_resident_scales');
        m.limits.engram_resident_scales = { auto_on: false, on_bytes: 1539796014 };
        m.limits.engram_cache_rows.disk_bytes = Object.fromEntries(Object.entries(bytes).map(([k, v]) => [k, v * 545 / 529]));
      }
      const { page, context } = await open(browser, server, '/models#' + id, { mode: 'advanced' });
      const rows = '.ui-domain-pane[data-domain="memory"] .ui-tuning-body ' + row('engram_cache_rows');
      await page.waitForSelector(rows + ' select');
      const labels = await page.locator(rows + ' select option:not([hidden])').allTextContents();
      assert.equal(labels.length, choices.length + 2);
      if (id === 'Deep-C') assert.equal(labels[0], 'Auto (0.57 GB)');
      assert.ok(labels.includes(expected), labels.join(', '));
      assert.ok(labels.every(label => / \(.* GB\)$/.test(label)));
      await page.selectOption(rows + ' select', pickVal);
      if (id === 'Deep-C') {
        await page.click(row('engram_resident_scales') + ' button:text-is("On (1.5 GB)")');
        await page.waitForFunction((sel) => [...document.querySelectorAll(sel)].some((o) => o.textContent === '8M (4.4 GB)'), rows + ' select option:not([hidden])');
        await page.click(row('engram_resident_scales') + ' button:text-is("Off (0 GB)")');
        await page.waitForFunction((sel) => [...document.querySelectorAll(sel)].some((o) => o.textContent === '8M (4.6 GB)'), rows + ' select option:not([hidden])');
      } else assert.equal(await page.locator(row('engram_resident_scales') + ' button:visible').count(), 0);
      await page.selectOption(rows + ' select', 'off');
      await page.click('.savebar button:text-is("Save")');
      await settle(page);
      const post = server.calls.find((c) => c.path === '/v1/settings' && c.method === 'POST');
      assert.deepEqual(post.body, { model: id, set: { engram_cache_rows: 'off', ...(id === 'Deep-C' ? { engram_resident_scales: false } : {}) } });
      assert.equal(await page.locator(rows + ' select').inputValue(), 'off');
      await context.close();
    }

    {
      // The user's choice for domain & tuning CollapsiblePanes, and the model they picked, survive polls.
      const server = makeServer();
      const { page, context } = await open(browser, server, '/models#Qwen-A', { mode: 'advanced' });
      await page.waitForSelector('.ui-domain-pane[data-domain="generation"] .ui-tuning-toggle');
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="generation"] .ui-tuning-body', 'data-state'), 'open', 'Advanced opens tuning sub-pane');
      await page.click('.ui-domain-pane[data-domain="generation"] .ui-tuning-toggle');
      await settle(page, 16_000);
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="generation"] .ui-tuning-body', 'data-state'), 'closed', 'a collapsed tuning pane stays collapsed across polls');
      await page.click('.ui-domain-pane[data-domain="generation"] .ui-domain-head');
      await settle(page, 16_000);
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="generation"]', 'data-state'), 'closed', 'a collapsed domain pane stays collapsed across polls');
      await context.close();
    }

    {
      // A failing answer shows a short alert, never HTML; the next good answer clears it.
      const server = makeServer();
      const { page, context } = await open(browser, server, '/models#Qwen-A');
      await page.waitForSelector(`${row('ctx_size')} input`);
      server.state.failSettings = 1;
      await settle(page, 16_000);
      assert.match(await page.textContent('#modelsPanel .alert.err'), /The server answered with error 500/);
      assert.equal(await page.evaluate(() => /<html>/.test(document.getElementById('modelsPanel').textContent)), false);
      await settle(page, 16_000);
      assert.equal(await page.isVisible('#modelsPanel .alert.err'), false, 'the alert goes when the server answers again');
      await context.close();
    }

    {
      // Load: one request however fast the double click, the row shows Loading, the poll keeps going, the result is announced.
      const server = makeServer();
      let release;
      server.state.loadDelay = new Promise((resolve) => { release = resolve; });
      const { page, context, errors } = await open(browser, server, '/models#GLM-B');
      await page.waitForSelector('.d-actions button');
      await page.dblclick('.d-actions >> text=Load');
      await settle(page);
      assert.equal(server.count('/v1/load-model'), 1, 'a double click is one request');
      assert.match(await page.textContent('.d-actions'), /Loading/);
      const before = server.count('/v1/models');
      for (let i = 0; i < 5; i++) await settle(page, 2000);
      assert.ok(server.count('/v1/models') - before >= 3, `polling continues while a load is pending (${server.count('/v1/models') - before})`);
      assert.match(await page.textContent('.list [data-id="GLM-B"]'), /Loading/);
      await page.click('.list [data-id="Deep-C"] button');
      await settle(page);
      assert.equal(server.count('/v1/load-model'), 2, 'another model can load meanwhile');
      release();
      await page.waitForFunction(() => /Loaded/.test(document.getElementById('toastHost').textContent));
      await settle(page, 6000);
      assert.match(await page.textContent('.d-actions'), /Unload/);
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // A failed load shows the server's reason where the user is looking and leaves Load available.
      const server = makeServer();
      server.state.loadFails = true;
      const { page, context } = await open(browser, server, '/models#GLM-B');
      await page.waitForSelector('.d-actions button');
      await page.click('.d-actions >> text=Load');
      await page.waitForSelector('.detail .alert.err');
      assert.match(await page.textContent('.detail .alert.err'), /out of memory: needs 61 GiB/);
      assert.equal(await page.isEnabled('.d-actions >> text=Load'), true);
      await context.close();
    }

    {
      // A Zig error name is turned into what to do about it, and the row keeps a failed marker after the load fails.
      const server = makeServer();
      server.state.loadFails = 'tag';
      const { page, context } = await open(browser, server, '/models#GLM-B');
      await page.waitForSelector('.d-actions button');
      await page.click('.d-actions >> text=Load');
      await page.waitForSelector('.detail .alert.err');
      const shown = await page.textContent('.detail .alert.err');
      assert.doesNotMatch(shown, /ExpertCacheTooSmall/);
      assert.match(shown, /Memory budget/);
      assert.match(await page.textContent('.list [data-id="GLM-B"]'), /Load failed/);
      await context.close();
    }

    {
      // The failed model's raw state word never reaches the screen.
      const server = makeServer();
      const { page, context } = await open(browser, server, '/models');
      await page.waitForSelector('.list [data-id="Broke-D"]');
      const text = await page.textContent('.list [data-id="Broke-D"]');
      assert.match(text, /Load failed/);
      assert.doesNotMatch(text, /error_state/);
      assert.ok(await page.isVisible('.list [data-id="Broke-D"] button'), 'a failed model can be loaded again');
      await context.close();
    }

    {
      // The oldest answer never overwrites a newer one.
      const server = makeServer();
      let slow;
      server.state.settingsDelay.push(new Promise((resolve) => { slow = resolve; }));
      const { page, context } = await open(browser, server, '/models#Qwen-A');
      await page.waitForTimeout(300);
      server.state.models[0].settings.ctx_size = keyState({ file: 2048, source: 'file' });
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForSelector(`${row('ctx_size')} input`);
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '2048');
      slow();
      await page.waitForTimeout(400);
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '2048', 'the late, older answer is dropped');
      await context.close();
    }

    {
      // A flag-locked key shows the flag's value and says why; a key the pack cannot use is not listed.
      const server = makeServer();
      const { page, context } = await open(browser, server, '/models#Qwen-A');
      await page.waitForSelector(row('kv_quant'));
      assert.equal(await page.$eval(`${row('kv_quant')} select`, (n) => n.selectedOptions[0].textContent), '8-bit');
      assert.equal(await page.isDisabled(`${row('kv_quant')} select`), true);
      assert.match(await page.textContent(row('kv_quant')), /--kv-quant 8/);
      assert.match(await page.textContent(row('kv_quant')), /Set at launch/);
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="runtime"]', 'data-state'), 'closed', 'uncustomized Capabilities & Engine starts collapsed in Compact');
      await page.click('.ui-domain-pane[data-domain="runtime"] .ui-domain-head');
      assert.equal(await page.isVisible(row('vision')), true, 'an image model lists its vision tower');
      assert.equal(await page.locator(row('memory_budget_gb')).count(), 0, 'a resident model has no memory budget row');
      assert.equal(await page.locator(row('ssd_budget_gb')).count(), 0, 'a resident model has no SSD budget row');
      await page.click('.list [data-id="Deep-C"]');
      await page.waitForSelector('.ui-domain-pane[data-domain="memory"]');
      await page.click('.ui-domain-pane[data-domain="memory"] .ui-domain-head');
      await page.waitForSelector(row('memory_budget_gb'));
      assert.equal(await page.isVisible(row('memory_budget_gb')), true, 'a streamed model shows memory_budget_gb inside Memory & SSD Streaming');
      assert.equal(await page.locator(row('vision')).count(), 0, 'a text model has no vision row');
      assert.equal(await page.evaluate(() => location.hash), '#Deep-C');
      // `streaming` only says the pack can stream; with no budget it loads resident.
      assert.match(await page.textContent('.detail .facts'), /can run partly from SSD/);
      assert.match(await page.textContent('.detail .facts'), /96\.0 GiB in-memory size.*40\.0 GiB linked from elsewhere/);
      assert.doesNotMatch(await page.textContent('.detail .facts'), /sushi pull/, 'an update is never answered with sushi pull');
      await page.click('.list [data-id="Qwen-A"]');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'Qwen-A');
      assert.doesNotMatch(await page.textContent('.detail .facts'), /linked from elsewhere|Pack .* available/);
      await page.click('.list [data-id="Deep-C"]');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'Deep-C');
      assert.doesNotMatch(await page.textContent('.list [data-id="Deep-C"]'), /runs partly from SSD/);
      await context.close();
    }

    {
      // Leaving a dirty form asks first; Rescan posts once.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A');
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('.list [data-id="GLM-B"]');
      assert.equal(await page.evaluate(() => document.getElementById('confirmDialog').open), true);
      assert.match(await page.textContent('#confirmDialog'), /unsaved/);
      await page.click('#confirmDialog >> text=Keep editing');
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096');
      await page.click('.list [data-id="GLM-B"]');
      await page.click('#confirmDialog button:text-is("Discard")');
      await page.waitForFunction(() => location.hash === '#GLM-B');
      await page.click('text=Rescan');
      await page.waitForFunction(() => /2 new models/.test(document.getElementById('toastHost').textContent));
      assert.equal(server.count('/v1/models/rescan'), 1);
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // The model's own cache: bytes in the button, and a dialog that names them; a loaded row shows its memory.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A');
      await page.waitForSelector('.detail >> text=Clear this model');
      assert.match(await page.textContent('.detail'), /41\.2 GiB/);
      assert.match(await page.textContent('.list [data-id="Qwen-A"]'), /40\.0 GiB in memory/);
      await page.click('.detail >> text=Clear this model');
      assert.match(await page.textContent('#confirmDialog'), /41\.2 GiB/);
      await page.click('#confirmDialog >> text=Cancel');
      assert.equal(server.count('/v1/prefix-cache/clear'), 0);
      await page.click('.detail >> text=Clear this model');
      await page.click('#confirmDialog button.danger-fill');
      await page.waitForFunction(() => /Freed/.test(document.getElementById('toastHost').textContent));
      assert.deepEqual(server.calls.find((c) => c.path === '/v1/prefix-cache/clear').body, { scope: 'model', model: 'Qwen-A' });
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // Settings: bulk buttons carry their bytes, confirm before deleting, and say what stays.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/settings');
      await page.waitForSelector('#clearStale');
      assert.match(await page.textContent('#clearStale'), /22\.1 GiB/);
      assert.match(await page.textContent('#clearAll'), /63\.3 GiB/, 'all = everything not held by another server');
      await page.click('#clearStale');
      assert.equal(await page.evaluate(() => document.getElementById('confirmDialog').open), true);
      assert.match(await page.textContent('#confirmDialog'), /22\.1 GiB/);
      assert.equal(await page.evaluate(() => document.activeElement.textContent), 'Cancel', 'focus starts on the safe choice');
      await page.keyboard.press('Escape');
      assert.equal(server.count('/v1/prefix-cache/clear'), 0, 'Escape cancels');
      await page.click('#clearStale');
      await page.click('#confirmDialog button.danger-fill');
      await page.waitForFunction(() => /Freed 22\.1 GiB/.test(document.getElementById('toastHost').textContent));
      assert.deepEqual(server.calls.find((c) => c.path === '/v1/prefix-cache/clear').body, { scope: 'stale' });
      assert.equal(server.count('/v1/prefix-cache/clear'), 1);
      await settle(page, 12_000);
      assert.equal(await page.isDisabled('#clearStale'), true, 'nothing stale is left to clear');
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // Assigned space: GiB, 0 turns the cache off only after a confirmation; a locked models folder offers no input.
      const server = makeServer({ dirLocked: true });
      const { page, context, errors } = await open(browser, server, '/settings');
      await page.waitForSelector('#cacheGb');
      assert.equal(await page.inputValue('#cacheGb'), '100');
      assert.match(await page.textContent('#cacheCard'), /GiB/);
      await page.fill('#cacheGb', '0');
      await page.click('#cacheSave');
      assert.match(await page.textContent('#confirmDialog'), /off/i);
      await page.click('#confirmDialog >> text=Cancel');
      assert.equal(server.count('/v1/settings', 'POST'), 0);
      assert.equal(await page.locator('#settingsPanel >> text=Models folder').count(), 0, 'the models folder is chosen on the Models page');
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // The 390 px phone: nothing scrolls sideways on the Models and Settings tabs, and the detail replaces the list.
      const server = makeServer();
      const phone = { width: 390, height: 844 };
      for (const view of ['/models', '/settings', '/models#Qwen-A']) {
        const { page, context } = await open(browser, server, view, { viewport: phone, mode: 'advanced' });
        await page.waitForSelector(view === '/models' ? '.list [data-id]' : view === '/settings' ? '#cacheCard' : '.detail .set');
        await page.waitForTimeout(300);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390, `${view} fits 390 px`);
        await context.close();
      }
      const { page, context } = await open(browser, server, '/models', { viewport: phone });
      await page.waitForSelector('.list [data-id="Qwen-A"]');
      await page.click('.list [data-id="Qwen-A"]');
      assert.equal(await page.isVisible('.list'), false, 'the detail takes the whole screen');
      assert.equal(await page.isVisible('.detail'), true);
      assert.equal(await page.evaluate(() => [...document.querySelectorAll('#modelsPanel h1, #modelsPanel h2, #modelsTitle')].filter((n) => n.offsetParent && n.textContent.trim() === 'Qwen-A').length), 1, 'the model name is not shown twice');
      await page.click('[aria-label="Back to models"]');
      assert.equal(await page.isVisible('.list'), true);
      assert.equal(await page.evaluate(() => location.hash), '');
      await context.close();
    }
    {
      // Per-model limits: a value or combination the model cannot run is refused on the row, before and after the save.
      const server = makeServer({ limits: true });
      server.state.models[0].settings.kv_quant = keyState();
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A', { mode: 'advanced' });
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '200000');
      assert.match(await page.textContent(`${row('ctx_size')} .bad`), /context window is 131072/);
      assert.equal(await page.isDisabled('.savebar button:text-is("Save")'), true, 'a value past the model maximum cannot be saved');
      await page.fill(`${row('ctx_size')} input`, '65536');
      assert.equal(await page.isVisible('.savebar'), false);
      const four = `${row('kv_quant')} option[value="4"]`;
      assert.equal(await page.isDisabled(four), true);
      assert.match(await page.textContent(four), /not for this model/);
      assert.match(await page.textContent(row('kv_quant')), /need a different cache layout/, 'the reason is on the row, not only in a tooltip');
      await page.click(`${row('mtp')} button:text-is("Off")`);
      await page.click('.savebar button:text-is("Save")');
      await settle(page, 1000);
      assert.deepEqual(server.calls.find((c) => c.path === '/v1/settings' && c.method === 'POST').body.set, { mtp: false }, 'only the usable change is sent');
      await page.fill(`${row('max_concurrent')} input`, '2');
      await page.click('.savebar button:text-is("Save")');
      await settle(page, 1000);
      assert.match(await page.textContent(`${row('max_concurrent')} .bad`), /not supported by this model/, 'a refusal naming a setting shows on its row');
      await page.click('.list [data-id="Deep-C"]');
      await page.click('#confirmDialog button.danger-fill');
      await page.waitForFunction(() => document.querySelector('.detail h2')?.textContent === 'Deep-C');
      assert.equal(await page.isDisabled(`${row('kv_quant')} select`), true, 'Advanced lists a key the model lacks, greyed');
      assert.match(await page.textContent(row('kv_quant')), /no KV cache to quantize/);
      assert.equal(await page.locator(row('max_tokens')).count(), 0, 'a key without a limits entry is not listed');
      assert.equal(await page.isDisabled(`${row('mtp')} button:text-is("On")`), false);
      await page.fill(`${row('memory_budget_gb')} input`, '45.5');
      assert.equal(await page.isDisabled(`${row('mtp')} button:text-is("On")`), true, 'a memory budget switches MTP off at once');
      assert.match(await page.textContent(row('mtp')), /cannot run while they stream/);
      await page.fill(`${row('memory_budget_gb')} input`, '');
      assert.equal(await page.isDisabled(`${row('mtp')} button:text-is("On")`), false);
      assert.equal(await page.locator(row('ssd_budget_gb')).count(), 0, 'deprecated ssd_budget_gb stays hidden when unset');
      server.state.models[2].settings.ssd_budget_gb = keyState({ file: 8, source: 'file' });
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForSelector(`${row('ssd_budget_gb')} input`);
      assert.equal(await page.isDisabled(`${row('mtp')} button:text-is("On")`), true, 'a saved legacy SSD budget also switches MTP off at once');
      await page.fill(`${row('ssd_budget_gb')} input`, '');
      assert.equal(await page.isDisabled(`${row('mtp')} button:text-is("On")`), false);
      assert.deepEqual(errors, []);
      await context.close();
    }
    {
      // A newer server says which keys apply, what the loaded model started with, and clears one namespace at a time.
      const server = makeServer();
      Object.assign(server.state.server.prefix_cache_disk_gb, { ask_bytes: 30 * GiB });
      Object.assign(server.state.models[0], { keys: ['ctx_size', 'kv_quant', 'mtp', 'vision'], loaded_with: { ctx_size: 65536, kv_quant: null } });
      server.state.cache.namespaces.push({ id: 'dddddddd44444444', bytes: Math.round(3 * GiB), entries: 2, newest_mtime: Date.now() / 1000 - 5 * 86400, model: null, stale: true, held_by_other_process: false, tier: null });
      const { page, context, errors } = await open(browser, server, '/models#Qwen-A', { mode: 'advanced' });
      await page.waitForSelector(`${row('ctx_size')} input`);
      assert.deepEqual(await page.$$eval('.detail .set', (rows) => rows.map((r) => r.dataset.key)), ['ctx_size', 'kv_quant', 'mtp', 'vision'], 'the server decides which keys the model has');
      assert.equal(await page.isVisible('.callout'), false, 'saved equals what the model loaded with: nothing to reload');
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('.savebar button:text-is("Save")');
      await settle(page, 1000);
      assert.equal(await page.isVisible('.callout'), true, 'a saved value the loaded model lacks asks for a reload');
      await page.fill(`${row('ctx_size')} input`, '65536');
      await page.click('.savebar button:text-is("Save")');
      await settle(page, 1000);
      assert.equal(await page.isVisible('.callout'), false, 'saving the loaded value back clears the prompt even after an earlier save');
      await page.click('#navSettings');
      await page.waitForSelector('#cacheRows tr');
      assert.equal(await page.getAttribute('#cacheGb', 'placeholder'), 'Default (30)', 'the placeholder is what the next load starts from');
      const clears = page.locator('#cacheRows button:text-is("Clear…")');
      assert.equal(await clears.count(), 3, 'every stale row can be cleared on its own, and the loaded one');
      await page.click('#cacheRows tr:has-text("22.1") button');
      assert.match(await page.textContent('#confirmDialog'), /22\.1 GiB/);
      await page.click('#confirmDialog button.danger-fill');
      await page.waitForFunction(() => /Freed 22\.1 GiB/.test(document.getElementById('toastHost').textContent));
      assert.deepEqual(server.calls.find((c) => c.path === '/v1/prefix-cache/clear').body, { scope: 'namespace', id: 'bbbbbbbb22222222' });
      assert.deepEqual(errors, []);
      await context.close();
    }
    const failures = [];
    const phone = { width: 390, height: 844 };
    // One bug, one scenario: a failure is recorded and the next scenario still runs.
    const scenario = async (name, cfg, fn) => {
      const server = makeServer(cfg.serverOpts);
      cfg.setup?.(server);
      let context;
      try {
        const o = await open(browser, server, cfg.path, cfg.open);
        context = o.context;
        await fn({ page: o.page, server, errors: o.errors });
        assert.deepEqual(o.errors, [], 'page errors');
      } catch (error) { failures.push(`${name}: ${String(error.message).split('\n').slice(0, 3).join(' ')}`); } finally { await context?.close(); }
    };
    const dialogOpen = (page) => page.evaluate(() => document.getElementById('confirmDialog').open);
    const plainModel = (id) => ({ id, state: 'unloaded', bytes_on_disk: 10 * GiB, context_length: 131072, input_modalities: ['text'], keys: BASE_KEYS, settings: allKeys() });

    await scenario('SSD context advice follows an explicit limit and its removal', { path: '/models#Qwen-A', setup: (s) => {
      Object.assign(s.state.server.kv_offload, { file: 'on', avail_bytes: 512 * 2 ** 20 });
      s.state.models[0].kv_offload = { supported: true, bytes_per_token: { '8': 16384 } };
    } }, async ({ page }) => {
      const ctx = page.locator(row('ctx_size'));
      await ctx.locator('input').waitFor();
      assert.match(await ctx.textContent(), /load will be refused/);
      await ctx.locator('input').fill('');
      assert.match(await ctx.textContent(), /auto-cap/i);
      assert.doesNotMatch(await ctx.textContent(), /load will be refused|Not enough free SSD/);
    });

    await scenario('hash change with unsaved edits: Keep editing holds the model', { path: '/models#Qwen-A' }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.evaluate(() => { location.hash = '#GLM-B'; });
      await page.waitForFunction(() => document.getElementById('confirmDialog').open);
      assert.equal(await page.textContent('#modelsDetail h2'), 'Qwen-A', 'the form stays while the prompt is open');
      const length = await page.evaluate(() => history.length);
      await page.click('#confirmDialog >> text=Keep editing');
      await settle(page);
      assert.equal(await page.textContent('#modelsDetail h2'), 'Qwen-A');
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096');
      assert.equal(await page.evaluate(() => location.hash), '#Qwen-A');
      assert.equal(await page.evaluate(() => history.length), length, 'no extra history entry');
    });
    await scenario('Back with unsaved edits: Keep editing, then Discard', { path: '/models#GLM-B', open: { clock: false } }, async ({ page }) => {
      await page.waitForSelector('.list [data-id="Qwen-A"]');
      await page.click('.list [data-id="Qwen-A"]');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'Qwen-A');
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.goBack();
      await page.waitForFunction(() => document.getElementById('confirmDialog').open);
      await page.click('#confirmDialog >> text=Keep editing');
      await page.waitForTimeout(200);
      assert.equal(await page.textContent('#modelsDetail h2'), 'Qwen-A');
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096');
      assert.equal(await page.evaluate(() => location.hash), '#Qwen-A');
      await page.click('.list [data-id="GLM-B"]');
      await page.click('#confirmDialog button:text-is("Discard")');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'GLM-B');
      assert.equal(await page.evaluate(() => location.hash), '#GLM-B');
    });
    await scenario('a vanished model leaves no live detail', { path: '/models#GLM-B' }, async ({ page, server }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      server.state.models = server.state.models.filter((m) => m.id !== 'GLM-B');
      await settle(page, 16_000);
      await settle(page, 16_000);
      assert.equal(await page.locator('#modelsDetail .set').count(), 0, 'no editable form for a model that is gone');
      assert.equal(await page.locator('#modelsDetail .d-actions').count(), 0, 'and no Load button');
      assert.match(await page.textContent('#modelsDetail'), /not (found|in the list)/i);
    });
    await scenario('an unknown model on a phone is not a blank screen', { path: '/models#Nope', open: { viewport: phone } }, async ({ page }) => {
      await page.waitForSelector('#modelsMd');
      await settle(page);
      assert.match(await page.innerText('#modelsDetail'), /not (found|in the list)/i);
      assert.equal(await page.isVisible('#modelsDetail'), true);
      await page.click('#modelsDetail >> text=Back to Models');
      assert.equal(await page.evaluate(() => location.hash), '');
      assert.equal(await page.isVisible('#modelsList'), true);
    });
    await scenario('alerts never print null', { path: '/models#Qwen-A' }, async ({ page, server }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      server.state.failSettings = 1;
      await settle(page, 16_000);
      assert.doesNotMatch(await page.innerText('#modelsAlert'), /null/);
      assert.equal(await page.locator('#modelsAlert button:text-is("Retry")').count(), 1);
      assert.equal(await page.evaluate(() => document.getElementById('modelsMd').inert), true, 'nothing can be edited while the page cannot reach the server');
      await page.click('#modelsAlert button:text-is("Retry")');
      await page.waitForFunction(() => !document.getElementById('modelsMd').inert);
      server.state.hooks['/v1/settings'] = async (body, method) => (method === 'POST' ? { status: 500, contentType: 'text/html', body: '<html>boom</html>' } : null);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('.savebar button:text-is("Save")');
      await settle(page, 500);
      const text = await page.innerText('#modelsDetail .alert.err:not([hidden])');
      assert.match(text, /Couldn't save/);
      assert.doesNotMatch(text, /null/);
    });
    await scenario('a Load failed message goes when the model is loaded elsewhere', { path: '/models#GLM-B', setup: (s) => { s.state.loadFails = true; } }, async ({ page, server }) => {
      await page.waitForSelector('.d-actions button');
      await page.click('.d-actions >> text=Load');
      await page.waitForSelector('.detail .alert.err:not([hidden])');
      server.state.loadFails = false;
      Object.assign(server.state.models.find((m) => m.id === 'GLM-B'), { state: 'ready', bytes_resident: 61 * GiB });
      await settle(page, 6000);
      assert.equal(await page.isVisible('.detail .alert.err'), false, 'a loaded model shows no failure');
      assert.doesNotMatch(await page.textContent('.list [data-id="GLM-B"]'), /failed/i);
    });
    await scenario('a flag-pinned assigned space shows the flag, not the file', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.prefix_cache_disk_gb, { file: 100, flag: '512MB', source: 'flag', locked: true, effective_bytes: 512 * 2 ** 20, ask_bytes: 512 * 2 ** 20 });
      Object.assign(s.state.server.models_dir, { flag: '/models', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector('#cacheGb');
      assert.equal(await page.inputValue('#cacheGb'), '512MB');
      assert.equal(await page.isDisabled('#cacheGb'), true);
      assert.match(await page.textContent('#cacheUsage'), /of 512 MiB/);
      assert.match(await page.textContent('#cacheCard'), /--prefix-cache-disk 512MB/);
      assert.match(await page.textContent('#cacheCard'), /Set at launch/);
      assert.doesNotMatch(await page.textContent('.set[data-key="prefix_cache_disk_gb"] .badges'), /Now|Next/, 'a pinned size has no timing badge');
    });
    await scenario('a value-only lock on a choice shows the choice it names', { path: '/models#Qwen-A', open: { mode: 'advanced' }, setup: (s) => {
      s.state.models[0].settings.kv_quant = keyState({ flag: '4', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector(row('kv_quant'));
      assert.equal(await page.$eval(`${row('kv_quant')} select`, (n) => n.selectedOptions[0].textContent), '4-bit');
      assert.match(await page.textContent(row('kv_quant')), /Set by --kv-quant 4 at launch/);
    });
    await scenario('a flag the page cannot read shows Set at launch, never "set"', { path: '/models#Qwen-A', open: { mode: 'advanced' }, setup: (s) => {
      s.state.models[0].settings.kv_quant = keyState({ flag: 'set', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector(row('kv_quant'));
      assert.equal(await page.$eval(`${row('kv_quant')} select`, (n) => n.selectedOptions[0].textContent), 'Set at launch');
    });
    await scenario('saving one server setting keeps the other one\'s draft', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#portNum');
      await page.fill('#portNum', '9001');
      await page.fill('#cacheGb', '7');
      await page.click('#cacheSave');
      await page.waitForSelector('.toast');
      await settle(page, 1000);
      assert.equal(await page.inputValue('#portNum'), '9001', 'the port draft survives a cache save');
      await page.fill('#cacheGb', '9');
      await page.click('#portSave');
      await settle(page, 1000);
      assert.equal(await page.inputValue('#cacheGb'), '9', 'the size draft survives a port save');
    });
    await scenario('a whole-number box refuses exponent notation, a context too small to answer, and a port that needs root says so', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#cacheGb');
      await page.fill('#cacheGb', '1e3');
      assert.equal(await page.getAttribute('#cacheGb', 'aria-invalid'), 'true', '1e3 is not a whole number');
      assert.equal(await page.isDisabled('#cacheSave'), true);
      await page.fill('#portNum', '1e3');
      assert.equal(await page.getAttribute('#portNum', 'aria-invalid'), 'true');
      await page.fill('#portNum', '80');
      assert.match(await page.textContent('#portCard'), /below 1024.*administrator/i);
    });
    await scenario('a context length under 256 tokens is refused with its reason', { path: '/models#Qwen-A' }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '100');
      assert.equal(await page.getAttribute(`${row('ctx_size')} input`, 'aria-invalid'), 'true');
      assert.match(await page.textContent(`${row('ctx_size')} .bad`), /256 or more/);
      await page.fill(`${row('ctx_size')} input`, '256');
      assert.equal(await page.getAttribute(`${row('ctx_size')} input`, 'aria-invalid'), 'false');
    });
    await scenario('an auto-selected model stays under an edit', { path: '/models', setup: (s) => { s.state.models[0].state = 'unloaded'; } }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      assert.equal(await page.textContent('#modelsDetail h2'), 'Broke-D');
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('.list [data-id="GLM-B"] button');
      await settle(page, 3000);
      assert.equal(await page.textContent('#modelsDetail h2'), 'Broke-D', 'a load elsewhere does not move the selection');
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096');
    });
    await scenario('a tab switch with unsaved edits asks, and the model is kept on return', { path: '/models#GLM-B' }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('#navSettings');
      assert.equal(await dialogOpen(page), true, 'leaving a dirty form asks');
      await page.click('#confirmDialog >> text=Keep editing');
      await settle(page);
      assert.equal(await page.isVisible('#modelsPanel'), true);
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096');
      await page.click('#navSettings');
      await page.click('#confirmDialog button:text-is("Discard")');
      await page.waitForSelector('#settingsPanel:not([hidden])');
      await page.click('#navModels');
      await page.waitForSelector('#modelsDetail h2');
      assert.equal(await page.textContent('#modelsDetail h2'), 'GLM-B', 'back on the model that was open');
      assert.equal(await page.evaluate(() => location.hash), '#GLM-B');
    });
    await scenario('Cmd+4 with unsaved edits asks like a click on Settings', { path: '/models#GLM-B' }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.keyboard.press('Meta+4');
      assert.equal(await dialogOpen(page), true, 'the shortcut asks before leaving a dirty form');
      await page.click('#confirmDialog >> text=Keep editing');
      await settle(page);
      assert.equal(await page.isVisible('#modelsPanel'), true);
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096');
    });
    await scenario('Available with unsaved edits asks like a tab switch', { path: '/models#GLM-B' }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('#modelsTabAvailable');
      assert.equal(await dialogOpen(page), true, 'the switch asks before leaving a dirty form');
      await page.click('#confirmDialog >> text=Keep editing');
      await settle(page);
      assert.equal(await page.evaluate(() => location.pathname), '/models');
      assert.equal(await page.inputValue(`${row('ctx_size')} input`), '4096');
    });
    await scenario('a clean tab switch returns to the same model', { path: '/models' }, async ({ page }) => {
      await page.waitForSelector('.list [data-id="GLM-B"]');
      await page.click('.list [data-id="GLM-B"]');
      await page.click('#navSettings');
      await page.waitForSelector('#settingsPanel:not([hidden])');
      await page.click('#navModels');
      await page.waitForSelector('#modelsDetail h2');
      assert.equal(await page.textContent('#modelsDetail h2'), 'GLM-B');
    });
    await scenario('a filter on a hidden box does not strand the list', { path: '/models', setup: (s) => {
      s.state.models = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'Zeta', 'Zulu'].map(plainModel);
    } }, async ({ page, server }) => {
      await page.waitForSelector('.list [data-id="A1"]');
      await page.fill('#modelsFilter', 'Z');
      assert.equal(await page.locator('#modelsList .row').count(), 2);
      server.state.models = server.state.models.filter((m) => !m.id.startsWith('Z') && m.id < 'A4');
      await settle(page, 16_000);
      await settle(page, 16_000);
      assert.equal(await page.locator('#modelsList .row').count(), 3, 'the three left show');
    });
    await scenario('a filter that hides the open model hides its detail too, and clearing it brings the detail back', { path: '/models#A1', setup: (s) => {
      s.state.models = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'Zeta', 'Zulu'].map(plainModel);
    } }, async ({ page }) => {
      await page.waitForSelector('#modelsDetail h2');
      await page.fill('#modelsFilter', 'zzzz');
      assert.match(await page.textContent('#modelsList'), /No model matches the filter/);
      assert.equal(await page.locator('#modelsDetail h2').count(), 0, 'no detail for a model the list does not show');
      assert.doesNotMatch(await page.textContent('#modelsDetail'), /not found/, 'a hidden model is not a missing one');
      await page.fill('#modelsFilter', '');
      await page.waitForSelector('#modelsDetail h2');
      assert.equal(await page.textContent('#modelsDetail h2'), 'A1');
    });
    await scenario('an invalid value in a closed fold opens it and says so', { path: '/models#Qwen-A', open: { mode: 'advanced' }, setup: (s) => { s.state.models[0].keys = [...BASE_KEYS, 'ssd_prefetch']; } }, async ({ page }) => {
      await page.waitForSelector(`${row('ssd_prefetch')} input`);
      await page.fill(`${row('ssd_prefetch')} input`, 'abc');
      await page.click('#modeToggle [data-mode="compact"]');
      await settle(page);
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="memory"]', 'data-state'), 'open', 'the domain holding the error is open');
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="memory"] .ui-tuning-body', 'data-state'), 'open', 'the tuning sub-pane holding the error is open');
      assert.equal(await page.isVisible(`${row('ssd_prefetch')} .bad`), true);
      assert.match(await page.textContent('.ui-domain-pane[data-domain="memory"] .ui-domain-head'), /1 invalid/);
    });
    await scenario('a saved value on a disabled key can be removed', { serverOpts: { limits: true }, path: '/models#Deep-C', open: { mode: 'advanced' }, setup: (s) => {
      s.state.models[2].settings.preserve_thinking = keyState({ file: true, source: 'file' });
    } }, async ({ page, server }) => {
      const remove = `${row('preserve_thinking')} button:text-is("Remove saved value")`;
      await page.waitForSelector(remove);
      await page.click(remove);
      await page.waitForFunction(() => /Removed|Saved/.test(document.getElementById('toastHost').textContent));
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { model: 'Deep-C', set: { preserve_thinking: null } });
      await settle(page, 1000);
      assert.equal(await page.isVisible(remove), false, 'nothing is left to remove');
    });
    await scenario('the load-error alert goes soon after the server is back', { path: '/models#Qwen-A' }, async ({ page, server }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await settle(page, 1000);
      server.state.down = true;
      await settle(page, 6000);
      await page.evaluate(() => window.sushiAdmin.refresh());
      await settle(page);
      assert.equal(await page.isVisible('#modelsAlert'), true);
      server.state.down = false;
      await settle(page, 5500);
      assert.equal(await page.isVisible('#modelsAlert'), false, 'the alert clears once the server answers');
    });
    await scenario('a rebuilt list keeps focus on the same control; rows take arrows and Space', { path: '/models#Qwen-A' }, async ({ page, server }) => {
      await page.waitForSelector('.list [data-id="Deep-C"] button');
      const nested = await page.evaluate(() => {
        const control = 'button, a[href], input, select, textarea, summary, [tabindex], [role=button], [role=option], [role=link]';
        return [...document.querySelectorAll(`#modelsList :is(${control})`)].filter((n) => n.parentElement.closest(`#modelsList :is(${control})`)).length;
      });
      assert.equal(nested, 0, 'no control sits inside another in the Models list');
      assert.equal(await page.evaluate(() => document.querySelectorAll('#modelsList [role=option], #modelsList [role=listbox]').length), 0, 'a list with buttons is not a listbox');
      assert.equal(await page.evaluate(() => document.querySelector('#modelsList .row.selected .main').getAttribute('aria-current')), 'true', 'the open model is marked current');
      await page.focus('.list [data-id="Deep-C"] button');
      server.state.models[0].bytes_resident = 12 * GiB;
      await settle(page, 6000);
      assert.equal(await page.evaluate(() => document.activeElement.matches('.row[data-id="Deep-C"] button.btn')), true, 'the Load button keeps focus');
      await page.focus('.list [data-id="Broke-D"] .main');
      await page.keyboard.press('ArrowDown');
      assert.equal(await page.evaluate(() => document.activeElement.closest('.row').dataset.id), 'Deep-C');
      await page.keyboard.press('Space');
      assert.equal(await page.evaluate(() => location.hash), '#Deep-C');
      await page.keyboard.press('ArrowUp');
      await page.keyboard.press('Enter');
      assert.equal(await page.evaluate(() => location.hash), '#Broke-D', 'Enter opens a row');
      assert.equal(await page.evaluate(() => document.activeElement.matches('.row[data-id="Broke-D"] .main')), true, 'and the focus stays on it');
    });
    await scenario('a file value the loader drops does not ask for a reload forever', { serverOpts: { limits: true }, path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].settings.kv_quant = keyState({ file: '4', source: 'file' });
      s.state.models[0].loaded_with = { ctx_size: 65536, kv_quant: null };
    } }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      assert.equal(await page.isVisible('.callout'), false);
    });
    await scenario('a click in the dialog padding does not close it', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#clearAll:not([disabled])');
      await page.click('#clearAll');
      const b = await page.locator('#confirmDialog').boundingBox();
      await page.mouse.click(b.x + 6, b.y + 6);
      assert.equal(await dialogOpen(page), true, 'padding is part of the dialog');
      await page.mouse.click(5, 5);
      assert.equal(await dialogOpen(page), false, 'the backdrop still cancels');
    });
    await scenario('a cache row\'s Clear goes pending and cannot be repeated', { path: '/settings', setup: (s) => {
      const gate = new Promise((resolve) => { s.release = resolve; });
      s.state.hooks['/v1/prefix-cache/clear'] = async () => { await gate; return null; };
    } }, async ({ page, server }) => {
      const clear = () => page.locator('#cacheRows tr', { hasText: '22.1' }).locator('button');
      await page.waitForSelector('#cacheRows tr button');
      await clear().click();
      await page.click('#cdOk');
      await settle(page);
      assert.equal(await clear().isDisabled(), true);
      assert.match(await clear().textContent(), /Clearing/);
      await clear().evaluate((b) => b.click());
      assert.equal(await dialogOpen(page), false, 'no second confirmation');
      server.release();
      await settle(page, 1000);
      assert.equal(server.count('/v1/prefix-cache/clear'), 1);
    });
    await scenario('many unused caches collapse behind a summary row instead of growing the page without bound', { path: '/settings', setup: (s) => {
      const nowSec = Date.now() / 1000;
      s.state.cache.namespaces = [
        { id: 'aaaaaaaa11111111', bytes: Math.round(41.2 * GiB), entries: 37, newest_mtime: nowSec - 2 * 86400, model: 'Qwen-A', stale: false, held_by_other_process: false, tier: { used_bytes: 41 * GiB, cap_bytes: 100 * GiB, entries: 37, written_bytes: 5 * GiB } },
        ...Array.from({ length: 50 }, (_, i) => ({ id: `stale${String(i).padStart(4, '0')}xxxxxxxx`, bytes: Math.round(0.1 * GiB), entries: 1, newest_mtime: nowSec - (i + 1) * 86400, model: null, stale: true, held_by_other_process: false, tier: null })),
      ];
      s.state.cache.total_bytes = s.state.cache.namespaces.reduce((a, n) => a + n.bytes, 0);
    } }, async ({ page, server }) => {
      await page.waitForSelector('#cacheRows tr[data-role="stale-summary"]');
      assert.equal(await page.locator('#cacheRows tr').count(), 2, 'only the loaded model and the summary render, not 51 rows');
      assert.match(await page.locator('#cacheRows tr.cache-stale-summary').textContent(), /50 unused caches/);
      assert.equal(await page.locator('#cacheRows [data-action="toggle-stale"]:text-is("Show list")').count(), 1);
      await page.locator('#cacheRows [data-action="toggle-stale"]').click();
      await page.waitForFunction(() => document.querySelectorAll('#cacheRows tr').length === 23);
      assert.equal(await page.locator('#cacheRows tr').count(), 23, '1 active + 1 summary + 20 stale + 1 more row');
      assert.match(await page.locator('#cacheRows tr.cache-stale-more').textContent(), /Show 20 more \(30 remaining\)/);
      const box = await page.locator('.cache-tablewrap').boundingBox();
      assert.ok(box && box.height <= 460, `the cache table stays bounded (height ${box?.height})`);
      await page.locator('.cache-stale-more button').first().click();
      await page.waitForFunction(() => document.querySelectorAll('#cacheRows tr').length === 43);
      assert.equal(await page.locator('#cacheRows tr').count(), 43, '40 stale rows are now shown');
      assert.match(await page.locator('#cacheRows tr.cache-stale-more').textContent(), /10 remaining/);
      await page.locator('#cacheRows [data-action="toggle-stale"]').click();
      await page.waitForFunction(() => document.querySelectorAll('#cacheRows tr').length === 2);
      assert.equal(await page.locator('#cacheRows tr').count(), 2, 'Hide list collapses back to the summary');
      await page.locator('#cacheRows tr.cache-stale-summary button:text-is("Clear all…")').click();
      await page.click('#confirmDialog button.danger-fill');
      await page.waitForFunction(() => /Freed/.test(document.getElementById('toastHost').textContent));
      assert.deepEqual(server.calls.find((c) => c.path === '/v1/prefix-cache/clear').body, { scope: 'stale' });
      assert.equal(server.state.cache.namespaces.filter((n) => n.stale).length, 0, 'all 50 stale namespaces are cleared');
      await page.waitForFunction(() => document.querySelectorAll('#cacheRows tr').length === 1);
      assert.equal(await page.locator('#cacheRows tr[data-role="stale-summary"]').count(), 0, 'the summary goes once nothing is stale');
    });
    await scenario('the zero-size toast quotes the server', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#cacheGb');
      await page.fill('#cacheGb', '0');
      await page.click('#cacheSave');
      await page.click('#cdOk');
      await page.waitForSelector('.toast');
      const toast = await page.textContent('#toastHost');
      assert.match(toast, /next model load/i);
      assert.doesNotMatch(toast, /now has 0/);
      await settle(page, 1000);
      assert.match(await page.textContent('.set[data-key="prefix_cache_disk_gb"] .badges'), /Next load/, 'a size of 0 applies at the next load');
    });
    await scenario('the model path shows when /v1/settings answers after /v1/models', { path: '/models#Qwen-A', open: { mode: 'advanced' }, setup: (s) => {
      s.state.settingsDelay.push(new Promise((resolve) => { s.releaseSettings = resolve; }));
    } }, async ({ page, server }) => {
      await page.waitForSelector('#modelsDetail h2');
      await page.waitForTimeout(300);
      server.releaseSettings();
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.waitForTimeout(300);
      assert.equal(await page.locator('.facts .mono').count(), 1);
    });
    await scenario('065536 over a saved 65536 is not a change', { path: '/models#Qwen-A' }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '065536');
      await settle(page);
      assert.equal(await page.evaluate(() => document.querySelector('.set[data-key="ctx_size"]').classList.contains('dirty')), false);
      assert.doesNotMatch(await page.textContent(`${row('ctx_size')} .hint`), /was/);
      assert.equal(await page.isVisible('.savebar'), false);
    });
    await scenario('an empty models folder shows one Rescan and no empty detail card', { path: '/models', setup: (s) => { s.state.models = []; } }, async ({ page }) => {
      await page.waitForSelector('#modelsList .empty');
      assert.equal(await page.isVisible('#modelsDetail'), false);
      assert.equal(await page.locator('button:visible', { hasText: 'Rescan' }).count(), 1);
      assert.equal(await page.locator('#modelsList .empty >> text=Choose folder…').count(), 1);
    });
    await scenario('the Models header lists the saved folder too', { path: '/models', setup: (s) => { s.state.server.models_dir.file = '/extra/packs'; } }, async ({ page }) => {
      await page.waitForFunction(() => document.getElementById('modelsDir').textContent.includes('/extra/packs'));
      const text = await page.textContent('#modelsDir');
      assert.match(text, /\/models/);
      assert.match(text, /\/extra\/packs/);
    });
    await scenario('Enter submits the size', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#cacheGb');
      await page.fill('#cacheGb', '12');
      await page.press('#cacheGb', 'Enter');
      await page.waitForSelector('.toast');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { prefix_cache_disk_gb: 12 } });
    });
    await scenario('a bulk Clear stays off until the table shows the new bytes', { path: '/settings', setup: (s) => {
      let hold = false;
      const clearGate = new Promise((resolve) => { s.releaseClear = resolve; }), getGate = new Promise((resolve) => { s.releaseGet = resolve; });
      s.state.hooks['/v1/prefix-cache/clear'] = async () => { hold = true; await clearGate; return null; };
      s.state.hooks['/v1/prefix-cache'] = async () => { if (hold) await getGate; return null; };
    } }, async ({ page, server }) => {
      await page.waitForSelector('#clearStale:not([disabled])');
      await page.click('#clearStale');
      await page.click('#cdOk');
      await settle(page);
      server.releaseClear();
      await page.waitForTimeout(400);
      assert.equal(await page.isDisabled('#clearStale'), true, 'still pending while the refreshed bytes are on their way');
      server.releaseGet();
      await settle(page, 500);
      assert.equal(await page.isDisabled('#clearStale'), true);
    });
    await scenario('an assigned-space box follows the file again once the typing matches it', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#cacheGb');
      await page.fill('#cacheGb', '5');
      await page.fill('#cacheGb', '100');
      Object.assign(server.state.server.prefix_cache_disk_gb, { file: 80, effective_bytes: 80 * GiB });
      await page.evaluate(() => window.sushiAdmin.refresh());
      await settle(page, 500);
      assert.equal(await page.inputValue('#cacheGb'), '80');
    });
    await scenario('the confirm dialog is described by its body', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#clearAll');
      assert.equal(await page.getAttribute('#confirmDialog', 'aria-describedby'), 'cdBody');
    });
    await scenario('Advanced lists the cache columns and each namespace\'s write rate', { path: '/settings', open: { mode: 'advanced' } }, async ({ page, server }) => {
      await page.waitForSelector('#cacheRows tr button');
      const heads = await page.$$eval('#cacheCard thead th', (ths) => ths.filter((t) => t.offsetParent).map((t) => t.textContent));
      for (const want of ['Entries', 'ID', 'Share used', 'Written', 'Write rate']) assert.ok(heads.includes(want), `column ${want} (${heads})`);
      const cells = await page.$$eval('#cacheRows tr:first-child td', (tds) => tds.map((t) => t.textContent));
      assert.ok(cells.includes('37'), `entries ${cells}`);
      assert.ok(cells.includes('aaaaaaaa'), `id ${cells}`);
      assert.ok(cells.some((c) => /41\.0 GiB \/ 100 GiB/.test(c)), `tier use ${cells}`);
      assert.ok(cells.includes('5.00 GiB'), `written ${cells}`);
      server.state.cache.namespaces[0].tier.written_bytes += 100 * 2 ** 20;
      server.state.cache.total_bytes += 1;
      await settle(page, 10_000);
      const rate = await page.$eval('#cacheRows tr:first-child td:nth-last-child(2)', (td) => td.textContent);
      assert.match(rate, /^\d+(\.\d+)? MiB\/s$/);
      assert.ok(Number.parseFloat(rate) > 5 && Number.parseFloat(rate) < 12, rate);
      assert.match(await page.textContent('#cacheKv'), /Write rate/);
      await page.click('#modeToggle [data-mode="compact"]');
      assert.equal(await page.isVisible('#cacheCard th:text-is("Entries")'), false, 'Compact keeps the short table');
    });
    await scenario('an assigned space beyond the free disk is flagged', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#cacheGb');
      assert.equal(await page.locator('#cacheCard .warn:visible').count(), 0);
      await page.fill('#cacheGb', '5000');
      assert.match(await page.textContent('#cacheCard .warn'), /free/);
      assert.equal(await page.isDisabled('#cacheSave'), false, 'a warning does not block saving');
      await page.fill('#cacheGb', '100');
      assert.equal(await page.locator('#cacheCard .warn:visible').count(), 0);
    });
    await scenario('the automatic update checks show Default (On) and save On or Off', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('.set[data-key="update_check"]');
      const row = (key) => page.locator(`.set[data-key="${key}"]`);
      assert.equal(await row('update_check').locator('button[data-value="null"]').textContent(), 'Default (On)');
      assert.equal(await row('update_check').locator('button[data-value="null"]').getAttribute('aria-pressed'), 'true');
      await row('pack_update_check').locator('button[data-value="false"]').click();
      await page.waitForFunction(() => document.querySelector('.set[data-key="pack_update_check"] button[data-value="false"]').getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { pack_update_check: false } });
      assert.equal(await row('update_check').locator('button[data-value="false"]').getAttribute('aria-pressed'), 'false', 'the other check is untouched');
    });
    await scenario('--no-update-check locks both automatic update checks', { path: '/settings', setup: (s) => {
      for (const k of ['update_check', 'pack_update_check']) Object.assign(s.state.server[k], { flag: '--no-update-check', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector('.set[data-key="update_check"]');
      assert.equal(await page.locator('.set[data-key="update_check"] button[data-value="true"]').isDisabled(), true);
      assert.equal(await page.locator('.set[data-key="update_check"] button[data-value="false"]').getAttribute('aria-pressed'), 'true');
      assert.match(await page.textContent('#updatesCard'), /Set by --no-update-check at launch/);
      assert.match(await page.textContent('#updatesCard'), /Set at launch/);
    });
    await scenario('the memory-check switch defaults to Off, warns about running out of memory, and saves On', { path: '/settings', open: { mode: 'advanced' } }, async ({ page, server }) => {
      await page.waitForSelector('.set[data-key="skip_mem_preflight"]');
      const row = page.locator('.set[data-key="skip_mem_preflight"]');
      const label = row.locator('.lab > .tip-u');
      assert.equal(await label.textContent(), 'Skip the memory check before loading');
      assert.match(await label.getAttribute('data-tip'), /out of memory/i);
      assert.match(await label.getAttribute('data-tip'), /crash|stall/);
      assert.match(await label.getAttribute('data-term'), /skip_mem_preflight.*--skip-mem-preflight/);
      assert.match(await row.locator('.help').textContent(), /out of memory/i, 'the warning is visible, not only in the tip');
      assert.equal(await row.locator('button[data-value="null"]').textContent(), 'Default (Off)');
      await row.locator('button[data-value="true"]').click();
      await page.waitForFunction(() => document.getElementById('confirmDialog').open);
      assert.match(await page.textContent('#confirmDialog'), /crash|stall/);
      await page.click('#confirmDialog >> text=Cancel');
      await settle(page, 300);
      assert.equal(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').length, 0, 'Cancel saves nothing');
      await row.locator('button[data-value="true"]').click();
      await page.waitForFunction(() => document.getElementById('confirmDialog').open);
      await page.click('#confirmDialog >> text=Skip the check');
      await page.waitForFunction(() => document.querySelector('.set[data-key="skip_mem_preflight"] button[data-value="true"]').getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { skip_mem_preflight: true } });
      assert.match(await row.locator('.badges').textContent(), /Now/);
    });
    await scenario('the continue-after-thought switch defaults to On, says what it does, and saves Off', { path: '/settings', open: { mode: 'advanced' } }, async ({ page, server }) => {
      await page.waitForSelector('.set[data-key="continue_after_thought"]');
      const row = page.locator('.set[data-key="continue_after_thought"]');
      assert.equal(await row.locator('.lab > .tip-u').textContent(), 'Continue a reply that ends its turn with only its thinking');
      assert.match(await row.locator('.lab > .tip-u').getAttribute('data-term'), /continue_after_thought.*--no-continue-after-thought/);
      assert.equal(await row.locator('.help').textContent(), 'When a model ends its turn with its thinking and no answer or tool call, sushi closes the thought and lets it continue once, so agents do not receive an empty turn. On by default.');
      assert.equal(await row.locator('button[data-value="null"]').textContent(), 'Default (On)');
      assert.equal(await row.locator('button[data-value="null"]').getAttribute('aria-pressed'), 'true');
      await row.locator('button[data-value="false"]').click();
      await page.waitForFunction(() => document.querySelector('.set[data-key="continue_after_thought"] button[data-value="false"]').getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { continue_after_thought: false } });
    });
    await scenario('--no-continue-after-thought locks the continue-after-thought switch off', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.continue_after_thought, { flag: '--no-continue-after-thought', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector('.set[data-key="continue_after_thought"]');
      const row = page.locator('.set[data-key="continue_after_thought"]');
      assert.equal(await row.locator('button[data-value="true"]').isDisabled(), true);
      assert.equal(await row.locator('button[data-value="false"]').getAttribute('aria-pressed'), 'true');
      assert.match(await row.textContent(), /Set by --no-continue-after-thought at launch/);
    });
    await scenario('--skip-mem-preflight locks the memory-check switch on', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.skip_mem_preflight, { flag: '--skip-mem-preflight', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector('.set[data-key="skip_mem_preflight"]');
      const row = page.locator('.set[data-key="skip_mem_preflight"]');
      assert.equal(await row.locator('button[data-value="false"]').isDisabled(), true);
      assert.equal(await row.locator('button[data-value="true"]').getAttribute('aria-pressed'), 'true');
      assert.match(await row.textContent(), /Set by --skip-mem-preflight at launch/);
    });
    await scenario('the Hugging Face cache switch defaults to Off, shows its path, and can be toggled from Settings or Models', { path: '/settings', open: { mode: 'advanced' } }, async ({ page, server }) => {
      await page.waitForSelector('.set[data-key="hf_cache"]');
      const row = page.locator('.set[data-key="hf_cache"]');
      assert.equal(await row.locator('.lab > .tip-u').textContent(), 'Hugging Face Hub cache');
      assert.match(await row.locator('.lab > .tip-u').getAttribute('data-term'), /hf_cache.*--hf-cache/);
      assert.match(await row.locator('.help').textContent(), /\/h\/\.cache\/huggingface\/hub/);
      assert.equal(await row.locator('button[data-value="null"]').textContent(), 'Default (Off)');
      assert.equal(await row.locator('button[data-value="null"]').getAttribute('aria-pressed'), 'true');
      await row.locator('button[data-value="true"]').click();
      await page.waitForFunction(() => document.querySelector('.set[data-key="hf_cache"] button[data-value="true"]').getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { hf_cache: true } });
      await page.click('#navModels');
      await page.waitForFunction(() => document.getElementById('modelsHfCache').textContent === 'HF cache: On');
      assert.equal(await page.getAttribute('#modelsHfCache', 'aria-pressed'), 'true');
      await page.click('#modelsHfCache');
      await page.waitForFunction(() => document.getElementById('modelsHfCache').textContent === '+ HF cache');
      assert.equal(await page.getAttribute('#modelsHfCache', 'aria-pressed'), 'false');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings')[1].body, { server: { hf_cache: false } });
    });
    await scenario('--hf-cache locks the Hugging Face cache switch on in Settings and Models', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.hf_cache, { flag: '--hf-cache', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector('.set[data-key="hf_cache"]');
      const row = page.locator('.set[data-key="hf_cache"]');
      assert.equal(await row.locator('button[data-value="false"]').isDisabled(), true);
      assert.equal(await row.locator('button[data-value="true"]').getAttribute('aria-pressed'), 'true');
      assert.match(await row.textContent(), /Set by --hf-cache at launch/);
      await page.click('#navModels');
      await page.waitForFunction(() => document.getElementById('modelsHfCache').textContent === 'HF cache: On');
      assert.equal(await page.getAttribute('#modelsHfCache', 'aria-disabled'), 'true');
      assert.equal(await page.getAttribute('#modelsHfCache', 'aria-pressed'), 'true');
      assert.match(await page.getAttribute('#modelsHfCache', 'data-tip'), /--hf-cache/);
    });
    await scenario('the default port shows its ghost text, refuses a bad number and saves a good one', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#portNum');
      assert.equal(await page.getAttribute('#portNum', 'placeholder'), 'Default (12345)');
      assert.equal(await page.isDisabled('#portSave'), true);
      await page.fill('#portNum', '70000');
      assert.equal(await page.isDisabled('#portSave'), true, 'a port past 65535 cannot be saved');
      assert.match(await page.textContent('.set[data-key="port"]'), /1 to 65535/);
      await page.fill('#portNum', '8080');
      await page.click('#portSave');
      await page.waitForFunction(() => document.querySelector('.set[data-key="port"] .badges').textContent.includes('Saved'));
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { port: 8080 } });
      await page.fill('#portNum', '');
      assert.equal(await page.textContent('#portSave'), 'Use default', 'an empty box saves the default');
      await page.click('#portSave');
      await page.waitForFunction(() => document.querySelector('#portNum').value === '');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings')[1].body, { server: { port: null } });
    });
    await scenario('request size limit validates, saves and resets without a restart', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#requestMb', { timeout: 3000 });
      assert.equal(await page.getAttribute('#requestMb', 'placeholder'), 'Default (128)');
      assert.match(await page.textContent('.set[data-key="max_request_mb"] .help'), /images.*memory/, 'the row says what the limit covers and what raising it costs');
      for (const value of ['0', '1025', '1.5', 'abc']) {
        await page.fill('#requestMb', value);
        assert.equal(await page.isDisabled('#requestSave'), true);
        assert.equal(await page.getAttribute('#requestMb', 'aria-invalid'), 'true');
        assert.equal(await page.textContent('.set[data-key="max_request_mb"] .bad'), 'Enter a whole number from 1 to 1024 MiB.');
      }
      await page.fill('#requestMb', '5');
      await page.click('#requestSave');
      await page.waitForFunction(() => document.querySelector('.set[data-key="max_request_mb"] .badges').textContent.includes('Saved'));
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { max_request_mb: 5 } });
      assert.match(await page.textContent('.set[data-key="max_request_mb"] .badges'), /Now/);
      await page.fill('#requestMb', '');
      await page.click('#requestSave');
      await page.waitForFunction(() => document.querySelector('#requestMb').value === '');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings')[1].body, { server: { max_request_mb: null } });
    });
    await scenario('the safety margin sits under the GPU limit command, validates, saves and resets', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#marginGib', { timeout: 3000 });
      const order = await page.evaluate(() => { const cmd = document.querySelector('#wiredCard .cmd'), row = document.querySelector('#wiredCard .set[data-key="wired_margin_gib"]'); return !!(cmd.compareDocumentPosition(row) & Node.DOCUMENT_POSITION_FOLLOWING); });
      assert.equal(order, true, 'the safety margin row follows the command row in the GPU memory card');
      assert.equal(await page.textContent('.set[data-key="wired_margin_gib"] label'), 'Safety margin (GB)');
      assert.equal(await page.getAttribute('#marginGib', 'placeholder'), 'Default (0)');
      assert.match(await page.textContent('.set[data-key="wired_margin_gib"] .help'), /macOS, the window server and your other apps/, 'the row says who the margin protects');
      assert.match(await page.textContent('.set[data-key="wired_margin_gib"] .help'), /Raise it if your Mac stutters or apps misbehave while sushi works\. It applies once a GPU limit is set with the command above\.$/, 'the row says the margin binds only under a declared GPU limit');
      for (const value of ['33', '1.5', 'abc']) {
        await page.fill('#marginGib', value);
        assert.equal(await page.isDisabled('#marginSave'), true);
        assert.equal(await page.textContent('.set[data-key="wired_margin_gib"] .bad'), 'Enter a whole number from 0 to 32 GB.');
      }
      for (const value of ['0', '32']) {
        await page.fill('#marginGib', value);
        assert.equal(await page.isDisabled('#marginSave'), false, `${value} is inside 0-32`);
      }
      await page.fill('#marginGib', '6');
      await page.click('#marginSave');
      await page.waitForFunction(() => document.querySelector('.set[data-key="wired_margin_gib"] .badges').textContent.includes('Saved'));
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { wired_margin_gib: 6 } });
      assert.match(await page.textContent('.set[data-key="wired_margin_gib"] .badges'), /Now/);
      await page.fill('#marginGib', '');
      await page.click('#marginSave');
      await page.waitForFunction(() => document.querySelector('#marginGib').value === '');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings')[1].body, { server: { wired_margin_gib: null } });
    });
    await scenario('a launch flag shows its value read-only in the safety margin row and says where it comes from', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.wired_margin_gib, { file: 8, flag: '3', source: 'flag', locked: true, applies: 'set by --wired-margin-gib until a start without it' });
    } }, async ({ page }) => {
      await page.waitForSelector('#marginGib', { timeout: 3000 });
      assert.equal(await page.inputValue('#marginGib'), '3', 'the flag outranks the saved 8');
      assert.equal(await page.isDisabled('#marginGib'), true);
      assert.equal(await page.isHidden('#marginSave'), true);
      assert.match(await page.textContent('.set[data-key="wired_margin_gib"] .hint'), /--wired-margin-gib 3 at launch/);
      assert.match(await page.textContent('.set[data-key="wired_margin_gib"] .badges'), /Set at launch/);
    });
    await scenario('the request size limit takes its range from the server', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.max_request_mb, { min: 2, max: 300 });
    } }, async ({ page }) => {
      await page.waitForSelector('#requestMb', { timeout: 3000 });
      for (const value of ['1', '301']) {
        await page.fill('#requestMb', value);
        assert.equal(await page.isDisabled('#requestSave'), true, `${value} is outside 2-300`);
        assert.equal(await page.textContent('.set[data-key="max_request_mb"] .bad'), 'Enter a whole number from 2 to 300 MiB.');
      }
      for (const value of ['2', '300']) {
        await page.fill('#requestMb', value);
        assert.equal(await page.isDisabled('#requestSave'), false, `${value} is inside 2-300`);
      }
    });
    await scenario('--port locks the default port and names the flag', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.port, { flag: '9000', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector('#portNum');
      assert.equal(await page.isDisabled('#portNum'), true);
      assert.equal(await page.inputValue('#portNum'), '9000');
      assert.match(await page.textContent('.set[data-key="port"]'), /Set by --port 9000 at launch/);
    });

    const badgesOf = (page, key) => page.textContent(`.set[data-key="${key}"] .badges`);
    await scenario('every setting says when it applies: Now, Next load or Next start; a default row carries no badge', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#portNum');
      assert.match(await badgesOf(page, 'port'), /Next start/);
      assert.match(await badgesOf(page, 'update_check'), /Now/);
      assert.match(await badgesOf(page, 'prefix_cache_disk_gb'), /Saved.*Now/);
      assert.doesNotMatch(await badgesOf(page, 'port'), /Default/, 'the box already says Default');
      server.state.server.prefix_cache_disk_gb.file = 0;
      await page.evaluate(() => window.sushiAdmin.refresh());
      await settle(page);
      assert.match(await badgesOf(page, 'prefix_cache_disk_gb'), /Next load/);
    });
    // Every setting label and every badge explains itself, and the keyboard reaches each explanation.
    const tipsOf = (page) => page.$$eval('.set', (rows) => rows.filter((r) => r.offsetParent).map((r) => ({
      key: r.dataset.key,
      label: r.querySelector('.lab [data-tip]') ? { tip: r.querySelector('.lab [data-tip]').dataset.tip, tab: r.querySelector('.lab [data-tip]').tabIndex } : null,
      badges: [...r.querySelectorAll('.badges .badge')].map((b) => ({ text: b.textContent, tip: b.dataset.tip ?? '', tab: b.tabIndex })),
    })));
    for (const path of ['/models#Qwen-A', '/settings'])
      await scenario(`every setting and badge on ${path} has a keyboard tooltip`, { path, open: { mode: 'advanced' } }, async ({ page }) => {
        await page.waitForSelector('.set .lab');
        const rows = await tipsOf(page);
        assert.ok(rows.length >= 5, `rows found (${rows.length})`);
        for (const r of rows) {
          assert.ok(r.label?.tip.length > 20 && r.label.tab === 0, `${r.key}: its label has a focusable tooltip`);
          for (const b of r.badges) assert.ok(b.tip.length > 10 && b.tab === 0, `${r.key}: the ${b.text} badge has a focusable tooltip`);
        }
        assert.ok(rows.some((r) => r.badges.length), 'some badge was checked');
        await page.keyboard.press('Tab');
        await page.locator('.set .lab [data-tip]').first().focus();
        await page.waitForFunction(() => document.getElementById('tip').classList.contains('show'), null, { timeout: 3000 });
        assert.equal(await page.evaluate(() => document.getElementById('tip').firstChild.textContent), rows[0].label.tip, 'keyboard focus opens the tooltip');
      });
    // A plain-worded setting or badge keeps its engineering name in the tooltip: the model-settings.json key and the launch flag.
    const FLAGS = { ctx_size: '--ctx-size', kv_quant: '--kv-quant', mtp: '--mtp', memory_budget_gb: '--memory-budget-gb', weight_budget_gb: '--weight-budget-gb', ssd_budget_gb: '--ssd-budget-gb', ssd_prefetch: '--ssd-prefetch', engram_cache_rows: '--engram-cache-rows', engram_resident_scales: '--engram-resident-scales',
      preserve_thinking: '--preserve-thinking', vision: '--vision', vision_dynamic: '--vision-dynamic', expert_cache_bias: '--expert-cache-bias', max_tokens: '--max-tokens', prefix_cache_disk_gb: '--prefix-cache-disk', prefix_cache_mem_gb: '--prefix-cache-mem', models_dir: null, port: '--port',
      prefill_chunk_max: '--prefill-chunk-max', prefill_chunk_min: '--prefill-chunk-min',
      update_check: '--no-update-check', pack_update_check: '--no-update-check', skip_mem_preflight: '--skip-mem-preflight', hf_cache: '--hf-cache' };
    const WORDS = { memory_budget_gb: /total memory budget/, weight_budget_gb: /weight & expert cache budget/, ssd_budget_gb: /expert/, ssd_prefetch: /prefetch/, expert_cache_bias: /expert cache bias/ };
    // A label that is already the common term keeps only the key and flag in its technical name.
    const KEY_ONLY = { kv_quant: 'kv_quant (--kv-quant)', mtp: 'mtp (--mtp)', vision: 'vision (--vision)' };
    const BADGE_TERMS = { Saved: /model-settings\.json/, 'Set at launch': /launch flag/, Now: /live/, 'Next load': /model load/, 'Next start': /server start/ };
    const termsOf = (page) => page.$$eval('.set', (rows) => rows.filter((r) => r.offsetParent || r.closest('details')).map((r) => ({ key: r.dataset.key, term: r.querySelector('.lab [data-tip]')?.dataset.term ?? '',
      badges: [...r.querySelectorAll('.badges .badge')].map((b) => [b.textContent, b.dataset.term ?? '']) })));
    for (const path of ['/models#Qwen-A', '/settings'])
      await scenario(`every setting and badge on ${path} names its key, its launch flag and its engineering term`, { path, open: { mode: 'advanced' }, setup: (s) => {
        s.state.models[0].keys = KEYS.map((k) => k.name);
        s.state.models[0].settings.mtp = keyState({ file: true, source: 'file' });
        s.state.server.port = { file: 12400, flag: null, default: 12345, source: 'file', locked: false, applies: 'applies at the next start' };
      } }, async ({ page }) => {
        await page.waitForSelector('.set .lab');
        const rows = await termsOf(page);
        assert.ok(rows.length >= 3, `rows found (${rows.length})`);
        const seen = new Set();
        for (const r of rows) {
          assert.ok(r.term.includes(r.key), `${r.key}: its term names the key (${r.term})`);
          if (FLAGS[r.key]) assert.ok(r.term.includes(FLAGS[r.key]), `${r.key}: its term names ${FLAGS[r.key]} (${r.term})`);
          if (WORDS[r.key]) assert.match(r.term, WORDS[r.key], `${r.key}: its engineering word`);
          if (KEY_ONLY[r.key]) assert.equal(r.term, KEY_ONLY[r.key], `${r.key}: its term does not repeat the label`);
          for (const [text, term] of r.badges) { assert.match(term, BADGE_TERMS[text], `${r.key}: the ${text} badge`); seen.add(text); }
        }
        assert.ok(seen.has(path === '/settings' ? 'Next start' : 'Saved'), `a badge was checked (${[...seen]})`);
        if (path !== '/settings') {
          assert.ok(rows.length >= 11, `every model key was checked (${rows.map((r) => r.key)})`);
          assert.ok(seen.has('Set at launch'), 'a launch-flag badge was checked');
        }
      });
    // The label is the term users know from other LLM apps; the page never says guess or Conversation cache.
    for (const path of ['/models#Qwen-A', '/settings'])
      await scenario(`${path} uses the common terms`, { path, open: { mode: 'advanced' }, setup: (s) => {
        s.state.models[0].keys = KEYS.map((k) => k.name);
        s.state.cache.namespaces.push({ id: 'dddddddd44444444', bytes: Math.round(3 * GiB), entries: 2, newest_mtime: Date.now() / 1000 - 5 * 86400, model: null, stale: true, held_by_other_process: false, tier: null });
      } }, async ({ page }) => {
        await page.waitForSelector('.set .lab');
        if (path === '/settings') assert.equal(await page.textContent('#cacheCard .card-h'), 'Prompt cache');
        else {
          const labels = await page.$$eval('.set', (rows) => Object.fromEntries(rows.map((r) => [r.dataset.key, r.querySelector('.lab [data-tip]')?.textContent])));
          assert.deepEqual([labels.kv_quant, labels.mtp, labels.vision], ['KV cache precision', 'Speculative decoding', 'Vision (image input)']);
          assert.ok((await page.$$eval('.ui-domain-pane .ui-domain-title', (ns) => ns.map((n) => n.textContent))).includes('Prompt cache'), 'the model page names its unified Prompt cache domain');
        }
        const words = await page.evaluate(() => [...document.querySelectorAll('body *:not(script):not(style)')].flatMap((n) => [...n.childNodes].filter((c) => c.nodeType === 3).map((c) => c.textContent)
          .concat(['tip', 'term'].map((k) => n.dataset[k]), n.getAttribute('aria-label'), n.title)).filter(Boolean).join('\n'));
        assert.doesNotMatch(words, /guess|conversation cache|conversation memory/i, 'no page says guess or Conversation cache');
      });
    await scenario('a model\'s facts keep their engineering names', { path: '/models#Qwen-A' }, async ({ page }) => {
      await page.waitForSelector('.facts [data-tip]');
      const facts = await page.$$eval('.facts [data-tip]', (ns) => ns.map((n) => [n.textContent, n.dataset.term ?? '']));
      const term = (re) => facts.find(([t]) => re.test(t))?.[1];
      assert.match(term(/in-memory size/), /bytes_on_disk/);
      assert.match(term(/in memory/), /bytes_resident/);
      assert.match(term(/max context/), /context_length/);
      assert.match(term(/Resident vision/), /vision/);
    });
    await scenario('a model that can stream from the SSD names expert streaming', { path: '/models#Deep-C' }, async ({ page }) => {
      await page.waitForSelector('.facts [data-tip]');
      const facts = await page.$$eval('.facts [data-tip]', (ns) => ns.map((n) => [n.textContent, n.dataset.term ?? '']));
      assert.match(facts.find(([t]) => /partly from SSD/.test(t))[1], /expert streaming.*ssd_budget_gb/);
      assert.match(facts.find(([t]) => /linked/.test(t))[1], /bytes_linked/);
    });
    await scenario('the cache card names what a plain word was before', { path: '/settings', open: { mode: 'advanced' }, setup: (s) => {
      s.state.cache.namespaces.push({ id: 'dddddddd44444444', bytes: Math.round(3 * GiB), entries: 2, newest_mtime: Date.now() / 1000 - 5 * 86400, model: null, stale: true, held_by_other_process: false, tier: null });
    } }, async ({ page }) => {
      await page.waitForSelector('#cacheRows tr');
      const heads = await page.$$eval('#cacheCard thead [data-tip]', (ns) => Object.fromEntries(ns.map((n) => [n.textContent, n.dataset.term ?? ''])));
      assert.match(heads.Entries, /prefix cache entries/);
      assert.match(heads.ID, /namespace/);
      assert.match(heads['Share used'], /tier/);
      assert.match(await page.getAttribute('#clearStale', 'data-term'), /stale/, 'Clear unused caches is the stale clear');
      assert.match(await page.getAttribute('#cacheRows td [data-term]', 'data-term'), /stale/, 'an Unused cache is stale');
    });
    await scenario('a model row is badged only when saved or pinned', { path: '/models#Qwen-A' }, async ({ page }) => {
      await page.waitForSelector(row('ctx_size'));
      assert.match(await badgesOf(page, 'ctx_size'), /Saved/);
      assert.match(await badgesOf(page, 'kv_quant'), /Set at launch/);
      assert.equal(await badgesOf(page, 'mtp'), '', 'a default row has no badge');
    });
    for (const [path, viewport] of [['/models#Qwen-A', { width: 1440, height: 900 }], ['/settings', { width: 1440, height: 900 }], ['/settings', phone]])
      await scenario(`Default (On) stays on one line on ${path} at ${viewport.width}px`, { path, open: { viewport }, setup: (s) => { s.state.models[0].defaults = { mtp: true, vision: false, preserve_thinking: true }; } }, async ({ page }) => {
        await page.waitForSelector('.tri button');
        const wrapped = await page.$$eval('.tri button', (bs) => bs.filter((b) => b.offsetParent && (b.scrollHeight > b.clientHeight || b.scrollWidth > b.clientWidth)).map((b) => b.textContent));
        assert.deepEqual(wrapped, [], 'no switch label wraps');
        assert.match(await page.textContent('.tri button'), /^Default \(/);
      });
    await scenario('a loaded model\'s cache size shows without a click', { path: '/models#Qwen-A', open: { clock: false } }, async ({ page, server }) => {
      await page.waitForSelector('.detail >> text=Clear this model', { timeout: 3000 });
      assert.match(await page.textContent('.detail'), /41\.2 GiB/);
      assert.ok(server.count('/v1/prefix-cache', 'GET') >= 1);
    });
    await scenario('KV-offload .kvp sidecars show in Settings and Models, and clear with scope kvp', { path: '/settings', setup: (s) => {
      s.state.cache.namespaces[0].kvp_bytes = Math.round(3.5 * GiB);
      s.state.cache.namespaces[1].kvp_bytes = Math.round(1.25 * GiB);
      s.state.cache.total_kvp_bytes = Math.round(4.75 * GiB);
    } }, async ({ page, server }) => {
      await page.waitForSelector('#clearKvp:not([disabled])');
      assert.match(await page.textContent('#cacheKv'), /KV-offload \(\.kvp\)/, 'Settings names the KV-offload footprint');
      assert.match(await page.textContent('#cacheKv'), /4\.75 GiB across 2 caches/);
      assert.match(await page.textContent('#cacheRows'), /3\.50 GiB \.kvp/, 'the per-cache size cell carries its .kvp footprint');
      assert.match(await page.textContent('#clearKvp'), /Clear \.kvp sidecars \(4\.75 GiB\)/, 'the bulk button carries the clearable .kvp size');
      await page.click('#clearKvp');
      assert.equal(await page.evaluate(() => document.getElementById('confirmDialog').open), true);
      assert.match(await page.textContent('#confirmDialog'), /Clear \.kvp sidecars\?/);
      assert.match(await page.textContent('#confirmDialog'), /4\.75 GiB/);
      await page.click('#confirmDialog button.danger-fill');
      await page.waitForFunction(() => /Freed 4\.75 GiB/.test(document.getElementById('toastHost').textContent));
      assert.deepEqual(server.calls.find((c) => c.path === '/v1/prefix-cache/clear').body, { scope: 'kvp' });
      await settle(page, 12_000);
      assert.equal(await page.isVisible('#clearKvp'), false, 'with 0 .kvp bytes left the button hides');
      assert.equal(server.state.cache.total_kvp_bytes, 0);
      assert.equal(server.state.cache.namespaces[0].kvp_bytes, 0);
      assert.equal(server.state.cache.namespaces[1].kvp_bytes, 0);
    });
    await scenario('the Models Prompt Cache meter names the model\'s .kvp footprint', { path: '/models#Qwen-A', setup: (s) => {
      s.state.cache.namespaces[0].kvp_bytes = Math.round(3.5 * GiB);
      s.state.cache.total_kvp_bytes = Math.round(3.5 * GiB);
    } }, async ({ page }) => {
      await page.waitForSelector('.detail >> text=Clear this model', { timeout: 3000 });
      assert.match(await page.textContent('.detail'), /3\.50 GiB \.kvp/, 'the Prompt Cache meter caption shows the .kvp footprint');
      assert.match(await page.textContent('.domain-cache-box'), /entries · 3\.50 GiB \.kvp · last used/, 'the .kvp size sits between entries and last used');
    });
    await scenario('Issue #1365: Prompt cache card measures physical bytes against cap and shows deduplicated logical size as a muted sub-line', { path: '/settings', setup: (s) => {
      s.state.server.prefix_cache_disk_gb.file = 400;
      s.state.server.prefix_cache_disk_gb.effective_bytes = 400 * GiB;
      s.state.cache.total_bytes = 184 * GiB;
      s.state.cache.total_logical_bytes = 437 * GiB;
      s.state.cache.namespaces = [
        {
          id: 'aaaaaaaa11111111',
          bytes: 184 * GiB,
          logical_bytes: 437 * GiB,
          kvp_bytes: 0,
          entries: 24,
          newest_mtime: Date.now() / 1000 - 120,
          model: 'Qwen-A',
          stale: false,
          held_by_other_process: false,
          tier: { used_bytes: 184 * GiB, cap_bytes: 400 * GiB, entries: 24, written_bytes: 500 * GiB },
        },
      ];
    } }, async ({ page }) => {
      await page.waitForSelector('#cacheRows tr');
      assert.equal(await page.textContent('#cacheUsage'), '184 GiB of 400 GiB assigned');
      assert.notEqual(await page.getAttribute('#cacheMeter', 'data-tone'), 'err', 'physical 184 GiB / 400 GiB cap must not render red/overfull');
      assert.equal(await page.getAttribute('#cacheMeter', 'data-tone'), 'ok');
      assert.equal(await page.getAttribute('#cacheMeter', 'aria-valuenow'), '46');
      assert.equal(await page.textContent('#clearAll'), 'Clear all caches (184 GiB)…');
      const sizeCell = await page.textContent('#cacheRows tr:first-child td:nth-child(2)');
      assert.match(sizeCell, /184 GiB/, 'Size cell leads with physical bytes');
      assert.match(sizeCell, /437 GiB logical/, 'Size cell shows deduplicated logical size as a muted sub-line');
      assert.equal(await page.textContent('#cacheRows tr:first-child td:nth-child(2) .muted'), '437 GiB logical');
      // Models page meter & Clear button also reflect physical 184 GiB / 400 GiB.
      await page.click('#navModels');
      await page.waitForSelector('.detail >> text=Clear this model', { timeout: 3000 });
      assert.match(await page.textContent('.domain-cache-box'), /SSD cache used: 184 GiB \/ 400 GiB/);
      assert.match(await page.textContent('.domain-cache-box button'), /Clear this model's cache \(184 GiB\)/);
    });
    await scenario('About shows the version as soon as /props answers', { path: '/settings', setup: (s) => {
      s.state.hooks['/props'] = async () => { await new Promise((resolve) => { s.releaseProps = resolve; }); return null; };
    } }, async ({ page, server }) => {
      await page.waitForSelector('#cacheCard:not([hidden])');
      await page.waitForFunction(() => document.getElementById('aboutVersion').textContent === '-');
      server.releaseProps();
      await page.waitForFunction(() => document.getElementById('aboutVersion').textContent === 'v9.9.9', null, { timeout: 2000 });
    });
    await scenario('Models and Available each name both sizes: in-memory size and full weight size', { path: '/models#Deep-C', setup: (s) => {
      const pack = { repo: 'beamster/Deep-Sushi', name: 'deep', tag: '', size_bytes: 150 * GiB, tier_gb: 64, fits: true, streams_experts: true, recommended: false, installed: true, path: '/models/Deep-C', partial_bytes: null, update: null, launch: null };
      s.state.hooks['/v1/downloads'] = async () => ({ status: 200, contentType: 'application/json', body: JSON.stringify({ ram_bytes: 128 * GiB, ram_gb: 128, update_check: true, catalog: 'ready', refreshing: false, dest: { path: '/models', source: 'default', locked: false, free_bytes: 900 * GiB, volume: 'Data' }, jobs: [], packs: [pack] }) });
    } }, async ({ page }) => {
      await page.waitForFunction(() => /150 GiB full weight size/.test(document.querySelector('.detail .facts')?.textContent ?? ''), null, { timeout: 8000 });
      const facts = await page.textContent('.detail .facts');
      assert.match(facts, /96\.0 GiB in-memory size/);
      assert.match(await page.getAttribute('.detail .facts >> text=full weight size', 'data-tip'), /ngram_table\.bin/);
      await page.click('#modelsTabAvailable');
      await page.waitForSelector('.dl-row');
      const meta = await page.textContent('.dl-row[data-repo="beamster/Deep-Sushi"] .meta');
      assert.match(meta, /150 GiB full weight size/);
      assert.match(meta, /96\.0 GiB in-memory size/);
    });
    await scenario('Models shows the full weight size from the model row when the catalog does not list the pack', { path: '/models#Qwen-A', setup: (s) => { s.state.models[0].bytes_total = 150 * GiB; } }, async ({ page }) => {
      await page.waitForSelector('.detail .facts');
      const facts = await page.textContent('.detail .facts');
      assert.match(facts, /38\.0 GiB in-memory size/);
      assert.match(facts, /150 GiB full weight size/);
    });
    await scenario('Load says what the server unloaded, and the button warns first', { path: '/models#GLM-B', setup: (s) => {
      s.state.hooks['/v1/load-model'] = async () => { s.state.models[0].state = 'unloaded'; return null; };
    } }, async ({ page }) => {
      await page.waitForSelector('.d-actions button');
      assert.match(await page.getAttribute('.d-actions >> text=Load', 'title'), /May unload Qwen-A/);
      assert.match(await page.getAttribute('.list [data-id="GLM-B"] button', 'title'), /May unload Qwen-A/);
      await page.click('.d-actions >> text=Load');
      await page.waitForFunction(() => /Loaded GLM-B · unloaded Qwen-A/.test(document.getElementById('toastHost').textContent));
    });
    await scenario('Load beside nothing else says only Loaded', { path: '/models#GLM-B', setup: (s) => { s.state.models[0].state = 'unloaded'; } }, async ({ page }) => {
      await page.waitForSelector('.d-actions button');
      assert.equal(await page.getAttribute('.d-actions >> text=Load', 'title'), null);
      await page.click('.d-actions >> text=Load');
      await page.waitForFunction(() => /Loaded GLM-B/.test(document.getElementById('toastHost').textContent));
      assert.doesNotMatch(await page.textContent('#toastHost'), /unloaded/);
    });
    await scenario('help text names no control the page lacks and no literal markup', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#portNum');
      const text = await page.textContent('#settingsPanel');
      assert.doesNotMatch(text, /Check for updates|sushi pull|`/);
      assert.match(await page.textContent('.set[data-key="update_check"] .help'), /Off stops automatic checks; a check you start yourself still runs\./);
      assert.match(await page.textContent('.set[data-key="pack_update_check"] .help'), /Off stops automatic checks, the Available list's included; Check again on Available still looks\./);
    });
    await scenario('a failed load after a reload still says why', { path: '/models#Broke-D', setup: (s) => { s.state.models[3].error = 'OutOfMemory'; } }, async ({ page }) => {
      await page.waitForSelector('.detail .alert.err:not([hidden])');
      assert.match(await page.textContent('.detail .alert.err'), /Load failed: OutOfMemory/);
      assert.doesNotMatch(await page.textContent('.detail .alert.err'), /last load failed/);
    });
    await scenario('an empty Models page points at Downloads', { path: '/models', setup: (s) => { s.state.models = []; } }, async ({ page }) => {
      await page.waitForSelector('#modelsList .empty');
      assert.match(await page.textContent('#modelsList .empty'), /Download/);
      await page.click('#modelsList .empty >> text=See available packs');
      await page.waitForFunction(() => location.pathname === '/downloads');
    });
    await scenario('one Reload at a time: the callout replaces the header button', { path: '/models#Qwen-A', setup: (s) => { s.state.models[0].loaded_with = { ctx_size: 1024 }; } }, async ({ page, server }) => {
      await page.waitForSelector('.callout:visible');
      const reloads = () => page.$$eval('#modelsDetail button', (bs) => bs.filter((b) => b.offsetParent && /^Reload/.test(b.textContent)).map((b) => b.textContent));
      assert.deepEqual(await reloads(), ['Reload now']);
      server.state.models[0].loaded_with = { ctx_size: 65536 };
      await settle(page, 16_000);
      assert.deepEqual(await reloads(), ['Reload'], 'with nothing to apply the header keeps Reload');
    });
    await scenario('a pack update opens Downloads at that pack, never sushi pull', { path: '/models#Deep-C', setup: (s) => {
      const pack = { repo: 'beamster/Deep-Sushi', name: 'deep', tag: '', size_bytes: 96 * GiB, tier_gb: 64, fits: true, streams_experts: true, recommended: false, installed: true, path: '/models/Deep-C', partial_bytes: null, update: { current: '1.0', latest: '2.0' }, launch: null };
      const other = { ...pack, repo: 'beamster/Other-Sushi', name: 'other', update: null, installed: false, path: null };
      s.state.hooks['/v1/downloads'] = async () => ({ status: 200, contentType: 'application/json', body: JSON.stringify({ ram_bytes: 128 * GiB, ram_gb: 128, update_check: true, catalog: 'ready', refreshing: false, dest: { path: '/models', source: 'default', locked: false, free_bytes: 900 * GiB, volume: 'Data' }, jobs: [], packs: [other, pack] }) });
    } }, async ({ page }) => {
      await page.waitForSelector('.callout:visible');
      const text = await page.textContent('#modelsDetail .callout:visible');
      assert.match(text, /newer version of this model \(2\.0\) is available/);
      assert.doesNotMatch(text, /sushi pull/);
      await page.click('#modelsDetail .callout:visible button');
      await page.waitForFunction(() => location.pathname === '/downloads');
      await page.waitForSelector('.dl-row[data-repo="beamster/Deep-Sushi"]');
      assert.equal(await page.evaluate(() => document.querySelector('.dl-row[data-repo="beamster/Deep-Sushi"]').classList.contains('pick')), true, 'the pack is marked');
      assert.equal(await page.evaluate(() => document.querySelector('.dl-row[data-repo="beamster/Other-Sushi"]').classList.contains('pick')), false);
    });
    await scenario('Settings Save appears only for a changed value; empty plus Save sends null; no Use default buttons', { path: '/settings', setup: (s) => {
      s.state.server.port.file = 8080;
      s.state.server.models_dir.file = '/extra/packs';
    } }, async ({ page, server }) => {
      await page.waitForSelector('#portNum');
      for (const id of ['cacheSave', 'portSave']) assert.equal(await page.isVisible(`#${id}`), false, `${id} waits for a change`);
      for (const id of ['cacheDefault', 'dirDefault', 'portDefault']) assert.equal(await page.locator(`#${id}`).count(), 0, `${id} is gone`);
      await page.fill('#portNum', '');
      assert.equal(await page.textContent('#portSave'), 'Use default');
      await page.click('#portSave');
      await page.fill('#cacheGb', '');
      await page.click('#cacheSave');
      while (server.count('/v1/settings', 'POST') < 2) await page.waitForTimeout(50);
      await page.waitForSelector('#cacheSave:not([aria-busy])', { state: 'attached' });
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body), [{ server: { port: null } }, { server: { prefix_cache_disk_gb: null } }]);
      await page.fill('#cacheGb', '7');
      assert.equal(await page.textContent('#cacheSave'), 'Save');
      assert.equal(await page.isVisible('#cacheSave'), true);
    });
    await scenario('a refused server setting is shown on its row, once, with no toast', { path: '/settings', setup: (s) => {
      s.state.hooks['/v1/settings'] = (body, method) => method === 'POST' && body.server && 'port' in body.server ? { status: 400, contentType: 'application/json', body: JSON.stringify({ error: { message: 'port 80 needs root; pick 1024 or higher' } }) } : null;
    } }, async ({ page }) => {
      await page.waitForSelector('#portNum');
      await page.fill('#portNum', '80');
      await page.click('#portSave');
      await settle(page, 400);
      assert.match(await page.textContent('.set[data-key="port"] .bad'), /port 80 needs root/);
      assert.equal(await page.locator('#toastHost .toast').count(), 0, 'the row already says it');
      await page.fill('#portNum', '81');
      assert.equal(await page.textContent('.set[data-key="port"] .bad'), '', 'typing clears the refusal');
    });
    await scenario('Expert cache bias is a segmented Off/Low/Medium/High/Max/Auto control with no checkbox or slider, Off by default', { path: '/models#Deep-C', open: { mode: 'advanced' },
      setup: (s) => { s.state.models[2].keys = [...BASE_KEYS, 'ssd_budget_gb', 'expert_cache_bias']; s.state.models[2].defaults = { ...s.state.models[2].defaults, expert_cache_bias: 'off' }; } }, async ({ page, server }) => {
      const seg = `${row('expert_cache_bias')} .seg`;
      await page.waitForSelector(seg);
      assert.match(await page.textContent(`${row('expert_cache_bias')} .lab`), /Expert cache bias/);
      assert.match(await page.textContent(`${row('expert_cache_bias')}`), /Approximate routing for faster SSD streaming/);
      assert.equal(await page.locator(`${row('expert_cache_bias')} input[type="checkbox"]`).count(), 0, 'no checkbox');
      assert.equal(await page.locator(`${row('expert_cache_bias')} input[type="range"]`).count(), 0, 'no slider');
      assert.deepEqual(await page.locator(`${seg} button:not([hidden])`).allTextContents(), ['Off', 'Low', 'Medium', 'High', 'Max', 'Auto']);
      assert.equal(await page.getAttribute(`${seg} button:text-is("Off")`, 'aria-pressed'), 'true', 'Off is pressed by default');
      await page.click(`${seg} button:text-is("Medium")`);
      assert.equal(await page.getAttribute(`${seg} button:text-is("Medium")`, 'aria-pressed'), 'true');
      // Rebuilding rows on a settings poll keeps the unset baseline, so clicking Off clears the dirty state.
      server.state.models[2].keys = [...BASE_KEYS, 'ssd_budget_gb', 'ssd_prefetch', 'expert_cache_bias'];
      await settle(page, 16_000);
      await page.waitForSelector(row('ssd_prefetch'));
      assert.equal(await page.getAttribute(`${seg} button:text-is("Medium")`, 'aria-pressed'), 'true');
      await page.click(`${seg} button:text-is("Off")`);
      assert.equal(await page.isVisible('.savebar'), false, 'reverting to Off on an unset model leaves 0 changes');
      await page.click(`${seg} button:text-is("Medium")`);
      await page.click('.savebar button:text-is("Save")');
      await page.waitForSelector('.toast');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { model: 'Deep-C', set: { expert_cache_bias: 'medium' } });
    });
    await scenario('a saved Expert cache bias value the server ignores shows on its row, with Off pressed', { path: '/models#Deep-C', open: { mode: 'advanced' },
      setup: (s) => { s.state.models[2].keys = [...BASE_KEYS, 'ssd_budget_gb', 'expert_cache_bias']; s.state.models[2].defaults = { ...s.state.models[2].defaults, expert_cache_bias: 'off' };
        s.state.models[2].settings = allKeys({ expert_cache_bias: keyState({ invalid: { key: 'expert_cache_bias', value: 3, expected: 'one of off, low, medium, high, max, or a number from 0 to 2' } }) }); } }, async ({ page }) => {
      const seg = `${row('expert_cache_bias')} .seg`;
      await page.waitForSelector(seg);
      assert.equal(await page.getAttribute(`${seg} button:text-is("Off")`, 'aria-pressed'), 'true', 'an ignored saved value loads exact, so Off is pressed');
      const bad = await page.textContent(`${row('expert_cache_bias')} .bad`);
      assert.match(bad, /3/);
      assert.match(bad, /one of off, low, medium, high, max, or a number from 0 to 2/);
      assert.match(bad, /ignored/);
    });
    await scenario('turning Expert cache bias off from a saved preset or legacy float saves "off"', { path: '/models#Deep-C', open: { mode: 'advanced' },
      setup: (s) => { s.state.models[2].keys = [...BASE_KEYS, 'ssd_budget_gb', 'expert_cache_bias']; s.state.models[2].defaults = { ...s.state.models[2].defaults, expert_cache_bias: 'off' };
        s.state.models[2].settings = allKeys({ expert_cache_bias: keyState({ file: 0.6, source: 'file' }) }); } }, async ({ page, server }) => {
      const seg = `${row('expert_cache_bias')} .seg`;
      await page.waitForSelector(seg);
      assert.equal(await page.locator(`${seg} button[aria-pressed="true"]`).count(), 0, 'custom numeric value matches no preset button');
      assert.match(await page.textContent(`${row('expert_cache_bias')} .hint`), /Custom value \(0\.6\)/);
      await page.click(`${seg} button:text-is("Off")`);
      assert.equal(await page.getAttribute(`${seg} button:text-is("Off")`, 'aria-pressed'), 'true');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForSelector('.toast');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { model: 'Deep-C', set: { expert_cache_bias: 'off' } });
    });
    await scenario('--expert-cache-bias at launch locks Expert cache bias, highlights a preset, and names the flag', { path: '/models#Deep-C', open: { mode: 'advanced' },
      setup: (s) => { s.state.models[2].keys = [...BASE_KEYS, 'expert_cache_bias']; s.state.models[2].settings = allKeys({ expert_cache_bias: keyState({ flag: 'medium', source: 'flag', locked: true }) }); } }, async ({ page }) => {
      const seg = `${row('expert_cache_bias')} .seg`;
      await page.waitForSelector(seg);
      for (const name of ['Off', 'Low', 'Medium', 'High', 'Max', 'Auto']) {
        assert.equal(await page.isDisabled(`${seg} button:text-is("${name}")`), true);
      }
      assert.equal(await page.getAttribute(`${seg} button:text-is("Medium")`, 'aria-pressed'), 'true');
      assert.match(await page.textContent(row('expert_cache_bias')), /--expert-cache-bias medium/);
    });
    await scenario('Expert cache bias hides Auto when limits.expert_cache_bias.choices omits it and lets a preset replace stale saved "auto"', { serverOpts: { limits: true }, path: '/models#Deep-C', open: { mode: 'advanced' },
      setup: (s) => {
        s.state.models[2].keys = [...BASE_KEYS, 'expert_cache_bias'];
        s.state.models[2].limits = { ...s.state.models[2].limits, expert_cache_bias: { choices: ['off', 'low', 'medium', 'high', 'max'], why: "This model's cache bias has no adaptive controller." } };
        s.state.models[2].settings = allKeys({ expert_cache_bias: keyState({ file: 'auto', source: 'file' }) });
      } }, async ({ page, server }) => {
      const seg = `${row('expert_cache_bias')} .seg`;
      await page.waitForSelector(seg);
      assert.deepEqual(await page.locator(`${seg} button:not([hidden])`).allTextContents(), ['Off', 'Low', 'Medium', 'High', 'Max']);
      assert.equal(await page.isVisible(`${seg} button:text-is("Auto")`), false);
      assert.equal(await page.locator(`${seg} button[aria-pressed="true"]`).count(), 0, 'stale saved auto does not press any button');
      assert.match(await page.textContent(`${row('expert_cache_bias')} .hint`), /no adaptive controller/);
      await page.click(`${seg} button:text-is("High")`);
      assert.equal(await page.isVisible(`${seg} button:text-is("Auto")`), false, 'clicking High keeps Auto hidden');
      assert.equal(await page.getAttribute(`${seg} button:text-is("High")`, 'aria-pressed'), 'true');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForSelector('.toast');
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { model: 'Deep-C', set: { expert_cache_bias: 'high' } });
    });
    await scenario('ssd_prefetch supports Auto toggle button, typed percent, inline float validation, and launch-flag lock', {
      path: '/models#Deep-C',
      open: { mode: 'advanced' },
      setup: (s) => {
        s.state.models[2].keys = [...BASE_KEYS, 'ssd_budget_gb', 'ssd_prefetch'];
      },
    }, async ({ page, server }) => {
      const pf = row('ssd_prefetch');
      await page.waitForSelector(`${pf} .row-in input`);
      const input = page.locator(`${pf} .row-in input`);
      const autoBtn = page.locator(`${pf} .row-in button:text-is("Auto")`);
      assert.equal(await autoBtn.getAttribute('aria-pressed'), 'false');
      await autoBtn.click();
      assert.equal(await input.inputValue(), 'auto');
      assert.equal(await autoBtn.getAttribute('aria-pressed'), 'true');
      assert.match(await page.textContent(`${pf} .hint`), /Adaptive \(starts at 65%\)/);
      await page.click('.savebar button:text-is("Save")');
      await settle(page);
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { model: 'Deep-C', set: { ssd_prefetch: 'auto' } });
      await input.fill('6.5');
      assert.equal(await autoBtn.getAttribute('aria-pressed'), 'false');
      assert.equal(await input.getAttribute('aria-invalid'), 'true');
      assert.match(await page.textContent(`${pf} .bad`), /Enter auto or a whole number from 0 to 100/);
      await input.fill('40');
      assert.equal(await input.getAttribute('aria-invalid'), 'false');
      await page.click('.savebar button:text-is("Save")');
      await settle(page);
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').at(-1).body, { model: 'Deep-C', set: { ssd_prefetch: 40 } });
    });
    await scenario('--ssd-prefetch auto launch lock disables both input and Auto button', {
      path: '/models#Deep-C',
      open: { mode: 'advanced' },
      setup: (s) => {
        s.state.models[2].keys = [...BASE_KEYS, 'ssd_budget_gb', 'ssd_prefetch'];
        s.state.models[2].settings = allKeys({ ssd_prefetch: keyState({ flag: 'auto', source: 'flag', locked: true }) });
      },
    }, async ({ page }) => {
      const pf = row('ssd_prefetch');
      await page.waitForSelector(`${pf} .row-in input`);
      assert.equal(await page.isDisabled(`${pf} .row-in input`), true);
      assert.equal(await page.isDisabled(`${pf} .row-in button:text-is("Auto")`), true);
      assert.equal(await page.locator(`${pf} .row-in input`).inputValue(), 'auto');
      assert.equal(await page.getAttribute(`${pf} .row-in button:text-is("Auto")`, 'aria-pressed'), 'true');
      assert.match(await page.textContent(pf), /--ssd-prefetch auto/);
    });
    await scenario('a refused model setting names a label, not a key, and raises no toast', { serverOpts: { limits: true }, path: '/models#Qwen-A', open: { mode: 'advanced' } }, async ({ page }) => {
      await page.waitForSelector(`${row('max_concurrent')} input`);
      await page.fill(`${row('max_concurrent')} input`, '2');
      await page.click('.savebar button:text-is("Save")');
      await settle(page, 500);
      const bad = await page.textContent(`${row('max_concurrent')} .bad`);
      assert.match(bad, /^Max concurrent requests is not supported by this model/);
      assert.doesNotMatch(bad, /max_concurrent/);
      assert.equal(await page.locator('#toastHost .toast').count(), 0);
    });
    await scenario('a bad number says "1 or more" and the save bar counts the invalid one', { path: '/models#Qwen-A', open: { mode: 'advanced' } }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.fill(`${row('max_tokens')} input`, '12x');
      assert.match(await page.textContent(`${row('max_tokens')} .bad`), /1 or more/);
      assert.doesNotMatch(await page.textContent(`${row('max_tokens')} .bad`), /4294967295/);
      assert.match(await page.textContent('.savebar'), /2 changes · 1 invalid/);
      await page.fill(`${row('max_tokens')} input`, '');
      await page.fill(`${row('max_concurrent')} input`, '2');
      assert.match(await page.textContent('.savebar'), /2 changes/);
      assert.doesNotMatch(await page.textContent('.savebar'), /invalid/);
    });
    await scenario('a failed load is announced once on the page that shows it', { path: '/models#GLM-B', setup: (s) => { s.state.loadFails = true; } }, async ({ page }) => {
      await page.waitForSelector('.d-actions button');
      await page.click('.d-actions >> text=Load');
      await page.waitForSelector('.detail .alert.err:not([hidden])');
      assert.equal(await page.locator('#toastHost .toast').count(), 0, 'no toast beside the alert');
      assert.doesNotMatch(await page.textContent('.list [data-id="GLM-B"] .meta'), /out of memory/, 'and the selected row only says it failed');
    });
    await scenario('an empty cache hides its Clear buttons and says Empty', { path: '/settings', setup: (s) => { s.state.cache.namespaces = []; s.state.cache.total_bytes = 0; } }, async ({ page }) => {
      await page.waitForSelector('#cacheUsage');
      assert.match(await page.textContent('#cacheUsage'), /^Empty · 100 GiB assigned$/);
      assert.equal(await page.isVisible('#clearStale'), false);
      assert.equal(await page.isVisible('#clearAll'), false);
      assert.doesNotMatch(await page.innerText('#cacheCard'), /0 KiB|Unused:/);
    });
    await scenario('a locked KV row shows no hint about unavailable choices', { serverOpts: { limits: true }, path: '/models#Qwen-A' }, async ({ page }) => {
      await page.waitForSelector(row('kv_quant'));
      assert.equal(await page.textContent(`${row('kv_quant')} .hint`), '');
    });
    await scenario('offline makes the dimmed areas inert, not just faded', { path: '/models#Qwen-A' }, async ({ page, server }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      server.state.down = true;
      await settle(page, 6000);
      await settle(page, 6000);
      assert.equal(await page.evaluate(() => document.getElementById('modelsMd').inert), true);
      assert.equal(await page.evaluate(() => document.getElementById('modelsAlert').closest('[inert]') === null), true, 'Retry stays usable');
      server.state.down = false;
      await settle(page, 6000);
      await settle(page, 6000);
      assert.equal(await page.evaluate(() => document.getElementById('modelsMd').inert), false);
    });
    await scenario('offline on Settings makes every card inert', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#cacheCard:not([hidden])');
      server.state.down = true;
      await settle(page, 6000);
      await settle(page, 6000);
      assert.deepEqual(await page.$$eval('#settingsPanel section.card:not([hidden])', (cs) => cs.filter((c) => !c.inert).map((c) => c.id)), []);
    });

    await scenario('the model page has no GPU memory limit; Settings shows the three wire limits now beside its command', { path: '/models#Deep-C' }, async ({ page }) => {
      await page.waitForSelector('#modelsDetail h2');
      await settle(page);
      assert.equal(await page.locator('#modelsDetail .gpu-limit').count(), 0, 'the limit lives on Settings alone');
      await page.click('#navSettings');
      await page.waitForSelector('#wiredCard:not([hidden])');
      assert.equal(await page.textContent('#wiredCard .kv'), 'iogpu.wired_limit_mb40.0 GiBvm.global_user_wire_limit40.0 GiBvm.user_wire_limit38.0 GiB');
      assert.equal(await page.isVisible('#wiredCard .warn'), false, 'sushi uses the GPU limit that reads now');
    });
    await scenario('a GPU limit raised since start says on Settings to restart; an undeclared one reads macOS default', { path: '/settings', setup: (s) => { s.state.gpuLimit.iogpu_mb = 45056; } }, async ({ page, server }) => {
      await page.waitForSelector('#wiredCard .warn:not([hidden])');
      assert.equal(await page.textContent('#wiredCard .warn'), 'sushi started with 40.0 GiB. Restart sushi to use the new GPU limit.');
      Object.assign(server.state.gpuLimit, { iogpu_mb: 0, in_use_mb: 0 });
      await page.evaluate(() => window.dispatchEvent(new Event('focus')));
      await settle(page);
      assert.match(await page.textContent('#wiredCard .kv'), /^iogpu\.wired_limit_mbmacOS default/);
      assert.equal(await page.isVisible('#wiredCard .warn'), false);
    });
    await scenario('Settings opens with a copyable wired-limit command, adjustable and saved in the browser', { path: '/settings' }, async ({ page }) => {
      await page.waitForSelector('#wiredCard:not([hidden])');
      assert.equal(await page.evaluate(() => document.getElementById('wiredCard').compareDocumentPosition(document.getElementById('secStorage')) & 4), 4, 'it sits before Storage');
      assert.equal(await page.inputValue('#wiredMb'), '44000', 'the default is the RAM in GB less 4');
      assert.equal(await page.textContent('#wiredCmd'), 'sudo sysctl iogpu.wired_limit_mb=44000 vm.global_user_wire_limit=46137344000 vm.user_wire_limit=46137344000');
      assert.equal(await page.isVisible('#wiredSave'), false, 'nothing to save yet');
      // #wiredMb must not be crushed inside .row-in; the default note lives in .hint directly below .row-in.
      const wiredLayout = await page.evaluate(() => {
        const input = document.getElementById('wiredMb');
        const row = document.querySelector('#wiredCard .set[data-key="wired_limit_mb"]');
        const rowIn = row?.querySelector('.row-in');
        const hint = row?.querySelector('.hint');
        const inRect = input?.getBoundingClientRect();
        const hintRect = hint?.getBoundingClientRect();
        return {
          inWidth: inRect ? inRect.width : 0,
          inBottom: inRect ? inRect.bottom : 0,
          hintTop: hintRect ? hintRect.top : 0,
          hintText: hint?.textContent || '',
          hintInRowIn: !!(rowIn && hint && rowIn.contains(hint)),
        };
      });
      assert.ok(wiredLayout.inWidth >= 100, `#wiredMb must not be crushed (got width ${wiredLayout.inWidth}px)`);
      assert.equal(wiredLayout.hintInRowIn, false, 'default note must sit outside .row-in');
      assert.ok(wiredLayout.hintTop >= wiredLayout.inBottom - 1, 'default note .hint must sit below #wiredMb');
      assert.equal(wiredLayout.hintText, 'Default 44000 (Mac memory 48 GB less 4)');
      await page.fill('#wiredMb', '125000');
      assert.equal(await page.textContent('#wiredCmd'), 'sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000');
      await page.evaluate(() => { window.__copied = null; Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: async (t) => { window.__copied = t; } } }); });
      await page.click('#wiredCard button[aria-label="Copy command"]');
      await page.waitForFunction(() => window.__copied);
      assert.equal(await page.evaluate(() => window.__copied), 'sudo sysctl iogpu.wired_limit_mb=125000 vm.global_user_wire_limit=131072000000 vm.user_wire_limit=131072000000');
      await page.fill('#wiredMb', '12e3');
      assert.equal(await page.isDisabled('#wiredSave'), true, 'a value that is not a whole number cannot be saved');
      await page.fill('#wiredMb', '125000');
      await page.click('#wiredSave');
      await page.reload();
      await page.waitForSelector('#wiredCard:not([hidden])');
      assert.equal(await page.inputValue('#wiredMb'), '125000', 'the saved value survives a reload');
      assert.match(await page.textContent('#wiredCmd'), /^sudo sysctl iogpu\.wired_limit_mb=125000 /);
      await page.fill('#wiredMb', '');
      await page.click('#wiredSave');
      await page.reload();
      await page.waitForSelector('#wiredCard:not([hidden])');
      assert.equal(await page.inputValue('#wiredMb'), '44000', 'an empty box goes back to the default');
    });
    await scenario('unknown RAM hides the wired-limit command', { path: '/settings', setup: (s) => { s.state.gpuLimit = null; } }, async ({ page }) => {
      await page.waitForSelector('#cacheCard:not([hidden])');
      assert.equal(await page.isVisible('#wiredCard'), false);
    });

    await scenario('Change folder browses the server\'s folders and saves the pick, then rescans', { path: '/models' }, async ({ page, server }) => {
      await page.click('#modelsDirChange');
      await page.waitForSelector('#folderPicker[open] #folderList >> text=beamster');
      assert.equal(await page.textContent('#folderTitle'), 'Models folder');
      assert.equal(await page.inputValue('#folderPath'), '/h/.sushi/models', 'it opens on the folder in use');
      assert.equal(await page.isVisible('#folderAlt'), false, 'no default to go back to');
      await page.fill('#folderPath', '/Volumes/ssd');
      await page.press('#folderPath', 'Enter');
      await page.click('#folderList >> text=models');
      await page.waitForFunction(() => document.getElementById('folderPath').value === '/Volumes/ssd/models');
      await page.click('#folderChoose');
      await page.waitForSelector('#folderPicker:not([open])', { state: 'attached' });
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body), [{ server: { models_dir: '/Volumes/ssd/models' } }]);
      await page.waitForFunction(() => document.getElementById('modelsDir').textContent.includes('/Volumes/ssd/models'));
    });
    await scenario('a refused folder keeps the picker open with the server\'s reason', { path: '/models', setup: (s) => { s.state.browseRefused = true; } }, async ({ page, server }) => {
      await page.click('#modelsDirChange');
      await page.waitForSelector('#folderError:not([hidden])');
      assert.match(await page.textContent('#folderError'), /loopback server bind\. Type the folder's full path above to use it\./);
      await page.fill('#folderPath', 'relative/path');
      assert.equal(await page.isDisabled('#folderChoose'), true, 'only an absolute path is taken as typed');
      await page.fill('#folderPath', '/nowhere');
      await page.click('#folderChoose');
      await page.waitForFunction(() => document.getElementById('folderError').textContent === 'No such folder.');
      assert.equal(await page.evaluate(() => document.getElementById('folderPicker').open), true);
      await page.fill('#folderPath', '/Volumes/ssd');
      await page.click('#folderChoose');
      await page.waitForSelector('#folderPicker:not([open])', { state: 'attached' });
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1), { server: { models_dir: '/Volumes/ssd' } });
    });
    await scenario('the folder picker opens calmly on a default folder that does not exist yet', { path: '/models', setup: (s) => { delete s.state.folders['/h/.sushi/models']; } }, async ({ page }) => {
      await page.click('#modelsDirChange');
      await page.waitForSelector('#folderPicker[open] #folderList >> text=models');
      assert.equal(await page.isVisible('#folderError'), false, 'no error on open');
      assert.equal(await page.inputValue('#folderPath'), '/h/.sushi', 'it shows the nearest folder that exists');
      assert.match(await page.textContent('#folderNote'), /\/h\/\.sushi\/models does not exist yet/);
      assert.equal(await page.isEnabled('#folderChoose'), true);
    });
    const privacy = 'no permission to read this folder: macOS privacy settings keep it from sushi; allow the app that runs sushi in System Settings → Privacy & Security → Files and Folders (Removable Volumes for an external drive) or Full Disk Access';
    await scenario('a models folder macOS keeps from sushi is named so, never "Not a folder", and is not swapped for a parent', { path: '/models', setup: (s) => { s.state.denied['/Volumes/ETH-Storage-ZHITAI/Models'] = privacy; s.state.server.models_dir.file = '/Volumes/ETH-Storage-ZHITAI/Models'; s.state.server.models_dir.source = 'file'; } }, async ({ page, server }) => {
      const sentence = `N${privacy.slice(1)}.`;
      await page.click('#modelsDirChange');
      await page.waitForSelector('#folderError:not([hidden])');
      assert.equal(await page.textContent('#folderError'), sentence);
      assert.equal(await page.isVisible('#folderNote'), false, 'a folder it may not read is not called missing');
      assert.equal(await page.inputValue('#folderPath'), '/Volumes/ETH-Storage-ZHITAI/Models');
      const browses = () => server.calls.filter((c) => c.path === '/v1/tools' && c.body?.browse).length;
      assert.equal(browses(), 1, 'no walk up to a parent');
      assert.equal(await page.isDisabled('#folderChoose'), true);
      await page.fill('#folderPath', '/Volumes/ETH-Storage-ZHITAI/Models/');
      await page.press('#folderPath', 'Enter');
      await page.waitForFunction(() => document.getElementById('folderList').textContent === '' && !document.getElementById('folderError').hidden);
      assert.equal(browses(), 2);
      assert.equal(await page.textContent('#folderError'), sentence);
      assert.equal(await page.isDisabled('#folderChoose'), true);
    });
    await scenario('a typed path that is no folder gets a plain sentence and cannot be used', { path: '/models' }, async ({ page, server }) => {
      await page.click('#modelsDirChange');
      await page.waitForSelector('#folderPicker[open] #folderList >> text=beamster');
      await page.fill('#folderPath', '/does/not/exist');
      await page.press('#folderPath', 'Enter');
      await page.waitForSelector('#folderError:not([hidden])');
      assert.equal(await page.textContent('#folderError'), 'No such folder.');
      assert.equal(await page.isDisabled('#folderChoose'), true, 'a path the server just refused is not offered');
      const browses = server.calls.filter((c) => c.path === '/v1/tools').length;
      await page.fill('#folderPath', '');
      await page.press('#folderPath', 'Enter');
      await page.waitForTimeout(150);
      assert.equal(server.calls.filter((c) => c.path === '/v1/tools').length, browses, 'an empty path asks nothing');
    });
    await scenario('a chosen folder can go back to the default', { path: '/models', setup: (s) => { s.state.server.models_dir.file = '/Volumes/ssd/models'; s.state.server.models_dir.source = 'file'; } }, async ({ page, server }) => {
      await page.click('#modelsDirChange');
      await page.waitForSelector('#folderPicker[open]');
      assert.equal(await page.inputValue('#folderPath'), '/Volumes/ssd/models');
      await page.click('#folderAlt');
      await page.waitForSelector('#folderPicker:not([open])', { state: 'attached' });
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body), [{ server: { models_dir: null } }]);
    });
    await scenario('a --model-dir launch flag leaves the folder shown and offers no change', { path: '/models', serverOpts: { dirLocked: true } }, async ({ page }) => {
      await page.waitForFunction(() => document.getElementById('modelsDir').textContent.includes('/models'));
      assert.equal(await page.isVisible('#modelsDirChange'), false);
      assert.match(await page.getAttribute('#modelsDir', 'data-tip'), /--model-dir/);
    });
    await scenario('the chat folder uses the same picker and keeps its own words', { path: '/chat' }, async ({ page, server }) => {
      await page.click('#directoryButton');
      await page.waitForSelector('#folderPicker[open] #folderList >> text=beamster');
      assert.equal(await page.textContent('#folderTitle'), 'Chat folder');
      assert.equal(await page.isVisible('#folderAlt'), false);
      await page.click('#folderChoose');
      await page.waitForSelector('#folderPicker:not([open])', { state: 'attached' });
      assert.equal(await page.textContent('#directoryName'), 'models');
      assert.equal(server.count('/v1/settings', 'POST'), 0, 'a chat folder is not the models folder');
    });

    const withYarn = (rope, file) => (s) => { Object.assign(s.state.models[0], { keys: [...BASE_KEYS, 'yarn_factor'], rope }); if (file) s.state.models[0].settings.yarn_factor = keyState({ file, source: 'file' }); };
    await scenario('Context extension offers Model default, Off (native), YaRN x2 and x4, and previews the resulting window before a load', { path: '/models#Qwen-A', setup: withYarn({ method: 'native', factor: 0, native: 262144, window: 262144 }) }, async ({ page, server }) => {
      server.state.models[0].state = 'unloaded';
      await page.waitForSelector('.ui-domain-pane[data-domain="context"] .ui-tuning-toggle');
      await page.click('.ui-domain-pane[data-domain="context"] .ui-tuning-toggle');
      await page.waitForSelector(`${row('yarn_factor')} select`);
      assert.match(await page.textContent(`${row('yarn_factor')} .lab`), /Context extension/);
      assert.deepEqual(await page.$$eval(`${row('yarn_factor')} select option`, (o) => o.map((n) => n.textContent)), ['Model default', 'Off (native)', 'YaRN ×2', 'YaRN ×4']);
      assert.match(await page.textContent(`${row('yarn_factor')} .help`), /lower quality on short prompts.*more memory/);
      assert.match(await page.textContent(`${row('yarn_factor')} .hint`), /Model default: no extension · up to 262,144 tokens/);
      await page.selectOption(`${row('yarn_factor')} select`, '1');
      assert.match(await page.textContent(`${row('yarn_factor')} .hint`), /RoPE: native \(no extension\) · up to 262,144 tokens/);
      await page.selectOption(`${row('yarn_factor')} select`, '2');
      assert.match(await page.textContent(`${row('yarn_factor')} .hint`), /RoPE: yarn, factor 2, original 262,144 · up to 524,288 tokens/);
      await page.selectOption(`${row('yarn_factor')} select`, '4');
      assert.match(await page.textContent(`${row('yarn_factor')} .hint`), /factor 4, original 262,144 · up to 1,048,576 tokens/);
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="yarn_factor"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1), { model: 'Qwen-A', set: { yarn_factor: '4' } });
    });
    await scenario('a pack that already ships YaRN previews the same window, says what the model default is, and lets Off (native) disable YaRN', { path: '/models#Qwen-A', setup: withYarn({ method: 'yarn', factor: 4, native: 262144, window: 1048576 }) }, async ({ page, server }) => {
      await page.waitForSelector('.ui-domain-pane[data-domain="context"] .ui-tuning-toggle');
      await page.click('.ui-domain-pane[data-domain="context"] .ui-tuning-toggle');
      await page.waitForSelector(`${row('yarn_factor')} select`);
      assert.match(await page.textContent(`${row('yarn_factor')} .hint`), /Model default: yarn, factor 4, original 262,144 · up to 1,048,576 tokens/);
      await page.selectOption(`${row('yarn_factor')} select`, '2');
      assert.match(await page.textContent(`${row('yarn_factor')} .hint`), /factor 2, original 262,144 · up to 524,288 tokens/);
      await page.selectOption(`${row('yarn_factor')} select`, '1');
      assert.match(await page.textContent(`${row('yarn_factor')} .hint`), /RoPE: native \(no extension\) · up to 262,144 tokens/);
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="yarn_factor"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1), { model: 'Qwen-A', set: { yarn_factor: '1' } });
    });
    await scenario('--config-overrides on the RoPE locks Context extension and says the flag outranks it', { path: '/models#Qwen-A', setup: (s) => { withYarn({ method: 'native', factor: 0, native: 262144, window: 262144 }, '2')(s); Object.assign(s.state.models[0].settings.yarn_factor, { flag: '--config-overrides', source: 'flag', locked: true }); } }, async ({ page }) => {
      await page.waitForSelector(`${row('yarn_factor')} select`);
      assert.equal(await page.isDisabled(`${row('yarn_factor')} select`), true);
      assert.match(await page.textContent(`${row('yarn_factor')} .help`), /--config-overrides.*outranks/);
      assert.match(await page.textContent(row('yarn_factor')), /Set at launch/);
    });

    // The prefill chunk bounds are a choice of six widths on every model, whatever its arch.
    const withChunks = (s) => { s.state.models[0].keys = [...BASE_KEYS, 'prefill_chunk_max', 'prefill_chunk_min']; s.state.models[0].defaults = { ...(s.state.models[0].defaults ?? {}), prefill_chunk_max: 4096, prefill_chunk_min: 512 }; };
    await scenario('the prefill chunk bounds are a select of the six widths every model takes', { path: '/models#Qwen-A', open: { mode: 'advanced' }, setup: withChunks }, async ({ page, server }) => {
      await page.waitForSelector(`${row('prefill_chunk_max')} select`);
      for (const [key, def] of [['prefill_chunk_max', '4096'], ['prefill_chunk_min', '512']]) {
        const opts = await page.$$eval(`${row(key)} select option`, (o) => o.map((n) => n.textContent));
        assert.deepEqual(opts, [`Default (${def})`, '512', '1024', '2048', '4096', '8192', '16384'], `${key} offers the six widths (${opts.join('|')})`);
      }
      await page.selectOption(`${row('prefill_chunk_max')} select`, '16384');
      await page.selectOption(`${row('prefill_chunk_min')} select`, '512');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="prefill_chunk_max"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1), { model: 'Qwen-A', set: { prefill_chunk_max: '16384', prefill_chunk_min: '512' } });
    });

    // Concurrency and the KV token pool sit grouped with context & KV precision at the top, outside More settings.
    const withCaps = (s) => { s.state.models[0].keys = [...BASE_KEYS, 'max_kv_tokens']; s.state.models[0].defaults = { ...(s.state.models[0].defaults ?? {}), max_concurrent: 1, max_kv_tokens: 0 }; };
    await scenario('concurrency and the KV token budget sit grouped with context and KV precision outside More settings, show their defaults, and save', { path: '/models#Qwen-A', setup: withCaps }, async ({ page, server }) => {
      await page.waitForSelector(`${row('max_concurrent')} input`);
      const ctxGroup = await page.evaluate(() => {
        const g = document.querySelector('.grp[data-group="context"]');
        return {
          heading: g?.querySelector('.ui-domain-title')?.textContent ?? null,
          inDetails: !!g?.closest('details'),
          keys: [...(g?.querySelectorAll('.set') ?? [])].map((r) => r.dataset.key),
          labels: [...(g?.querySelectorAll('.set .lab > [data-tip]') ?? [])].map((n) => n.textContent),
        };
      });
      assert.equal(ctxGroup.heading, 'Context & KV cache');
      assert.equal(ctxGroup.inDetails, false, 'Context & KV cache group is visible outside More settings');
      assert.deepEqual(ctxGroup.keys, ['ctx_size', 'kv_quant', 'max_kv_tokens', 'max_concurrent']);
      assert.deepEqual(ctxGroup.labels, ['Context length', 'KV cache precision', 'Total KV cache (tokens)', 'Max concurrent requests']);
      assert.equal(await page.getAttribute(`${row('max_concurrent')} input`, 'placeholder'), 'Default (1)');
      assert.equal(await page.getAttribute(`${row('max_kv_tokens')} input`, 'placeholder'), 'No cap');
      await page.fill(`${row('max_concurrent')} input`, '4');
      await page.fill(`${row('max_kv_tokens')} input`, '65536');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="max_concurrent"] .badges')?.textContent.includes('Saved'));
      const posted = server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1);
      assert.deepEqual(posted, { model: 'Qwen-A', set: { max_concurrent: 4, max_kv_tokens: 65536 } });
    });
    await scenario('a budget below the context a launch flag holds is refused on its row, never posted', { path: '/models#Qwen-A', open: { mode: 'advanced' }, setup: (s) => { withCaps(s); s.state.models[0].settings.ctx_size = keyState({ file: 131072, flag: '65536', source: 'flag', locked: true }); } }, async ({ page, server }) => {
      await page.waitForSelector(`${row('max_kv_tokens')} input`);
      await page.fill(`${row('max_kv_tokens')} input`, '4096');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => /--ctx-size 65536/.test(document.querySelector('.set[data-key="max_kv_tokens"]')?.textContent ?? ''));
      assert.match(await page.textContent(row('max_kv_tokens')), /--ctx-size 65536 is above this model's .*4096/);
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings'), [], 'the refused save is never posted');
    });
    await scenario('a model without its own max_concurrent shows the value it inherits as its placeholder', { path: '/models#Qwen-A', open: { mode: 'advanced' }, setup: (s) => { withCaps(s); s.state.models[0].defaults.max_concurrent = 3; } }, async ({ page }) => {
      await page.waitForSelector(`${row('max_concurrent')} input`);
      assert.equal(await page.getAttribute(`${row('max_concurrent')} input`, 'placeholder'), 'Default (3)');
    });
    await scenario('the server Settings page sets every model\'s max_concurrent in Inference → Concurrency, saves it, and shows a launch flag read-only', { path: '/settings' }, async ({ page, server }) => {
      const set = '#concurrencyCard .set[data-key="max_concurrent"]';
      await page.waitForSelector(`${set} input`);
      assert.equal(await page.isVisible('#secInference'), true, 'Inference section stays visible when Concurrency card is shown');
      assert.equal(await page.isVisible('#concurrencyCard'), true, 'Concurrency card is visible under Inference');
      assert.equal(await page.textContent('#concurrencyCard .card-h'), 'Concurrency');
      assert.equal(await page.evaluate(() => {
        const sec = document.getElementById('secInference');
        const card = document.getElementById('concurrencyCard');
        const srv = document.getElementById('secServer');
        return Boolean(sec && card && srv && (sec.compareDocumentPosition(card) & 4) && (card.compareDocumentPosition(srv) & 4));
      }), true, 'Concurrency card sits under Inference before Server');
      assert.equal(await page.locator('#requestCard .set[data-key="max_concurrent"]').count(), 0, 'max_concurrent is no longer buried in HTTP requests');
      assert.equal(await page.getAttribute(`${set} input`, 'placeholder'), 'Default (1)');
      assert.match(await page.textContent(`${set} .help`), /model's own value/);
      await page.fill(`${set} input`, '0');
      assert.equal(await page.textContent(`${set} .bad`), 'Enter a whole number from 1 to 32.');
      await page.fill(`${set} input`, '3');
      await page.click(`${set} button:text-is("Save")`);
      await page.waitForFunction((sel) => document.querySelector(`${sel} .badges`).textContent.includes('Saved'), set);
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { server: { max_concurrent: 3 } });
    });
    await scenario('unloaded models inherit global server.max_concurrent as Default (N), clamped to each model limit', { path: '/settings', serverOpts: { limits: true }, setup: (s) => {
      s.state.models[1].limits = { max_concurrent: { max: 8, why: 'This model serves up to 8 requests at a time.' } };
      s.state.models[2].keys = [...BASE_KEYS];
      s.state.models[2].limits = { max_concurrent: { max: 1, why: 'This model serves one request at a time.' } };
    } }, async ({ page }) => {
      const set = '#concurrencyCard .set[data-key="max_concurrent"]';
      await page.waitForSelector(`${set} input`);
      await page.fill(`${set} input`, '4');
      await page.click(`${set} button:text-is("Save")`);
      await page.waitForFunction((sel) => document.querySelector(`${sel} .badges`).textContent.includes('Saved'), set);

      await page.click('#navModels');
      await page.waitForSelector('.list [data-id="GLM-B"]');
      await page.click('.list [data-id="GLM-B"]');
      await page.waitForSelector(`${row('max_concurrent')} input`);
      assert.equal(await page.getAttribute(`${row('max_concurrent')} input`, 'placeholder'), 'Default (4)', 'unloaded eligible model inherits global default 4');

      await page.click('.list [data-id="Deep-C"]');
      await page.waitForSelector(`${row('max_concurrent')} input`);
      assert.equal(await page.getAttribute(`${row('max_concurrent')} input`, 'placeholder'), 'Default (1)', 'unloaded exclusive-decode model clamps inherited default to 1');
      assert.equal(await page.isDisabled(`${row('max_concurrent')} input`), true);
    });
    await scenario('a launch flag --max-concurrent locks the server field and shows its value', { path: '/settings', setup: (s) => { Object.assign(s.state.server.max_concurrent, { file: 2, flag: '4', source: 'flag', locked: true, applies: 'set by --max-concurrent until a start without it' }); } }, async ({ page }) => {
      const set = '#concurrencyCard .set[data-key="max_concurrent"]';
      await page.waitForSelector(`${set} input`);
      assert.equal(await page.inputValue(`${set} input`), '4');
      assert.equal(await page.isDisabled(`${set} input`), true);
      assert.match(await page.textContent(`${set} .hint`), /--max-concurrent 4 at launch/);
    });
    await scenario('an exclusive model shows max_concurrent disabled at 1 with its reason', { path: '/models#Qwen-A', open: { mode: 'advanced' }, serverOpts: { limits: true }, setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'max_concurrent'];
      s.state.models[0].limits = { max_concurrent: { max: 1, why: 'This model serves one request at a time.' } };
    } }, async ({ page }) => {
      await page.waitForSelector(`${row('max_concurrent')} input`);
      const box = `${row('max_concurrent')} input`;
      assert.equal(await page.isDisabled(box), true);
      assert.equal(await page.inputValue(box), '1');
      assert.match(await page.textContent(`${row('max_concurrent')} .help`), /one request at a time/);
    });
    await scenario('a fixed setting with a saved override displays the saved value, conflict notice, and Remove saved value', { path: '/models#Qwen-A', open: { mode: 'advanced' }, serverOpts: { limits: true }, setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'max_concurrent'];
      s.state.models[0].limits = { max_concurrent: { max: 1, why: 'This model serves one request at a time.' } };
      s.state.models[0].settings.max_concurrent = { file: 4, flag: null, source: 'file', locked: false };
    } }, async ({ page, server }) => {
      await page.waitForSelector(`${row('max_concurrent')} input`);
      const box = `${row('max_concurrent')} input`;
      const removeBtn = `${row('max_concurrent')} button:text-is("Remove saved value")`;
      assert.equal(await page.isDisabled(box), true);
      assert.equal(await page.inputValue(box), '4', 'saved override is not overwritten with 1');
      assert.match(await page.textContent(`${row('max_concurrent')} .badges`), /Saved/);
      assert.match(await page.textContent(`${row('max_concurrent')} .hint`), /4.*1|capped at 1/i);
      assert.equal(await page.isVisible(removeBtn), true, 'Remove saved value stays visible on a fixed row');
      await page.click(removeBtn);
      await page.waitForFunction((sel) => document.querySelector(sel)?.value === '1', box);
      assert.deepEqual(server.calls.find((c) => c.method === 'POST' && c.path === '/v1/settings').body, { model: 'Qwen-A', set: { max_concurrent: null } });
      assert.equal(await page.isVisible(removeBtn), false, 'Remove saved value hides once cleared');
    });

    // One refresh rule: an action that moves server state re-reads what it moved, and every view shows the latest answer.
    const reply = (body, status = 200) => ({ status, contentType: 'application/json', body: JSON.stringify(body) });
    const listIds = (page) => page.evaluate(() => [...document.querySelectorAll('#modelsList .row')].map((r) => r.dataset.id));
    const metaOfRow = (page, id) => page.evaluate((i) => document.querySelector(`#modelsList .row[data-id="${i}"] .meta`)?.textContent ?? null, id);
    // A load that fails the way the engine stores it: the entry goes to error_state and /v1/models carries the reason.
    const failLoadHook = (server, id) => {
      server.state.hooks['/v1/load-model'] = (body) => {
        const m = server.state.models.find((x) => x.id === body.model);
        if (m.id !== id) return null;
        m.state = 'error_state'; m.error = 'Failed to load model: ExpertCacheTooSmall';
        return reply({ error: { message: 'Failed to load model: ExpertCacheTooSmall' } }, 500);
      };
    };
    // The server forgets a stored failure on a rescan and on a settings save: the entry is unloaded again, without its error.
    const forgetFailure = (server, id) => { const m = server.state.models.find((x) => x.id === id); m.state = 'unloaded'; delete m.error; };
    await scenario('a rescan drops a vanished model from the list, the chat picker and the open detail', { path: '/models#GLM-B' }, async ({ page, server }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      server.state.hooks['/v1/models/rescan'] = () => { server.state.models = server.state.models.filter((m) => m.id !== 'GLM-B'); return reply({ added: 0 }); };
      await page.click('#modelsRescan');
      await settle(page, 500);
      assert.equal((await listIds(page)).includes('GLM-B'), false, 'the list drops the vanished model');
      assert.equal(await page.evaluate(() => [...document.querySelectorAll('#modelSelect option')].some((o) => o.value === 'GLM-B')), false, 'the chat picker drops it');
      assert.notEqual(await page.evaluate(() => document.querySelector('#modelsDetail h2')?.textContent ?? null), 'GLM-B', 'the detail of the vanished model goes');
    });
    await scenario('a rescan that clears a stored load failure clears the row\'s Load failed', { path: '/models#Qwen-A', setup: (s) => failLoadHook(s, 'GLM-B') }, async ({ page, server }) => {
      await page.waitForSelector('#modelsList .row[data-id="GLM-B"] button');
      await page.click('#modelsList .row[data-id="GLM-B"] button');
      await settle(page, 500);
      assert.match(await metaOfRow(page, 'GLM-B'), /Load failed/, 'the failure shows');
      server.state.hooks['/v1/models/rescan'] = () => { forgetFailure(server, 'GLM-B'); return reply({ added: 0 }); };
      await page.click('#modelsRescan');
      await settle(page, 500);
      const after = await metaOfRow(page, 'GLM-B');
      assert.doesNotMatch(after, /Load failed/, `the server reports unloaded; the row reads "${after}"`);
    });
    await scenario('a settings save that clears a stored load failure clears the row and the detail alert', { path: '/models#GLM-B', setup: (s) => failLoadHook(s, 'GLM-B') }, async ({ page, server }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.click('#modelsList .row[data-id="GLM-B"] button');
      await settle(page, 500);
      assert.match(await metaOfRow(page, 'GLM-B'), /Load failed/, 'the failure shows');
      assert.match(await page.textContent('#modelsDetail'), /needs more memory for SSD streaming/);
      server.state.hooks['/v1/settings'] = (body, method) => { if (method === 'POST') forgetFailure(server, 'GLM-B'); return null; };
      await page.fill(`${row('ctx_size')} input`, '4096');
      await page.click('.savebar button:text-is("Save")');
      await settle(page, 1000);
      const after = await metaOfRow(page, 'GLM-B');
      assert.equal(server.count('/v1/settings', 'POST'), 1, 'the save posted');
      assert.doesNotMatch(after, /Load failed/, `the server reports unloaded; the row reads "${after}"`);
      assert.doesNotMatch(await page.textContent('#modelsDetail'), /needs more memory for SSD streaming/, 'the detail alert goes too');
    });
    // A refusal (not enough memory) leaves the entry unloaded, so only this page remembers it: it forgets it when the
    // user changes what the refusal depends on, or the server restarts.
    for (const [name, act] of [
      ['a settings save', async (page) => { await page.fill(`${row('ctx_size')} input`, '4096'); await page.click('.savebar button:text-is("Save")'); }],
      ['a rescan', async (page) => { await page.click('#modelsRescan'); }],
    ]) {
      await scenario(`a refused load's note goes after ${name}`, { path: '/models#GLM-B', setup: (s) => { s.state.loadFails = true; } }, async ({ page, server }) => {
        await page.waitForSelector(`${row('ctx_size')} input`);
        await page.click('.d-actions >> text=Load');
        await page.waitForSelector('.detail .alert.err:not([hidden])');
        assert.match(await metaOfRow(page, 'GLM-B'), /Load failed/, 'the refusal shows');
        server.state.loadFails = false;
        await act(page);
        await settle(page, 1000);
        assert.doesNotMatch(await metaOfRow(page, 'GLM-B'), /Load failed/, 'the note is gone');
        assert.equal(await page.isVisible('.detail .alert.err'), false, 'and so is the alert');
      });
    }
    await scenario('a refused load\'s note goes after a saved value is removed', { serverOpts: { limits: true }, path: '/models#Deep-C', open: { mode: 'advanced' }, setup: (s) => {
      s.state.models[2].settings.preserve_thinking = keyState({ file: true, source: 'file' });
      s.state.loadFails = true;
    } }, async ({ page, server }) => {
      await page.waitForSelector('.d-actions >> text=Load');
      await page.click('.d-actions >> text=Load');
      await page.waitForSelector('.detail .alert.err:not([hidden])');
      server.state.loadFails = false;
      await page.click(`${row('preserve_thinking')} button:text-is("Remove saved value")`);
      await settle(page, 1000);
      assert.doesNotMatch(await metaOfRow(page, 'Deep-C'), /Load failed/, 'the note is gone');
      assert.equal(await page.isVisible('.detail .alert.err'), false, 'and so is the alert');
    });
    await scenario('a refused load\'s note goes once the server is back from a restart', { path: '/models#Qwen-A', setup: (s) => { s.state.loadFails = true; } }, async ({ page, server }) => {
      await page.waitForSelector('#modelsList .row[data-id="GLM-B"] button');
      await page.click('#modelsList .row[data-id="GLM-B"] button');
      await settle(page, 500);
      assert.match(await metaOfRow(page, 'GLM-B'), /Load failed/, 'the refusal shows');
      server.state.down = true;
      await settle(page, 6000);
      server.state.down = false;
      await settle(page, 6000);
      assert.doesNotMatch(await metaOfRow(page, 'GLM-B'), /Load failed/, 'the restarted server knows no refusal');
    });
    await scenario('a failed /v1/settings during a rescan does not keep the vanished model in the list', { path: '/models' }, async ({ page, server }) => {
      await page.waitForSelector('#modelsList .row[data-id="GLM-B"]');
      server.state.hooks['/v1/models/rescan'] = () => { server.state.models = server.state.models.filter((m) => m.id !== 'GLM-B'); server.state.failSettings = 1; return reply({ added: 0 }); };
      await page.click('#modelsRescan');
      await settle(page, 300);
      const ids = await listIds(page);
      assert.equal(ids.includes('GLM-B'), false, `/v1/models dropped GLM-B; the list shows ${ids}`);
    });
    const cacheProps = (server) => {
      server.state.diskUsed = 41 * GiB;
      server.state.diskBudget = 100 * GiB;
      server.state.hooks['/props'] = () => {
        const ready = server.state.models.some((m) => m.state === 'ready');
        return reply({ settings: { version: '9.9.9', mtp: {}, ...(ready ? { prefix_cache: { disk_bytes: server.state.diskBudget, disk_used_bytes: server.state.diskUsed, disk_entries: server.state.diskUsed ? 37 : 0 } } : {}) }, memory: { available_bytes: 5e9, total_bytes: 48 * GiB }, batching: {} });
      };
      server.state.hooks['/v1/prefix-cache/clear'] = (body) => {
        if (body.scope !== 'model' && body.scope !== 'all') return null;
        server.state.cache.namespaces = server.state.cache.namespaces.filter((n) => body.scope === 'all' ? n.held_by_other_process : n.model !== body.model);
        server.state.diskUsed = 0;
        return reply({ freed_bytes: 41 * GiB });
      };
    };
    const chatMeter = (page) => page.evaluate(() => ({ hidden: document.getElementById('prefixCacheSection').hidden, usage: document.getElementById('prefixCacheUsage').textContent }));
    await scenario('the chat\'s prompt-cache meter follows Clear all caches on Settings', { path: '/chat', open: { mode: 'advanced' }, setup: cacheProps }, async ({ page, server }) => {
      await page.waitForFunction(() => /41\.0/.test(document.getElementById('prefixCacheUsage').textContent));
      await page.click('#navSettings');
      await page.waitForSelector('#clearAll:not([disabled])');
      await page.click('#clearAll');
      await page.click('#cdOk');
      await settle(page, 500);
      await page.click('#navChat');
      await settle(page, 500);
      assert.equal(server.state.diskUsed, 0, 'the clear reached the server');
      const m = await chatMeter(page);
      assert.doesNotMatch(m.usage, /41\.0/, `/props reports nothing used; the meter reads "${m.usage}"`);
    });
    await scenario('the chat\'s prompt-cache meter goes when the model is unloaded on Models', { path: '/chat', open: { mode: 'advanced' }, setup: cacheProps }, async ({ page, server }) => {
      await page.waitForFunction(() => /41\.0/.test(document.getElementById('prefixCacheUsage').textContent));
      await page.click('#navModels');
      await page.waitForSelector('#modelsDetail button:text-is("Unload")');
      await page.click('#modelsDetail button:text-is("Unload")');
      await settle(page, 500);
      await page.click('#navChat');
      await settle(page, 500);
      assert.equal(server.state.models[0].state, 'unloaded');
      const m = await chatMeter(page);
      assert.equal(m.hidden, true, `no model is loaded and /props has no prefix_cache; the meter shows "${m.usage}"`);
    });
    await scenario('the chat\'s prompt-cache meter follows a saved cache size', { path: '/chat', open: { mode: 'advanced' }, setup: cacheProps }, async ({ page, server }) => {
      await page.waitForFunction(() => /41\.0 \/ 100\.0/.test(document.getElementById('prefixCacheUsage').textContent));
      server.state.hooks['/v1/settings'] = (body, method) => { if (method === 'POST' && body.server?.prefix_cache_disk_gb) server.state.diskBudget = body.server.prefix_cache_disk_gb * GiB; return null; };
      await page.click('#navSettings');
      await page.waitForSelector('#cacheGb');
      await page.fill('#cacheGb', '50');
      await page.press('#cacheGb', 'Enter');
      await page.waitForSelector('.toast');
      await page.click('#navChat');
      await settle(page, 500);
      const m = await chatMeter(page);
      assert.match(m.usage, /41\.0 \/ 50\.0/, `the budget is 50 GiB now; the meter reads "${m.usage}"`);
    });
    await scenario('the API-key overlay goes once the server answers without a key', { path: '/models', setup: (s) => {
      s.state.needKey = true;
      for (const p of ['/v1/models', '/v1/settings', '/props', '/v1/prefix-cache', '/metrics.json', '/v1/tools']) s.state.hooks[p] = () => s.state.needKey ? { status: 401, contentType: 'application/json', headers: { 'WWW-Authenticate': 'Basic realm="sushi"' }, body: JSON.stringify({ error: { message: 'invalid api key' } }) } : null;
    } }, async ({ page, server }) => {
      await page.waitForFunction(() => !document.getElementById('keyOverlay').hidden);
      server.state.needKey = false;
      await settle(page, 35_000);
      assert.equal(await page.evaluate(() => !document.getElementById('keyOverlay').hidden), false, 'the modal overlay is gone');
      assert.equal(await page.evaluate(() => document.getElementById('appShell').inert), false, 'and the page takes input again');
    });

    // One answer per store: staleness is decided before ok or error, and a failed read keeps the last good value.
    await scenario('a failed prefix-cache read beside a new settings answer keeps the settings answer', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#portNum');
      await settle(page, 500);
      server.state.server.port = { ...server.state.server.port, file: 8080, source: 'file' };
      let served = 0;
      server.state.hooks['/v1/prefix-cache'] = () => (served++ < 1 ? { status: 500, contentType: 'text/plain', body: 'boom' } : null);
      await settle(page, 10_500);
      await settle(page, 4_500);
      assert.ok(served >= 1, 'the failure was served');
      await settle(page, 10_500);
      assert.equal(await page.inputValue('#portNum'), '8080', `the server's saved port is 8080 (alert: "${(await page.textContent('#settingsAlert')).trim()}")`);
    });
    await scenario('a late failed settings read does not override a newer good one', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#portNum');
      await settle(page, 500);
      let release, polls = 0;
      const held = new Promise((r) => { release = r; });
      server.state.hooks['/v1/settings'] = async (body, method) => { if (method === 'GET' && polls++ === 0) { await held; return { status: 502, contentType: 'text/plain', body: 'proxy reset' }; } return null; };
      await page.clock.runFor(10_100);
      await page.waitForTimeout(100);
      await page.evaluate(() => window.dispatchEvent(new Event('focus')));
      await page.waitForTimeout(200);
      release();
      await page.waitForTimeout(200);
      assert.equal((await page.textContent('#settingsAlert')).trim(), '', 'the newest settings answer was good');
      assert.equal(await page.evaluate(() => document.getElementById('portCard').inert), false, 'and Settings takes input');
    });
    await scenario('Clear unused caches keeps the cleared table when the settings read after it fails once', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#clearStale:not([disabled])');
      await settle(page, 300);
      let fail = 1, armed = false;
      server.state.hooks['/v1/prefix-cache/clear'] = () => { armed = true; return null; };
      server.state.hooks['/v1/settings'] = (body, method) => (method === 'GET' && armed && fail-- > 0 ? { status: 503, contentType: 'application/json', body: JSON.stringify({ error: { message: 'server is not ready' } }) } : null);
      await page.click('#clearStale');
      await page.click('#confirmDialog button.danger-fill');
      await page.waitForFunction(() => /Freed 22\.1 GiB/.test(document.getElementById('toastHost').textContent));
      await settle(page, 4_500);
      await settle(page, 10_500);
      assert.equal((await page.textContent('#settingsAlert')).trim(), '', 'the error has passed');
      assert.equal(server.state.cache.namespaces.some((n) => n.stale), false, 'the server holds nothing stale');
      assert.equal(await page.isDisabled('#clearStale'), true, `nothing stale is left to clear, yet the button offers "${await page.textContent('#clearStale')}"`);
    });
    await scenario('a models answer sent before a refused load does not erase its note', { path: '/models#GLM-B' }, async ({ page, server }) => {
      await page.waitForSelector('#modelsDetail button:text-is("Load")');
      const g = server.state.models.find((m) => m.id === 'GLM-B');
      let releaseLoad, releaseOld, releaseNew, hold = null;
      server.state.hooks['/v1/load-model'] = async () => { g.state = 'loading'; await new Promise((r) => { releaseLoad = r; }); g.state = 'unloaded'; return reply({ error: { message: 'out of memory: needs 61 GiB' } }, 503); };
      server.state.hooks['/v1/models'] = async () => {
        // The old poll answers from what the server held when it was handled: GLM-B loading.
        if (hold === 'old') { hold = null; const snap = server.state.models.map((m) => ({ ...m })); await new Promise((r) => { releaseOld = r; }); const now = server.state.models; server.state.models = snap; setTimeout(() => { server.state.models = now; }, 0); return null; }
        if (hold === 'new') { hold = null; await new Promise((r) => { releaseNew = r; }); }
        return null;
      };
      await page.click('#modelsDetail button:text-is("Load")');
      await page.waitForTimeout(100);
      hold = 'old';
      await page.clock.runFor(2100); // the busy poll goes out while GLM-B loads, and answers after the refusal
      await page.waitForTimeout(150);
      assert.ok(releaseOld, 'the poll is held');
      hold = 'new';
      releaseLoad();
      await page.waitForTimeout(150);
      assert.ok(releaseNew, 'the read after the refusal is held');
      releaseOld();
      await page.waitForTimeout(150);
      releaseNew();
      await page.waitForTimeout(300);
      const note = await page.evaluate(() => document.getElementById('modelsDetail').innerText);
      assert.match(note, /out of memory/, `the refusal is shown (detail: ${JSON.stringify(note.slice(0, 200))})`);
    });
    await scenario('Available opened directly names an installed pack\'s in-memory size', { path: '/downloads', setup: (s) => {
      const pack = { repo: 'beamster/Deep-Sushi', name: 'deep', tag: '', size_bytes: 150 * GiB, tier_gb: 64, fits: true, streams_experts: true, recommended: false, installed: true, path: '/models/Deep-C', partial_bytes: null, update: null, launch: null };
      s.state.hooks['/v1/downloads'] = () => reply({ ram_bytes: 128 * GiB, ram_gb: 128, update_check: true, catalog: 'ready', refreshing: false, dest: { path: '/models', source: 'default', locked: false, free_bytes: 900 * GiB, volume: 'Data' }, jobs: [], packs: [pack] });
    } }, async ({ page }) => {
      await page.waitForSelector('.dl-row');
      await settle(page, 3000);
      assert.match(await page.textContent('.dl-row[data-repo="beamster/Deep-Sushi"] .meta'), /96\.0 GiB in-memory size/);
    });
    await scenario('Reload now takes the not-in-use callout down once the model runs its saved settings', { path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].loaded_with = { ctx_size: 32768 };
      s.state.hooks['/v1/load-model'] = (body) => { s.state.models.find((x) => x.id === body.model).loaded_with = { ctx_size: 65536 }; return null; };
    } }, async ({ page }) => {
      await page.click('#modelsDetail .callout:not([hidden]) >> text=Reload now');
      await page.waitForFunction(() => /Reloaded Qwen-A/.test(document.getElementById('toastHost').textContent));
      await settle(page, 1000);
      const up = await page.evaluate(() => [...document.querySelectorAll('#modelsDetail .callout')].some((c) => !c.hidden && /not in use yet/.test(c.textContent)));
      assert.equal(up, false, 'the model runs its saved settings');
    });

    // /props answers for the registry's default model (Qwen-A here) unless ?model=<id> names another, and carries a prefix cache only while that model is loaded.
    const perModelProps = (server) => {
      const tiers = { 'Qwen-A': 41 * GiB, 'GLM-B': 3 * GiB };
      server.state.hooks['/props'] = (body, method, url) => {
        const m = server.state.models.find((x) => x.id === (url.searchParams.get('model') || 'Qwen-A'));
        const cache = m?.state === 'ready' ? { prefix_cache: { disk_bytes: 100 * GiB, disk_used_bytes: tiers[m.id], disk_entries: 5 } } : {};
        return reply({ settings: { version: '9.9.9', mtp: {}, ...cache }, memory: { available_bytes: 5e9, total_bytes: 48 * GiB }, batching: {} });
      };
    };
    await scenario('the chat\'s prompt-cache meter reads the chat model\'s cache, not the default model\'s', { path: '/chat', open: { mode: 'advanced' }, setup: (s) => { perModelProps(s); s.state.models[0].state = 'unloaded'; s.state.models[1].state = 'ready'; } }, async ({ page, server }) => {
      await page.waitForFunction(() => document.getElementById('modelSelect').value === 'GLM-B');
      await settle(page, 3000);
      const m = await chatMeter(page);
      const asked = server.calls.filter((c) => c.path === '/props').map((c) => c.query || '(bare)');
      assert.equal(m.hidden, false, `the chat is on GLM-B, loaded with a 3 GiB cache, yet the meter is hidden (reads: ${asked})`);
      assert.match(m.usage, /3\.00 \/ 100\.0/);
    });
    await scenario('the chat\'s prompt-cache meter follows the model picker', { path: '/chat', open: { mode: 'advanced' }, setup: (s) => { perModelProps(s); s.state.models[1].state = 'ready'; } }, async ({ page }) => {
      await page.waitForFunction(() => /41\.0 \/ 100\.0/.test(document.getElementById('prefixCacheUsage').textContent));
      await page.selectOption('#modelSelect', 'GLM-B');
      await settle(page, 500);
      assert.match((await chatMeter(page)).usage, /3\.00 \/ 100\.0/, 'the picker is on GLM-B (3 GiB used)');
    });
    await scenario('the chat\'s prompt-cache meter hides while no model is chosen', { path: '/chat', open: { mode: 'advanced' }, setup: (s) => { perModelProps(s); s.state.models[0].state = 'unloaded'; } }, async ({ page, server }) => {
      await settle(page, 3000);
      assert.equal((await chatMeter(page)).hidden, true, 'no chat model, so no meter');
      assert.deepEqual(server.calls.filter((c) => c.path === '/props' && c.query).map((c) => c.query), [], 'and no read for a model');
    });
    await scenario('a 401 to a request sent before the key was entered leaves the overlay closed over a good key', { path: '/chat', setup: (s) => {
      for (const p of ['/v1/models', '/v1/settings', '/props', '/v1/prefix-cache', '/metrics.json', '/v1/tools']) s.state.hooks[p] = async () => {
        if (s.calls.at(-1)?.auth === 'Bearer K') return null;
        if (p === '/v1/models' && s.state.holdNext) { s.state.holdNext = false; await new Promise((r) => { s.state.held = r; }); }
        return { status: 401, contentType: 'application/json', body: JSON.stringify({ error: { message: 'invalid api key' } }) };
      };
    } }, async ({ page, server }) => {
      await page.waitForFunction(() => !document.getElementById('keyOverlay').hidden);
      server.state.holdNext = true;
      await page.clock.runFor(31_000); // a keyless poll goes out, and its 401 is slow
      await page.waitForTimeout(100);
      assert.ok(server.state.held, 'a keyless poll is in flight');
      await page.fill('#keyInput', 'K');
      await page.press('#keyInput', 'Enter');
      await page.waitForTimeout(300);
      assert.equal(await page.evaluate(() => document.getElementById('keyOverlay').hidden), true, 'the good key closes the overlay');
      server.state.held();
      await page.waitForTimeout(300);
      const shown = await page.evaluate(() => ({ hidden: document.getElementById('keyOverlay').hidden, err: document.getElementById('keyError').textContent }));
      assert.equal(shown.hidden, true, `the key K is accepted, yet the overlay is back saying "${shown.err}"`);
    });
    await scenario('issue #1645: --admin-key + --api-key split keeps Chat/Dashboard working and validates admin unlock cleanly', { path: '/chat', open: { storage: { 'sushi-api-key': 'sk-inf' } }, setup: (s) => {
      const adminOnly = new Set(['/v1/settings', '/v1/prefix-cache', '/v1/downloads', '/v1/load-model', '/v1/tools', '/metrics/enable']);
      const unauth = { status: 401, contentType: 'application/json', body: JSON.stringify({ error: { message: 'missing or invalid API key' } }) };
      for (const p of ['/v1/models', '/props', '/metrics.json', ...adminOnly]) {
        s.state.hooks[p] = () => {
          const auth = s.calls.at(-1)?.auth;
          if (adminOnly.has(p)) return auth === 'Bearer adm-boss' ? null : unauth;
          return (auth === 'Bearer sk-inf' || auth === 'Bearer adm-boss') ? null : unauth;
        };
      }
    } }, async ({ page, server }) => {
      await settle(page, 4000);
      assert.ok(server.count('/v1/tools') >= 1, 'startup /v1/tools probe ran');
      assert.equal(await page.evaluate(() => document.getElementById('keyOverlay').hidden), true, 'startup /v1/tools 401 must not lock Chat or reject stored --api-key');
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-api-key')), 'sk-inf', 'stored --api-key survives silent /v1/tools 401');
      await page.click('#navSettings');
      await page.waitForFunction(() => !document.getElementById('keyOverlay').hidden);
      assert.match(await page.textContent('#keyError'), /not accepted/);
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-api-key')), null, 'rejected --api-key is cleared from localStorage');
      await page.fill('#keyInput', 'adm-boss');
      await page.press('#keyInput', 'Enter');
      await page.waitForFunction(() => document.getElementById('keyOverlay').hidden);
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-api-key')), 'adm-boss', 'valid --admin-key persists in localStorage');
      await settle(page, 300);
      assert.equal(await page.evaluate(() => document.getElementById('settingsPanel').hidden), false, 'Settings renders after admin unlock');
    });
    await scenario('Settings RAM cache size validates decimals, saves, and respects --prefix-cache-mem lock', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#cacheMemGb');
      assert.equal(await page.getAttribute('#cacheMemGb', 'placeholder'), 'Default (Off)');
      assert.equal(await page.isVisible('#cacheMemSave'), false);
      await page.fill('#cacheMemGb', '1.25');
      assert.equal(await page.getAttribute('#cacheMemGb', 'aria-invalid'), 'true');
      assert.equal(await page.isDisabled('#cacheMemSave'), true);
      await page.fill('#cacheMemGb', '2.5');
      assert.equal(await page.getAttribute('#cacheMemGb', 'aria-invalid'), 'false');
      assert.equal(await page.isDisabled('#cacheMemSave'), false);
      await page.click('#cacheMemSave');
      await page.waitForSelector('#cacheMemSave', { state: 'hidden' });
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1), { server: { prefix_cache_mem_gb: 2.5 } });
      await page.fill('#cacheMemGb', '0');
      await page.click('#cacheMemSave');
      await page.waitForSelector('#cacheMemSave', { state: 'hidden' });
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1), { server: { prefix_cache_mem_gb: 0 } });
    });
    await scenario('a launch flag --prefix-cache-mem locks the Settings RAM cache input and shows its value', { path: '/settings', setup: (s) => {
      Object.assign(s.state.server.prefix_cache_mem_gb, { file: 2.5, flag: '4 GB', source: 'flag', locked: true, ask_bytes: 4 * GiB });
    } }, async ({ page }) => {
      await page.waitForSelector('#cacheMemGb');
      assert.equal(await page.isDisabled('#cacheMemGb'), true);
      assert.equal(await page.inputValue('#cacheMemGb'), '4 GB');
      assert.match(await page.textContent('.set[data-key="prefix_cache_mem_gb"] .help'), /--prefix-cache-mem 4 GB/);
    });
    await scenario('per-model SSD and RAM prompt cache settings sit under Prompt cache, show inherited defaults, validate, save, and lock under flags', { path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'prefix_cache_disk_gb', 'prefix_cache_mem_gb'];
      s.state.models[0].defaults = { ...(s.state.models[0].defaults ?? {}), prefix_cache_disk_gb: 100, prefix_cache_mem_gb: 0 };
    } }, async ({ page, server }) => {
      await page.waitForSelector(`${row('prefix_cache_disk_gb')} input`);
      const grp = await page.evaluate(() => {
        const d = document.querySelector('.set[data-key="prefix_cache_disk_gb"]')?.closest('.grp');
        return { heading: d?.querySelector('.ui-domain-title')?.textContent ?? null, domain: d?.dataset.domain ?? null, inDetails: !!d?.closest('details'), keys: [...(d?.querySelectorAll('.set') ?? [])].map((r) => r.dataset.key) };
      });
      assert.equal(grp.heading, 'Prompt cache');
      assert.equal(grp.domain, 'prompt-cache');
      assert.equal(grp.inDetails, false);
      assert.deepEqual(grp.keys, ['prefix_cache_disk_gb', 'prefix_cache_mem_gb']);
      assert.equal(await page.getAttribute(`${row('prefix_cache_disk_gb')} input`, 'placeholder'), 'Default (100)');
      assert.equal(await page.getAttribute(`${row('prefix_cache_mem_gb')} input`, 'placeholder'), 'Default (Off)');
      await page.fill(`${row('prefix_cache_mem_gb')} input`, '1.25');
      assert.equal(await page.getAttribute(`${row('prefix_cache_mem_gb')} input`, 'aria-invalid'), 'true');
      await page.fill(`${row('prefix_cache_disk_gb')} input`, '0');
      await page.fill(`${row('prefix_cache_mem_gb')} input`, '3.5');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="prefix_cache_mem_gb"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1), { model: 'Qwen-A', set: { prefix_cache_disk_gb: 0, prefix_cache_mem_gb: 3.5 } });
    });
    await scenario('launch flags lock per-model SSD and RAM prompt cache settings', { path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'prefix_cache_disk_gb', 'prefix_cache_mem_gb'];
      s.state.models[0].settings.prefix_cache_disk_gb = keyState({ flag: 'off', source: 'flag', locked: true });
      s.state.models[0].settings.prefix_cache_mem_gb = keyState({ flag: '4 GB', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector(`${row('prefix_cache_disk_gb')} input`);
      assert.equal(await page.isDisabled(`${row('prefix_cache_disk_gb')} input`), true);
      assert.equal(await page.inputValue(`${row('prefix_cache_disk_gb')} input`), 'off');
      assert.equal(await page.isDisabled(`${row('prefix_cache_mem_gb')} input`), true);
      assert.equal(await page.inputValue(`${row('prefix_cache_mem_gb')} input`), '4 GB');
    });
    await scenario('Output script suppression lives under Settings Advanced, saves off/cjk/default, and locks under --ban-script', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#aboutCard:not([hidden])');
      assert.equal(await page.isVisible('#banScriptCard'), false, 'hidden in Compact mode');
      await page.click('#modeToggle button[data-mode="advanced"]');
      await page.waitForSelector('#banScriptCard:visible');
      assert.equal(await page.isVisible('#secAdvanced'), true);
      assert.equal(await page.getAttribute('.set[data-key="ban_script"] button[data-value="null"]', 'aria-pressed'), 'true');
      await page.click('.set[data-key="ban_script"] button[data-value="cjk"]');
      await page.waitForFunction(() => document.querySelector('.set[data-key="ban_script"] button[data-value="cjk"]')?.getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').at(-1).body, { server: { ban_script: 'cjk' } });
      await page.click('.set[data-key="ban_script"] button[data-value="null"]');
      await page.waitForFunction(() => document.querySelector('.set[data-key="ban_script"] button[data-value="null"]')?.getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').at(-1).body, { server: { ban_script: null } });
    });
    await scenario('--ban-script launch flag locks Output script suppression on Settings Advanced', { path: '/settings', open: { mode: 'advanced' }, setup: (s) => {
      s.state.server.ban_script = { file: null, flag: 'cjk', default: 'off', choices: ['off', 'cjk'], source: 'flag', locked: true, applies: 'set by --ban-script until a start without it' };
    } }, async ({ page }) => {
      await page.waitForSelector('#banScriptCard:visible');
      assert.equal(await page.isDisabled('.set[data-key="ban_script"] button[data-value="cjk"]'), true);
      assert.equal(await page.getAttribute('.set[data-key="ban_script"] button[data-value="cjk"]', 'aria-pressed'), 'true');
      assert.match(await page.textContent('.set[data-key="ban_script"] .help'), /--ban-script cjk/);
    });
    await scenario('SSD KV offload lives under Settings Advanced, saves on/off/default, and locks under --kv-offload', { path: '/settings' }, async ({ page, server }) => {
      await page.waitForSelector('#aboutCard:not([hidden])');
      assert.equal(await page.isVisible('#kvOffloadCard'), false, 'hidden in Compact mode');
      await page.click('#modeToggle button[data-mode="advanced"]');
      await page.waitForSelector('#kvOffloadCard:visible');
      assert.equal(await page.textContent('#kvOffloadCard .card-h .ui-pill'), 'Experimental');
      assert.match(await page.textContent('.set[data-key="kv_offload"] .help'), /\(Experimental\)/);
      assert.equal(await page.isVisible('#secAdvanced'), true);
      assert.equal(await page.getAttribute('.set[data-key="kv_offload"] button[data-value="null"]', 'aria-pressed'), 'true');
      assert.equal(await page.isVisible('.set[data-key="kv_offload_ram_gb"]'), false, 'no pool-size setting');
      await page.click('.set[data-key="kv_offload"] button[data-value="on"]');
      await page.waitForFunction(() => document.querySelector('.set[data-key="kv_offload"] button[data-value="on"]')?.getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').at(-1).body, { server: { kv_offload: 'on' } });
      await page.click('.set[data-key="kv_offload"] button[data-value="null"]');
      await page.waitForFunction(() => document.querySelector('.set[data-key="kv_offload"] button[data-value="null"]')?.getAttribute('aria-pressed') === 'true');
      assert.deepEqual(server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').at(-1).body, { server: { kv_offload: null } });
    });
    await scenario('--kv-offload launch flag locks SSD KV offload on Settings Advanced', { path: '/settings', open: { mode: 'advanced' }, setup: (s) => {
      s.state.server.kv_offload = { file: null, flag: 'on', default: 'off', choices: ['off', 'on'], source: 'flag', locked: true, applies: 'set by --kv-offload* flags until a start without them' };
    } }, async ({ page }) => {
      await page.waitForSelector('#kvOffloadCard:visible');
      assert.equal(await page.isDisabled('.set[data-key="kv_offload"] button[data-value="on"]'), true);
      assert.equal(await page.getAttribute('.set[data-key="kv_offload"] button[data-value="on"]', 'aria-pressed'), 'true');
      assert.match(await page.textContent('.set[data-key="kv_offload"] .help'), /--kv-offload on/);
    });
    await scenario('Looped reasoning section stays hidden for unsupported arches and shows inline download panel when supported without /loop', { path: '/models#Qwen-A', mode: 'advanced', setup: (s) => {
      s.state.models[0].loop = { supported: false, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default' };
      s.state.models[0].limits = { loop: { disabled: true, why: 'This model does not support looped reasoning.' } };
      s.state.models[2].loop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_repo: 'sliderforthewin/Looped-DeepSeek-V4.1-Flash', download_bytes: 125_976_981, download_blocked_reason: null,
        download_state: 'idle', download_bytes_done: 0, download_error: null, latest_version: 'v41-000060', update_available: false,
      };
    } }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      assert.equal(await page.locator('.grp[data-group="loop"]').count(), 0, 'hidden on unsupported arch even in advanced mode');
      assert.equal(await page.locator(row('loop')).count(), 0);
      assert.doesNotMatch(await page.textContent('.model-hero-caps'), /Looped/i);
      await page.goto(`${ORIGIN}/models#Deep-C`);
      await page.waitForSelector('.grp[data-group="loop"] .loop-dl');
      assert.equal(await page.locator(row('loop')).count(), 0, 'loop controls stay hidden until /loop is installed or active');
      assert.doesNotMatch(await page.textContent('.model-hero-caps'), /Looped/i, 'hero pill stays hidden until /loop is installed or active');
      const dlText = await page.textContent('.grp[data-group="loop"] .loop-dl');
      assert.match(dlText, /Looped-DeepSeek-V4\.1-Flash/);
      assert.doesNotMatch(dlText, /null/i, 'null children must never stringify into the loop panel');
      assert.equal(await page.locator('.grp[data-group="loop"] .loop-dl button:has-text("Download loop adapter")').count(), 1);
    });
    await scenario('Looped reasoning section stays hidden when supported checkpoint has no /loop and no cataloged official adapter (e.g. DS4.1 1214)', { path: '/models#Deep-C', mode: 'advanced', setup: (s) => {
      s.state.models[2].settings.loop = keyState({ file: true, source: 'file' });
      s.state.models[2].loop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_repo: null, download_bytes: 0, download_blocked_reason: null,
        download_state: 'idle', download_bytes_done: 0, download_error: null, latest_version: null, update_available: false,
      };
    } }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      assert.equal(await page.locator('.grp[data-group="loop"]').count(), 0, 'uncataloged checkpoint without /loop must not show loop adapter panel');
      assert.equal(await page.locator(row('loop')).count(), 0);
      assert.doesNotMatch(await page.textContent('.model-hero-caps'), /Looped/i, 'DS4.1 1214 without /loop must not show Looped-ready pill');
    });
    await scenario('Looped reasoning section appears when supported + baked/active, shows trained passes hint, and round-trips save and clear', { path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref'];
      s.state.models[0].propsLoop = { supported: true, baked_available: true, active: false, depth: 1, trained_passes: 4, cd_omega: 0, cd_ref: 'prev', source: 'default' };
      s.state.models[0].loaded_with = { ctx_size: 65536, loop: null, loop_depth: null, loop_cd_omega: null, loop_cd_ref: null };
    } }, async ({ page, server }) => {
      await page.waitForSelector('.grp[data-group="loop"]');
      assert.match(await page.textContent('.model-hero-caps'), /Looped-ready/);
      const grp = await page.evaluate(() => {
        const d = document.querySelector('.grp[data-group="loop"]');
        return { heading: d?.querySelector('.ui-domain-title')?.textContent ?? null, domain: d?.dataset.domain ?? null, inDetails: !!d?.closest('details'), keys: [...(d?.querySelectorAll('.set') ?? [])].map((r) => r.dataset.key) };
      });
      assert.equal(grp.heading, 'Looped reasoning');
      assert.equal(grp.domain, 'loop');
      assert.equal(grp.inDetails, false);
      assert.deepEqual(grp.keys, ['loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref']);
      assert.equal(await page.getAttribute(`${row('loop_depth')} input`, 'placeholder'), 'Default (4 trained)');
      assert.match(await page.textContent(`${row('loop_depth')} .hint`), /Trained for 4 passes/);
      await page.click('.grp[data-group="loop"] .ui-domain-head');
      await page.click('.grp[data-group="loop"] .ui-tuning-toggle');
      assert.equal(await page.getAttribute(`${row('loop_cd_omega')} input`, 'step'), '0.05');
      assert.match(await page.textContent(`${row('loop')} .badges`), /Next load/);

      // Save round-trip.
      await page.click(`${row('loop')} button:text-is("On")`);
      await page.fill(`${row('loop_depth')} input`, '3');
      assert.match(await page.textContent('.model-hero-caps'), /Looped · T=3/);
      await page.fill(`${row('loop_cd_omega')} input`, '0.25');
      await page.selectOption(`${row('loop_cd_ref')} select`, 'first');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="loop"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1),
        { model: 'Qwen-A', set: { loop: true, loop_depth: 3, loop_cd_omega: 0.25, loop_cd_ref: 'first' } },
      );

      // Clear round-trip back to defaults.
      await page.click(`${row('loop')} .tri button:first-child`);
      await page.fill(`${row('loop_depth')} input`, '');
      await page.fill(`${row('loop_cd_omega')} input`, '');
      await page.selectOption(`${row('loop_cd_ref')} select`, '');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => !document.querySelector('.set[data-key="loop"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1),
        { model: 'Qwen-A', set: { loop: null, loop_depth: null, loop_cd_omega: null, loop_cd_ref: null } },
      );
    });
    await scenario('launch flags lock Looped reasoning controls and display Set at launch badges', { path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref'];
      s.state.models[0].propsLoop = { supported: true, baked_available: false, active: true, depth: 4, trained_passes: 4, cd_omega: 0.25, cd_ref: 'first', source: 'flag' };
      s.state.models[0].settings.loop = keyState({ flag: '--loop', source: 'flag', locked: true });
      s.state.models[0].settings.loop_depth = keyState({ flag: '4', source: 'flag', locked: true });
      s.state.models[0].settings.loop_cd_omega = keyState({ flag: '0.25', source: 'flag', locked: true });
      s.state.models[0].settings.loop_cd_ref = keyState({ flag: 'first', source: 'flag', locked: true });
    } }, async ({ page }) => {
      await page.waitForSelector('.grp[data-group="loop"]');
      for (const k of ['loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref']) {
        assert.match(await page.textContent(`${row(k)} .badges`), /Set at launch/);
      }
      assert.equal(await page.isDisabled(`${row('loop')} button:text-is("On")`), true);
      assert.equal(await page.getAttribute(`${row('loop')} button:text-is("On")`, 'aria-pressed'), 'true');
      assert.equal(await page.isDisabled(`${row('loop_depth')} input`), true);
      assert.equal(await page.inputValue(`${row('loop_depth')} input`), '4');
      assert.equal(await page.isDisabled(`${row('loop_cd_omega')} input`), true);
      assert.equal(await page.inputValue(`${row('loop_cd_omega')} input`), '0.25');
      assert.equal(await page.isDisabled(`${row('loop_cd_ref')} select`), true);
      assert.match(await page.textContent(`${row('loop')} .help`), /--loop at launch/);
    });
    await scenario('unloading an active-only loop model replaces loop controls with the inline panel immediately and reloading refreshes props.settings.loop', { path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref'];
      s.state.models[0].loop = { supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default', download_repo: 'sliderforthewin/Looped-Qwen4-35B-A3B', download_bytes: 23_924_759, download_state: 'idle' };
      s.state.models[0].propsLoop = { supported: true, baked_available: false, active: true, depth: 4, trained_passes: 4, cd_omega: 0, cd_ref: 'prev', source: 'flag' };
    } }, async ({ page, server }) => {
      await page.waitForSelector('.grp[data-group="loop"]');
      assert.match(await page.textContent(`${row('loop_depth')} .hint`), /Trained for 4 passes/);

      // Unload: stale A.props must be cleared so loop controls disappear and the download panel renders.
      await page.click('.d-actions button:text-is("Unload")');
      await page.waitForFunction(() => !document.querySelector('.set[data-key="loop"]'));
      assert.equal(await page.locator(row('loop')).count(), 0);
      assert.equal(await page.locator('.grp[data-group="loop"] .loop-dl button:has-text("Download loop adapter")').count(), 1);

      // Update /props to report a different trained pass count on reload, then Load and confirm fresh /props renders.
      server.state.models[0].propsLoop = { supported: true, baked_available: false, active: true, depth: 6, trained_passes: 6, cd_omega: 0, cd_ref: 'prev', source: 'flag' };
      await page.click('.d-actions button:text-is("Load")');
      await page.waitForSelector(`${row('loop_depth')} input`);
      await page.waitForFunction(() => document.querySelector('.set[data-key="loop_depth"] .hint')?.textContent.includes('Trained for 6 passes'));
      assert.equal(await page.getAttribute(`${row('loop_depth')} input`, 'placeholder'), 'Default (6 trained)');
    });
    await scenario('Looped reasoning download button handles HF cache block, live progress, auto-reveal of controls, failed retry, and update transition', { path: '/models#Deep-C', setup: (s) => {
      s.state.models[1].loop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_repo: 'sliderforthewin/Looped-Qwen4-35B-A3B', download_bytes: 23_924_759, download_blocked_reason: 'hf_cache',
        download_state: 'idle', download_bytes_done: 0, download_error: null, latest_version: 'v1.0-t3', update_available: false,
      };
      s.state.models[2].loop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_repo: 'sliderforthewin/Looped-DeepSeek-V4.1-Flash', download_bytes: 125_976_981, download_blocked_reason: null,
        download_state: 'idle', download_bytes_done: 0, download_error: null, latest_version: 'v41-000060', update_available: false,
      };
    } }, async ({ page, server }) => {
      // 1. Missing /loop shows Download button; clicking starts download and polls live progress.
      const dlBtn = page.locator('.grp[data-group="loop"] .loop-dl button:has-text("Download loop adapter")');
      await dlBtn.waitFor();
      await dlBtn.click();
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl-prog')?.textContent.includes('Downloading'));
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/models/loop/download').map((c) => c.body).at(-1),
        { model: 'Deep-C' },
      );

      // 2. Progress updates to Verifying SHA-256… then finishes and reveals loop controls without page reload!
      server.state.models[2].loop.download_state = 'verifying';
      server.state.models[2].loop.download_bytes_done = 125_976_981;
      await settle(page, 900);
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl-prog')?.textContent.includes('Verifying SHA-256'));

      server.state.models[2].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref'];
      Object.assign(server.state.models[2].loop, {
        baked_available: true, download_state: 'idle', download_bytes_done: 0, download_error: null,
        installed_version: 'v41-000060', latest_version: 'v41-000060', update_available: false,
      });
      await settle(page, 900);
      await page.waitForSelector(`${row('loop')} button:text-is("On")`);
      assert.match(await page.textContent('.grp[data-group="loop"] .loop-dl'), /Adapter installed in \/loop · v41-000060/);

      // 3. Clicking "Check for update" calls POST /v1/models/loop/check; if an update is found, shows "Update loop adapter" button while keeping controls usable!
      server.state.onLoopCheck = (m) => {
        m.loop.latest_version = 'v41-000120';
        m.loop.update_available = true;
        return { ok: true, checked: true, update_available: true, latest_version: 'v41-000120' };
      };
      await page.click('.grp[data-group="loop"] .loop-dl button:text-is("Check for update")');
      await page.waitForSelector('.grp[data-group="loop"] .loop-dl.loop-dl-update button:text-is("Update loop adapter")');
      assert.match(await page.textContent('.grp[data-group="loop"] .loop-dl'), /v41-000060 → v41-000120/);
      assert.equal(await page.locator(row('loop')).count(), 1, 'loop controls stay usable while update is offered');

      // Clicking "Update loop adapter" sends { model, update: true } and clears banner when finished.
      await page.click('.grp[data-group="loop"] .loop-dl button:text-is("Update loop adapter")');
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl-prog')?.textContent.includes('Updating'));
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/models/loop/download').map((c) => c.body).at(-1),
        { model: 'Deep-C', update: true },
      );
      Object.assign(server.state.models[2].loop, {
        download_state: 'idle', download_bytes_done: 0, installed_version: 'v41-000120', latest_version: 'v41-000120', update_available: false,
      });
      await settle(page, 900);
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl')?.textContent.includes('Adapter installed in /loop · v41-000120'));

      // 4. Read-only HF cache model disables the Download button with an explanation.
      await page.goto(`${ORIGIN}/models#GLM-B`);
      const blockedBtn = page.locator('.grp[data-group="loop"] .loop-dl button:has-text("Download loop adapter")');
      await blockedBtn.waitFor();
      assert.equal(await blockedBtn.isDisabled(), true);
      assert.match(await page.textContent('.grp[data-group="loop"] .loop-dl-hint'), /read-only Hugging Face Hub cache/);

      // 5. Failed download shows error alert and Retry download button.
      server.state.models[1].loop.download_blocked_reason = null;
      server.state.models[1].loop.download_state = 'failed';
      server.state.models[1].loop.download_error = 'SHA-256 verification failed';
      await settle(page, 15100);
      await page.waitForSelector('.grp[data-group="loop"] .loop-dl .why.err');
      assert.match(await page.textContent('.grp[data-group="loop"] .loop-dl .why.err'), /SHA-256 verification failed/);
      assert.equal(await page.locator('.grp[data-group="loop"] .loop-dl button:text-is("Retry download")').count(), 1);
    });
    await scenario('switching away from a loaded model during loop download stops 800ms polling on completion and prunes vanished watched models', { path: '/models#Qwen-A', setup: (s) => {
      s.state.models[0].loop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_repo: 'sliderforthewin/Looped-Qwen4-35B-A3B', download_bytes: 23_924_759, download_blocked_reason: null,
        download_state: 'idle', download_bytes_done: 0, download_error: null, latest_version: 'v1.0-t3', update_available: false,
      };
      // Stale /props snapshot reports downloading even after /v1/settings finishes.
      s.state.models[0].propsLoop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_state: 'downloading', download_bytes_done: 1024,
      };
    } }, async ({ page, server }) => {
      const dlBtn = page.locator('.grp[data-group="loop"] .loop-dl button:has-text("Download loop adapter")');
      await dlBtn.waitFor();
      await dlBtn.click();
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl-prog')?.textContent.includes('Downloading'));

      // Switch to GLM-B while Qwen-A is downloading; complete Qwen-A in /v1/settings while Qwen-A's cached /props stays stale.
      await page.click('.list [data-id="GLM-B"] .main');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'GLM-B');
      Object.assign(server.state.models[0].loop, {
        baked_available: true, download_state: 'idle', download_bytes_done: 0, installed_version: 'v1.0-t3', latest_version: 'v1.0-t3', update_available: false,
      });
      await settle(page, 900);
      await page.waitForFunction(() => document.querySelector('.toast')?.textContent.includes('Loop adapter installed for Qwen-A'));

      // After completion, 800ms loop polling must stop (no extra /v1/settings calls over the next 3.5s, well below the 15s base timer).
      const before = server.calls.filter((c) => c.method === 'GET' && c.path === '/v1/settings').length;
      await settle(page, 3500);
      const after = server.calls.filter((c) => c.method === 'GET' && c.path === '/v1/settings').length;
      assert.equal(after, before, '800ms loop poll must stop once /v1/settings reports idle even if cached /props is stale');

      // Disappeared watched model must also be pruned and stop 800ms polling.
      server.state.models[2].loop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_repo: 'sliderforthewin/Looped-DeepSeek-V4.1-Flash', download_bytes: 125_976_981, download_blocked_reason: null,
        download_state: 'idle', download_bytes_done: 0, download_error: null, latest_version: 'v41-000060', update_available: false,
      };
      await page.click('.list [data-id="Deep-C"] .main');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'Deep-C');
      await page.locator('.grp[data-group="loop"] .loop-dl button:has-text("Download loop adapter")').click();
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl-prog')?.textContent.includes('Downloading'));
      server.state.models = server.state.models.filter((m) => m.id !== 'Deep-C');
      await settle(page, 16_000);
      const beforeGone = server.calls.filter((c) => c.method === 'GET' && c.path === '/v1/settings').length;
      await settle(page, 3500);
      const afterGone = server.calls.filter((c) => c.method === 'GET' && c.path === '/v1/settings').length;
      assert.equal(afterGone, beforeGone, '800ms loop poll must stop when watched model vanishes');
    });
    await scenario('dynamic limit update refreshes reused row spec.max, DOM bounds, and re-validates edited values', { path: '/models#Qwen-A', serverOpts: { limits: true }, open: { clock: false }, setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref'];
      s.state.models[0].propsLoop = { supported: true, baked_available: true, active: false, trained_passes: 4 };
      s.state.models[0].settings = allKeys();
      s.state.models[0].limits = { ctx_size: { max: 131072, why: 'Max context is 131072.' }, loop_cd_omega: { max: 4 } };
    } }, async ({ page, server }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.click('.grp[data-group="loop"] .ui-domain-head');
      await page.click('.grp[data-group="loop"] .ui-tuning-toggle');
      await page.waitForSelector(`${row('loop_cd_omega')} input`);

      // Tighten ctx_size.max (131072 -> 32768) and loop_cd_omega.max (4 -> 2) dynamically via /v1/settings refresh.
      server.state.models[0].limits.ctx_size = { max: 32768, why: 'Tightened to 32768.' };
      server.state.models[0].limits.loop_cd_omega = { max: 2, why: 'Tightened omega to 2.' };
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => document.querySelector('.set[data-key="loop_cd_omega"] input')?.getAttribute('max') === '2');

      // Typing 65536 (valid under old 131072, invalid under new 32768) must show the new error and keep Save bar visible.
      await page.fill(`${row('ctx_size')} input`, '65536');
      await page.click(`${row('mtp')} button:text-is("Off")`);
      assert.match(await page.textContent(`${row('ctx_size')} .bad`), /32768/, 'onChange must read updated S.spec.max');
      assert.equal(await page.$eval('.savebar', (n) => n.hidden), false, 'Save bar must remain visible with invalid change');
      assert.equal(await page.isDisabled('.savebar button:text-is("Save")'), true, 'Save stays disabled while invalid');

      // Loosening ctx_size.max back to 131072 while 65536 is already in P.texts must re-validate and clear the error.
      server.state.models[0].limits.ctx_size = { max: 131072, why: 'Max context is 131072.' };
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => document.querySelector('.set[data-key="ctx_size"] .bad')?.textContent === '');
      assert.equal(await page.isDisabled('.savebar button:text-is("Save")'), false, 'Save re-enables once re-validation passes');
    });
    await scenario('Discard on model switch (leaveOk) clears refused/saveError state and Discard clears number badInput', { path: '/models#Qwen-A', open: { clock: false }, setup: (s) => {
      s.state.models[0].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref'];
      s.state.models[0].propsLoop = { supported: true, baked_available: true, active: false, trained_passes: 4 };
      s.state.models[0].settings = allKeys();
      s.state.hooks['/v1/settings'] = (body, method) => {
        if (method === 'POST' && body?.set && 'ctx_size' in body.set) {
          return { status: 400, contentType: 'application/json', body: JSON.stringify({ error: { message: 'ctx_size exceeds server ceiling' } }) };
        }
        return null;
      };
    } }, async ({ page }) => {
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.click('.grp[data-group="loop"] .ui-domain-head');
      await page.click('.grp[data-group="loop"] .ui-tuning-toggle');
      await page.waitForSelector(`${row('loop_cd_omega')} input`);

      // Part A: trigger server refusal on ctx_size, switch to GLM-B confirming Discard, switch back to Qwen-A.
      await page.fill(`${row('ctx_size')} input`, '16384');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="ctx_size"] .bad')?.textContent.includes('exceeds server ceiling'));

      await page.click('#modelsList .row[data-id="GLM-B"] .main');
      await page.waitForSelector('#confirmDialog[open]');
      await page.click('#cdOk');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'GLM-B');

      await page.click('#modelsList .row[data-id="Qwen-A"] .main');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'Qwen-A');
      assert.equal(await page.textContent(`${row('ctx_size')} .bad`), '', 'leaveOk must clear P.refused');
      assert.equal(await page.$eval(row('ctx_size'), (n) => n.classList.contains('dirty')), false, 'row .dirty must be cleared');

      // Part B: invalid <input type="number"> text ("1e") enters validity.badInput; Discard must reset it.
      const omega = page.locator(`${row('loop_cd_omega')} input`);
      await omega.click();
      await page.keyboard.type('1e');
      assert.equal(await omega.evaluate((el) => el.validity.badInput), true, 'precondition: browser marks "1e" as badInput');
      await page.click('.savebar button:text-is("Discard")');
      const after = await omega.evaluate((el) => ({ value: el.value, badInput: el.validity.badInput }));
      assert.equal(after.badInput, false, 'Discard must clear badInput on <input type="number">');
      assert.equal(after.value, '', 'Discard restores default empty value');
    });
    await scenario('Adaptive early exit (loop_exit_cos): gated by exit_supported, dynamic depth hint, save/clear, launch lock, and reload callout without non-dyadic drift', { path: '/models#Deep-C', serverOpts: { limits: true }, open: { clock: false }, setup: (s) => {
      // Deep-C: ready DeepSeek-V4.1 with exit_supported: true.
      s.state.models[2].state = 'ready';
      s.state.models[2].bytes_resident = 96 * GiB;
      s.state.models[2].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref', 'loop_exit_cos'];
      s.state.models[2].limits = {};
      s.state.models[2].loop = { supported: true, exit_supported: true, baked_available: true, active: true, depth: 3, trained_passes: 3, cd_omega: 0, cd_ref: 'prev', exit_cos: 1, source: 'model' };
      s.state.models[2].propsLoop = { supported: true, exit_supported: true, baked_available: true, active: true, depth: 3, trained_passes: 3, cd_omega: 0, cd_ref: 'prev', exit_cos: 1, source: 'model' };
      s.state.models[2].loaded_with = { ctx_size: null, loop: true, loop_depth: null, loop_cd_omega: null, loop_cd_ref: null, loop_exit_cos: null };
      s.state.models[2].settings = allKeys({ loop: keyState({ file: true, source: 'file' }) });

      // Qwen-A: loop-capable but exit_supported: false; hidden when unset.
      s.state.models[0].keys = [...BASE_KEYS, 'loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref'];
      s.state.models[0].limits = {};
      s.state.models[0].loop = { supported: true, exit_supported: false, baked_available: true, active: false, depth: 1, trained_passes: 3, cd_omega: 0, cd_ref: 'prev', exit_cos: 1, source: 'default' };
      s.state.models[0].propsLoop = { supported: true, exit_supported: false, baked_available: true, active: false, depth: 1, trained_passes: 3, cd_omega: 0, cd_ref: 'prev', exit_cos: 1, source: 'default' };
    } }, async ({ page, server }) => {
      // 1. Visible for Deep-C (`exit_supported: true`) inside Looped reasoning domain, 95–100%, step 0.1, Default (100% · Off).
      await page.waitForSelector('.grp[data-group="loop"] .ui-tuning-toggle');
      await page.click('.grp[data-group="loop"] .ui-tuning-toggle');
      await page.waitForSelector(`${row('loop_exit_cos')} input`);
      const grpKeys = await page.evaluate(() => [...document.querySelectorAll('.grp[data-group="loop"] .set')].map((r) => r.dataset.key));
      assert.deepEqual(grpKeys, ['loop', 'loop_depth', 'loop_cd_omega', 'loop_cd_ref', 'loop_exit_cos']);
      assert.equal(await page.getAttribute(`${row('loop_exit_cos')} input`, 'step'), '0.1');
      assert.equal(await page.getAttribute(`${row('loop_exit_cos')} input`, 'min'), '95');
      assert.equal(await page.getAttribute(`${row('loop_exit_cos')} input`, 'max'), '100');
      assert.equal(await page.getAttribute(`${row('loop_exit_cos')} input`, 'placeholder'), 'Default (100% · Off)');

      // 2. Dynamic hint & validation: rejects 94.9 / 100.1 / 99.95, shows Off at 100%, Active/Inactive by pass depth below 100%.
      for (const badVal of ['94.9', '100.1', '99.95']) {
        await page.fill(`${row('loop_exit_cos')} input`, badVal);
        assert.match(await page.textContent(`${row('loop_exit_cos')} .bad`), /95 to 100/);
      }
      await page.fill(`${row('loop_exit_cos')} input`, '100');
      assert.equal(await page.textContent(`${row('loop_exit_cos')} .bad`), '');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /Off \(always runs all passes\)/);
      await page.fill(`${row('loop_exit_cos')} input`, '99.9');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /Active at pass depth ≥ 3/);
      await page.fill(`${row('loop_depth')} input`, '2');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /Inactive below pass depth 3/);
      await page.fill(`${row('loop_depth')} input`, '');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /Active at pass depth ≥ 3/);

      // 3. Save 99.9 -> sends exact 0.999 and triggers Reload now callout (differs from loaded_with.loop_exit_cos === null).
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => document.querySelector('.set[data-key="loop_exit_cos"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1),
        { model: 'Deep-C', set: { loop_exit_cos: 0.999 } },
      );
      await page.waitForSelector('.callout:not([hidden]) button:text-is("Reload now")');

      // 4. Simulate reload stamped with non-dyadic 0.999: displays "99.9", hides Reload callout, and is NOT dirty.
      server.state.models[2].loaded_with.loop_exit_cos = 0.999;
      server.state.models[2].propsLoop.exit_cos = 0.999;
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => document.querySelector('.callout')?.hidden === true);
      assert.equal(await page.inputValue(`${row('loop_exit_cos')} input`), '99.9');
      assert.equal(await page.$eval('.savebar', (n) => n.hidden), true, 'non-dyadic 0.999 must not cause false dirty state');
      assert.equal(await page.$eval(row('loop_exit_cos'), (n) => n.classList.contains('dirty')), false);

      // Editing 99.9 -> 98 shows percentage in dirty `was ...` hint ("was 99.9%"), saves 0.98, and reloads cleanly without drift.
      await page.fill(`${row('loop_exit_cos')} input`, '98');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /was 99\.9%/);
      await page.click('.savebar button:text-is("Save")');
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1),
        { model: 'Deep-C', set: { loop_exit_cos: 0.98 } },
      );
      server.state.models[2].loaded_with.loop_exit_cos = 0.98;
      server.state.models[2].propsLoop.exit_cos = 0.98;
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => document.querySelector('.callout')?.hidden === true);
      assert.equal(await page.inputValue(`${row('loop_exit_cos')} input`), '98');
      assert.equal(await page.$eval('.savebar', (n) => n.hidden), true, 'non-dyadic 0.98 must not cause false dirty state');

      // Saving 100.0 sends exact 1 and shows Off without false dirty/reload.
      await page.fill(`${row('loop_exit_cos')} input`, '100.0');
      await page.click('.savebar button:text-is("Save")');
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1),
        { model: 'Deep-C', set: { loop_exit_cos: 1 } },
      );
      server.state.models[2].loaded_with.loop_exit_cos = 1;
      server.state.models[2].propsLoop.exit_cos = 1;
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => document.querySelector('.callout')?.hidden === true);
      assert.equal(await page.inputValue(`${row('loop_exit_cos')} input`), '100');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /Off \(always runs all passes\)/);
      assert.equal(await page.$eval('.savebar', (n) => n.hidden), true);

      // 5. Clear back to default (null).
      await page.fill(`${row('loop_exit_cos')} input`, '');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction(() => !document.querySelector('.set[data-key="loop_exit_cos"] .badges')?.textContent.includes('Saved'));
      assert.deepEqual(
        server.calls.filter((c) => c.method === 'POST' && c.path === '/v1/settings').map((c) => c.body).at(-1),
        { model: 'Deep-C', set: { loop_exit_cos: null } },
      );

      // 5b. Loaded at depth 2 with trained_passes 3 and saved loop_depth=2 + loop_exit_cos=0.98:
      // shows "Inactive below pass depth 3", and clearing loop_depth to default flips live to "Active at pass depth ≥ 3".
      server.state.models[2].loop.depth = 2;
      server.state.models[2].propsLoop.depth = 2;
      server.state.models[2].settings.loop_depth = keyState({ file: 2, source: 'file' });
      server.state.models[2].settings.loop_exit_cos = keyState({ file: 0.98, source: 'file' });
      server.state.models[2].loaded_with.loop_depth = 2;
      server.state.models[2].loaded_with.loop_exit_cos = 0.98;
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => document.querySelector('.set[data-key="loop_depth"] input')?.value === '2');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /Inactive below pass depth 3/);
      await page.fill(`${row('loop_depth')} input`, '');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .hint`), /Active at pass depth ≥ 3/);
      await page.click('.savebar button:text-is("Discard")');
      server.state.models[2].loop.depth = 3;
      server.state.models[2].propsLoop.depth = 3;
      server.state.models[2].settings.loop_depth = keyState();
      server.state.models[2].loaded_with.loop_depth = null;
      server.state.models[2].loaded_with.loop_exit_cos = null;

      // 6. Launch lock `--loop-exit-cos 0.999`: displays "99.9" in disabled input and names `--loop-exit-cos 0.999` in help.
      server.state.models[2].settings.loop_exit_cos = keyState({ flag: '0.999', source: 'flag', locked: true });
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => document.querySelector('.set[data-key="loop_exit_cos"] .badges')?.textContent.includes('Set at launch'));
      assert.equal(await page.isDisabled(`${row('loop_exit_cos')} input`), true);
      assert.equal(await page.inputValue(`${row('loop_exit_cos')} input`), '99.9');
      assert.match(await page.textContent(`${row('loop_exit_cos')} .help`), /--loop-exit-cos 0\.999 at launch/);

      // 7. Hidden on Qwen-A (`exit_supported: false`), unless a stray saved value exists (which shows disabled + Remove saved value).
      await page.click('#modelsList .row[data-id="Qwen-A"] .main');
      await page.waitForFunction(() => document.querySelector('#modelsDetail h2')?.textContent === 'Qwen-A');
      assert.equal(await page.locator(row('loop_exit_cos')).count(), 0, 'loop_exit_cos hidden when exit_supported is false');

      server.state.models[0].settings.loop_exit_cos = keyState({ file: 0.98, source: 'file' });
      server.state.models[0].limits = { loop_exit_cos: { disabled: true, why: 'This model does not support adaptive early exit.' } };
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForSelector(`${row('loop_exit_cos')} button:text-is("Remove saved value")`);
      assert.equal(await page.isDisabled(`${row('loop_exit_cos')} input`), true);
      assert.match(await page.textContent(`${row('loop_exit_cos')} .help`), /does not support adaptive early exit/);
    });
    await scenario('Hunt3-3: loop download watch survives tab switch and transient /v1/settings refresh failure', { path: '/models#Deep-C', open: { clock: false }, setup: (s) => {
      s.state.models[2].loop = {
        supported: true, baked_available: false, active: false, depth: 1, trained_passes: 1, cd_omega: 0, cd_ref: 'prev', source: 'default',
        download_repo: 'sliderforthewin/Looped-DeepSeek-V4.1-Flash', download_bytes: 125_976_981, download_blocked_reason: null,
        download_state: 'idle', download_bytes_done: 0, download_error: null, latest_version: 'v41-000060', update_available: false,
      };
    } }, async ({ page, server }) => {
      // Part A: Start download, fail the very first post-start /v1/settings fetch transiently -> watch must stay alive and recover.
      let releasePost;
      const postGate = new Promise((r) => { releasePost = r; });
      server.state.hooks['/v1/models/loop/download'] = async (body) => {
        server.state.failSettings = 1;
        await postGate;
        const m = server.state.models.find((x) => x.id === body.model);
        m.loop.download_state = 'downloading';
        m.loop.download_bytes_done = 50_000_000;
        return { status: 202, contentType: 'application/json', body: JSON.stringify({ ok: true, started: true, state: 'downloading' }) };
      };
      const dlBtn = page.locator('.grp[data-group="loop"] .loop-dl button:has-text("Download loop adapter")');
      await dlBtn.waitFor();
      await dlBtn.click();
      // Switch to Chat tab while download start is in flight so startLoopDownload's refresh() exits early.
      await page.click('#navChat');
      await page.waitForFunction(() => document.getElementById('modelsPanel').hidden === true);
      releasePost();
      await settle(page, 120);
      // Switch back to Models: show("models") runs synchronous pre-refresh renderAll() with stale "idle",
      // and the first post-return /v1/settings fails with 500 — watch must NOT be pruned!
      await page.click('#navModels');
      await page.waitForFunction(() => document.getElementById('modelsPanel').hidden === false);
      // 800ms loop poll recovers on the subsequent /v1/settings fetch and shows Downloading progress.
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl-prog')?.textContent.includes('Downloading'), null, { timeout: 5000 });

      // Finish download and verify completion toast still fires.
      Object.assign(server.state.models[2].loop, {
        baked_available: true, download_state: 'idle', download_bytes_done: 0, installed_version: 'v41-000060', latest_version: 'v41-000060', update_available: false,
      });
      await page.waitForFunction(() => document.querySelector('.toast')?.textContent.includes('Loop adapter installed for Deep-C'), null, { timeout: 5000 });

      // Part B (review-hunt-cw #483): Overlapping pre-POST refresh holding "failed" + post-POST 500 on Retry download
      // must NOT prune the watch against the stale "failed" snapshot when the pre-POST refresh resumes.
      delete server.state.hooks['/v1/models/loop/download'];
      Object.assign(server.state.models[2].loop, {
        baked_available: false, download_state: 'failed', download_bytes_done: 0, download_error: 'transient network error',
      });
      await page.evaluate(() => window.sushiAdmin.refresh());
      const retryBtn = page.locator('.grp[data-group="loop"] .loop-dl button:text-is("Retry download")');
      await retryBtn.waitFor();

      // Hold /v1/models/load-preview on a pre-POST refresh() so its /v1/settings (mine=N, state="failed") succeeds
      // while Promise.all stays suspended until after Retry download POST + a failing 500 /v1/settings (mine=N+1).
      let releasePreview;
      let previewHeld = false;
      const previewGate = new Promise((r) => { releasePreview = r; });
      server.state.hooks['/v1/models/load-preview'] = async () => {
        if (!previewHeld) {
          previewHeld = true;
          await previewGate;
        }
        return { status: 200, contentType: 'application/json', body: JSON.stringify({ data: [] }) };
      };
      const preRefresh = page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => true);
      await settle(page, 80);

      // Fail the first post-POST /v1/settings (mine=N+1 advances Store.applied while leaving A.settings at "failed").
      server.state.failSettings = 1;
      await retryBtn.click();
      await settle(page, 120);
      // Now let the pre-POST refresh() finish Promise.all and call renderAll({ settingsSeq: N }):
      // settingsSeq <= w.afterSeq (and A.stores.settings.error is set), so watch must stay alive!
      releasePreview();
      await preRefresh;

      // Subsequent 800ms loop poll succeeds and shows Downloading progress, then completes with toast.
      await page.waitForFunction(() => document.querySelector('.grp[data-group="loop"] .loop-dl-prog')?.textContent.includes('Downloading'), null, { timeout: 5000 });
      Object.assign(server.state.models[2].loop, {
        baked_available: true, download_state: 'idle', download_bytes_done: 0, installed_version: 'v41-000060', latest_version: 'v41-000060', update_available: false,
      });
      await page.waitForFunction(() => document.querySelector('.toast')?.textContent.includes('Loop adapter installed for Deep-C'), null, { timeout: 5000 });
    });
    await scenario('Hunt3-4: removeSaved clears stale badInput and refused state so Save bar and refusal error do not linger', { serverOpts: { limits: true }, path: '/models#Deep-C', open: { mode: 'advanced' }, setup: (s) => {
      s.state.models[2].keys = [...s.state.models[2].keys, 'loop', 'loop_cd_omega'];
      s.state.models[2].loop = { supported: true, baked_available: true, active: false, depth: 3, trained_passes: 3, cd_omega: 0, cd_ref: 'prev', source: 'default' };
      s.state.models[2].settings.loop_cd_omega = keyState({ file: 0.5, source: 'file' });
      s.state.models[2].settings.ssd_budget_gb = keyState({ file: 32, source: 'file' });
      s.state.models[2].limits = {
        ...s.state.models[2].limits,
        loop_cd_omega: { unset: ['memory_budget_gb'], why: 'Memory budget disables LoopCD override in this test.' },
        ssd_budget_gb: { unset: ['memory_budget_gb'], why: 'Memory budget controls SSD spilling automatically.' },
      };
    } }, async ({ page, server }) => {
      const omegaIn = `${row('loop_cd_omega')} input`;
      const omegaRemove = `${row('loop_cd_omega')} button:text-is("Remove saved value")`;
      const ssdIn = `${row('ssd_budget_gb')} input`;
      const ssdRemove = `${row('ssd_budget_gb')} button:text-is("Remove saved value")`;
      const memIn = `${row('memory_budget_gb')} input`;
      await page.waitForSelector(omegaIn);

      // Case 1: Enter invalid number (real DOM validity.badInput = true on type="number") on loop_cd_omega,
      // disable via memory_budget_gb, click Remove saved value, then clear memory_budget_gb.
      await page.click(omegaIn);
      await page.keyboard.press('Meta+a');
      await page.keyboard.type('1e');
      assert.equal(await page.$eval(omegaIn, (n) => n.validity.badInput), true, 'type="number" input entered browser badInput state');
      assert.equal(await page.$eval('.savebar', (n) => n.hidden), false, 'savebar opens for badInput loop_cd_omega');
      await page.fill(memIn, '40');
      await page.waitForSelector(omegaRemove);
      await page.click(omegaRemove);
      await page.waitForFunction((sel) => document.querySelector(sel)?.hidden === true, `${row('loop_cd_omega')} button`);
      await page.fill(memIn, '');
      assert.equal(await page.$eval('.savebar', (n) => n.hidden), true, 'savebar must close cleanly after removeSaved clears badInput');
      assert.equal(await page.textContent(`${row('loop_cd_omega')} .bad`), '', 'no stale validation error after removeSaved');
      assert.equal(await page.inputValue(omegaIn), '', 'input cleared after removeSaved');

      // Case 2: Trigger a 400 refusal (P.refused['ssd_budget_gb']), disable via memory_budget_gb,
      // click Remove saved value, then clear memory_budget_gb.
      server.state.hooks['/v1/settings'] = (body, method) => {
        if (method === 'POST' && body?.set && body.set.ssd_budget_gb != null) {
          return { status: 400, contentType: 'application/json', body: JSON.stringify({ error: { message: 'ssd_budget_gb exceeds disk capacity' } }) };
        }
        return null;
      };
      await page.fill(ssdIn, '64');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForFunction((sel) => document.querySelector(sel)?.textContent.includes('exceeds disk capacity'), `${row('ssd_budget_gb')} .bad`);
      await page.fill(memIn, '40');
      await page.waitForSelector(ssdRemove);
      await page.click(ssdRemove);
      await page.waitForFunction((sel) => !document.querySelector(sel), row('ssd_budget_gb'));
      await page.fill(memIn, '');
      assert.equal(await page.locator(row('ssd_budget_gb')).count(), 0, 'deprecated ssd_budget_gb disappears once removed');
      assert.equal(await page.$eval('.savebar', (n) => n.hidden), true, 'savebar closes cleanly after removeSaved clears refused');
    });
    const groupLabels = (page) => page.evaluate(() => [...document.querySelectorAll('#modelsList .group-l')].map((n) => n.textContent));
    await scenario('with no model loaded, the last-loaded model pins to the top row under Last loaded and auto-selects on wide screens', {
      path: '/models',
      open: { storage: { 'sushi-last-loaded': 'Qwen-A' } },
      setup: (s) => { for (const m of s.state.models) { m.state = 'unloaded'; m.bytes_resident = 0; } },
    }, async ({ page }) => {
      await page.waitForSelector('#modelsList .row[data-id="Qwen-A"]');
      assert.deepEqual(await groupLabels(page), ['Last loaded', 'On disk']);
      assert.deepEqual(await listIds(page), ['Qwen-A', 'Broke-D', 'Deep-C', 'GLM-B']);
      assert.equal(await page.evaluate(() => document.querySelector('#modelsList .row.selected')?.dataset.id), 'Qwen-A', 'wide screen auto-selects the last-loaded top row');
      assert.equal(await page.textContent('#modelsDetail h2'), 'Qwen-A');

      // Loading GLM-B switches the top section to Loaded and remembers GLM-B as the most recently loaded model.
      await page.click('#modelsList .row[data-id="GLM-B"] button');
      await page.waitForSelector('#modelsList .row[data-id="GLM-B"] .dot.ok');
      assert.deepEqual(await groupLabels(page), ['Loaded', 'On disk']);
      assert.deepEqual(await listIds(page), ['GLM-B', 'Broke-D', 'Deep-C', 'Qwen-A']);
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-last-loaded')), 'GLM-B');

      // Unloading GLM-B keeps it pinned at the top row under Last loaded.
      await page.click('#modelsList .row[data-id="GLM-B"] .main');
      await page.waitForSelector('.d-actions button:text-is("Unload")');
      await page.click('.d-actions button:text-is("Unload")');
      await page.waitForFunction(() => [...document.querySelectorAll('#modelsList .group-l')].map((n) => n.textContent).join('|') === 'Last loaded|On disk');
      assert.deepEqual(await listIds(page), ['GLM-B', 'Broke-D', 'Deep-C', 'Qwen-A']);
    });
    await scenario('with no model loaded and no last-loaded history, the models list stays alphabetical with no section headers', {
      path: '/models',
      setup: (s) => { for (const m of s.state.models) { m.state = 'unloaded'; m.bytes_resident = 0; } },
    }, async ({ page }) => {
      await page.waitForSelector('#modelsList .row[data-id="Broke-D"]');
      assert.deepEqual(await groupLabels(page), []);
      assert.deepEqual(await listIds(page), ['Broke-D', 'Deep-C', 'GLM-B', 'Qwen-A']);
    });
    await scenario('reloading one of two loaded models makes it the most recent last-loaded top row once unloaded', {
      path: '/models#Qwen-A',
      open: { storage: { 'sushi-last-loaded': 'GLM-B' } },
      setup: (s) => {
        s.state.models[0].state = 'ready'; s.state.models[0].bytes_resident = 40 * GiB;
        s.state.models[1].state = 'ready'; s.state.models[1].bytes_resident = 61 * GiB;
      },
    }, async ({ page, server }) => {
      await page.waitForSelector('.d-actions button:text-is("Unload")');
      // Trigger a Reload via modelStore.act to verify reload updates last-loaded even when both stay ready.
      await page.evaluate(() => modelStore.act('Qwen-A', 'reload'));
      await settle(page, 500);
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-last-loaded')), 'Qwen-A');
      // Unload both on the server and refresh.
      for (const m of server.state.models) { m.state = 'unloaded'; m.bytes_resident = 0; }
      await page.evaluate(() => modelStore.refresh());
      await page.waitForFunction(() => [...document.querySelectorAll('#modelsList .group-l')].map((n) => n.textContent).join('|') === 'Last loaded|On disk');
      assert.deepEqual(await listIds(page), ['Qwen-A', 'Broke-D', 'Deep-C', 'GLM-B']);
    });
    await scenario('Models 1.10 domain grouping: customized counts, All vs Customized filter, live SSD resize vs Reload Savebar, and Memory & SSD Streaming', {
      path: '/models#Qwen-A',
      setup: (s) => {
        s.state.models[0].keys = [...BASE_KEYS, 'vision', 'prefix_cache_disk_gb', 'prefix_cache_mem_gb'];
        s.state.models[0].defaults = { ...(s.state.models[0].defaults ?? {}), prefix_cache_disk_gb: 20, prefix_cache_mem_gb: 0 };
        s.state.models[2].keys = [...BASE_KEYS, 'memory_budget_gb', 'ssd_budget_gb', 'expert_cache_bias', 'ssd_prefetch'];
        s.state.models[2].settings.ssd_budget_gb = keyState({ file: 32, source: 'file' });
      },
    }, async ({ page }) => {
      await page.waitForSelector('.ui-domain-pane[data-domain="context"]');
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="context"]', 'data-customized-count'), '1');
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="context"]', 'data-locked-count'), '1');
      assert.ok(await page.isVisible('[data-ui="meter-bar"][data-meter="memory"]'));
      assert.ok(await page.isVisible('[data-ui="meter-bar"][data-meter="context"]'));

      // Live SSD resize -> Applies immediately (no Save & Reload)
      await page.fill(`${row('prefix_cache_disk_gb')} input`, '50');
      assert.match(await page.textContent('.savebar'), /Applies immediately/);
      assert.equal(await page.getAttribute('.savebar', 'data-reload-needed'), 'false');
      assert.equal(await page.isVisible('.savebar button:text-is("Save & Reload")'), false);

      // Reload-bound key -> Reload needed after save + Save & Reload visible
      await page.fill(`${row('ctx_size')} input`, '32768');
      assert.match(await page.textContent('.savebar'), /Reload needed after save/);
      assert.equal(await page.getAttribute('.savebar', 'data-reload-needed'), 'true');
      assert.equal(await page.isVisible('.savebar button:text-is("Save & Reload")'), true);
      await page.click('.savebar button:text-is("Discard")');

      // Customized filter hides uncustomized domains (generation, prompt-cache, runtime)
      await page.click('.domain-toolbar button[data-value="customized"]');
      assert.equal(await page.isVisible('.ui-domain-pane[data-domain="context"]'), true);
      assert.equal(await page.isVisible('.ui-domain-pane[data-domain="generation"]'), false);
      await page.click('.domain-toolbar button[data-value="all"]');

      // Deep-C shows Memory & SSD Streaming with legacy ssd_budget_gb migration cue
      await page.click('.list [data-id="Deep-C"]');
      await page.waitForSelector('.ui-domain-pane[data-domain="memory"] .deprecated-note');
      assert.equal(await page.getAttribute('.ui-domain-pane[data-domain="memory"]', 'data-customized-count'), '1');
    });
    await scenario('Dual memory/weight budget: live streaming_plan split card, W > M inline validation, CLI lock, duplicate alias, and 1-click migrate', {
      path: '/models#Deep-C',
      open: { mode: 'advanced' },
      setup: (s) => {
        const m = s.state.models[2];
        m.state = 'ready';
        m.bytes_resident = 53 * GiB;
        m.keys = [...BASE_KEYS, 'memory_budget_gb', 'weight_budget_gb', 'ssd_budget_gb', 'expert_cache_bias', 'ssd_prefetch'];
        m.loaded_with = { memory_budget_gb: 53, weight_budget_gb: 42 };
        m.settings.memory_budget_gb = keyState({ file: 53, source: 'file' });
        m.settings.weight_budget_gb = keyState({ file: 42, source: 'file' });
        m.streaming_plan = {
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
      },
    }, async ({ page, server }) => {
      const splitCard = '.ui-domain-pane[data-domain="memory"] [data-budget-split="true"]';
      const memIn = `${row('memory_budget_gb')} input`;
      const wtIn = `${row('weight_budget_gb')} input`;
      const saveBtn = '.savebar button:text-is("Save")';

      // 1. Live streaming_plan split card renders 3-segment stacked bar + legend on load
      await page.waitForSelector(splitCard);
      assert.equal(await page.getAttribute(splitCard, 'data-tone'), 'live');
      assert.match(await page.textContent(`${splitCard} .budget-bar-title`), /Live memory split · 53\.0 GiB/);
      assert.match(await page.textContent(`${splitCard} .budget-bar-meta`), /Live · 47\/128 slots · chunk 2048 · 131\.1k ctx/);
      assert.equal(await page.getAttribute(`${splitCard} .budget-bar-track`, 'role'), 'img');
      assert.ok((await page.getAttribute(`${splitCard} .budget-bar-track`, 'aria-label')).includes('Live memory split'));
      const liveSegs = await page.$$eval(`${splitCard} .budget-bar-seg`, (els) => els.map((e) => ({ seg: e.dataset.seg, width: e.style.width })));
      assert.deepEqual(liveSegs.map((s) => s.seg), ['resident', 'cache', 'serving']);
      assert.ok(liveSegs.every((s) => parseFloat(s.width) > 0), `all 3 live segments must have positive width: ${JSON.stringify(liveSegs)}`);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /Resident weights & scratch.*19\.0 GiB/);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /Expert cache \(47\/128 slots\).*23\.0 GiB/);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /KV & prefill \(chunk 2048\).*11\.0 GiB/);
      assert.match(await page.textContent('.ui-domain-pane[data-domain="memory"] .ui-domain-sum'), /Streaming · 53 GiB RAM \/ 42 GiB weights · 47\/128 slots · chunk 2048/);

      // 2. Live stacked bar updates smoothly on keystroke (M=64, W=50 -> plan; W=70 -> error overflow; W=42 -> plan)
      await page.fill(memIn, '64');
      await page.fill(wtIn, '50');
      assert.equal(await page.getAttribute(splitCard, 'data-tone'), 'plan');
      assert.match(await page.textContent(`${splitCard} .budget-bar-title`), /Planned memory split · 64 GiB/);
      assert.match(await page.textContent(`${splitCard} .budget-bar-meta`), /Planned · Applies on reload/);
      const planSegs = await page.$$eval(`${splitCard} .budget-bar-seg`, (els) => els.map((e) => ({ seg: e.dataset.seg, width: e.style.width })));
      assert.deepEqual(planSegs.map((s) => s.seg), ['weights', 'serving']);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /Weights \+ expert cache.*≤ 50 GiB/);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /Reserved for KV & prefill chunks.*≥ 14 GiB/);
      // Verify DOM segment nodes are reused in place when weight changes from 50 -> 48 (zero flicker)
      await page.evaluate(() => { window.__wtSegNode = document.querySelector('[data-budget-split="true"] .budget-bar-seg[data-seg="weights"]'); });
      await page.fill(wtIn, '48');
      assert.equal(await page.evaluate(() => window.__wtSegNode === document.querySelector('[data-budget-split="true"] .budget-bar-seg[data-seg="weights"]')), true, 'segment node reused on keystroke without flicker');

      // Typing W=70 > M=64 -> error overflow bar + inline error + Save disabled
      await page.fill(wtIn, '70');
      assert.equal(await page.getAttribute(splitCard, 'data-tone'), 'error');
      assert.equal(await page.getAttribute(splitCard, 'data-overflow'), 'true');
      assert.equal(await page.getAttribute(splitCard, 'role'), 'alert');
      const errSegs = await page.$$eval(`${splitCard} .budget-bar-seg`, (els) => els.map((e) => ({ seg: e.dataset.seg, width: e.style.width })));
      assert.deepEqual(errSegs.map((s) => s.seg), ['weights', 'overflow']);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /Over Memory budget.*\+6 GiB/);
      assert.match(await page.textContent(`${row('weight_budget_gb')} .bad`), /cannot exceed Memory budget/i);
      assert.equal(await page.isDisabled(saveBtn), true, 'Save must be disabled when W > M');

      // Lowering M=48, W=42 clears error + updates planned split + enables Save
      await page.fill(memIn, '48');
      await page.fill(wtIn, '42');
      assert.equal(await page.getAttribute(splitCard, 'data-tone'), 'plan');
      assert.match(await page.textContent(`${splitCard} .budget-bar-title`), /Planned memory split · 48 GiB/);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /Weights \+ expert cache.*≤ 42 GiB/);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /Reserved for KV & prefill chunks.*≥ 6 GiB/);
      assert.equal(await page.textContent(`${row('weight_budget_gb')} .bad`), '');
      assert.equal(await page.isDisabled(saveBtn), false, 'Save re-enables once W <= M');

      // 3. CLI-locked --memory-budget-gb 48 keeps weight_budget_gb editable; typing 50 fails inline, 42 succeeds
      server.state.models[2].settings.memory_budget_gb = keyState({ flag: '48', locked: true, source: 'flag' });
      server.state.models[2].settings.weight_budget_gb = keyState();
      await page.click('.savebar button:text-is("Discard")');
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction((sel) => document.querySelector(sel)?.disabled === true, memIn);
      assert.equal(await page.isDisabled(wtIn), false, 'weight_budget_gb remains editable when memory_budget_gb is CLI-locked');
      await page.fill(wtIn, '50');
      assert.match(await page.textContent(`${row('weight_budget_gb')} .bad`), /locked at 48 GiB/i);
      assert.equal(await page.isDisabled(saveBtn), true);
      await page.fill(wtIn, '42');
      assert.equal(await page.textContent(`${row('weight_budget_gb')} .bad`), '');
      assert.equal(await page.isDisabled(saveBtn), false);

      // 4. Atomic 1-click Migrate to Weight budget posts { weight_budget_gb: V, ssd_budget_gb: null }
      server.state.models[2].settings.weight_budget_gb = keyState();
      server.state.models[2].settings.ssd_budget_gb = keyState({ file: 40, source: 'file' });
      await page.click('.savebar button:text-is("Discard")');
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForSelector('.deprecated-note button:text-is("Migrate to Weight budget")');
      await page.click('.deprecated-note button:text-is("Migrate to Weight budget")');
      await page.waitForFunction(() => !document.querySelector('.set[data-key="ssd_budget_gb"]'));
      const migPost = server.calls.filter((p) => p.method === 'POST' && p.path === '/v1/settings').at(-1);
      assert.deepEqual(migPost.body.set, { weight_budget_gb: 40, ssd_budget_gb: null });
      assert.equal(await page.inputValue(wtIn), '40');

      // 5. Fallback to "Remove legacy ssd_budget_gb" when V > eff_M (50 > locked 48)
      server.state.models[2].settings.weight_budget_gb = keyState();
      server.state.models[2].settings.ssd_budget_gb = keyState({ file: 50, source: 'file' });
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForSelector('.deprecated-note button:text-is("Remove legacy ssd_budget_gb")');
      await page.click('.deprecated-note button:text-is("Remove legacy ssd_budget_gb")');
      await page.waitForFunction(() => !document.querySelector('.set[data-key="ssd_budget_gb"]'));
      const remPost = server.calls.filter((p) => p.method === 'POST' && p.path === '/v1/settings').at(-1);
      assert.deepEqual(remPost.body.set, { ssd_budget_gb: null });

      // 6. Typing weight_budget_gb while ssd_budget_gb is saved (and limits.ssd_budget_gb.unset includes weight_budget_gb)
      //    triggers Rule 1 inline error on weight_budget_gb and disables Save; unsaved memory_budget_gb draft does not enable 1-click Migrate.
      server.state.models[2].settings.memory_budget_gb = keyState({ file: 45, source: 'file' });
      server.state.models[2].settings.weight_budget_gb = keyState();
      server.state.models[2].settings.ssd_budget_gb = keyState({ file: 48, source: 'file' });
      server.state.models[2].limits = {
        ...(server.state.models[2].limits || {}),
        ssd_budget_gb: { unset: ['weight_budget_gb'], why: 'Ignored when weight_budget_gb is set.' },
      };
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForSelector('.deprecated-note button:text-is("Remove legacy ssd_budget_gb")');
      // Nit 9: when ssd_budget_gb > memory_budget_gb and weight_budget_gb is unset, banner explains ssd_budget_gb exceeds memory_budget_gb
      assert.match(await page.textContent('.deprecated-note'), /ssd_budget_gb \(48 GiB\) exceeds memory_budget_gb \(45 GiB\)/);
      // Typing higher draft memory_budget_gb (60) must NOT switch Remove -> Migrate because Migrate posts without memory_budget_gb
      await page.fill(memIn, '60');
      assert.equal(await page.locator('.deprecated-note button:text-is("Remove legacy ssd_budget_gb")').count(), 1, 'unsaved memory_budget_gb draft must not enable 1-click Migrate');
      // Typing weight_budget_gb while ssd_budget_gb is saved triggers Rule 1 inline error and disables Save
      await page.fill(wtIn, '42');
      assert.match(await page.textContent(`${row('weight_budget_gb')} .bad`), /cannot both be set/i);
      assert.equal(await page.isDisabled(saveBtn), true, 'Save must be disabled when weight_budget_gb conflicts with saved ssd_budget_gb');
      await page.click('.savebar button:text-is("Discard")');

      // 7. P2-4: Manually clearing saved ssd_budget_gb and typing weight_budget_gb sends { weight_budget_gb: 42.5, ssd_budget_gb: null }
      const ssdIn = `${row('ssd_budget_gb')} input`;
      await page.fill(ssdIn, '');
      await page.fill(wtIn, '42.5');
      assert.equal(await page.isDisabled(saveBtn), false, 'Save must be enabled after manually clearing ssd_budget_gb and setting weight_budget_gb');
      await page.click(saveBtn);
      await page.waitForFunction(() => !document.querySelector('.set[data-key="ssd_budget_gb"]'));
      const manualPost = server.calls.filter((p) => p.method === 'POST' && p.path === '/v1/settings').at(-1);
      assert.deepEqual(manualPost.body.set, { weight_budget_gb: 42.5, ssd_budget_gb: null });

      // 8. Unloaded streamable model with neither budget set renders hint card + bar, and M-only / W-only update live
      server.state.models[2].state = 'unloaded';
      server.state.models[2].streaming_plan = null;
      server.state.models[2].loaded_with = null;
      server.state.models[2].settings.memory_budget_gb = keyState();
      server.state.models[2].settings.weight_budget_gb = keyState();
      server.state.models[2].settings.ssd_budget_gb = keyState();
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction((sel) => document.querySelector(sel)?.dataset.tone === 'hint', splitCard);
      assert.equal(await page.isVisible(splitCard), true);
      assert.match(await page.textContent(`${splitCard} .budget-bar-note`), /Memory budget caps total RAM; Weight budget caps weights \+ expert cache/);
      const hintSegs = await page.$$eval(`${splitCard} .budget-bar-seg`, (els) => els.map((e) => e.dataset.seg));
      assert.deepEqual(hintSegs, ['weights', 'free']);

      // M-only (30 GiB < 40 GiB GPU limit): auto + free
      await page.fill(memIn, '30');
      assert.equal(await page.getAttribute(splitCard, 'data-tone'), 'plan');
      assert.deepEqual(await page.$$eval(`${splitCard} .budget-bar-seg`, (els) => els.map((e) => e.dataset.seg)), ['auto', 'free']);
      assert.match(await page.textContent(`${splitCard} .budget-bar-note`), /Set Weight budget below Memory budget/);

      // W-only (24 GiB < 40 GiB GPU limit): weights + serving up to GPU limit
      await page.fill(memIn, '');
      await page.fill(wtIn, '24');
      assert.equal(await page.getAttribute(splitCard, 'data-tone'), 'plan');
      assert.deepEqual(await page.$$eval(`${splitCard} .budget-bar-seg`, (els) => els.map((e) => e.dataset.seg)), ['weights', 'serving']);
      assert.match(await page.textContent(`${splitCard} .budget-bar-legend`), /GPU limit/);
      await page.click('.savebar button:text-is("Discard")');
    });
    await scenario('Models detail trash icon button with inline Yes/No confirmation deletes model and disables read-only HF cache models', {
      path: '/models#GLM-B',
      setup: (s) => {
        s.state.models[2].from_hf_cache = true;
      },
    }, async ({ page, server }) => {
      // Unloaded model shows trash icon button; clicking it opens inline "Delete? [Yes] [No]" (no modal dialog).
      await page.waitForSelector('.d-actions button[data-action="delete-model"]');
      assert.equal(await page.isDisabled('.d-actions button[data-action="delete-model"]'), false);
      await page.click('.d-actions button[data-action="delete-model"]');
      await page.waitForSelector('.d-actions .inline-confirm');
      assert.equal(await page.textContent('.d-actions .inline-confirm-label'), 'Delete?');
      assert.equal(await page.isVisible('dialog.confirm[open]'), false, 'confirmation must be inline, not a modal dialog');

      // Clicking "No" cancels without calling /v1/models/delete and restores focus to the trash button.
      await page.click('.d-actions button[data-action="delete-no"]');
      await page.waitForSelector('.d-actions button[data-action="delete-model"]');
      assert.equal(server.calls.filter((r) => r.path === '/v1/models/delete').length, 0);
      assert.equal(await page.evaluate(() => document.activeElement?.dataset?.action), 'delete-model');

      // Escape key also dismisses inline confirmation and restores focus to the trash button.
      await page.click('.d-actions button[data-action="delete-model"]');
      await page.waitForSelector('.d-actions .inline-confirm');
      await page.keyboard.press('Escape');
      await page.waitForSelector('.d-actions button[data-action="delete-model"]');
      assert.equal(await page.evaluate(() => document.activeElement?.dataset?.action), 'delete-model');

      // Loaded model prompts "Unload & delete?" when trash is clicked, and fits on a 375px mobile viewport without horizontal overflow.
      await page.click('.list [data-id="Qwen-A"]');
      await page.waitForSelector('.d-actions button[data-action="delete-model"]');
      await page.click('.d-actions button[data-action="delete-model"]');
      assert.equal(await page.textContent('.d-actions .inline-confirm-label'), 'Unload & delete?');
      await page.setViewportSize({ width: 375, height: 667 });
      const overflowPx = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
      assert.ok(overflowPx <= 0, `mobile inline-confirm overflowed by ${overflowPx}px`);
      await page.setViewportSize({ width: 1280, height: 900 });

      // Switching models clears the open inline confirmation; HF cache model has disabled trash button.
      await page.click('.list [data-id="Deep-C"]');
      await page.waitForSelector('.d-actions button[data-action="delete-model"]');
      assert.equal(await page.isDisabled('.d-actions button[data-action="delete-model"]'), true);

      // Failed delete recovers UI controls, keeps model in list, shows error toast, and preserves unsaved edits.
      await page.click('.list [data-id="GLM-B"]');
      await page.waitForSelector('.d-actions button[data-action="delete-model"]');
      await page.waitForSelector(`${row('ctx_size')} input`);
      await page.fill(`${row('ctx_size')} input`, '16384');
      await page.waitForSelector('.savebar:not([hidden])');
      server.state.deleteFails = 'The model is currently busy or loading: delete refused';
      await page.click('.d-actions button[data-action="delete-model"]');
      await page.click('.d-actions button[data-action="delete-yes"]');
      await page.waitForSelector('.d-actions button[data-action="delete-model"]');
      assert.match(await page.textContent('#toastHost'), /Delete model failed:.*busy or loading/);
      assert.equal(await page.isVisible('.savebar'), true, 'unsaved edits must remain after failed delete');
      assert.ok(await page.$('#modelsList .row[data-id="GLM-B"]'), 'model must stay listed after failed delete');
      server.state.deleteFails = false;

      // Confirming "Yes" on GLM-B posts /v1/models/delete, clears unsaved edits, shows toast, and removes GLM-B from list and chat picker.
      await page.click('.d-actions button[data-action="delete-model"]');
      await page.click('.d-actions button[data-action="delete-yes"]');
      await page.waitForFunction(() => ![...document.querySelectorAll('#modelsList .row')].some((n) => n.dataset.id === 'GLM-B'));
      const dels = server.calls.filter((r) => r.path === '/v1/models/delete');
      assert.equal(dels.length, 2);
      assert.deepEqual(dels[1].body, { model: 'GLM-B' });
      assert.match(await page.textContent('#toastHost'), /Deleted GLM-B/);
      assert.equal(await page.evaluate(() => [...document.querySelectorAll('#modelSelect option')].some((o) => o.value === 'GLM-B')), false);

      // External Trash removal reflected on background poll drops model from "On disk" list, detail view, and #modelSelect.
      await page.click('.list [data-id="Deep-C"]');
      await page.waitForSelector('.d-head h2');
      assert.equal(await page.textContent('.d-head h2'), 'Deep-C');
      server.state.models = server.state.models.filter((m) => m.id !== 'Deep-C');
      await page.evaluate(() => modelStore.refresh());
      await page.waitForFunction(() => ![...document.querySelectorAll('#modelsList .row')].some((n) => n.dataset.id === 'Deep-C'));
      assert.equal(await page.evaluate(() => [...document.querySelectorAll('#modelSelect option')].some((o) => o.value === 'Deep-C')), false);
      assert.match(await page.textContent('#modelsDetail'), /Model Deep-C was not found/);
    });
    await scenario('Dynamic vision checkbox, live Vision toggle, Remove saved value, and Models hero states', {
      path: '/models#Qwen-A',
      setup: (s) => {
        const attachBytes = Math.round(1.72 * GiB);
        s.state.models[0].keys = [...BASE_KEYS, 'vision', 'vision_dynamic'];
        s.state.models[0].defaults = { vision: true, vision_dynamic: false };
        s.state.models[0].limits = { vision_dynamic: { attach_bytes: attachBytes } };
        s.state.models[0].input_modalities = ['text', 'image', 'video'];
        s.state.models[0].vision = { mode: 'dynamic', dynamic: true, attached: false, tower_bytes: 0, attach_bytes: attachBytes };
        s.state.models[1].limits = { vision_dynamic: { disabled: true, why: 'This model has no vision tower.' } };
        s.state.models[2].keys = [...BASE_KEYS, 'vision', 'vision_dynamic'];
        s.state.models[2].defaults = { vision: true, vision_dynamic: false };
        s.state.models[2].input_modalities = ['text', 'image'];
        s.state.models[2].vision = { mode: 'resident', dynamic: false, attached: true, tower_bytes: attachBytes, attach_bytes: 0 };
        s.state.models[2].settings.vision = keyState({ file: false, source: 'file' });
        s.state.models[2].settings.vision_dynamic = keyState({ file: true, source: 'file' });
      },
    }, async ({ page, server }) => {
      // Open Capabilities & Engine domain and verify vision_dynamic checkbox sits directly under vision.
      const runtimePane = '.ui-domain-pane[data-domain="runtime"]';
      await page.waitForSelector(runtimePane);
      if ((await page.getAttribute(runtimePane, 'data-state')) !== 'open') {
        await page.click(`${runtimePane} .ui-domain-head`);
      }
      await page.waitForSelector('#set-vision_dynamic');
      const runtimeKeys = await page.$$eval(`${runtimePane} .set`, (ns) => ns.map((n) => n.dataset.key));
      assert.deepEqual(runtimeKeys, ['vision', 'vision_dynamic']);
      assert.equal(await page.isChecked('#set-vision_dynamic'), false, 'unchecked by default');
      assert.equal(await page.isDisabled('#set-vision_dynamic'), false);
      assert.equal(await page.textContent(`${row('vision_dynamic')} .chk label`), 'Load vision tower on demand');
      assert.equal(await page.$(`${row('vision_dynamic')} a.report`), null, 'no stray GitHub link on checkbox');

      // Hero shows Dynamic at rest pill & image/video fact.
      assert.match(await page.textContent('.model-hero-caps'), /Vision · Dynamic/);
      assert.match(await page.textContent('.detail .facts'), /Dynamic vision \(0 B at rest, 1\.72 GiB on image\/video\)/);

      // Check -> Save posts vision_dynamic: true; Uncheck -> Save posts vision_dynamic: null.
      await page.check('#set-vision_dynamic');
      await page.waitForSelector('.savebar:not([hidden])');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForSelector('.savebar', { state: 'hidden' });
      let post = server.calls.filter((r) => r.path === '/v1/settings' && r.method === 'POST').at(-1);
      assert.deepEqual(post.body, { model: 'Qwen-A', set: { vision_dynamic: true } });

      await page.uncheck('#set-vision_dynamic');
      await page.waitForSelector('.savebar:not([hidden])');
      await page.click('.savebar button:text-is("Save")');
      await page.waitForSelector('.savebar', { state: 'hidden' });
      post = server.calls.filter((r) => r.path === '/v1/settings' && r.method === 'POST').at(-1);
      assert.deepEqual(post.body, { model: 'Qwen-A', set: { vision_dynamic: null } });

      // Toggling Vision live to Off disables vision_dynamic immediately; toggling On re-enables it.
      await page.click(`${row('vision')} .tri button:text-is("Off")`);
      assert.equal(await page.isDisabled('#set-vision_dynamic'), true);
      assert.equal(await page.evaluate(() => document.querySelector('.set[data-key="vision_dynamic"]').classList.contains('locked')), true);
      assert.match(await page.textContent(`${row('vision_dynamic')} .help`), /Turn Vision on above/);
      await page.click(`${row('vision')} .tri button:text-is("On")`);
      assert.equal(await page.isDisabled('#set-vision_dynamic'), false);
      await page.click('.savebar button:text-is("Discard")');

      // Live /props dynamic attached=true updates hero pill & fact to active.
      server.state.hooks['/props'] = () => ({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          settings: {
            vision: { loaded: true, source: 'model', mode: 'dynamic', dynamic: true, attached: true, tower_bytes: 0, attach_bytes: Math.round(1.72 * GiB), encode_bytes: 0, streamed_tower_bytes: 0, streamed_encode_bytes: 0 },
          },
        }),
      });
      await page.evaluate(() => window.sushiAdmin.refresh());
      await page.waitForFunction(() => /Vision · Dynamic \(active\)/.test(document.querySelector('.model-hero-caps')?.textContent ?? ''));
      assert.match(await page.textContent('.detail .facts'), /Dynamic vision \(1\.72 GiB active\)/);
      delete server.state.hooks['/props'];

      // Text-only model (GLM-B) shows visible-but-disabled checkbox with contextual help.
      await page.click('.list [data-id="GLM-B"]');
      await page.waitForSelector(runtimePane);
      if ((await page.getAttribute(runtimePane, 'data-state')) !== 'open') {
        await page.click(`${runtimePane} .ui-domain-head`);
      }
      await page.waitForSelector('#set-vision_dynamic');
      assert.equal(await page.isDisabled('#set-vision_dynamic'), true);
      assert.match(await page.textContent(`${row('vision_dynamic')} .help`), /This model has no vision tower\./);

      // Saved vision: false with saved vision_dynamic: true (Deep-C) disables checkbox while preserving Remove saved value.
      await page.click('.list [data-id="Deep-C"]');
      await page.waitForSelector('#set-vision_dynamic');
      assert.equal(await page.isDisabled('#set-vision_dynamic'), true);
      assert.equal(await page.isVisible(`${row('vision_dynamic')} button:text-is("Remove saved value")`), true);
      await page.click(`${row('vision_dynamic')} button:text-is("Remove saved value")`);
      await page.waitForFunction(() => !document.querySelector('.set[data-key="vision_dynamic"] button')?.offsetParent);
      post = server.calls.filter((r) => r.path === '/v1/settings' && r.method === 'POST').at(-1);
      assert.deepEqual(post.body, { model: 'Deep-C', set: { vision_dynamic: null } });
    });
    if (failures.length) throw new Error(`${failures.length} admin scenario(s) failed:\n  ${failures.join('\n  ')}`);
    console.log('Web UI admin views (browser): passed');
  } finally {
    await browser.close();
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
