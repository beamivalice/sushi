// sushi-test: tier=hermetic needs=node
// Pure-Node headless unit tests for the Dashboard Page Redesign:
// 1. 15 -> 10 MERGED layout migration & picker domain grouping
// 2. Prometheus linear histogramQuantile (p50 / p95 / overflow / edge cases)
// 3. Upgraded Active & Cached Requests panel (active rows, idle empty state, cached disclosure, XSS escaping)
// 4. All 5 consolidated lower-tier reporting cards (active + inactive / resident states)
'use strict';

const vm = require('node:vm');
const assert = require('node:assert/strict');
const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const { createMiniDocument } = require('./lib/mini_dom.cjs');

const html = assembleWebuiHtml();
const primSrc = html.match(/<script id="primitivesScript">([\s\S]*?)<\/script>/)[1];
const mainScript = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const dashSrc = html.match(/<script id="dashboardScript">([\s\S]*?)<\/script>/)[1];

// Extract pure prefill-rate helpers from admin script (historyRates, liveSessionPrefillRate, nextPrefillRun)
const adminSrc = html.match(/<script id="adminScript">([\s\S]*?)<\/script>/)[1];
const realRateHelpers = (() => {
  const s = adminSrc.indexOf('function historyRates(');
  const e = adminSrc.indexOf('function uiModeOf(', s);
  assert.ok(s >= 0 && e > s, 'admin.js must define historyRates, liveSessionPrefillRate, nextPrefillRun');
  const hCtx = vm.createContext({});
  vm.runInContext(adminSrc.slice(s, e) + '\nthis.historyRates = historyRates; this.liveSessionPrefillRate = liveSessionPrefillRate; this.nextPrefillRun = nextPrefillRun;', hCtx);
  return hCtx;
})();

function extractFn(src, startSig, endSig) {
  const s = src.indexOf(startSig);
  assert.ok(s >= 0, `could not locate ${startSig}`);
  const e = src.indexOf(endSig, s);
  assert.ok(e > s, `could not locate end marker ${endSig}`);
  return src.slice(s, e);
}

// 1. Verify histogramQuantile directly via node:vm
{
  const qStart = dashSrc.indexOf('function histogramQuantile(');
  const qEnd = dashSrc.indexOf('const fmtLatQ', qStart);
  assert.ok(qStart > 0 && qEnd > qStart, 'dashboard.js must define histogramQuantile()');
  const qCtx = vm.createContext({});
  vm.runInContext(dashSrc.slice(qStart, qEnd) + '\nthis.histogramQuantile = histogramQuantile;', qCtx);
  const hq = qCtx.histogramQuantile;

  // Missing / empty / malformed histograms & non-finite quantiles
  assert.equal(hq(null, 0.5), null);
  assert.equal(hq({ count: 0, sum: 0, bounds: [0.1, 1], bucket_counts: [0, 0, 0] }, 0.5), null);
  assert.equal(hq({ count: 5, sum: 1, bounds: [], bucket_counts: [5] }, 0.5), null);
  assert.equal(hq({ count: 5, sum: 1, bounds: [0.1, 1], bucket_counts: [] }, 0.5), null);
  assert.equal(hq({ count: 5, sum: 1, bounds: [0.1, 1], bucket_counts: [5] }, 0.5), null);
  assert.equal(hq({ count: 10, sum: 4, bounds: [0.1, 1.0], bucket_counts: [2, 8, 10] }, NaN), null);
  assert.equal(hq({ count: 10, sum: 4, bounds: [0.1, 1.0], bucket_counts: [2, 8, 10] }, Infinity), null);
  assert.equal(hq({ count: 10, sum: 4, bounds: [0.1, 1.0], bucket_counts: [2, 8, 10] }, -Infinity), null);

  // Exact linear interpolation across buckets:
  // bounds: [0.1, 0.5, 1.0, 5.0]
  // per-bucket: [2, 6, 1, 1, 0] -> cumulative: [2, 8, 9, 10, 10]
  const h1 = { count: 10, sum: 4.2, bounds: [0.1, 0.5, 1.0, 5.0], bucket_counts: [2, 8, 9, 10, 10] };
  const p50 = hq(h1, 0.5); // rank 5 in [2, 8] -> frac 3/6 = 0.5 -> 0.1 + 0.4 * 0.5 = 0.3
  assert.equal(p50.overflow, false);
  assert.ok(Math.abs(p50.value - 0.3) < 1e-9, `expected p50=0.3, got ${p50.value}`);
  const p95 = hq(h1, 0.95); // rank 9.5 in [9, 10] -> frac 0.5 -> 1.0 + 4.0 * 0.5 = 3.0
  assert.equal(p95.overflow, false);
  assert.ok(Math.abs(p95.value - 3.0) < 1e-9, `expected p95=3.0, got ${p95.value}`);

  // First bucket interpolation (loBound = 0)
  const hFirst = { count: 4, sum: 0.2, bounds: [0.1, 1.0], bucket_counts: [4, 4, 4] };
  const p50First = hq(hFirst, 0.5);
  assert.equal(p50First.overflow, false);
  assert.ok(Math.abs(p50First.value - 0.05) < 1e-9, `expected 0.05, got ${p50First.value}`);

  // q = 0 with empty first bucket must return 0 (not bounds[0])
  const hEmptyFirst = { count: 10, sum: 5, bounds: [0.1, 1.0], bucket_counts: [0, 5, 10] };
  assert.deepEqual({ ...hq(hEmptyFirst, 0) }, { value: 0, overflow: false });
  assert.deepEqual({ ...hq(hEmptyFirst, -0.5) }, { value: 0, overflow: false });

  // +Inf overflow bucket (partial and all-in-+Inf)
  const hOver = { count: 10, sum: 500, bounds: [1, 10], bucket_counts: [1, 5, 10] };
  const p95Over = hq(hOver, 0.95); // rank 9.5 > bucket_counts[1]=5 -> overflow >10
  assert.equal(p95Over.overflow, true);
  assert.equal(p95Over.value, 10);
  const hAllInf = { count: 10, sum: 500, bounds: [0.1, 1.0], bucket_counts: [0, 0, 10] };
  assert.deepEqual({ ...hq(hAllInf, 0.5) }, { value: 1.0, overflow: true });
  assert.deepEqual({ ...hq(hAllInf, 0) }, { value: 0, overflow: false });

  // q clamping
  assert.equal(hq(h1, -0.2).value, 0);
  assert.equal(hq(h1, 1.5).value, 5.0);

  // Binary search with many buckets + flat/duplicate cumulative counts must match first bucket >= rank
  const hDup = {
    count: 100,
    sum: 50,
    bounds: [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
    bucket_counts: [10, 50, 50, 50, 60, 80, 90, 95, 100, 100, 100],
  };
  const p50Dup = hq(hDup, 0.5); // rank 50 -> first bucket with count >= 50 is index 1 (bound 0.02, loCount 10 -> frac 1.0 -> 0.02)
  assert.equal(p50Dup.overflow, false);
  assert.ok(Math.abs(p50Dup.value - 0.02) < 1e-9, `expected 0.02 on duplicate cumulative bucket, got ${p50Dup.value}`);
  const p95Dup = hq(hDup, 0.95); // rank 95 -> index 7 (bound 2.0, loCount 90 -> frac 1.0 -> 2.0)
  assert.equal(p95Dup.overflow, false);
  assert.ok(Math.abs(p95Dup.value - 2.0) < 1e-9, `expected 2.0, got ${p95Dup.value}`);
}

// 1B. Verify fmtHistTok & HIST_META directly via node:vm (pure-binary, strictly monotonic, zero .0k/.0m, <= 5 chars)
{
  const fStart = dashSrc.indexOf('const fmt =');
  const fEnd = dashSrc.indexOf('const gib =', fStart);
  const hmStart = dashSrc.indexOf('const HIST_META =');
  const hmEnd = dashSrc.indexOf('function hist(', hmStart);
  assert.ok(fStart > 0 && fEnd > fStart && hmStart > 0 && hmEnd > hmStart, 'dashboard.js must define fmtHistTok and HIST_META');
  const fCtx = vm.createContext({});
  vm.runInContext(
    dashSrc.slice(fStart, fEnd) + '\n' + dashSrc.slice(hmStart, hmEnd) + '\nthis.fmtInt = fmtInt; this.fmtHistTok = fmtHistTok; this.HIST_META = HIST_META;',
    fCtx
  );
  const { fmtInt, fmtHistTok, HIST_META } = fCtx;

  // Nullish & non-finite guards
  for (const bad of [null, undefined, NaN, Infinity, -Infinity]) {
    assert.equal(fmtHistTok(bad), '-', `fmtHistTok(${String(bad)}) must return '-'`);
  }

  // Zero and plain integers < 1024 (locale-independent, no thousands comma)
  assert.equal(fmtHistTok(0), '0');
  assert.equal(fmtHistTok(1000), '1000');
  assert.equal(fmtHistTok(1023), '1023');

  // Full power-of-2 TOKEN_BOUNDS ladder (32..2097152)
  const pow2Expected = [
    [32, '32'], [64, '64'], [128, '128'], [256, '256'], [512, '512'],
    [1024, '1k'], [2048, '2k'], [4096, '4k'], [8192, '8k'], [16384, '16k'],
    [32768, '32k'], [65536, '64k'], [131072, '128k'], [262144, '256k'], [524288, '512k'],
    [1048576, '1m'], [2097152, '2m'],
  ];
  for (const [v, exp] of pow2Expected) {
    assert.equal(fmtHistTok(v), exp, `fmtHistTok(${v})`);
  }

  // Boundary transitions & zero .0k / .0m clutter
  assert.equal(fmtHistTok(1536), '1.5k');
  assert.equal(fmtHistTok(102399), '100k');
  assert.equal(fmtHistTok(102400), '100k');
  assert.equal(fmtHistTok(500000), '488k');
  assert.equal(fmtHistTok(500001), '488k');
  assert.equal(fmtHistTok(999500), '976k');
  assert.equal(fmtHistTok(1000000), '977k');
  assert.equal(fmtHistTok(1023487), '999k');
  assert.equal(fmtHistTok(1023488), '1m');
  assert.equal(fmtHistTok(1024000), '1m');
  assert.equal(fmtHistTok(1048575), '1m');
  assert.equal(fmtHistTok(1048577), '1m');
  assert.equal(fmtHistTok(2048000), '2m');
  assert.equal(fmtHistTok(10485761), '10m');

  // Strict monotonicity across 127000 / 128000 / 129000 and full sample sweep + <= 5-char & zero-.0k/.0m invariants
  const parseCompactTok = (s) => s.endsWith('m') ? parseFloat(s) * 1048576 : s.endsWith('k') ? parseFloat(s) * 1024 : parseFloat(s);
  const monoSamples = [
    0, 1, 32, 512, 1000, 1023, 1024, 1500, 1536, 102399, 102400, 102500,
    127000, 128000, 129000, 256000, 500000, 500001, 512000,
    999499, 999500, 1000000, 1000001, 1023487, 1023488, 1024000,
    1048575, 1048576, 1048577, 1500000, 2000000, 2000001, 2048000, 2097152, 10485761, 104857600,
  ];
  let prevNum = -1;
  for (const v of monoSamples) {
    const lbl = fmtHistTok(v);
    assert.ok(lbl.length <= 5, `fmtHistTok(${v})="${lbl}" exceeds 5-char budget`);
    assert.equal(/\.0[km]$/.test(lbl), false, `fmtHistTok(${v})="${lbl}" must not emit .0k/.0m`);
    const num = parseCompactTok(lbl);
    assert.ok(num >= prevNum, `fmtHistTok not monotonic at ${v}: "${lbl}" (${num}) < ${prevNum}`);
    prevNum = num;
  }
  assert.ok(parseCompactTok(fmtHistTok(127000)) < parseCompactTok(fmtHistTok(128000)), '127000 < 128000');
  assert.ok(parseCompactTok(fmtHistTok(128000)) < parseCompactTok(fmtHistTok(129000)), '128000 < 129000');

  // HIST_META.lat.label IEEE-754 rounding & HIST_META.len.unit exact tooltip count
  assert.equal(HIST_META.lat.label(0.29), '290ms', 'HIST_META.lat.label rounds IEEE-754 0.29 * 1000 cleanly');
  assert.equal(HIST_META.lat.label(0.1), '100ms');
  assert.equal(HIST_META.lat.label(1), '1s');
  assert.equal(HIST_META.len.label, fmtHistTok);
  assert.equal(HIST_META.len.unit(1048576), fmtInt(1048576) + ' tokens', 'HIST_META.len.unit preserves exact hover tooltip count');
}

// 2. Verify 15 -> 10 MERGED migration logic via node:vm
{
  const migStart = dashSrc.indexOf('const CHART_DOMAINS =');
  const migEnd = dashSrc.indexOf('const order = () =>', migStart);
  assert.ok(migStart > 0 && migEnd > migStart, 'dashboard.js must define CHARTS/MERGED/migrateLayout');
  const snippet = dashSrc.slice(migStart, migEnd)
    .replace("const grid = $('charts'), cardOf = id => grid.querySelector(`[data-chart=\"${id}\"]`);", '')
    .replace("try { const j = JSON.parse(store.get('charts', 'null')); if (Array.isArray(j?.order) && Array.isArray(j?.hidden)) layout = migrateLayout(j); } catch { /* a stale value */ }", '');
  const saved = {};
  const ctx = vm.createContext({
    store: { set(k, v) { saved[k] = v; } },
  });
  vm.runInContext(snippet + '\nthis.ALL = ALL; this.MERGED = MERGED; this.COMPACT_SET = COMPACT_SET; this.ADVANCED_OFF = ADVANCED_OFF; this.migrateLayout = migrateLayout;', ctx);

  assert.deepEqual([...ctx.ALL], ['prefill', 'decode', 'gpu', 'memory', 'bandwidth', 'requests', 'latency', 'cachereuse', 'length', 'specaccept', 'experts']);
  assert.deepEqual([...ctx.COMPACT_SET], ['prefill', 'decode', 'gpu', 'memory']);
  assert.deepEqual([...ctx.ADVANCED_OFF], []);

  // All 5 newly merged IDs map to canonical members of ALL
  for (const [oldId, target] of Object.entries({
    cachetiers: 'cachereuse',
    cachewrites: 'cachereuse',
    outcomes: 'latency',
    serial: 'latency',
    specrows: 'specaccept',
    memsplit: 'memory',
    specmodes: 'specaccept',
    cachetok: 'cachereuse',
    ttft: 'latency',
    e2e: 'latency',
    ptok: 'length',
    otok: 'length',
  })) {
    assert.equal(ctx.MERGED[oldId], target, `${oldId} -> ${target}`);
    assert.ok(ctx.ALL.includes(target), `${target} is canonical`);
  }

  // Case A: Only some absorbed parts hidden -> merged card stays VISIBLE
  const resA = ctx.migrateLayout({
    order: ['cachewrites', 'prefill', 'outcomes', 'specrows', 'specaccept', 'cachetiers', 'serial', 'bogus'],
    hidden: ['cachewrites', 'specrows', 'serial'],
  });
  assert.deepEqual([...resA.order], ['cachereuse', 'prefill', 'latency', 'specaccept'], 'first occurrence wins position');
  assert.deepEqual([...resA.hidden], [], 'card stays visible if any absorbed part was visible');
  assert.ok(saved.charts, 'migration persists rewritten layout');

  // Case B: ALL absorbed parts hidden -> merged card is HIDDEN
  const resB = ctx.migrateLayout({
    order: ['prefill', 'cachetiers', 'cachewrites', 'outcomes', 'serial', 'latency', 'specrows'],
    hidden: ['cachetiers', 'cachewrites', 'outcomes', 'serial', 'latency', 'specrows'],
  });
  assert.deepEqual([...resB.order], ['prefill', 'cachereuse', 'latency', 'specaccept']);
  assert.deepEqual([...resB.hidden].sort(), ['cachereuse', 'latency', 'specaccept'], 'hidden only when every absorbed part was hidden');

  // Case C: Already-canonical layout returns unchanged without rewriting store
  delete saved.charts;
  const resC = ctx.migrateLayout({ order: ['prefill', 'decode'], hidden: ['experts'] });
  assert.deepEqual(JSON.parse(JSON.stringify(resC)), { order: ['prefill', 'decode'], hidden: ['experts'] });
  assert.equal(saved.charts, undefined, 'canonical layout needs no rewrite');
}

// 3. Full headless Dashboard harness for Requests panel & all 5 consolidated lower-tier cards
function bootDashboardHarness(opts = {}) {
  const dashSectionMatch = html.match(/<section id="dashPanel"[\s\S]*?<\/section>\s*<section id="modelsPanel"/);
  assert.ok(dashSectionMatch, 'assembled HTML must contain #dashPanel before #modelsPanel');
  const dashHtml = dashSectionMatch[0].replace(/<section id="modelsPanel"$/, '');

  const docHtml = `
    <header id="appTopbar">
      <nav id="viewNav">
        <a id="navDashboard" href="/dashboard">Dashboard</a>
        <a id="navChat" href="/chat">Chat</a>
        <a id="navModels" href="/models">Models</a>
        <a id="navSettings" href="/settings">Settings</a>
        <a id="navBoard" href="/board">Board</a>
      </nav>
      <button id="serverDot"></button>
      <a id="modelsTabInstalled"></a>
      <a id="modelsTabAvailable"></a>
    </header>
    <main id="appMain">
      <section id="chatPanel"></section>
      ${dashHtml}
    </main>
  `;
  const document = createMiniDocument(docHtml);
  document.body.dataset.mode = 'advanced';

  const origCreate = document.createElement.bind(document);
  function patchEl(node) {
    if (!node || node.__dashPatched) return node;
    node.__dashPatched = true;
    node.ownerDocument = document;
    if (node.tagName === 'CANVAS') {
      node.width = 400;
      node.height = 200;
      node.clientWidth = 400;
      node.clientHeight = 200;
      node.offsetWidth = 0; // skip 2D canvas draws in pure-Node harness
      node.getContext = () => ({
        save() {}, restore() {}, setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
        stroke() {}, fill() {}, arc() {}, rect() {}, clip() {}, closePath() {}, setLineDash() {}, fillText() {},
      });
    }
    if (!('attributes' in node) && node._attrs) {
      Object.defineProperty(node, 'attributes', {
        get() { return [...node._attrs.entries()].map(([name, value]) => ({ name, value })); },
        configurable: true,
      });
    }
    if (!('nodeName' in node)) {
      Object.defineProperty(node, 'nodeName', {
        get() { return node.nodeType === 1 ? node.tagName : '#text'; },
        configurable: true,
      });
    }
    if (node.nodeType === 3 && !('nodeValue' in node)) {
      Object.defineProperty(node, 'nodeValue', {
        get() { return node.textContent; },
        set(v) { node.textContent = String(v); },
        configurable: true,
      });
    }
    if (node.tagName === 'TEMPLATE') {
      node.content = createMiniDocument('');
      Object.defineProperty(node, 'innerHTML', {
        set(val) {
          const parsed = createMiniDocument(String(val));
          patchTree(parsed.body);
          node.content = parsed.body;
        },
        get() { return ''; },
        configurable: true,
      });
    }
    if (!node.insertAdjacentHTML) {
      node.insertAdjacentHTML = (pos, markup) => {
        const parsed = createMiniDocument(String(markup));
        const kids = [...parsed.body.childNodes];
        if (pos === 'afterbegin') {
          const first = node.childNodes[0] || null;
          for (const k of kids) { patchTree(k); node.insertBefore(k, first); }
        } else {
          for (const k of kids) { patchTree(k); node.appendChild(k); }
        }
      };
    }
    if (!node.getBoundingClientRect) {
      node.getBoundingClientRect = () => ({ left: 0, top: 0, right: 200, bottom: 100, width: 200, height: 100 });
    }
    if (!node.scrollIntoView) node.scrollIntoView = () => {};
    if (!node.focus) node.focus = () => {};
    if (!node.toggleAttribute) {
      node.toggleAttribute = (name, force) => {
        const has = node.hasAttribute(name);
        const want = force === undefined ? !has : Boolean(force);
        if (want && !has) node.setAttribute(name, '');
        else if (!want && has) node.removeAttribute(name);
        return want;
      };
    }
    if (!('onclick' in node)) {
      let fn = null;
      Object.defineProperty(node, 'onclick', {
        get() { return fn; },
        set(v) {
          if (fn) node.removeEventListener('click', fn);
          fn = typeof v === 'function' ? v : null;
          if (fn) node.addEventListener('click', fn);
        },
        configurable: true,
      });
    }
    return node;
  }
  function patchTree(root) {
    patchEl(root);
    if (root.childNodes) for (const ch of root.childNodes) patchTree(ch);
  }
  document.createElement = (tag) => patchEl(origCreate(tag));
  document.elementFromPoint = () => null;
  patchTree(document.body);

  // Instrument dashboardScript to expose internal render/sessions/update functions for deterministic unit testing
  const instrumentedDash = dashSrc.replace(
    'if (!dashActive) tick();',
    'window.__dash = { update, render, renderCompact, renderCards, sessions, cacheTiers, modelProps, syncModels, trim, drawAll, series, finished, reqs, specReqs, hover, charts, tip, applyView, setFeedOffline: (v) => { feedOffline = v; }, setServerInfo: (si) => { serverInfo = si; }, getLayout: () => layout, cancelStates, HIST_META, fmtInt, syncPill, syncMeter };'
  );

  let currentMetrics = null;
  let cancelHandler = null;
  let purifyCalls = 0;
  const timers = [];
  const storeMap = new Map();
  const win = {
    document,
    location: { pathname: '/dashboard' },
    history: { pushState() {} },
    navigator: { platform: 'MacIntel' },
    devicePixelRatio: 1,
    innerWidth: 1280,
    innerHeight: 900,
    CSS: { escape: (s) => String(s) },
    Node: { DOCUMENT_POSITION_FOLLOWING: 4 },
    localStorage: {
      getItem: (k) => (storeMap.has(k) ? storeMap.get(k) : null),
      setItem: (k, v) => storeMap.set(k, String(v)),
    },
    matchMedia: (q) => ({ matches: Boolean(opts.reducedMotion && /reduced-motion/.test(q)), addEventListener() {}, removeEventListener() {} }),
    getComputedStyle: () => ({ color: 'rgb(100, 100, 100)' }),
    requestAnimationFrame: () => 0,
    setTimeout: (fn, ms) => { const id = timers.length + 1; timers.push({ id, fn, ms, cleared: false }); return id; },
    clearTimeout: (id) => { const t = timers.find(x => x.id === id); if (t) t.cleared = true; },
    setInterval: () => 0,
    clearInterval: () => {},
    addEventListener: () => {},
    performance: { now: () => 1000 },
    MutationObserver: class { observe() {} disconnect() {} },
    DOMPurify: { isSupported: true, sanitize: (s) => { purifyCalls += 1; return s; } },
    // Pure helpers normally provided by core.js / admin.js
    historyRates: opts.realRates ? realRateHelpers.historyRates : () => ({ gen: 0, pre: 0 }),
    nextPrefillRun: opts.realRates ? realRateHelpers.nextPrefillRun : (run) => ({ run, rate: 0 }),
    reanchorRead: (_prev, rep, now) => ({ ...rep, at: now }),
    carriedRead: (a) => a,
    readMeterText: (rep) => {
      const work = Math.max(0, rep.total - rep.cache);
      const pct = work > 0 ? Math.floor(100 * Math.max(0, rep.processed - rep.cache) / work) : 100;
      return pct >= 100 ? '100%' : `${pct}% (est. 5 s)`;
    },
    liveSessionPrefillRate: opts.realRates ? realRateHelpers.liveSessionPrefillRate : () => 0,
    cacheVolumeText: (v) => v ? `${v.name} · 1.40 TiB free (70%)` : '',
    modelStore: {
      list: [{ id: 'org/DeepSeek-V4.1', state: 'ready' }],
      online: true,
      subscribe() {},
      setView() {},
    },
    api: async (url, opts) => {
      if (url === '/v1/slots/cancel' && cancelHandler) return cancelHandler(opts);
      return {
        ok: true,
        status: 200,
        json: async () => (url.startsWith('/metrics.json') ? (currentMetrics || {}) : {}),
      };
    },
    chatAbort: null,
    tipState: { anchor: null },
    tipOpens: [],
    tipOpen: (el) => { win.tipOpens.push(el); },
  };
  win.window = win;
  win.globalThis = win;

  const ctx = vm.createContext(win);
  vm.runInContext(primSrc, ctx);
  vm.runInContext(instrumentedDash, ctx);
  return {
    document,
    win,
    dash: win.__dash,
    timers,
    getPurifyCalls: () => purifyCalls,
    resetPurifyCalls: () => { purifyCalls = 0; },
    setCancelHandler: (fn) => { cancelHandler = fn; },
    setMetrics: (m) => { currentMetrics = m; },
  };
}

function collectElements(root, pred, out = []) {
  if (!root) return out;
  if (root.nodeType === 1 && pred(root)) out.push(root);
  if (root.childNodes) for (const c of root.childNodes) collectElements(c, pred, out);
  return out;
}

// Run all DOM + rendering tests against the real Dashboard code
{
  const { document, win, dash } = bootDashboardHarness();
  const GiB = 1024 ** 3;
  const now = 1_700_000_000_000;

  // Seed /props model cache info
  dash.modelProps.set('org/DeepSeek-V4.1', {
    memory: { available_bytes: 38 * GiB, total_bytes: 256 * GiB },
    settings: {
      prefix_cache: {
        ram_enabled: true,
        mem_bytes: 6 * GiB,
        disk_bytes: 20 * GiB,
        disk_used_bytes: 18 * GiB, // 90% -> warn tone
        disk_entries: 41,
        volume: { name: 'Macintosh HD', free_bytes: 1400 * GiB, total_bytes: 2000 * GiB },
      },
    },
  });
  dash.setServerInfo({ free: 38 * GiB, total: 256 * GiB, peak: 220 * GiB });

  // --- Test 3A: Upgraded Requests panel with active rows (prefill + decode + waiting) + XSS payload ---
  const xssModel = 'evil/<img src=x onerror=alert(1)>model';
  const xssReqId = '42"><script>alert(1)</script>';
  const activePayload = {
    history: { started_ms: now - 3600_000, samples: [] },
    gauges: {
      requests_running: 2,
      requests_waiting: 1,
      requests_prefilling: 1,
      batched_group_size: 2,
      gpu_utilization_pct: 84,
      gpu_clock_mhz: 1398,
      gpu_clock_max_mhz: 1620,
      memory_mb: 218 * 1024,
      gpu_active_bytes: 180 * GiB,
      gpu_cache_bytes: 20 * GiB,
      generation_tokens_live: 1480000,
    },
    counters: {
      prompt_tokens_total: 100000,
      prefill_tokens_total: 10000,
      prefix_cache_tokens_total: 90000,
      prefix_cache_hits_total: 137,
      prefix_cache_queries_total: 147,
      generation_tokens_total: 1480000,
      requests_success_total: 142,
      requests_cancelled_total: 4,
      requests_failed_total: 1,
      requests_rejected_total: 0,
    },
    histograms: {
      time_to_first_token_seconds: { count: 10, sum: 3.0, bounds: [0.1, 0.5, 1.0, 5.0], bucket_counts: [2, 8, 9, 10, 10] },
      prefill_time_seconds: { count: 10, sum: 2.0, bounds: [0.1, 0.5, 1.0, 5.0], bucket_counts: [3, 9, 10, 10, 10] },
      decode_time_seconds: { count: 10, sum: 20.0, bounds: [0.1, 0.5, 1.0, 5.0], bucket_counts: [0, 0, 2, 10, 10] },
      e2e_request_latency_seconds: { count: 10, sum: 23.0, bounds: [0.1, 0.5, 1.0, 5.0], bucket_counts: [0, 0, 1, 9, 10] },
      prompt_tokens: { count: 10, sum: 110000, bounds: [256, 2048, 8192, 32768], bucket_counts: [0, 2, 6, 9, 10] },
      output_tokens: { count: 10, sum: 10000, bounds: [256, 2048, 8192, 32768], bucket_counts: [1, 8, 10, 10, 10] },
    },
    decode_serial: { spec_active: 120, pad_waste: 15 },
    prefix_cache_tiers: {
      hits: { hot: 79, held: 15, ssd: 43 },
      evictions: { hot: 6, ssd: 2 },
      evicted_bytes: { hot: 4 * GiB, ssd: 2 * GiB },
      hot_bytes: 3.5 * GiB,
    },
    prefix_cache_writes: {
      written_bytes: { kv: 10 * GiB, ssm: 2 * GiB, qsa: 0, spec: 0, ring: 0, meta: 1024 },
      failed_bytes: 4 * 1048576,
    },
    speculative: {
      mtp: { requests: 4, rounds: 40, drafted: 120, accepted: 84, plain_rounds: 3 },
      dspark: { requests: 2, rounds: 20, drafted: 100, accepted: 60, plain_rounds: 5, rows: { 1: 5, 3: 10, 5: 5 } },
    },
    expert_stream: {
      engines: 1,
      cache_bytes: 24 * GiB,
      forwards: 100,
      forward_ns: 10e9,
      routes: 10000,
      hits: 9400,
      fill_bytes: 2 * GiB,
      fill_ns: 8e8, // 8% -> ok
      ssd_read_bytes: 4 * GiB,
    },
    requests: [
      { request_id: 1, model: 'org/DeepSeek-V4.1', t_ms: now - 2000, prompt_tokens: 1000, cached_tokens: 9000, prefill_seconds: 0.5, generated_tokens: 500, decode_seconds: 8, outcome: 'ok', spec: { mode: 'mtp', rounds: 10, drafted: 30, accepted: 21 } },
    ],
    sessions: [
      {
        request_id: xssReqId,
        model: xssModel,
        phase: 'prefill',
        context_length: 32768,
        context_tokens: 12000,
        cached_tokens: 9000,
        generated_tokens: 0,
        max_tokens: 4096,
        elapsed_seconds: 4.2,
        state_bytes: 512 * 1048576,
        prefill: { total: 12000, cache: 9000, processed: 10500, time_ms: 1500 },
      },
      {
        request_id: 43,
        model: 'org/DeepSeek-V4.1',
        phase: 'decode',
        context_length: 32768,
        context_tokens: 8500,
        cached_tokens: 6000,
        generated_tokens: 500,
        max_tokens: 4096,
        elapsed_seconds: 12.5,
        state_bytes: 768 * 1048576,
      },
      {
        request_id: 101,
        model: 'org/DeepSeek-V4.1',
        phase: 'cached',
        context_length: 32768,
        context_tokens: 16000,
        cached_tokens: 16000,
        generated_tokens: 0,
        elapsed_seconds: 0,
        state_bytes: 1 * GiB,
      },
    ],
  };

  dash.update(activePayload, true);

  // Verify Requests panel header pill, summary stat, and quick cached toggle
  const reqPill = document.getElementById('dashReqStatusPill');
  assert.equal(reqPill.textContent, '2 running · 1 queued');
  assert.equal(reqPill.dataset.tone, 'info');
  assert.equal(reqPill.dataset.dot, 'busy');
  assert.equal(document.getElementById('dashReqMeta').textContent, '147 served · 1 cached');
  const quickBtn = document.getElementById('dashReqCachedQuick');
  assert.equal(quickBtn.hidden, false);
  assert.equal(quickBtn.textContent, '1 cached ▾');

  // Verify Requests chart card pill
  assert.equal(document.getElementById('dashCardPillRequests').textContent, '2 active · 1 queued');
  assert.equal(document.getElementById('dashCardPillRequests').dataset.tone, 'info');

  // Verify active rows structure, semantic accent rail (data-row-phase, NOT data-phase), 3-segment micro-bar, reused% pill, and XSS safety
  const sessTbody = document.getElementById('dashSessions');
  const activeTrs = sessTbody.children;
  assert.equal(activeTrs.length, 2, 'only active rows in #dashSessions');
  assert.equal(activeTrs[0].dataset.rowPhase, 'prefill');
  assert.equal(activeTrs[1].dataset.rowPhase, 'decode');
  assert.equal(activeTrs[0].hasAttribute('data-phase'), false, '<tr> must not carry data-phase (reserved for phase chips)');
  assert.equal(activeTrs[1].hasAttribute('data-phase'), false, '<tr> must not carry data-phase (reserved for phase chips)');
  // XSS check: zero <script> or <img> nodes created from malicious model/request IDs!
  assert.equal(collectElements(sessTbody, (n) => n.tagName === 'SCRIPT' || n.tagName === 'IMG').length, 0, 'XSS payloads must be escaped, never parsed as elements');
  assert.ok(activeTrs[0].textContent.includes('<script>alert(1)</script>'), 'escaped ID text stays readable');
  assert.ok(activeTrs[0].textContent.includes('<img src=x onerror=alert(1)>model'), 'escaped model name stays readable');
  // Prefill progress bar & reused% badge; gen span always emitted (even at 0.0%) to keep DOM shape stable
  assert.ok(collectElements(activeTrs[0], (n) => n.classList?.contains('pbar')).length === 1, 'prefill row has .pbar');
  assert.ok(collectElements(activeTrs[0], (n) => n.classList?.contains('req-reuse-pct')).length === 1, 'prefill row has reused% badge');
  assert.ok(collectElements(activeTrs[0], (n) => n.classList?.contains('gen')).length === 1, '0-token row still emits .gen span for sameShape() stability');
  // Decode row has 3-segment micro-bar (.cached, .used, .gen)
  assert.ok(collectElements(activeTrs[1], (n) => n.classList?.contains('gen')).length === 1, 'decode row micro-bar includes generated segment');

  // Keyboard reachability: first legend item in #dashOutcomes and #dashReuseBars is a Tab stop (tabindex="0"), others "-1"
  const outSpans = collectElements(document.getElementById('dashOutcomes'), (n) => n.tagName === 'SPAN' && n.hasAttribute('data-tip'));
  assert.deepEqual(outSpans.map((s) => s.getAttribute('tabindex')), ['0', '-1', '-1', '-1'], 'outcomes legend has roving tabindex starting at 0');
  const reuseSpans = collectElements(document.getElementById('dashReuseBars'), (n) => n.tagName === 'SPAN' && n.hasAttribute('data-tip'));
  assert.deepEqual(reuseSpans.map((s) => s.getAttribute('tabindex')), ['0', '-1', '-1'], 'reuse-bars legend has roving tabindex starting at 0');
  const tierBoxes = collectElements(document.getElementById('dashTiers'), (n) => n.classList?.contains('dash-tier-box'));
  assert.deepEqual(tierBoxes.map((b) => b.getAttribute('tabindex')), ['0', '-1'], 'tiers boxes have roving tabindex');

  // Focus & tooltip preservation across live polls in tiers(), outcomesSummary(), reuse(), and 0 -> 1 generated token row update
  // First run a warm poll so decode row's rate cell is already populated, then verify 0 -> 1 token keeps the exact <tr> node
  const warmPoll = structuredClone(activePayload);
  warmPoll.sessions[1].generated_tokens = 501;
  dash.update(warmPoll, true);
  const tierBoxesNow = collectElements(document.getElementById('dashTiers'), (n) => n.classList?.contains('dash-tier-box'));
  tierBoxesNow[1].focus();
  win.tipState.anchor = tierBoxesNow[1];
  win.tipOpens.length = 0;
  const prefillTrBefore = document.getElementById('dashSessions').children[0];
  const poll2 = structuredClone(warmPoll);
  poll2.prefix_cache_tiers.hot_bytes = 4.2 * GiB;
  poll2.counters.requests_success_total = 143;
  poll2.prefix_cache_tiers.hits.hot = 80;
  poll2.sessions[0].generated_tokens = 1; // 0 -> 1 transition should not rebuild tbody
  dash.update(poll2, true);
  assert.ok(document.activeElement === tierBoxesNow[1], 'tiers() live poll preserves focus on SSD cache box');
  assert.ok(document.getElementById('dashTiers').children[1] === tierBoxesNow[1], 'tiers() updates in place via setHtml');
  assert.ok(win.tipOpens.includes(tierBoxesNow[1]), 'tiers() refreshes active tooltip on live poll');
  assert.ok(document.getElementById('dashSessions').children[0] === prefillTrBefore, '0 -> 1 generated_tokens transition keeps the same <tr> node');

  // Edge cases: real Zig cached row with request_id: 0, waiting-only pill count, genToks >= ctx bar clamping, and hits > routes clamping
  const edgePayload = structuredClone(activePayload);
  edgePayload.gauges.requests_running = 0;
  edgePayload.gauges.requests_waiting = 1;
  edgePayload.expert_stream.hits = 10100; // monotonic atomic race > routes (10000)
  edgePayload.sessions = [
    {
      request_id: 55,
      model: 'org/DeepSeek-V4.1',
      phase: 'waiting',
      context_length: 1000,
      context_tokens: 500,
      cached_tokens: 500,
      generated_tokens: 600, // >= ctx (promptToks === 0)
      max_tokens: 1000,
      elapsed_seconds: 1.0,
      state_bytes: 128 * 1048576,
    },
    {
      request_id: 0, // real Zig metrics.zig always emits request_id: 0 for cached rows
      model: 'org/DeepSeek-V4.1',
      phase: 'cached',
      context_length: 32768,
      context_tokens: 16000,
      cached_tokens: 16000,
      generated_tokens: 0,
      elapsed_seconds: 0,
      state_bytes: 1 * GiB,
    },
  ];
  dash.update(edgePayload, true);
  assert.equal(reqPill.textContent, '1 queued', 'single waiting session must not double-count as running');
  const waitTr = document.getElementById('dashSessions').children[0];
  assert.equal(waitTr.dataset.rowPhase, 'waiting');
  const waitBar = collectElements(waitTr, (n) => n.classList?.contains('bar'))[0];
  const barSpans = waitBar.children;
  assert.equal(barSpans[0].getAttribute('style'), 'width:0.0%', 'genToks >= ctx yields 0.0% cached segment');
  assert.equal(barSpans[1].getAttribute('style'), 'left:0.0%;width:0.0%', 'genToks >= ctx yields 0.0% fresh segment');
  assert.equal(barSpans[2].getAttribute('style'), 'left:0.0%;width:50.0%', 'genToks clamped to ctx (500/1000 = 50.0%, no double-count)');
  assert.equal(collectElements(waitTr, (n) => n.classList?.contains('req-reuse-pct')).length, 0, 'promptToks === 0 emits no bogus reuse% badge');
  const cachedTrZero = document.getElementById('dashCachedSessions').children[0];
  assert.equal(cachedTrZero.children[0].textContent, '', 'cached row with request_id: 0 renders empty ID cell');
  assert.equal(cachedTrZero.children[0].hasAttribute('title'), false, 'cached row with request_id: 0 has no Request 0 title');
  assert.equal(collectElements(cachedTrZero, (n) => n.classList?.contains('req-id-chip')).length, 0, 'cached row with request_id: 0 emits no ID chip');
  assert.equal(document.getElementById('dashCardPillExperts').textContent, 'Streaming · 100% RAM hit', 'hitPct clamps to 100 when hits > routes');
  const expMeterTrack = collectElements(document.getElementById('dashExpertsStats'), (n) => n.getAttribute?.('role') === 'meter')[0];
  assert.equal(expMeterTrack.getAttribute('aria-valuenow'), '100', 'expert meter aria-valuenow clamps to 100');

  // Restore activePayload before checking Test 3B assertions
  dash.update(activePayload, true);

  // Verify Cached Sessions disclosure toggle (CollapsiblePane state + tier badges)
  const cachedWrap = document.getElementById('dashCachedWrap');
  assert.equal(cachedWrap.dataset.ui, 'collapsible-pane');
  assert.equal(cachedWrap.dataset.state, 'closed');
  assert.equal(cachedWrap.hidden, true);
  assert.match(document.getElementById('dashCachedSummary').textContent, /^1 cached conversation · 1\.00 GiB · 16\.0k tokens$/);
  assert.ok(document.getElementById('dashCachedTiers').textContent.includes('RAM 1.00 GiB'), 'tier badge shows RAM footprint');
  assert.ok(document.getElementById('dashCachedTiers').textContent.includes('SSD 18.00 GiB'), 'tier badge shows SSD footprint');
  document.getElementById('dashReqCachedQuick').dispatchEvent({ type: 'click' });
  assert.equal(cachedWrap.hidden, false, 'quick toggle opens cached disclosure');
  assert.equal(cachedWrap.dataset.state, 'open');
  assert.equal(document.getElementById('dashCachedToggle').getAttribute('aria-expanded'), 'true');
  assert.equal(quickBtn.textContent, '1 cached ▴');

  // --- Test 3B: All 5 Consolidated Lower-Tier Cards (Active state) ---
  // Card 6: latency
  assert.equal(document.getElementById('dashCardPillLatency').textContent, '96.6% ok · 147 req');
  assert.equal(document.getElementById('dashCardPillLatency').dataset.tone, 'warn'); // 96.6% in [90, 98)
  assert.equal(document.getElementById('dashLatStats').hidden, false);
  assert.ok(document.getElementById('dashLatStats').textContent.includes('300 ms'), 'p50 TTFT computed via histogramQuantile');
  assert.ok(document.getElementById('dashOutcomes').textContent.includes('142 Succeeded'));
  assert.equal(document.getElementById('dashSerialPill').dataset.tone, 'warn');
  assert.ok(document.getElementById('dashSerialPill').textContent.includes('135 unbatched'));

  // Card 7: cachereuse
  assert.equal(document.getElementById('dashCardPillCache').textContent, '90% reused');
  assert.equal(document.getElementById('dashCardPillCache').dataset.tone, 'ok');
  assert.ok(document.getElementById('dashReuseBars').textContent.includes('RAM 58% (79)'));
  assert.ok(document.getElementById('dashReuseBars').textContent.includes('Held 11% (15)'));
  assert.ok(document.getElementById('dashReuseBars').textContent.includes('SSD 31% (43)'));
  const tierMeters = collectElements(document.getElementById('dashTiers'), (n) => n.dataset?.ui === 'meter-bar');
  assert.equal(tierMeters.length, 2, 'paired RAM & SSD MeterBars');
  assert.equal(tierMeters[1].dataset.tone, 'warn', 'SSD at 90% escalates to warn');
  assert.equal(document.getElementById('dashWritesPill').textContent, '4.0 MiB failed');
  assert.equal(document.getElementById('dashWritesPill').dataset.tone, 'err');

  // Card 8: length
  assert.equal(document.getElementById('dashCardPillLength').textContent, '11:1 in/out');
  assert.equal(document.getElementById('dashLenSummary').hidden, false);
  assert.ok(document.getElementById('dashLenSummary').textContent.includes('11.0k avg'));
  assert.ok(document.getElementById('dashLenSummary').textContent.includes('p50'));
  assert.ok(document.getElementById('dashLenSummary').textContent.includes('p95'));
  const lenSpans = document.getElementById('dashHlLen').querySelectorAll('span').map((s) => s.textContent);
  assert.deepEqual(lenSpans, ['≤256', '≤2k', '≤8k', '≤32k', '>32k'], '#dashHlLen renders compact binary axis labels');
  assert.equal(dash.HIST_META.len.unit(1048576), dash.fmtInt(1048576) + ' tokens', 'hover tooltip unit keeps exact token count');

  // Card 9: specaccept
  const specCard = document.querySelector('[data-chart="specaccept"]');
  assert.equal(specCard.dataset.inactive, 'false');
  assert.equal(document.getElementById('dashCardPillSpec').dataset.tone, 'ok');
  assert.ok(document.getElementById('dashCardPillSpec').textContent.includes('65% avg'));
  assert.equal(document.getElementById('dashSpecRowsPill').dataset.tone, 'info');
  assert.ok(document.getElementById('dashSpecRowsPill').textContent.includes('20 rounds'));

  // Card 10: experts (streaming)
  const expCard = document.querySelector('[data-chart="experts"]');
  assert.equal(expCard.dataset.inactive, 'false');
  assert.equal(document.getElementById('dashCardPillExperts').textContent, 'Streaming · 94% RAM hit');
  assert.equal(document.getElementById('dashCardPillExperts').dataset.tone, 'ok');
  assert.equal(document.getElementById('dashExpertsStats').hidden, false);
  assert.ok(document.getElementById('dashExpertsStats').textContent.includes('8%'));
  assert.ok(document.getElementById('dashExperts').textContent.includes('In memory'));

  // --- Test 3C: Idle Requests empty state + Inactive Speculative + Resident Experts + Clean Batching ---
  const zeroSpec = { requests: 0, rounds: 0, drafted: 0, accepted: 0, plain_rounds: 0 };
  dash.update({
    history: { started_ms: now - 3600_000, samples: [] },
    gauges: { requests_running: 0, requests_waiting: 0, gpu_utilization_pct: 5, memory_mb: 16 * 1024 },
    counters: { requests_success_total: 10, requests_cancelled_total: 0, requests_failed_total: 0, requests_rejected_total: 0 },
    histograms: {},
    decode_serial: {},
    prefix_cache_tiers: {},
    prefix_cache_writes: { written_bytes: { kv: 0, ssm: 0, qsa: 0, spec: 0, ring: 0, meta: 0 }, failed_bytes: 0 },
    speculative: { mtp: zeroSpec, dspark: zeroSpec },
    expert_stream: { engines: 0, cache_bytes: 0, forwards: 0, forward_ns: 0, routes: 0, hits: 0, fill_bytes: 0, fill_ns: 0, ssd_read_bytes: 0 },
    requests: [],
    sessions: [],
  }, true);

  assert.equal(reqPill.textContent, 'Idle');
  assert.equal(reqPill.dataset.tone, 'neutral');
  assert.equal(document.getElementById('dashCardPillRequests').textContent, 'Idle');
  assert.ok(document.getElementById('dashSessions').textContent.includes('Server ready — no active requests'), 'structured idle empty state');
  assert.ok(document.getElementById('dashSessions').textContent.includes('10 served since start'));
  assert.equal(cachedWrap.hidden, true, 'cached disclosure auto-closes when cached drops to 0');
  assert.equal(cachedWrap.dataset.state, 'closed');
  assert.equal(quickBtn.hidden, true, 'quick cached toggle hides when 0 cached');

  assert.equal(document.getElementById('dashCardPillLatency').textContent, '100.0% ok · 10 req');
  assert.equal(document.getElementById('dashCardPillLatency').dataset.tone, 'ok');
  assert.equal(document.getElementById('dashSerialPill').textContent, 'All batched cleanly');
  assert.equal(document.getElementById('dashSerialPill').dataset.tone, 'ok');
  assert.equal(document.getElementById('dashWritesPill').textContent, '0 errors');
  assert.equal(document.getElementById('dashWritesPill').dataset.tone, 'ok');
  assert.equal(specCard.dataset.inactive, 'true');
  assert.equal(document.getElementById('dashCardPillSpec').textContent, 'Inactive');
  assert.match(document.getElementById('dashSpecRows').textContent, /No DSpark \/ DFly2\.1 round yet/);
  assert.equal(expCard.dataset.inactive, 'true');
  assert.equal(document.getElementById('dashCardPillExperts').textContent, 'Resident (100% RAM)');
  assert.equal(document.getElementById('dashExpertsStats').hidden, true);
  assert.match(document.getElementById('dashExperts').textContent, /streams its experts/);

  // --- Test 3D: DFly2.1 speculative drafting (solo + mixed DSpark/DFly2.1 histogram merge) ---
  {
    const specCanvas = document.getElementById('dashCSpec');
    specCanvas.offsetWidth = 400;
    specCanvas.clientWidth = 400;
    specCanvas.clientHeight = 200;
    specCanvas.getBoundingClientRect = () => ({ left: 0, top: 0, right: 400, bottom: 200, width: 400, height: 200 });
    const dflyOnly = structuredClone(activePayload);
    dflyOnly.speculative = {
      mtp: zeroSpec,
      dspark: zeroSpec,
      dfly2: { requests: 3, rounds: 10, drafted: 70, accepted: 35, plain_rounds: 2, rows: { 1: 2, 4: 3, 8: 5 } },
    };
    dflyOnly.requests = [
      { request_id: 2, model: 'org/Hy4.1-Flash', t_ms: Date.now() - 1000, prompt_tokens: 500, cached_tokens: 0, prefill_seconds: 0.2, generated_tokens: 100, decode_seconds: 2, outcome: 'ok', spec: { mode: 'dfly2', rounds: 10, drafted: 70, accepted: 35 } },
    ];
    dash.update(dflyOnly, true);
    assert.equal(specCard.dataset.inactive, 'false', 'dfly2 activates speculative card');
    assert.equal(document.getElementById('dashCardPillSpec').textContent, '50% avg · 3.5 tok/rd');
    assert.equal(document.getElementById('dashCardPillSpec').dataset.tone, 'ok');
    const modeBars = collectElements(document.getElementById('dashSpecModes'), (n) => n.classList?.contains('hb'))
      .map((r) => [r.querySelector('span').textContent, r.querySelector('b').textContent]);
    assert.deepEqual(modeBars, [
      ['DFly2.1', '50%, 3.5 per round'],
      ['DFly2.1 rounds without a draft', '20%'],
    ]);
    const rowBars = collectElements(document.getElementById('dashSpecRows'), (n) => n.classList?.contains('hb'))
      .map((r) => [r.querySelector('span').textContent, r.querySelector('b').textContent]);
    assert.deepEqual(rowBars, [
      ['1 token (no draft)', '2'],
      ['4 tokens', '3'],
      ['8 tokens', '5'],
    ]);
    assert.equal(document.getElementById('dashSpecRowsPill').textContent, 'avg 5.40 tok/rd · 10 rounds');
    assert.equal(document.getElementById('dashSpecRowsPill').dataset.tone, 'info');

    // Mixed session where both dspark and dfly2 have rows histograms: must merge/sum instead of shadowing.
    const mixed = structuredClone(dflyOnly);
    mixed.speculative = {
      mtp: zeroSpec,
      dspark: { requests: 2, rounds: 20, drafted: 100, accepted: 60, plain_rounds: 5, rows: { 1: 5, 3: 10, 5: 5 } },
      dfly2: { requests: 3, rounds: 12, drafted: 84, accepted: 42, plain_rounds: 3, rows: { 1: 2, 3: 4, 8: 6 } },
    };
    dash.update(mixed, true);
    const mixedModes = collectElements(document.getElementById('dashSpecModes'), (n) => n.classList?.contains('hb'))
      .map((r) => [r.querySelector('span').textContent, r.querySelector('b').textContent]);
    assert.deepEqual(mixedModes, [
      ['DSpark', '60%, 3.0 per round'],
      ['DFly2.1', '50%, 3.5 per round'],
      ['DSpark rounds without a draft', '25%'],
      ['DFly2.1 rounds without a draft', '25%'],
    ]);
    const mixedRows = collectElements(document.getElementById('dashSpecRows'), (n) => n.classList?.contains('hb'))
      .map((r) => [r.querySelector('span').textContent, r.querySelector('b').textContent]);
    assert.deepEqual(mixedRows, [
      ['1 token (no draft)', '7'],
      ['3 tokens', '14'],
      ['5 tokens', '5'],
      ['8 tokens', '6'],
    ]);
    // Weighted average: (1*7 + 3*14 + 5*5 + 8*6) / 32 = 122 / 32 = 3.8125 -> 3.81
    assert.equal(document.getElementById('dashSpecRowsPill').textContent, 'avg 3.81 tok/rd · 32 rounds');

    // Per-request keyboard focus on acceptChart resolves mode "dfly2" -> "DFly2.1".
    specCanvas.dispatchEvent({ type: 'keydown', key: 'ArrowRight', preventDefault() {} });
    dash.update(mixed, true);
    assert.ok(document.getElementById('dashTip').textContent.includes('DFly2.1'), 'acceptChart tooltip labels dfly2 as DFly2.1');
    specCanvas.dispatchEvent({ type: 'keydown', key: 'Escape', preventDefault() {} });
  }

  // Zero visible "decode" word anywhere in #dashPanel text
  assert.equal(/\bdecode\b/i.test(document.getElementById('dashPanel').textContent), false, 'no visible "decode" word in Dashboard text');
}

// 4. Regression tests: cancel-state survives 2s poll, zero DOMPurify in sessions(), cross-tab Escape guard,
//    offline clears cm-ssd-volume, Waiting pill tone, and trim() batch splice.
(async () => {
  const { document, dash, timers, getPurifyCalls, resetPurifyCalls, setCancelHandler } = bootDashboardHarness();
  const GiB = 1024 ** 3;
  const now = 1_700_000_500_000;

  // 4A. sessions() uses keyed <tr> patching with ZERO DOMPurify calls and preserves cancel-state across 2s polls
  const makeSessions = (elapsed, gen) => [
    { request_id: 77, model: 'org/DeepSeek-V4.1', phase: 'decode', context_length: 32768, context_tokens: 4000, cached_tokens: 2000, generated_tokens: gen, max_tokens: 2048, elapsed_seconds: elapsed, state_bytes: 256 * 1048576 },
  ];
  resetPurifyCalls();
  dash.sessions(makeSessions(1.0, 10), now, { requests_running: 1 }, {});
  dash.sessions(makeSessions(3.0, 40), now + 2000, { requests_running: 1 }, {});
  assert.equal(getPurifyCalls(), 0, 'sessions() 2s polls must make zero DOMPurify calls');

  const sessTbody = document.getElementById('dashSessions');
  const cancelBtn = sessTbody.querySelector('button[data-cancel="77"]');
  assert.ok(cancelBtn, 'cancel button exists');
  assert.equal(cancelBtn.textContent, 'Cancel');
  assert.equal(cancelBtn.disabled, false);

  // Hold /v1/slots/cancel in flight and verify 2s poll does not clobber Stopping… state
  let resolveCancel;
  setCancelHandler(() => new Promise((res) => { resolveCancel = res; }));
  cancelBtn.dispatchEvent({ type: 'click' });
  assert.equal(cancelBtn.textContent, 'Stopping…');
  assert.equal(cancelBtn.disabled, true);
  assert.equal(cancelBtn.getAttribute('aria-busy'), 'true');
  assert.equal(cancelBtn.dataset.busy, 'true');

  // 2s poll arrives while cancel is still in flight
  dash.sessions(makeSessions(5.0, 60), now + 4000, { requests_running: 1 }, {});
  const cancelBtnAfterPoll = sessTbody.querySelector('button[data-cancel="77"]');
  assert.equal(cancelBtnAfterPoll, cancelBtn, '2s poll keeps the exact cancel button node');
  assert.equal(cancelBtnAfterPoll.textContent, 'Stopping…', '2s poll does not clobber Stopping…');
  assert.equal(cancelBtnAfterPoll.disabled, true, '2s poll keeps cancel button disabled');
  assert.equal(cancelBtnAfterPoll.getAttribute('aria-busy'), 'true', '2s poll keeps aria-busy');
  assert.equal(cancelBtnAfterPoll.dataset.busy, 'true', '2s poll keeps data-busy');

  // Resolve cancel with HTTP 404 failure -> Failed + error title must survive the next 2s poll
  resolveCancel({ ok: false, status: 404, json: async () => ({ error: { message: 'No in-flight slot' } }) });
  await new Promise((r) => setImmediate(r));
  assert.equal(cancelBtnAfterPoll.textContent, 'Failed');
  assert.equal(cancelBtnAfterPoll.title, 'No in-flight slot');
  assert.equal(cancelBtnAfterPoll.disabled, true);
  assert.equal(cancelBtnAfterPoll.dataset.busy, 'false');

  dash.sessions(makeSessions(7.0, 80), now + 6000, { requests_running: 1 }, {});
  assert.equal(cancelBtnAfterPoll.textContent, 'Failed', '2s poll does not clobber Failed state');
  assert.equal(cancelBtnAfterPoll.title, 'No in-flight slot', '2s poll preserves error tooltip');

  // When the request leaves active while Cancel button holds focus, focus moves to empty row (never <body>)
  cancelBtnAfterPoll.disabled = false;
  cancelBtnAfterPoll.focus();
  assert.equal(document.activeElement, cancelBtnAfterPoll, 'cancel button holds focus before table empties');
  dash.sessions([], now + 8000, { requests_running: 0 }, {});
  assert.equal(dash.cancelStates.has('77'), false, 'cancel state pruned once request exits active');
  assert.notEqual(document.activeElement, document.body, 'emptying focused table must not drop focus to document.body');
  assert.equal(document.activeElement, sessTbody.querySelector('.req-empty-row'), 'focus lands on empty session row');

  // syncPill re-queries detached .ui-pill-label / .dot and preserves .dot when label is missing
  const pillTest = document.getElementById('dashReqStatusPill');
  const origDot = pillTest.querySelector('.dot');
  const freshDot = document.createElement('span');
  freshDot.className = 'dot ok';
  const freshLbl = document.createElement('span');
  freshLbl.className = 'ui-pill-label';
  pillTest.replaceChildren(freshDot, freshLbl);
  dash.syncPill(pillTest, 'Rebound', 'ok', 'ok');
  assert.equal(freshLbl.textContent, 'Rebound', 'syncPill re-queries detached .ui-pill-label');
  assert.equal(freshDot.className, 'dot ok', 'syncPill re-queries detached .dot');
  assert.notStrictEqual(freshDot, origDot);
  // Pill with .dot but no .ui-pill-label creates label span instead of wiping .dot
  pillTest.replaceChildren(freshDot);
  dash.syncPill(pillTest, 'Safe', 'info', 'busy');
  assert.equal(pillTest.querySelector('.dot'), freshDot, 'syncPill preserves .dot when .ui-pill-label is absent');
  assert.equal(pillTest.querySelector('.ui-pill-label').textContent, 'Safe');

  // syncMeter delegates to SushiUI.MeterBar.sync with exact { pct, tone } return
  const mWrap = document.getElementById('dashTGpuMeter');
  const mBar = document.getElementById('dashTGpuBar');
  const mRes = dash.syncMeter(mWrap, mBar, 80, 100, { warn: 75, err: 92 }, 'info');
  assert.deepEqual({ ...mRes }, { pct: 80, tone: 'warn' });
  assert.equal(mWrap.dataset.tone, 'warn');
  assert.equal(mBar.style.width, '80%');

  // 4B. Cross-tab Escape ignored when !dashActive (#196 #13)
  const picker = document.getElementById('dashPicker');
  const chartsBtn = document.getElementById('dashChartsBtn');
  let chartsBtnFocused = 0;
  chartsBtn.focus = () => { chartsBtnFocused += 1; };
  chartsBtn.dispatchEvent({ type: 'click' });
  assert.equal(picker.hidden, false, 'picker opens on Dashboard');

  dash.applyView('chat');
  chartsBtnFocused = 0;
  document.dispatchEvent({ type: 'keydown', key: 'Escape', defaultPrevented: false });
  assert.equal(picker.hidden, false, 'Escape on another tab must NOT close hidden #dashPicker');
  assert.equal(chartsBtnFocused, 0, 'Escape on another tab must NOT steal focus to #dashChartsBtn');

  dash.applyView('dashboard');
  document.dispatchEvent({ type: 'keydown', key: 'Escape', defaultPrevented: false });
  assert.equal(picker.hidden, true, 'Escape on active Dashboard closes #dashPicker');
  assert.equal(chartsBtnFocused, 1, 'Escape on active Dashboard returns focus to #dashChartsBtn');

  // 4C. Waiting pill drops conflicting .busy class (#195 #3) & offline clears cm-ssd-volume + title (#196 #19)
  dash.modelProps.set('org/DeepSeek-V4.1', {
    memory: { available_bytes: 38 * GiB, total_bytes: 256 * GiB },
    settings: {
      prefix_cache: {
        ram_enabled: true,
        mem_bytes: 6 * GiB,
        disk_bytes: 20 * GiB,
        disk_used_bytes: 8 * GiB,
        disk_entries: 12,
        volume: { name: 'Macintosh HD', path: '/Volumes/SSD/cache', free_bytes: 1400 * GiB, total_bytes: 2000 * GiB },
      },
    },
  });
  dash.update({
    history: { started_ms: now - 60_000, samples: [] },
    gauges: { requests_running: 0, requests_waiting: 2, requests_prefilling: 0, memory_mb: 16 * 1024 },
    counters: {}, histograms: {}, requests: [], sessions: [],
  }, true);
  const cmState = document.getElementById('dashCmState');
  assert.equal(cmState.textContent, 'Waiting');
  assert.equal(cmState.dataset.tone, 'warn');
  assert.equal(cmState.classList.contains('busy'), false, 'Waiting pill must not carry conflicting .busy class');
  const ssdVol = document.getElementById('dashCmSsdVolume');
  assert.match(ssdVol.textContent, /Macintosh HD/);
  assert.equal(ssdVol.title, '/Volumes/SSD/cache');

  dash.setFeedOffline(true);
  dash.renderCompact();
  assert.equal(ssdVol.textContent, '', 'offline clears stale #dashCmSsdVolume text');
  assert.equal(ssdVol.title, '', 'offline clears stale #dashCmSsdVolume title');
  dash.setFeedOffline(false);

  // 4D. trim() O(log N) binary-search batch splice across all parallel series arrays + event arrays
  document.getElementById('dashWindow').value = '300';
  const keys = ['t', 'gen', 'pre', 'run', 'rep', 'wait', 'pref', 'batch', 'gpu', 'mem', 'act', 'cache', 'other', 'mhz'];
  for (const k of keys) dash.series[k].length = 0;
  dash.finished.length = 0;
  dash.reqs.length = 0;
  dash.specReqs.length = 0;
  const baseT = now - 600_000;
  for (let i = 0; i < 301; i++) {
    const t = baseT + i * 2000; // 0..600s every 2s
    for (const k of keys) dash.series[k].push(k === 't' ? t : i);
    dash.finished.push({ t, rate: 1000 + i, tokens: 100, restored: 0 });
    dash.reqs.push({ t, computed: 100, restored: 50 });
    dash.specReqs.push({ t, mode: 'mtp', rounds: 10, drafted: 20, accepted: 15 });
  }
  dash.trim(now);
  // cut = now - 300_000 -> indices 150..300 (151 entries) survive
  assert.equal(dash.series.t.length, 151, 'trim() retains exact window samples');
  assert.equal(dash.series.t[0], now - 300_000);
  for (const k of keys) {
    assert.equal(dash.series[k].length, 151, `series.${k} length stays synchronized after batch splice`);
  }
  assert.equal(dash.series.gen[0], 150, 'parallel array values align with trimmed timestamps');
  assert.equal(dash.finished.length, 151);
  assert.equal(dash.finished[0].t, now - 300_000);
  assert.equal(dash.reqs.length, 151);
  assert.equal(dash.specReqs.length, 151);

  // 5. Prefill-row poll ticks that repeat the server's read numbers keep the anchor (no re-anchor, no churn);
  //    a moved report re-anchors exactly once.
  {
    const { win: w5, dash: d5 } = bootDashboardHarness();
    const calls = [];
    const real = w5.reanchorRead;
    w5.reanchorRead = (old, rep, t) => { const a = real(old, rep, t); calls.push({ old, rep, a }); return a; };
    const row = (processed, time_ms) => [{ request_id: 91, model: 'org/DeepSeek-V4.1', phase: 'prefill', context_length: 32768, context_tokens: 12000, cached_tokens: 9000, generated_tokens: 0, elapsed_seconds: 2, prefill: { total: 12000, cache: 9000, processed, time_ms } }];
    d5.sessions(row(10500, 1500), now, { requests_running: 1, requests_prefilling: 1 }, {});
    assert.equal(calls.length, 1, 'first prefill report anchors once');
    const first = calls[0].a;
    d5.sessions(row(10500, 1500), now + 2000, { requests_running: 1, requests_prefilling: 1 }, {});
    d5.sessions(row(10500, 1500), now + 4000, { requests_running: 1, requests_prefilling: 1 }, {});
    assert.equal(calls.length, 1, 'identical report ticks do not re-anchor or allocate a fresh anchor');
    d5.sessions(row(11000, 3500), now + 6000, { requests_running: 1, requests_prefilling: 1 }, {});
    assert.equal(calls.length, 2, 'a moved report re-anchors exactly once');
    assert.equal(calls[1].old, first, 'the re-anchor is measured against the prior anchor');
    assert.equal(calls[1].a.processed, 11000);
    d5.sessions(row(11000, 3500), now + 8000, { requests_running: 1, requests_prefilling: 1 }, {});
    assert.equal(calls.length, 2, 'steady ticks after the move stay quiet');
  }

  // 6. Dashboard StatusPill a11y contract: dots are decorative; no live region nested in a pill that re-renders every poll.
  {
    const { document: d6 } = bootDashboardHarness();
    for (const sel of ['#dashDot', '#dashReqStatusPill .dot']) {
      assert.equal(d6.querySelector(sel).getAttribute('aria-hidden'), 'true', `${sel} must carry aria-hidden="true"`);
    }
    const pill = d6.getElementById('dashStatusPill');
    assert.equal(pill.getAttribute('data-ui'), 'status-pill');
    assert.equal(d6.getElementById('dashStatus').getAttribute('role'), null, '#dashStatus must not be a live region');
    assert.equal(collectElements(pill, (n) => n.getAttribute('role') === 'status').length, 0, 'no nested role="status" inside #dashStatusPill');
  }

  // 7. By-Batch Generation speed: the blue ramp slices 1..max_concurrent, orange marks a split prefill,
  //    and the toggle/legend/Mix strip follow the same state.
  {
    const bStart = dashSrc.indexOf('const hexRGB =');
    const bEnd = dashSrc.indexOf('function syncBatchLegend()', bStart);
    assert.ok(bStart > 0 && bEnd > bStart, 'dashboard.js must define the batch colour helpers');
    const bCtx = vm.createContext({ console });
    // The assembled page strips // comments and the slice reaches DOM-touching sync code, so cut at the legend sync instead.
    const helpers = dashSrc.slice(bStart, bEnd);
    const stubAt = helpers.indexOf('function batchMixTip(');
    const codeHelpers = stubAt >= 0 ? helpers.slice(0, stubAt) : helpers;
    vm.runInContext(codeHelpers + '\nthis.batchHue = batchHue; this.BATCH_PREFILL = BATCH_PREFILL; this.batchSplit = batchSplit;', bCtx);
    const { batchHue, BATCH_PREFILL, batchSplit } = bCtx;
    const bSeries = { rep: [2, 0, 1], pref: [1, 1, 0] };
    const LO = '#93c5fd', HI = '#1d4ed8';
    assert.equal(batchHue(1, 4, LO, HI), 'rgb(147, 197, 253)', 'batch 1 of 4 is the light sky blue');
    assert.equal(batchHue(4, 4, LO, HI), 'rgb(29, 78, 216)', 'batch 4 of 4 is the deep blue');
    assert.equal(batchHue(1, 4, 'light-dark(#93c5fd, #bae6fd)', 'light-dark(#1d4ed8, #2563eb)'), 'rgb(147, 197, 253)', 'light-dark() CSS values resolve cleanly without NaN');
    assert.equal(batchHue(4, 4, 'light-dark(#93c5fd, #bae6fd)', 'light-dark(#1d4ed8, #2563eb)'), 'rgb(29, 78, 216)', 'light-dark() deep blue resolves cleanly without NaN');
    assert.equal(batchHue(1, 8, LO, HI), 'rgb(147, 197, 253)', 'batch 1 of 8 stays the light sky blue');
    assert.equal(batchHue(8, 8, LO, HI), 'rgb(29, 78, 216)', 'batch 8 of 8 is the deep blue');
    const lum = (s) => { const m = s.match(/\d+/g).map(Number); return 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]; };
    for (const maxC of [4, 8]) {
      const l1 = lum(batchHue(1, maxC, LO, HI)), lM = lum(batchHue(maxC, maxC, LO, HI));
      assert.ok(l1 > lM, `max_concurrent=${maxC}: 1 is strictly lighter than ${maxC} (${l1} vs ${lM})`);
      const mid = lum(batchHue(Math.ceil(maxC / 2), maxC, LO, HI));
      assert.ok(mid < l1 && mid > lM, `max_concurrent=${maxC}: a middle batch sits between the ends`);
    }
    assert.equal(batchHue(1, 1, LO, HI), 'rgb(88, 138, 235)', 'max_concurrent=1 takes the mid blue shade');
    assert.equal(batchHue(99, 4, LO, HI), batchHue(4, 4, LO, HI), 'a batch past the cap clamps to the deep blue');
    assert.equal(batchHue(0, 4, LO, HI), batchHue(1, 4, LO, HI), 'batch 0 clamps to the light blue');
    assert.equal(BATCH_PREFILL, '#f97316', 'split prefill is orange');
    const splitOf = (i) => (bSeries.pref[i] || 0) > 0 && (bSeries.rep[i] || 0) > 0;
    assert.equal(splitOf(0), true, 'decoding beside a prefill is a split');
    assert.equal(splitOf(1), false, 'prefill alone is not a split');
    assert.equal(splitOf(2), false, 'decode alone is not a split');
    assert.match(dashSrc, /const batchSplit = i => \(series\.pref\[i\] \|\| 0\) > 0 && \(series\.rep\[i\] \|\| 0\) > 0;/, 'the page splits only when prefill overlaps decode');
    const styles = require('node:fs').readFileSync(require('node:path').join(__dirname, '..', 'src', 'webui', 'styles.css'), 'utf8');
    assert.match(styles, /--batch-lo:\s*light-dark\(/, 'light blue token is a light-dark pair');
    assert.match(styles, /--batch-hi:\s*light-dark\(/, 'deep blue token is a light-dark pair');
    assert.match(styles, /--batch-prefill:\s*light-dark\(/, 'orange prefill token is a light-dark pair');
    assert.match(html, /data-gen-view="batch"/, 'the By-Batch toggle button exists');
    assert.match(html, /id="dashGenView"/, 'the segmented toggle is in the panel header');
    assert.match(html, /id="dashBatchLegend"/, 'the batch legend container exists');
    assert.match(html, /id="dashBatchMix"/, 'the Mix activity strip exists');
    assert.doesNotMatch(styles, /font-size:\s*\d+(?:\.\d+)?px/, 'styles.css strictly uses --fs-* tokens');
  }

  // 8. Eff. Mem BW (% of SoC peak + unknown-SoC fallback) & Live Measured SSD Read GB/s meter
  {
    // 8.0 Deterministic pure math check via node:vm (Δbytes/Δns for Eff. Mem BW + Δssd_read_bytes/Δt for SSD GB/s)
    const eStart = dashSrc.indexOf('function expertStream(');
    const eEnd = dashSrc.indexOf('function push(', eStart);
    assert.ok(eStart > 0 && eEnd > eStart, 'dashboard.js defines expertStream and computeBandwidth');
    const bwCtx = vm.createContext({});
    vm.runInContext(dashSrc.slice(eStart, eEnd) + '\nthis.expertStream = expertStream; this.computeBandwidth = computeBandwidth;', bwCtx);

    const ex1 = bwCtx.expertStream({ engines: 1, cache_bytes: 12e9, forwards: 10, forward_ns: 4e8, routes: 1000, hits: 850, fill_bytes: 2e9, fill_ns: 4e7, ssd_read_bytes: 4_000_000_000 }, null, 10_000);
    const bw1 = bwCtx.computeBandwidth({
      gauges: { requests_decoding: 1, requests_running: 1, soc_peak_mem_bw_gbps: 614, decode_eff_bw_mbps: 400_000, ssd_read_mbps: 4_800 },
      counters: { decode_steps_total: 10, decode_step_bytes_total: 181_000_000_000, decode_step_ns_total: 400_000_000 },
      expert_stream: { engines: 1, forwards: 10 },
    }, ex1, null, 10_000);
    assert.equal(bw1.effGbps, 400, 'first poll while decoding uses server rolling gauge');
    assert.equal(bw1.live, true);
    assert.equal(bw1.ssdGbps, 4.8, 'first poll while streaming uses server rolling SSD gauge');

    const ex2 = bwCtx.expertStream({ engines: 1, cache_bytes: 12e9, forwards: 20, forward_ns: 8e8, routes: 1200, hits: 1000, fill_bytes: 4e9, fill_ns: 8e7, ssd_read_bytes: 13_600_000_000 }, ex1, 12_000);
    const bw2 = bwCtx.computeBandwidth({
      gauges: { requests_decoding: 1, requests_running: 1, soc_peak_mem_bw_gbps: 614, decode_eff_bw_mbps: 400_000, ssd_read_mbps: 0 },
      counters: { decode_steps_total: 20, decode_step_bytes_total: 362_000_000_000, decode_step_ns_total: 800_000_000 },
      expert_stream: { engines: 1, forwards: 20 },
    }, ex2, bw1, 12_000);
    assert.ok(Math.abs(bw2.effGbps - 452.5) < 1e-9, `step delta 181GB / 400ms = 452.5 GB/s, got ${bw2.effGbps}`);
    assert.equal(bw2.live, true);
    assert.ok(Math.abs(bw2.pctPeak - (100 * 452.5 / 614)) < 1e-9, '% of M5 Max 614 GB/s peak');
    assert.ok(Math.abs(bw2.ssdGbps - 4.8) < 1e-9, `Δssd_read_bytes 9.6GB / 2s = 4.8 GB/s SSD, got ${bw2.ssdGbps}`);

    // Load-time 93 GB spike guard (#1104): engine 0 -> 1 with 93 GB read & 0 forwards must NOT emit a 46.5 GB/s spike!
    const exIdle0 = bwCtx.expertStream({ engines: 0, cache_bytes: 0, forwards: 0, forward_ns: 0, routes: 0, hits: 0, fill_bytes: 0, fill_ns: 0, ssd_read_bytes: 0 }, null, 20_000);
    const bwIdle0 = bwCtx.computeBandwidth({ gauges: { requests_running: 0, ssd_read_mbps: 0 }, counters: {}, expert_stream: { engines: 0, forwards: 0 } }, exIdle0, null, 20_000);
    const exLoaded = bwCtx.expertStream({ engines: 1, cache_bytes: 12e9, forwards: 0, forward_ns: 0, routes: 0, hits: 0, fill_bytes: 0, fill_ns: 0, ssd_read_bytes: 93_000_000_000 }, exIdle0, 22_000);
    const bwLoaded = bwCtx.computeBandwidth({ gauges: { requests_running: 0, ssd_read_mbps: 0 }, counters: {}, expert_stream: { engines: 1, forwards: 0 } }, exLoaded, bwIdle0, 22_000);
    assert.equal(bwLoaded.ssdGbps, 0, '93 GB load-time resident expert reads must not spike SSD Read GB/s');

    const { document: d8, dash: dash8 } = bootDashboardHarness();
    const baseNow = 1_700_001_000_000;
    const bwTile = d8.querySelector('[data-tile="bw"]');
    assert.ok(bwTile, 'Hardware & Memory group includes Eff. Mem BW tile');
    assert.ok(
      bwTile.getAttribute('data-tip').includes('Estimated active weights + KV read per decode step (not hardware DRAM counters)'),
      'Eff. Mem BW tooltip explains step-based estimate and disclaims hardware DRAM counters',
    );

    // 8A. Idle before any decode: '-' with hidden SSD line, SoC peak noted when known
    dash8.update({
      history: { started_ms: baseNow - 60_000, samples: [] },
      gauges: { requests_running: 0, requests_waiting: 0, gpu_utilization_pct: 4, memory_mb: 16 * 1024, soc_peak_mem_bw_gbps: 614, decode_eff_bw_mbps: 0, ssd_read_mbps: 0 },
      counters: { decode_steps_total: 0, decode_step_bytes_total: 0, decode_step_ns_total: 0 },
      histograms: {},
      expert_stream: { engines: 0, cache_bytes: 0, forwards: 0, forward_ns: 0, routes: 0, hits: 0, fill_bytes: 0, fill_ns: 0, ssd_read_bytes: 0 },
      requests: [],
      sessions: [],
    }, true);
    assert.equal(d8.getElementById('dashTBw').textContent, '-');
    assert.equal(d8.getElementById('dashTBwMeter').hidden, false, 'meter visible when SoC peak is known');
    assert.equal(d8.getElementById('dashTBwS').textContent, 'idle · 614 GB/s peak');
    assert.equal(d8.getElementById('dashTBwSsd').hidden, true, 'SSD read rate hidden when not streaming');
    assert.equal(d8.getElementById('dashCmMemBw').hidden, true, 'compact BW subline hidden when idle with no data');

    // 8B. Active decode + active SSD expert streaming (fresh process start so first poll uses server rolling gauges)
    dash8.update({
      history: { started_ms: baseNow - 50_000, samples: [] },
      gauges: { requests_running: 1, requests_decoding: 1, requests_waiting: 0, gpu_utilization_pct: 96, memory_mb: 32 * 1024, soc_peak_mem_bw_gbps: 614, decode_eff_bw_mbps: 452_500, ssd_read_mbps: 4_800 },
      counters: { decode_steps_total: 10, decode_step_bytes_total: 181_000_000_000, decode_step_ns_total: 400_000_000 },
      histograms: {},
      expert_stream: { engines: 1, cache_bytes: 12 * 1024 ** 3, forwards: 10, forward_ns: 4e8, routes: 1000, hits: 850, fill_bytes: 2e9, fill_ns: 4e7, ssd_read_bytes: 4_000_000_000 },
      requests: [],
      sessions: [],
    }, false);
    assert.equal(d8.getElementById('dashTBw').textContent, '452.5 GB/s');
    assert.equal(d8.getElementById('dashTBwS').textContent, '74% of 614 GB/s · live');
    assert.equal(d8.getElementById('dashTBwS').classList.contains('live'), true);
    assert.equal(d8.getElementById('dashTBwMeter').dataset.pct, '74');
    assert.equal(d8.getElementById('dashTBwSsd').hidden, false, 'SSD read line shown while streaming');
    assert.equal(d8.getElementById('dashTBwSsd').textContent, '4.8 GB/s SSD');
    assert.equal(d8.getElementById('dashTBwSsd').classList.contains('live'), true);
    assert.equal(d8.getElementById('dashCmMemBw').hidden, false, 'compact BW subline visible when active');
    assert.ok(d8.getElementById('dashCmMemBw').textContent.includes('452.5 GB/s (74%)'));
    assert.ok(d8.getElementById('dashCmMemBw').textContent.includes('4.8 GB/s SSD'));
    assert.ok(d8.getElementById('dashExpertsStats').textContent.includes('4.8 GB/s SSD'));
    assert.equal(/\bdecode\b/i.test(d8.getElementById('dashPanel').textContent), false, 'no visible "decode" word even with Eff. Mem BW active');

    // 8C. Idle after completed decode: retains last Eff. Mem BW without live badge
    dash8.update({
      history: { started_ms: baseNow - 50_000, samples: [] },
      gauges: { requests_running: 0, requests_decoding: 0, requests_waiting: 0, gpu_utilization_pct: 5, memory_mb: 32 * 1024, soc_peak_mem_bw_gbps: 614, decode_eff_bw_mbps: 452_500, ssd_read_mbps: 0 },
      counters: { decode_steps_total: 10, decode_step_bytes_total: 181_000_000_000, decode_step_ns_total: 400_000_000 },
      histograms: {},
      expert_stream: { engines: 1, cache_bytes: 12 * 1024 ** 3, forwards: 10, forward_ns: 4e8, routes: 1000, hits: 850, fill_bytes: 2e9, fill_ns: 4e7, ssd_read_bytes: 4_000_000_000 },
      requests: [],
      sessions: [],
    }, false);
    assert.equal(d8.getElementById('dashTBw').textContent, '452.5 GB/s');
    assert.equal(d8.getElementById('dashTBwS').textContent, '74% of 614 GB/s · last gen');
    assert.equal(d8.getElementById('dashTBwS').classList.contains('live'), false);

    // 8D. Unknown SoC peak (soc_peak_mem_bw_gbps: 0): shows GB/s alone without '%' and hides peak meter
    dash8.update({
      history: { started_ms: baseNow - 30_000, samples: [] },
      gauges: { requests_running: 1, requests_decoding: 1, requests_waiting: 0, gpu_utilization_pct: 88, memory_mb: 16 * 1024, soc_peak_mem_bw_gbps: 0, decode_eff_bw_mbps: 312_400, ssd_read_mbps: 0 },
      counters: { decode_steps_total: 20, decode_step_bytes_total: 312_400_000_000, decode_step_ns_total: 1_000_000_000 },
      histograms: {},
      expert_stream: { engines: 0, cache_bytes: 0, forwards: 0, forward_ns: 0, routes: 0, hits: 0, fill_bytes: 0, fill_ns: 0, ssd_read_bytes: 0 },
      requests: [],
      sessions: [],
    }, true);
    assert.equal(d8.getElementById('dashTBw').textContent, '312.4 GB/s');
    assert.equal(d8.getElementById('dashTBwMeter').hidden, true, 'meter hidden when SoC peak is unknown');
    assert.equal(d8.getElementById('dashTBwS').textContent, 'live');
    assert.equal(d8.getElementById('dashTBwS').textContent.includes('%'), false, 'no % shown when SoC peak is unknown');
    assert.equal(d8.getElementById('dashTBwSsd').hidden, true, 'SSD read line hidden when not streaming');
    assert.equal(d8.getElementById('dashCmMemBw').textContent, 'Eff. Mem BW 312.4 GB/s');
    assert.equal(d8.getElementById('dashCmMemBw').textContent.includes('%'), false);
    assert.equal(d8.getElementById('dashCardPillBandwidth').textContent, '312.4 GB/s', 'bandwidth chart pill omits % when SoC peak is unknown');
    assert.equal(d8.getElementById('dashCardPillBandwidth').dataset.tone, 'ok');
    assert.equal(d8.getElementById('dashCBwPeakK').hidden, true, 'SoC peak legend hidden when SoC peak is unknown');

    // 8E. Effective Memory Bandwidth vs Time chart panel: history ingestion (default + reordered + omitted fields),
    //     pill live/idle transitions, and SoC peak legend sync.
    const bwCard = d8.querySelector('[data-chart="bandwidth"]');
    assert.ok(bwCard, 'Dashboard includes Effective memory bandwidth chart card');
    assert.equal(bwCard.dataset.domain, 'hardware');
    assert.ok(d8.getElementById('dashCBw'), 'Effective memory bandwidth card has canvas #dashCBw');

    // Active burst followed by idle sample in history ring (default column order, 14 fields)
    dash8.update({
      history: {
        started_ms: baseNow - 20_000,
        fields: ['t_ms', 'gen_tokens', 'prefill_tokens', 'running', 'waiting', 'prefilling', 'batched', 'gpu_pct', 'memory_mb', 'gpu_active', 'gpu_cache', 'gpu_mhz', 'eff_bw_mbps', 'ssd_read_mbps'],
        samples: [
          [baseNow - 6_000, 100, 0, 1, 0, 0, 1, 95, 32 * 1024, 24e9, 2e9, 1500, 452_500, 4_800],
          [baseNow - 4_000, 200, 0, 1, 0, 0, 1, 96, 32 * 1024, 24e9, 2e9, 1500, 468_000, 3_200],
          [baseNow - 2_000, 200, 0, 0, 0, 0, 0, 5, 32 * 1024, 24e9, 2e9, 0, 0, 0],
        ],
      },
      gauges: { requests_running: 1, requests_decoding: 1, requests_waiting: 0, gpu_utilization_pct: 96, memory_mb: 32 * 1024, soc_peak_mem_bw_gbps: 614, decode_eff_bw_mbps: 452_500, ssd_read_mbps: 4_800 },
      counters: { decode_steps_total: 10, decode_step_bytes_total: 181_000_000_000, decode_step_ns_total: 400_000_000 },
      histograms: {},
      expert_stream: { engines: 1, cache_bytes: 12e9, forwards: 10, forward_ns: 4e8, routes: 1000, hits: 850, fill_bytes: 2e9, fill_ns: 4e7, ssd_read_bytes: 4_000_000_000 },
      requests: [],
      sessions: [],
    }, true);
    assert.deepEqual([...dash8.series.bw], [452.5, 468, 0], 'series.bw converts eff_bw_mbps (SI MB/s) to GB/s and keeps 0 when idle');
    assert.deepEqual([...dash8.series.ssdBw], [4.8, 3.2, 0], 'series.ssdBw converts ssd_read_mbps (SI MB/s) to GB/s');
    assert.equal(d8.getElementById('dashCardPillBandwidth').textContent, '452.5 GB/s · 74%');
    assert.equal(d8.getElementById('dashCardPillBandwidth').dataset.tone, 'ok');
    assert.equal(d8.getElementById('dashCBwPeakK').hidden, false, 'SoC peak legend shown when peak is known');
    assert.equal(d8.getElementById('dashCBwPeakL').textContent, '614 GB/s peak');

    // Reordered history.fields still extracts eff_bw_mbps & ssd_read_mbps accurately, and idle resets pill to Idle
    dash8.update({
      history: {
        started_ms: baseNow - 20_000,
        fields: ['eff_bw_mbps', 'ssd_read_mbps', 't_ms', 'gen_tokens', 'prefill_tokens', 'running', 'waiting', 'prefilling', 'batched', 'gpu_pct', 'memory_mb', 'gpu_active', 'gpu_cache', 'gpu_mhz'],
        samples: [
          [512_000, 6_400, baseNow, 250, 0, 0, 0, 0, 0, 8, 32 * 1024, 24e9, 2e9, 0],
        ],
      },
      gauges: { requests_running: 0, requests_decoding: 0, requests_waiting: 0, gpu_utilization_pct: 8, memory_mb: 32 * 1024, soc_peak_mem_bw_gbps: 614, decode_eff_bw_mbps: 0, ssd_read_mbps: 0 },
      counters: { decode_steps_total: 10, decode_step_bytes_total: 181_000_000_000, decode_step_ns_total: 400_000_000 },
      histograms: {},
      expert_stream: { engines: 1, cache_bytes: 12e9, forwards: 10, forward_ns: 4e8, routes: 1000, hits: 850, fill_bytes: 2e9, fill_ns: 4e7, ssd_read_bytes: 4_000_000_000 },
      requests: [],
      sessions: [],
    }, false);
    assert.equal(dash8.series.bw.at(-1), 512, 'reordered history.fields resolves eff_bw_mbps by name');
    assert.equal(dash8.series.ssdBw.at(-1), 6.4, 'reordered history.fields resolves ssd_read_mbps by name');
    assert.equal(d8.getElementById('dashCardPillBandwidth').textContent, 'Idle');
    assert.equal(d8.getElementById('dashCardPillBandwidth').dataset.tone, 'neutral');

    // Older server omitting eff_bw_mbps / ssd_read_mbps gracefully ingests 0 without NaN
    dash8.update({
      history: {
        started_ms: baseNow - 20_000,
        fields: ['t_ms', 'gen_tokens', 'prefill_tokens', 'running', 'waiting', 'prefilling', 'batched', 'gpu_pct', 'memory_mb', 'gpu_active', 'gpu_cache', 'gpu_mhz'],
        samples: [[baseNow + 2_000, 250, 0, 0, 0, 0, 0, 4, 32 * 1024, 24e9, 2e9, 0]],
      },
      gauges: { requests_running: 0, requests_decoding: 0, requests_waiting: 0, gpu_utilization_pct: 4, memory_mb: 32 * 1024 },
      counters: {},
      histograms: {},
      requests: [],
      sessions: [],
    }, false);
    assert.equal(dash8.series.bw.at(-1), 0, 'missing eff_bw_mbps defaults cleanly to 0');
    assert.equal(dash8.series.ssdBw.at(-1), 0, 'missing ssd_read_mbps defaults cleanly to 0');
    assert.equal(/\bdecode\b/i.test(d8.getElementById('dashPanel').textContent), false, 'no visible "decode" word with bandwidth chart active');
  }

  // 9. Prompt speed chart live prefill line + finished-request overlay (#1374)
  {
    const FIELDS = ['t_ms', 'gen_tokens', 'prefill_tokens', 'running', 'waiting', 'prefilling', 'batched', 'gpu_pct', 'memory_mb', 'gpu_active', 'gpu_cache', 'gpu_mhz'];
    function attachRecorder(doc) {
      const cv = doc.getElementById('dashCCpre');
      cv.offsetWidth = 400;
      cv.clientWidth = 400;
      cv.clientHeight = 200;
      cv.getBoundingClientRect = () => ({ left: 0, top: 0, right: 400, bottom: 200, width: 400, height: 200 });
      const rec = { texts: [], strokes: [], fills: [], arcs: [], coords: [] };
      let curPath = [];
      let curAlpha = 1;
      const alphaStack = [];
      const ctx2d = {
        get globalAlpha() { return curAlpha; },
        set globalAlpha(v) { curAlpha = v; },
        save() { alphaStack.push(curAlpha); },
        restore() { curAlpha = alphaStack.length ? alphaStack.pop() : 1; },
        setTransform() {},
        clearRect() { rec.texts.length = 0; rec.strokes.length = 0; rec.fills.length = 0; rec.arcs.length = 0; rec.coords.length = 0; curPath = []; },
        beginPath() { curPath = []; },
        moveTo(x, y) { curPath.push(['M', x, y]); rec.coords.push(x, y); },
        lineTo(x, y) { curPath.push(['L', x, y]); rec.coords.push(x, y); },
        arc(x, y, r) { curPath.push(['A', x, y, r]); rec.arcs.push({ x, y, r, alpha: curAlpha }); rec.coords.push(x, y, r); },
        rect() {},
        clip() {},
        closePath() { curPath.push(['Z']); },
        setLineDash() {},
        stroke() { rec.strokes.push({ path: curPath.slice(), alpha: curAlpha }); },
        fill() { rec.fills.push({ path: curPath.slice(), alpha: curAlpha }); },
        fillText(text, x, y) { rec.texts.push(String(text)); rec.coords.push(x, y); },
      };
      cv.getContext = () => ctx2d;
      return rec;
    }

    const { document: d9, dash: dash9 } = bootDashboardHarness({ realRates: true, reducedMotion: true });
    const rec = attachRecorder(d9);
    const t0 = 1_700_010_000_000;
    const sample = (dt, preTok, pref) => [t0 + dt, 0, preTok, pref ? 1 : 0, 0, pref, 0, pref ? 90 : 5, 16 * 1024, 12e9, 1e9, 1400];

    // 9A. Truly empty window (no finished requests, no active prefill) renders the empty message cleanly
    dash9.update({
      history: { started_ms: t0 - 60_000, fields: FIELDS, samples: [sample(0, 0, 0), sample(2000, 0, 0)] },
      gauges: { requests_running: 0, requests_prefilling: 0, requests_waiting: 0, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, true);
    assert.ok(rec.texts.includes('No request finished in this window yet'), 'empty window shows empty note');
    assert.equal(d9.getElementById('dashCPreLegend').hidden, true, 'legend hidden when empty');
    assert.equal(d9.getElementById('dashCmPreSub').hidden, false, 'subtitle visible when empty');
    assert.equal(d9.getElementById('dashCmPreSub').textContent, 'live & finished requests');
    assert.equal(dash9.charts['c-cpre'].len, 0);

    // 9B. Active prefill with 0 finished requests: chunked history uses nextPrefillRun smoothing (341 tok/s),
    //     matches live Prompt speed tile & card pill, plots a live line, and suppresses the empty message.
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [
          sample(0, 0, 1),
          sample(2000, 0, 1),
          sample(4000, 0, 1),
          sample(6000, 2048, 1),
          sample(8000, 2048, 1),
          sample(12000, 4096, 1),
        ],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, prefill_tokens_live: 4096, prefill_tokens_expected: 32000, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, true);
    assert.equal(rec.texts.includes('No request finished in this window yet'), false, 'active prefill must NOT show empty message');
    assert.equal(d9.getElementById('dashTPre').textContent, '341 tok/s', 'tile shows smoothed nextPrefillRun rate');
    assert.equal(d9.getElementById('dashTPreS').textContent, 'live, 4,096 / 32.0k tokens');
    assert.equal(d9.getElementById('dashCardPillPrefill').textContent, '341 tok/s');
    assert.equal(d9.getElementById('dashCardPillPrefill').dataset.tone, 'info');
    assert.equal(d9.getElementById('dashCPreLegend').hidden, true, 'legend hidden when only live series is present');
    assert.equal(d9.getElementById('dashCmPreSub').hidden, false);
    assert.equal(d9.getElementById('dashCmPreSub').textContent, 'while reading prompt');
    assert.equal(dash9.charts['c-cpre'].len, 3, '3 active live points (t=6s, 8s, 12s)');
    assert.ok(rec.texts.includes('500'), `Y-axis scales nicely above 341 tok/s (${rec.texts})`);
    const lineStrokes9B = rec.strokes.filter((s) => s.alpha === 1 && s.path.filter((p) => p[0] === 'L').length >= 2);
    assert.equal(lineStrokes9B.length, 1, 'draws one continuous live prefill line across the 3 active samples');
    assert.ok(rec.coords.every(Number.isFinite), 'all canvas coordinates are finite');

    // Hovering a live point shows the live prefill tooltip matching the tile value
    dash9.hover['c-cpre'] = { x: dash9.charts['c-cpre'].xAt(2), y: dash9.charts['c-cpre'].y };
    dash9.drawAll();
    assert.equal(dash9.tip.style.display, 'block', 'hovering live prefill line displays tooltip');
    assert.match(dash9.tip.textContent, /Live prompt speed.*341 tokens\/s/, `live tooltip matches tile (${dash9.tip.textContent})`);
    delete dash9.hover['c-cpre'];

    // 9C. Single live sample with liveSessionPrefillRate (s.prefill) AND empty history with liveSessionPrefillRate:
    //     both align tile and chart to exact session rate (1,024 tok/s) with no empty message.
    dash9.update({
      history: { started_ms: t0 - 60_000, fields: FIELDS, samples: [sample(20000, 10240, 1)] },
      gauges: { requests_running: 1, requests_prefilling: 1, prefill_tokens_live: 10240, prefill_tokens_expected: 32000, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [],
      sessions: [{ request_id: 7, model: 'org/m', phase: 'prefill', context_length: 32768, prefill: { total: 32000, cache: 0, processed: 10240, time_ms: 10000 } }],
    }, true);
    assert.equal(d9.getElementById('dashTPre').textContent, '1,024 tok/s');
    assert.equal(dash9.series.pre[0], 1024, 'single live history sample syncs to liveSessionPrefillRate');
    assert.equal(rec.texts.includes('No request finished in this window yet'), false, 'single live sample suppresses empty message');
    assert.equal(dash9.charts['c-cpre'].len, 1);
    assert.ok(rec.arcs.some((a) => a.r === 2.5), 'single live sample renders as a visible dot');
    assert.ok(rec.texts.includes('2k'), `Y-axis covers 1,024 tok/s (${rec.texts})`);

    // Empty history samples with active session prefill still plots a live fallback point
    dash9.update({
      history: { started_ms: t0 - 60_000, fields: FIELDS, samples: [] },
      gauges: { requests_running: 1, requests_prefilling: 1, prefill_tokens_live: 10240, prefill_tokens_expected: 32000, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [],
      sessions: [{ request_id: 7, model: 'org/m', phase: 'prefill', context_length: 32768, prefill: { total: 32000, cache: 0, processed: 10240, time_ms: 10000 } }],
    }, true);
    assert.equal(rec.texts.includes('No request finished in this window yet'), false, 'live session fallback suppresses empty message when history is empty');
    assert.equal(dash9.charts['c-cpre'].len, 1);
    assert.ok(rec.arcs.some((a) => a.r === 2.5), 'live session fallback plots a single dot');

    // 9D. Mixed finished requests + active prefill: both series render, legend shows both, Y-axis covers max of both,
    //     and hover distinguishes finished-request dots from live prefill samples.
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [
          sample(0, 0, 0),
          sample(2000, 1800, 1),
          sample(4000, 3600, 1),
          sample(6000, 5400, 1),
        ],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, prefill_tokens_live: 5400, prefill_tokens_expected: 32000, memory_mb: 16 * 1024 },
      counters: {}, histograms: {},
      requests: [{ request_id: 42, model: 'org/m', t_ms: t0 - 30000, prompt_tokens: 4800, cached_tokens: 0, prefill_seconds: 2, generated_tokens: 10, decode_seconds: 1, outcome: 'ok' }],
      sessions: [],
    }, true);
    assert.equal(d9.getElementById('dashCPreLegend').hidden, false, 'legend visible when both live and finished are present');
    assert.equal(d9.getElementById('dashCmPreSub').hidden, true, 'subtitle hidden when legend is shown');
    assert.ok(rec.texts.includes('2.5k'), `Y-axis scales to cover 2,400 tok/s finished dot alongside 900 tok/s live line (${rec.texts})`);
    assert.ok(rec.arcs.some((a) => a.r === 4.5), 'finished request renders lollipop dot (r=4.5)');
    assert.ok(rec.strokes.some((s) => s.alpha === 1 && s.path.filter((p) => p[0] === 'L').length >= 2), 'live prefill renders continuous line');

    // Hover finished dot (nav index 0, at t0 - 30s) vs live line (nav index 3, at t0 + 6s)
    dash9.hover['c-cpre'] = { x: dash9.charts['c-cpre'].xAt(0), y: dash9.charts['c-cpre'].y };
    dash9.drawAll();
    assert.match(dash9.tip.textContent, /Prompt speed2,400 tokens\/s|Prompt speed.*2,400 tokens\/s/, `hovering finished dot shows finished speed (${dash9.tip.textContent})`);
    dash9.hover['c-cpre'] = { x: dash9.charts['c-cpre'].xAt(dash9.charts['c-cpre'].len - 1), y: dash9.charts['c-cpre'].y };
    dash9.drawAll();
    assert.match(dash9.tip.textContent, /Live prompt speed.*900 tokens\/s/, `hovering live line shows live rate (${dash9.tip.textContent})`);
    delete dash9.hover['c-cpre'];

    // Reverse scale dominance: live prefill (3,200 tok/s) > finished request (500 tok/s) -> Y-axis scales to 5k
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [sample(0, 0, 0), sample(2000, 6400, 1), sample(4000, 12800, 1)],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, prefill_tokens_live: 12800, prefill_tokens_expected: 32000, memory_mb: 16 * 1024 },
      counters: {}, histograms: {},
      requests: [{ request_id: 43, model: 'org/m', t_ms: t0 - 20000, prompt_tokens: 1000, cached_tokens: 0, prefill_seconds: 2, generated_tokens: 10, decode_seconds: 1, outcome: 'ok' }],
      sessions: [],
    }, true);
    assert.ok(rec.texts.includes('5k'), `Y-axis covers 3,200 tok/s live prefill above 500 tok/s finished dot (${rec.texts})`);

    // 9E. Idle gaps between prefills break cleanly into separate runs (no fake diagonal bridge!)
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [
          sample(0, 0, 0),
          sample(2000, 2000, 1),  // run 1 start (1000 tok/s)
          sample(4000, 4000, 1),  // run 1 end
          sample(6000, 0, 0),     // idle gap
          sample(8000, 0, 0),     // idle gap
          sample(10000, 1600, 1), // run 2 start (800 tok/s)
          sample(12000, 3200, 1), // run 2 end
        ],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, prefill_tokens_live: 3200, prefill_tokens_expected: 16000, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, true);
    const gapLineStrokes = rec.strokes.filter((s) => s.alpha === 1 && s.path.filter((p) => p[0] === 'L').length === 1 && s.path[0][0] === 'M' && s.path[0][1] > 40);
    assert.equal(gapLineStrokes.length, 2, `idle gap splits live prefill into 2 disjoint line segments, got ${gapLineStrokes.length}`);
    assert.equal(dash9.series.pre[3], 0, 'idle sample stays 0');
    assert.equal(dash9.series.pre[4], 0, 'idle sample stays 0');

    // 9F. Edge cases: dt <= 0, counter reset / drop, server restart, NaN/Infinity never produce NaN/Infinity or bogus spikes
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [
          sample(0, 0, 0),
          sample(2000, 2000, 1),   // 1000 tok/s
          sample(2000, 99999, 1),  // dt === 0 -> ignored
          sample(1000, 99999, 1),  // dt < 0 -> ignored
          sample(4000, 500, 1),    // counter drop (concurrent prefill finished): keeps 1000 tok/s, no spike
          [t0 + 6000, 0, NaN, 1, 0, 1, 0, 80, 16 * 1024, 12e9, 1e9, 1400],
          [t0 + 8000, 0, Infinity, 1, 0, 1, 0, 80, 16 * 1024, 12e9, 1e9, 1400],
        ],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, true);
    assert.ok([...dash9.series.pre].every((v) => Number.isFinite(v) && v >= 0 && v <= 1000.001), `no NaN/Infinity/spike in series.pre: ${dash9.series.pre}`);
    assert.ok(rec.coords.every(Number.isFinite), 'all canvas coordinates remain finite under adversarial samples');

    // Server restart resets preRun and breaks runs cleanly
    dash9.update({
      history: {
        started_ms: t0 + 9_000, // new process!
        fields: FIELDS,
        samples: [sample(10000, 4096, 1)],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, false);
    assert.equal(dash9.series.pre.at(-1), 0, 'first sample after server restart resets prefill run without bogus delta spike');

    // 9G. Window switching (5m -> 1m) trims old live prefill samples and restores empty state cleanly
    dash9.update({
      history: {
        started_ms: t0 - 300_000,
        fields: FIELDS,
        samples: [
          sample(-122_000, 0, 0),
          sample(-120_000, 2048, 1),
          sample(-118_000, 4096, 1),
          sample(0, 0, 0),
        ],
      },
      gauges: { requests_running: 0, requests_prefilling: 0, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, true);
    assert.equal(rec.texts.includes('No request finished in this window yet'), false, 'historical prefill 2m ago is visible in 5m window');
    d9.getElementById('dashWindow').value = '60';
    dash9.trim(t0);
    dash9.drawAll();
    assert.ok(rec.texts.includes('No request finished in this window yet'), 'shrinking window to 1m trims 2m-old prefill and shows empty state');
    assert.equal(d9.getElementById('dashCPreLegend').hidden, true);
    assert.equal(d9.getElementById('dashCmPreSub').textContent, 'live & finished requests');

    // 9H. Review P1/P2 regressions: keyboard vs pointer tie-breaking, post-restart empty samples,
    //     lastRates reset on restart/full, concurrency-change overwrite guard, and navT deduplication.
    d9.getElementById('dashWindow').value = '300';

    // P1.1: Keyboard hover on a live point near a finished dot (within 6px horizontally) picks by X (not Y),
    //       while pointer hover only uses 2D tie-breaking when BOTH points are <= 6px from cursor.
    //       Also verifies P2.2: two finished requests with identical t_ms deduplicate to 1 navT stop.
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [
          sample(0, 0, 0),
          sample(2000, 4000, 1), // live point at t0 + 2s: 2,000 tok/s (top of 2k scale)
        ],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {},
      requests: [
        // Two finished requests at identical t0 + 5s (~3.5px right of live point on 300s/352px plot), 1,000 tok/s (vertical center!)
        { request_id: 71, model: 'org/m', t_ms: t0 + 5000, prompt_tokens: 2000, cached_tokens: 0, prefill_seconds: 2, generated_tokens: 5, decode_seconds: 1, outcome: 'ok' },
        { request_id: 72, model: 'org/m', t_ms: t0 + 5000, prompt_tokens: 2000, cached_tokens: 0, prefill_seconds: 2, generated_tokens: 5, decode_seconds: 1, outcome: 'ok' },
      ],
      sessions: [],
    }, true);
    assert.equal(dash9.charts['c-cpre'].len, 2, 'P2.2: duplicate finished timestamps collapse into a single navT stop');
    const liveX = dash9.charts['c-cpre'].xAt(0);
    const finX = dash9.charts['c-cpre'].xAt(1);
    assert.ok(finX - liveX > 0 && finX - liveX <= 6, `live and finished points sit within 6px horizontally (${finX - liveX}px)`);
    // Keyboard hover landed on liveX (y = vertical center, right on finished dot's Y!): must STILL pick live point!
    dash9.hover['c-cpre'] = { x: liveX, y: dash9.charts['c-cpre'].y, key: true };
    dash9.drawAll();
    assert.match(dash9.tip.textContent, /Live prompt speed.*2,000 tokens\/s/, `P1.1: keyboard scrub on live point must not be stolen by nearby finished dot (${dash9.tip.textContent})`);
    // Pointer hover with BOTH <= 6px horizontally uses 2D distance: near top Y picks live (2k), near center Y picks finished (1k)
    dash9.hover['c-cpre'] = { x: (liveX + finX) / 2, y: 12 };
    dash9.drawAll();
    assert.match(dash9.tip.textContent, /Live prompt speed.*2,000 tokens\/s/, `P1.1: pointer hover near live Y selects live point (${dash9.tip.textContent})`);
    dash9.hover['c-cpre'] = { x: (liveX + finX) / 2, y: dash9.charts['c-cpre'].y };
    dash9.drawAll();
    assert.match(dash9.tip.textContent, /Prompt speed.*1,000 tokens\/s/, `P1.1: pointer hover near finished Y selects finished dot (${dash9.tip.textContent})`);
    // Pointer hover where live is 8px away (> 6px) and finished is 4px away (<= 6px): must pick closer X (finished), even at top Y!
    dash9.hover['c-cpre'] = { x: finX + 4, y: 12 };
    dash9.drawAll();
    assert.match(dash9.tip.textContent, /Prompt speed.*1,000 tokens\/s/, `P1.1: pointer hover with >6px horizontal separation picks closer X (${dash9.tip.textContent})`);
    delete dash9.hover['c-cpre'];

    // P1.2: Post-restart poll with empty history.samples must NOT mutate previous process's series.pre[last],
    //       and must clamp livePrefillPoint at/past started_ms (never left of the restart marker).
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [sample(0, 0, 0), sample(2000, 2000, 1), sample(4000, 4000, 1)],
      },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, true);
    assert.equal(dash9.series.pre.at(-1), 1000, 'pre-restart last sample is 1000 tok/s');
    const preRestartIdx = dash9.series.pre.length - 1;
    dash9.update({
      history: { started_ms: t0 + 9_000, fields: FIELDS, samples: [] },
      gauges: { requests_running: 1, requests_prefilling: 1, prefill_tokens_live: 3000, prefill_tokens_expected: 16000, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [],
      sessions: [{ request_id: 2, model: 'org/m', phase: 'prefill', context_length: 32768, prefill: { total: 16000, cache: 0, processed: 3000, time_ms: 2000 } }],
    }, false);
    assert.equal(dash9.series.pre[preRestartIdx], 1000, 'P1.2: post-restart empty poll must not overwrite old process sample');
    assert.equal(d9.getElementById('dashTPre').textContent, '1,500 tok/s', 'tile shows new process live session rate');
    assert.equal(dash9.charts['c-cpre'].len, 3, '2 pre-restart live points + 1 post-restart fallback point');
    const lastLiveX = dash9.charts['c-cpre'].xAt(2);
    const oldLiveX = dash9.charts['c-cpre'].xAt(1);
    assert.ok(lastLiveX > oldLiveX, `P1.2: post-restart fallback plots strictly right of old process sample (${lastLiveX} > ${oldLiveX})`);
    dash9.hover['c-cpre'] = { x: lastLiveX, y: dash9.charts['c-cpre'].y, key: true };
    dash9.drawAll();
    assert.match(dash9.tip.textContent, /Live prompt speed.*1,500 tokens\/s/, `P1.2: post-restart fallback point renders 1,500 tok/s (${dash9.tip.textContent})`);
    delete dash9.hover['c-cpre'];

    // P1.3: Reset lastRates on forgetProcess() (restart) and full refresh so stale pre/gen never leak when samples are empty.
    dash9.update({
      history: { started_ms: t0 + 20_000, fields: FIELDS, samples: [] }, // another restart, empty samples, no session rate
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, false);
    assert.equal(d9.getElementById('dashTPre').textContent, '-', 'P1.3: restart with empty samples resets lastRates.pre');
    assert.equal(d9.getElementById('dashCardPillPrefill').textContent, 'Idle');
    dash9.update({
      history: { started_ms: t0 + 20_000, fields: FIELDS, samples: [sample(22000, 0, 0), sample(24000, 2000, 1)] },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, false);
    assert.equal(d9.getElementById('dashTPre').textContent, '1,000 tok/s');
    dash9.update({
      history: { started_ms: t0 + 20_000, fields: FIELDS, samples: [] },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [], sessions: [],
    }, true);
    assert.equal(d9.getElementById('dashTPre').textContent, '-', 'P1.3: full refresh with empty samples resets lastRates.pre');

    // P1.4: Concurrency-change overwrite guard on empty-sample poll preserves historical series.pre[last].
    dash9.update({
      history: {
        started_ms: t0 - 60_000,
        fields: FIELDS,
        samples: [sample(0, 0, 0), sample(2000, 2000, 1)], // pref = 1, rate = 1000
      },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [],
      sessions: [{ request_id: 1, model: 'org/m', phase: 'prefill', context_length: 32768, prefill: { total: 16000, cache: 0, processed: 2000, time_ms: 2000 } }],
    }, true);
    assert.equal(dash9.series.pre.at(-1), 1000);
    // Empty-sample poll where a 2nd concurrent prefill started (requests_prefilling: 2, sesPre: 1800)
    dash9.update({
      history: { started_ms: t0 - 60_000, fields: FIELDS, samples: [] },
      gauges: { requests_running: 2, requests_prefilling: 2, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [],
      sessions: [
        { request_id: 1, model: 'org/m', phase: 'prefill', context_length: 32768, prefill: { total: 16000, cache: 0, processed: 2000, time_ms: 2000 } },
        { request_id: 2, model: 'org/m', phase: 'prefill', context_length: 32768, prefill: { total: 16000, cache: 0, processed: 1600, time_ms: 2000 } },
      ],
    }, false);
    assert.equal(dash9.series.pre.at(-1), 1000, 'P1.4: concurrency change on empty poll must not overwrite 1-request historical sample with 2-request sum');
    assert.equal(d9.getElementById('dashTPre').textContent, '1,800 tok/s', 'live tile still reflects current 2-request sum');
    // Same-concurrency empty-sample poll when series.pre[last] is already non-zero also preserves historical sample
    dash9.update({
      history: { started_ms: t0 - 60_000, fields: FIELDS, samples: [] },
      gauges: { requests_running: 1, requests_prefilling: 1, memory_mb: 16 * 1024 },
      counters: {}, histograms: {}, requests: [],
      sessions: [{ request_id: 1, model: 'org/m', phase: 'prefill', context_length: 32768, prefill: { total: 16000, cache: 0, processed: 2400, time_ms: 2000 } }],
    }, false);
    assert.equal(dash9.series.pre.at(-1), 1000, 'P1.4: non-zero historical sample is not overwritten on empty-sample poll');
  }

  // Flush any remaining cancel timers harmlessly
  for (const t of timers) if (!t.cleared && t.ms === 2000) t.fn();

  console.log('Web UI dashboard cards: passed');
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
