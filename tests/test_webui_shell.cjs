// sushi-test: tier=hermetic needs=node,playwright
// The page's shell in a real headless browser against a stubbed server: the top bar and the phone layout, the Compact and
// Advanced switch, the shared page frame, the dashboard's offline and metrics-off states, the chat composer and drawers.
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
const PHONE = { width: 390, height: 844 };

function makeServer({ metrics = 200, loaded = true, down = false, apiKey = null, adminKey = null } = {}) {
  const calls = [];
  const state = { loaded };
  const adminPaths = new Set([
    '/v1/settings', '/v1/prefix-cache', '/v1/prefix-cache/clear',
    '/v1/downloads', '/v1/downloads/cancel', '/v1/downloads/settings',
    '/v1/load-model', '/v1/unload-model', '/v1/models/rescan', '/v1/models/delete',
    '/v1/models/loop/download', '/v1/models/loop/check',
    '/v1/slots/cancel', '/metrics/enable', '/v1/tools', '/v1/update',
  ]);
  const isAdminPath = (p) => adminPaths.has(p) || p.startsWith('/api/board/');
  const json = (body, status = 200) => ({ status, contentType: 'application/json', body: JSON.stringify(body) });
  async function handle(route) {
    const request = route.request(), url = new URL(request.url()), p = url.pathname;
    if (/^\/(chat|dashboard|models|settings|downloads|board)?$/.test(p)) return route.fulfill({ status: 200, contentType: 'text/html; charset=utf-8', body: html });
    calls.push({ path: p, method: request.method() });
    if (adminKey && isAdminPath(p) && request.headers().authorization !== `Bearer ${adminKey}`) return route.fulfill(json({ error: { message: 'bad admin key' } }, 401));
    if (apiKey && request.headers().authorization !== `Bearer ${apiKey}` && (!adminKey || request.headers().authorization !== `Bearer ${adminKey}`)) return route.fulfill(json({ error: { message: 'bad key' } }, 401));
    if (down) return route.abort();
    switch (p) {
      case '/v1/models': if (state.modelsReply) return route.fulfill(state.modelsReply); return route.fulfill(json({ data: [{ id: 'Chat-A', state: state.loaded ? 'ready' : 'unloaded', loaded: state.loaded, capabilities: ['chat'], context_length: 8192, bytes_on_disk: 2 ** 30, input_modalities: ['text'] }] }));
      case '/v1/load-model': if (state.loadReply) return route.fulfill(state.loadReply); state.loaded = true; return route.fulfill(json({ ok: true }));
      case '/props': return route.fulfill(json({ settings: { version: '9.9.9', mtp: {}, prefix_cache: {} }, memory: { available_bytes: 5e9, total_bytes: 128 * 2 ** 30 }, batching: {} }));
      case '/v1/tools': return route.fulfill(json({ edit_default: false }));
      case '/v1/settings': return route.fulfill(json({ file: '/h/f.json', model_keys: [], applies: 'x', server: { models_dir: { default: '/d', boot_roots: ['/m'], file: null, flag: '', locked: false }, prefix_cache_disk_gb: { file: null, locked: false, effective_bytes: 2 ** 30 } }, models: [] }));
      case '/v1/prefix-cache': return route.fulfill(json({ root: '/c', volume: null, total_bytes: 0, namespaces: [] }));
      case '/v1/downloads': return route.fulfill(json({ ram_bytes: 64 * 2 ** 30, ram_gb: 64, dest: { path: '/m', source: 'default', locked: false, volume: 'Disk', free_bytes: 2 ** 40, total_bytes: 2 ** 41 }, catalog: 'ready', refreshing: false, packs: [{ repo: 'beamster/A-Sushi-2bpw', name: 'a', tag: '2bpw', size_bytes: 2 ** 34, tier_gb: 48, fits: true, recommended: true, installed: false, path: null, partial_bytes: null, update: null, launch: null }], jobs: [] }));
      case '/metrics.json': return metrics === 200 ? route.fulfill(json({ counters: {}, gauges: {}, histograms: {}, sessions: [] })) : route.fulfill(json({ error: { message: 'off' } }, metrics));
      case '/metrics/enable': return route.fulfill(json({ metrics: true }));
      case '/api/board/messages': return route.fulfill(json({ head: 1, messages: [{ seq: 1, agent: 'alice', ts_ms: Date.now(), text: 'hello @user' }] }));
      case '/api/board/wait': await new Promise((r) => setTimeout(r, 400)); return route.fulfill(json({ head: 1, timed_out: true, cancelled: false, messages: [] }));
      case '/api/board/workers': return route.fulfill(json({ workers: [{ worker_id: 'w1', name: 'alice', flavor: 'omp', pid: 123, state: 'idle', turns: 1, tool_calls: 2 }] }));
      case '/api/board/post': return route.fulfill(json({ seq: 2, head: 2, ts_ms: Date.now(), steered: 0, woken: 1, failed: 0 }));
      case '/api/board/clear': return route.fulfill(json({ cleared: true, head: 0, dropped: 1 }));
      default: return route.fulfill(json({}, 404));
    }
  }
  return { handle, calls, state };
}

async function open(browser, server, urlPath, { viewport = { width: 1440, height: 900 }, mode = 'compact', scheme = 'dark', clock = false, storage = {}, platform = null } = {}) {
  const context = await browser.newContext({ viewport, colorScheme: scheme });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.route(`${ORIGIN}/**`, server.handle);
  await page.addInitScript(([m, seed]) => {
    if (sessionStorage.getItem('__seeded')) return;
    sessionStorage.setItem('__seeded', '1');
    try { localStorage.setItem('sushi-ui-mode', m); for (const [k, v] of Object.entries(seed)) localStorage.setItem(k, v); } catch { /* storage off */ }
  }, [mode, storage]);
  if (platform) await page.addInitScript((p) => Object.defineProperty(Navigator.prototype, 'platform', { get: () => p }), platform);
  if (clock) await page.clock.install();
  await page.goto(`${ORIGIN}${urlPath}`);
  return { page, context, errors };
}

async function main() {
  const playwright = loadPlaywright();
  if (!playwright) { console.log('Web UI shell: skipped (Playwright is not installed)'); return; }
  let browser;
  try { browser = await playwright.chromium.launch(); } catch (error) {
    console.log(`Web UI shell: skipped (no Chromium: ${String(error.message).split('\n')[0]})`);
    return;
  }
  try {
    {
      // The phone: nothing scrolls sideways on any tab, and the More menu holds the view and theme switches.
      const server = makeServer();
      for (const view of ['/chat', '/dashboard', '/models', '/settings', '/downloads', '/board']) {
        const { page, context } = await open(browser, server, view, { viewport: PHONE, mode: 'advanced' });
        await page.waitForTimeout(500);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390, `${view} fits 390 px`);
        assert.equal(await page.isVisible('#serverDotLight'), true, 'the status dot stays');
        await context.close();
      }
      const { page, context } = await open(browser, server, '/chat', { viewport: PHONE });
      assert.equal(await page.isVisible('#modeToggle'), false, 'the segmented switch lives in the menu on a phone');
      await page.click('#moreButton');
      await page.click('#themeMenu [data-theme-mode="day"]');
      assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'day');
      await page.click('#modeToggleMenu [data-mode="advanced"]');
      assert.equal(await page.evaluate(() => document.body.dataset.mode), 'advanced');
      await context.close();
    }

    {
      // One switch for the view: it names the current mode, and both Compact and Advanced reach every tab.
      const server = makeServer();
      const { page, context } = await open(browser, server, '/models');
      assert.equal(await page.getAttribute('#modeToggle [data-mode="compact"]', 'aria-pressed'), 'true');
      await page.click('#modeToggle [data-mode="advanced"]');
      assert.equal(await page.getAttribute('#modeToggle [data-mode="advanced"]', 'aria-pressed'), 'true');
      assert.equal(await page.getAttribute('#modeToggle [data-mode="compact"]', 'aria-pressed'), 'false');
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-ui-mode')), 'advanced');
      await page.click('#navChat');
      assert.equal(await page.isVisible('#modeToggle'), true, 'the switch shows on every tab');
      await page.waitForSelector('#perfStatus', { state: 'visible', timeout: 3000 });
      await page.click('#modeToggle [data-mode="compact"]');
      await page.waitForSelector('#perfStatus', { state: 'hidden', timeout: 3000 });
      assert.match(await page.getAttribute('meta[name="theme-color"]', 'content'), /^#|^rgb/);
      await context.close();
    }

    for (const viewport of [{ width: 1440, height: 900 }, { width: 2000, height: 1050 }]) {
      // Heading and content share one left edge on the tabs that use the page frame.
      const server = makeServer();
      for (const view of ['/dashboard', '/models', '/settings', '/downloads', '/board']) {
        const { page, context } = await open(browser, server, view, { viewport });
        await page.waitForSelector(`#${{ '/dashboard': 'dashPanel', '/models': 'modelsPanel', '/settings': 'settingsPanel', '/downloads': 'modelsPanel', '/board': 'boardPanel' }[view]} .page-head h1`);
        await page.waitForTimeout(400);
        const edges = await page.evaluate(() => {
          const panel = [...document.querySelectorAll('.panel')].find((p) => !p.hidden);
          const h1 = panel.querySelector('h1').getBoundingClientRect().left;
          const card = [...panel.querySelectorAll('.card')].find((c) => c.offsetParent !== null).getBoundingClientRect().left;
          return { h1, card };
        });
        assert.ok(Math.abs(edges.h1 - edges.card) <= 1, `${view} at ${viewport.width}: heading ${edges.h1} and first card ${edges.card} share an edge`);
        await context.close();
      }
    }

    {
      // The type scale: the sizes on screen are the seven of the design system (plus chat markdown headings).
      const allowed = new Set([11, 12, 13, 15, 17, 22, 28]);
      const server = makeServer();
      for (const [view, mode] of [['/chat', 'advanced'], ['/dashboard', 'advanced'], ['/dashboard', 'compact'], ['/models', 'advanced'], ['/settings', 'advanced'], ['/downloads', 'advanced'], ['/board', 'advanced']]) {
        const { page, context } = await open(browser, server, view, { mode });
        await page.waitForTimeout(700);
        const sizes = await page.evaluate(() => {
          const found = new Map();
          for (const e of document.querySelectorAll('body *')) {
            if (!e.offsetParent && getComputedStyle(e).position !== 'fixed') continue;
            if (![...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
            if (e.closest('script, style, dialog:not([open]), [popover]:not(:popover-open)')) continue;
            const size = parseFloat(getComputedStyle(e).fontSize);
            found.set(size, e.className || e.tagName);
          }
          return [...found];
        });
        for (const [size, who] of sizes) assert.ok(allowed.has(size), `${view} ${mode}: ${size}px on ${who}`);
        await context.close();
      }
    }

    {
      // Dashboard states: offline says so, metrics off is an explained card with the way out, Pause is not an error.
      const { page, context } = await open(browser, makeServer({ down: true }), '/dashboard');
      await page.waitForFunction(() => document.getElementById('dashCmState').textContent === 'Offline', null, { timeout: 15000 });
      assert.equal(await page.textContent('#serverDotLabel'), 'Offline');
      await context.close();
    }
    {
      const server = makeServer({ metrics: 503 });
      const { page, context } = await open(browser, server, '/dashboard');
      await page.waitForSelector('#dashEnableMetrics');
      assert.match(await page.textContent('#dashOff'), /not collecting live statistics/);
      assert.equal(await page.isVisible('.tiles-cmp'), false, 'no empty tiles under the explanation');
      assert.equal(await page.isVisible('.cm-strip'), true, 'the strip stays');
      assert.equal(await page.evaluate(() => document.getElementById('dashDot').className.includes('err')), false, 'metrics off is not an error');
      await context.close();
    }
    {
      const { page, context } = await open(browser, makeServer(), '/dashboard');
      await page.waitForFunction(() => /Live/.test(document.getElementById('dashStatus').textContent));
      await page.click('#dashPause');
      assert.match(await page.getAttribute('#dashDot', 'class'), /\boff\b/, 'Paused is a grey dot');
      assert.equal(await page.textContent('#dashStatus'), 'Paused');
      await context.close();
    }
    {
      const { page, context } = await open(browser, makeServer(), '/dashboard', { viewport: PHONE });
      await page.waitForFunction(() => /Live/.test(document.getElementById('dashStatus').textContent));
      const rows = await page.evaluate(() => new Set([...document.querySelectorAll('.tiles-cmp .tile')].map((t) => Math.round(t.getBoundingClientRect().y))).size);
      assert.equal(rows, 3, 'five Compact tiles take three rows on a phone');
      await context.close();
    }

    {
      // The chat on a phone: chips keep their icons, the drawers have a title, a close button and a scrim.
      const { page, context } = await open(browser, makeServer(), '/chat', { viewport: PHONE });
      await page.waitForSelector('#modelSelect option', { state: 'attached' });
      const chips = await page.evaluate(() => [...document.querySelectorAll('.composer-row .chip-toggle')].filter((c) => c.offsetParent).map((c) => ({ id: c.id, w: c.getBoundingClientRect().width, clipped: c.scrollWidth > c.clientWidth })));
      assert.ok(chips.every((c) => !c.clipped && c.w >= 28), `no clipped chip (${JSON.stringify(chips)})`);
      assert.equal(await page.evaluate(() => document.getElementById('composerEffortName').getBoundingClientRect().width > 0), true, 'the effort word always shows');
      assert.equal(await page.evaluate(() => document.querySelector('.composer-note')), null, 'the hint moved into the placeholder');
      await page.click('#rightbarToggle');
      assert.equal(await page.isVisible('#rightbarClose'), true);
      assert.equal(await page.isVisible('#chatScrim'), true);
      assert.equal(await page.evaluate(() => document.activeElement.id), 'rightbarClose', 'focus moves into the drawer');
      await page.click('#rightbarClose');
      assert.equal(await page.evaluate(() => document.activeElement.id), 'rightbarToggle', 'and back to its button');
      await page.click('#sidebarToggle');
      await page.waitForTimeout(300);
      await page.mouse.click(385, 400);
      assert.equal(await page.evaluate(() => document.getElementById('chatPanel').classList.contains('left-open')), false, 'a tap on the scrim closes the drawer');
      await context.close();
    }

    {
      // A model that is not loaded can be loaded from the chat, once.
      const server = makeServer({ loaded: false });
      const { page, context } = await open(browser, server, '/chat');
      await page.waitForSelector('#modelSelect option', { state: 'attached' });
      await page.selectOption('#modelSelect', 'Chat-A');
      await page.waitForSelector('#modelStatus button');
      await page.dblclick('#modelStatus button');
      await page.waitForFunction(() => /Loaded/.test(document.getElementById('toastHost').textContent));
      assert.equal(server.calls.filter((c) => c.path === '/v1/load-model').length, 1);
      await page.waitForFunction(() => !document.querySelector('#modelStatus button'));
      await context.close();
    }

    {
      // The landing view is the Dashboard, and the top bar lists Dashboard, Chat, Models, Settings, each with its icon.
      const { page, context } = await open(browser, makeServer(), '/');
      await page.waitForSelector('#dashPanel:not([hidden])');
      assert.equal(await page.getAttribute('#navDashboard', 'aria-current'), 'page', 'the root shows the Dashboard');
      assert.equal(await page.evaluate(() => document.getElementById('chatPanel').inert), true);
      assert.deepEqual(await page.$$eval('#viewNav a', (links) => links.map((a) => a.textContent)), ['Dashboard', 'Chat', 'Models', 'Settings', 'Board']);
      const shown = (p) => p.$$eval('#viewNav a', (links) => links.map((a) => [a.getAttribute('aria-label'), !!a.querySelector('.nav-i')?.getBoundingClientRect().width, !!a.querySelector('.nav-l')?.getBoundingClientRect().width]));
      assert.deepEqual(await shown(page), [['Dashboard', true, true], ['Chat', true, true], ['Models', true, true], ['Settings', true, true], ['Board', true, true]], 'icon and label on a wide screen');
      await page.click('#navChat');
      assert.equal(new URL(page.url()).pathname, '/chat');
      await page.goBack();
      assert.equal(await page.getAttribute('#navDashboard', 'aria-current'), 'page', 'Back from the chat returns to the Dashboard');
      await context.close();
      const phone = await open(browser, makeServer(), '/', { viewport: PHONE });
      assert.deepEqual(await shown(phone.page), [['Dashboard', true, false], ['Chat', true, false], ['Models', true, false], ['Settings', true, false], ['Board', true, false]], 'same order on a phone, as icons named by their labels');
      await phone.context.close();
    }

    {
      // Cmd+1..5 (Ctrl+1..5 off a Mac) switch Dashboard, Chat, Models, Settings, Board, even from the chat prompt, and each link names its key.
      const { page, context } = await open(browser, makeServer(), '/');
      await page.waitForSelector('#dashPanel:not([hidden])');
      const at = () => new URL(page.url()).pathname;
      await page.keyboard.press('Meta+2');
      assert.equal(at(), '/chat', 'Cmd+2 opens the chat');
      await page.click('#promptInput');
      await page.keyboard.type('half a thought');
      await page.keyboard.press('Meta+3');
      assert.equal(at(), '/models', 'Cmd+3 works while typing in the prompt');
      await page.keyboard.press('Control+4');
      assert.equal(at(), '/settings', 'Ctrl+4 works too');
      await page.keyboard.press('Meta+5');
      assert.equal(at(), '/board', 'Cmd+5 opens the Board');
      await page.keyboard.press('Meta+6');
      assert.equal(at(), '/board', 'Cmd+6 is no tab');
      await page.keyboard.press('Meta+1');
      assert.equal(at(), '/dashboard', 'Cmd+1 returns to the Dashboard');
      await page.keyboard.press('Meta+Shift+2');
      assert.equal(at(), '/dashboard', 'a shifted digit is not a tab switch');
      assert.deepEqual(await page.$$eval('#viewNav a', (links) => links.map((a) => a.getAttribute('aria-keyshortcuts'))), ['Meta+1', 'Meta+2', 'Meta+3', 'Meta+4', 'Meta+5']);
      await page.keyboard.press('Meta+2');
      assert.equal(await page.inputValue('#promptInput'), 'half a thought', 'the prompt survives the tab round trip');
      await context.close();
      const pc = await open(browser, makeServer(), '/', { platform: 'Win32' });
      assert.deepEqual(await pc.page.$$eval('#viewNav a', (links) => links.map((a) => a.getAttribute('aria-keyshortcuts'))), ['Control+1', 'Control+2', 'Control+3', 'Control+4', 'Control+5'], 'off a Mac the links name the key that works');
      await pc.context.close();
      const keyed = await open(browser, makeServer({ apiKey: 'sekret' }), '/chat');
      await keyed.page.waitForSelector('#keyOverlay:not([hidden])');
      await keyed.page.keyboard.press('Meta+1');
      assert.equal(new URL(keyed.page.url()).pathname, '/chat', 'the key overlay keeps the shortcuts from switching the page behind it');
      await keyed.context.close();
    }

    {
      // Board tab: 503 offline & 403 forbidden cards stop polling; XSS-safe @mention rendering; multi-page catch-up & restart reset; tab-switch aborts long-poll.
      for (const [status, expectedTitle] of [[503, 'MCP message board is off'], [403, 'Board access restricted']]) {
        const calls = [];
        const srv = makeServer();
        const baseHandle = srv.handle;
        const customSrv = {
          async handle(route) {
            const p = new URL(route.request().url()).pathname;
            if (p.startsWith('/api/board/')) {
              calls.push(p);
              return route.fulfill({ status, contentType: 'application/json', body: JSON.stringify({ error: { message: `board ${status}` } }) });
            }
            return baseHandle(route);
          },
        };
        const { page, context } = await open(browser, customSrv, '/board');
        await page.waitForSelector('#boardOffline:not([hidden])');
        assert.equal(await page.textContent('#boardOfflineTitle'), expectedTitle);
        assert.equal(await page.isHidden('#boardContent'), true);
        assert.equal(await page.isDisabled('#boardDelivery'), true, `Board ${status} disables #boardDelivery`);
        assert.equal(await page.getAttribute('#boardDelivery', 'aria-expanded'), 'false', `Board ${status} keeps delivery menu closed`);
        const beforeWait = calls.length;
        await page.waitForTimeout(350);
        assert.equal(calls.length, beforeWait, `Board ${status} stops polling instead of retrying`);
        await context.close();
      }

      // Multi-page >100 catch-up, XSS-safe @mention pills, server restart cursor reset, and tab-switch AbortController stop.
      const boardCalls = [];
      let allMsgs = Array.from({ length: 120 }, (_, i) => ({
        seq: i + 1,
        agent: 'alice',
        ts_ms: 1700000000000 + i * 1000,
        text: i === 119 ? '<img src=x onerror="window.__boardXss=1"> ping @bob and @all' : `msg #${i + 1}`,
      }));
      let restarted = false;
      const srv2 = makeServer();
      const baseHandle2 = srv2.handle;
      const liveSrv = {
        async handle(route) {
          const url = new URL(route.request().url());
          const p = url.pathname;
          if (p === '/api/board/messages' || p === '/api/board/wait') {
            boardCalls.push(p + url.search);
            const since = Number(url.searchParams.get('since') || '0');
            const limit = Number(url.searchParams.get('limit') || '20');
            const head = allMsgs.length ? allMsgs[allMsgs.length - 1].seq : 0;
            const slice = allMsgs.filter((m) => m.seq > since).slice(0, limit);
            if (p === '/api/board/wait' && slice.length === 0 && head >= since) {
              await new Promise((r) => setTimeout(r, 400));
              return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head, timed_out: true, cancelled: false, messages: [] }) });
            }
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head, timed_out: false, cancelled: false, messages: slice }) });
          }
          if (p === '/api/board/workers') {
            boardCalls.push(p);
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ workers: [{ worker_id: 'w1', name: 'bob', flavor: 'omp', pid: 42, state: 'idle', turns: 1, tool_calls: 0 }] }) });
          }
          return baseHandle2(route);
        },
      };
      const { page, context } = await open(browser, liveSrv, '/board');
      // Wait for all 120 messages to drain across 2 pages (100 + 20) without skipping #101..#120!
      await page.waitForFunction(() => document.querySelectorAll('#boardFeed .board-msg').length === 120, null, { timeout: 5000 });
      const xssCheck = await page.evaluate(() => ({
        xss: window.__boardXss ?? null,
        imgs: document.querySelectorAll('#boardFeed img').length,
        mentions: [...document.querySelectorAll('#boardFeed .board-msg:last-child .board-mention')].map((n) => n.textContent),
        lastText: document.querySelector('#boardFeed .board-msg:last-child .board-msg-body').textContent,
      }));
      assert.equal(xssCheck.xss, null, 'XSS payload must not execute');
      assert.equal(xssCheck.imgs, 0, 'HTML tags must render as plain text');
      assert.deepEqual(xssCheck.mentions, ['@bob', '@all']);
      assert.ok(xssCheck.lastText.includes('<img src=x'));

      // Simulate server restart (head drops from 120 -> 2): next wait detects head < headSeq and resets cleanly!
      if (!restarted) {
        restarted = true;
        allMsgs = [
          { seq: 1, agent: 'bob', ts_ms: 1700000500000, text: 'after restart 1' },
          { seq: 2, agent: 'bob', ts_ms: 1700000501000, text: 'after restart 2' },
        ];
      }
      await page.waitForFunction(() => document.querySelectorAll('#boardFeed .board-msg').length === 2, null, { timeout: 5000 });
      assert.ok((await page.textContent('#boardFeed')).includes('after restart 2'));

      // Switching away from /board aborts the active long-poll and sends zero further /api/board/* requests.
      await page.click('#navDashboard');
      await page.waitForSelector('#dashPanel:not([hidden])');
      await page.waitForTimeout(100);
      const afterLeave = boardCalls.length;
      await page.waitForTimeout(600);
      assert.equal(boardCalls.length, afterLeave, 'leaving /board stops all /api/board/* polling');
      await context.close();
    }

    {
      // Worker pills: thinking/streaming progress, a crash's exit code and stderr, and the silent post switch.
      const workerCalls = [];
      let postBody = null;
      let postStatus = 200;
      const srv = makeServer();
      const baseHandle = srv.handle;
      const customSrv = {
        async handle(route) {
          const request = route.request();
          const p = new URL(request.url()).pathname;
          if (p === '/api/board/workers') {
            workerCalls.push(p);
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ workers: [
              { worker_id: 'w1', name: 'thinker', flavor: 'omp', pid: 1, state: 'running', turns: 3, tool_calls: 1, thinking_chars: 1200, streaming_chars: 420 },
              { worker_id: 'w2', name: 'streamer', flavor: 'omp', pid: 2, state: 'running', turns: 0, tool_calls: 0, streaming_chars: 420 },
              { worker_id: 'w3', name: 'crasher', flavor: 'omp', pid: 3, state: 'exited', turns: 1, tool_calls: 0, exit_code: 137, stderr_preview: 'killed by SIGKILL' },
              { worker_id: 'w4', name: 'signaled', flavor: 'omp', pid: 4, state: 'exited', turns: 2, tool_calls: 1, exit_code: -9, stderr_preview: 'terminated by SIGKILL' },
            ] }) });
          }
          if (p === '/api/board/workers/w2/log') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                worker_id: 'w2',
                name: 'old-worker',
                state: 'exited',
                turns: 4,
                tool_calls: 5,
                log_path: '/Users/dev/.sushi/logs/workers/old-worker-w2.jsonl',
                head: 0,
                counts: { lifecycle: 0, thinking: 0, assistant: 0, tool: 0, board: 0, usage: 0 },
                entries: [],
              }),
            });
          }
          if (p === '/api/board/workers/abort') {
            const body = request.postDataJSON();
            abortRequests.push(body);
            workerState = body.terminate ? 'exited' : 'idle';
            if (body.terminate) livePayload = null;
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({ ok: true, worker_id: body.worker_id, terminate: !!body.terminate }),
            });
          }
          if (p === '/api/board/post') {
            postBody = request.postDataJSON();
            if (postStatus !== 200) {
              return route.fulfill({ status: postStatus, contentType: 'application/json', body: JSON.stringify({ error: { message: 'board off' } }) });
            }
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ seq: 9, head: 9, ts_ms: Date.now(), steered: 0, woken: 1, failed: 0 }) });
          }
          return baseHandle(route);
        },
      };
      const { page, context } = await open(browser, customSrv, '/board', { clock: true });
      await page.waitForSelector('#boardWorkers .bw-row');
      const rows = await page.evaluate(() => [...document.querySelectorAll('#boardWorkers .bw-row')].map((tr) => ({
        title: tr.querySelector('.bw-worker-btn')?.title || '',
        activity: tr.querySelector('td[data-col="activity"]')?.textContent || '',
        pauses: tr.querySelectorAll('td[data-col="actions"] button[data-action="pause"]').length,
        deletes: tr.querySelectorAll('td[data-col="actions"] button[data-action="delete"]').length,
        avatars: tr.querySelectorAll('[data-ui="pixel-avatar"] svg').length,
      })));
      assert.equal(rows.every((r) => r.avatars === 1), true, 'every worker row renders a 64x64@2x PixelAvatar SVG');
      assert.match(rows[2].title, /exit 137/);
      assert.match(rows[2].title, /killed by SIGKILL/, `stderr preview is in the tooltip (${rows[2].title})`);
      assert.match(rows[3].title, /signal 9/);
      assert.doesNotMatch(rows[3].title, /exit -9/);
      assert.match(rows[3].title, /terminated by SIGKILL/);
      assert.ok(rows[0].activity.includes('streaming 420 ch'), `an answer streaming after thinking shows the stream count (${rows[0].activity})`);
      assert.ok(!rows[0].activity.includes('thinking 1.2k ch'), `streaming takes precedence while thinking_chars stays set (${rows[0].activity})`);
      assert.ok(rows[1].activity.includes('streaming 420 ch'), `streaming progress shows in table activity (${rows[1].activity})`);
      assert.ok(rows[2].activity.includes('exited · exit 137'), `the crash exit code shows in the table state pill (${rows[2].activity})`);
      assert.ok(rows[3].activity.includes('exited · signal 9'), `signal death renders signal N in table state pill (${rows[3].activity})`);
      assert.ok(!rows[3].activity.includes('exit -9'), `signal death must not render exit -9 in table state pill (${rows[3].activity})`);
      assert.equal(rows.reduce((n, r) => n + r.pauses, 0), 2, 'active workers offer Pause in table view');
      assert.equal(rows.reduce((n, r) => n + r.deletes, 0), 2, 'ended workers offer Delete in table view');

      const before = workerCalls.length;
      await page.clock.runFor(4500);
      await page.waitForTimeout(300);
      assert.ok(workerCalls.length > before, `the worker strip polls on its own timer (${before} -> ${workerCalls.length})`);

      await page.click('#navDashboard');
      await page.waitForTimeout(150);
      const afterLeave = workerCalls.length;
      await page.clock.runFor(5000);
      await page.waitForTimeout(300);
      assert.equal(workerCalls.length, afterLeave, 'the worker timer is cleared when the board tab is left');

      await page.click('#navBoard');
      await page.waitForSelector('#boardDelivery');
      assert.equal(await page.evaluate(() => document.getElementById('boardDelivery').tagName), 'BUTTON', '#boardDelivery is a custom menu button, not a native select');
      assert.equal(await page.getAttribute('#boardDelivery', 'aria-haspopup'), 'listbox');
      assert.equal(await page.getAttribute('#boardDelivery', 'aria-expanded'), 'false');
      assert.equal(await page.isVisible('#boardDeliveryMenu'), false, 'delivery menu starts closed');
      assert.deepEqual(
        await page.$$eval('#boardDeliveryMenu [role="option"]', (opts) => opts.map((o) => [o.dataset.value, o.querySelector('.board-delivery-opt-name')?.textContent])),
        [['auto', 'Auto'], ['steer', 'Steer'], ['follow_up', 'Follow-up'], ['none', 'Silent (no wake)']],
        'delivery menu exposes auto, steer, follow_up, and none',
      );
      const triggerMetrics = await page.evaluate(() => {
        const trigger = document.getElementById('boardDelivery');
        const send = document.getElementById('boardSend');
        const tr = trigger.getBoundingClientRect();
        const sr = send.getBoundingClientRect();
        const cs = getComputedStyle(trigger);
        return {
          heightDiff: Math.abs(tr.height - sr.height),
          bottomDiff: Math.abs(tr.bottom - sr.bottom),
          bgImage: cs.backgroundImage,
          svgCount: trigger.querySelectorAll('svg').length,
        };
      });
      assert.ok(triggerMetrics.heightDiff <= 1, `delivery trigger height matches Post button (diff=${triggerMetrics.heightDiff})`);
      assert.ok(triggerMetrics.bottomDiff <= 1, `delivery trigger aligns with Post button (diff=${triggerMetrics.bottomDiff})`);
      assert.equal(triggerMetrics.bgImage, 'none', 'delivery trigger has no CSS linear-gradient arrow (zero double arrows)');
      assert.equal(triggerMetrics.svgCount, 1, 'delivery trigger renders exactly one SVG chevron');

      const pickDelivery = async (val) => {
        await page.click('#boardDelivery');
        await page.waitForSelector('#boardDeliveryMenu:not([hidden])');
        assert.equal(await page.getAttribute('#boardDelivery', 'aria-expanded'), 'true');
        const geom = await page.evaluate(() => {
          const t = document.getElementById('boardDelivery').getBoundingClientRect();
          const m = document.getElementById('boardDeliveryMenu').getBoundingClientRect();
          return { menuBottom: m.bottom, triggerTop: t.top, menuRight: m.right, triggerRight: t.right };
        });
        assert.ok(geom.menuBottom <= geom.triggerTop, `delivery menu opens upward above trigger (${geom.menuBottom} <= ${geom.triggerTop})`);
        assert.ok(Math.abs(geom.menuRight - geom.triggerRight) <= 2, `delivery menu right-aligns to trigger (${geom.menuRight} vs ${geom.triggerRight})`);
        await page.click(`#boardDeliveryMenu [role="option"][data-value="${val}"]`);
        assert.equal(await page.isVisible('#boardDeliveryMenu'), false, 'selecting an option closes delivery menu');
        assert.equal(await page.getAttribute('#boardDelivery', 'aria-expanded'), 'false');
      };

      await pickDelivery('none');
      assert.equal(await page.textContent('#boardDeliveryLabel'), 'Silent', 'none mode shows compact Silent label on trigger');
      assert.equal(await page.getAttribute('#boardDeliveryMenu [data-value="none"]', 'aria-selected'), 'true');
      await page.fill('#boardInput', 'silent hello');
      await page.click('#boardSend');
      await page.waitForTimeout(300);
      assert.deepEqual(postBody, { agent: 'user', text: 'silent hello', notify: false }, 'none delivery sends notify: false');

      await pickDelivery('follow_up');
      assert.equal(await page.textContent('#boardDeliveryLabel'), 'Follow-up');
      await page.fill('#boardInput', 'follow up hello');
      await page.click('#boardSend');
      await page.waitForTimeout(300);
      assert.deepEqual(postBody, { agent: 'user', text: 'follow up hello', delivery: 'follow_up' }, 'follow_up delivery sends delivery: follow_up');

      await pickDelivery('steer');
      assert.equal(await page.textContent('#boardDeliveryLabel'), 'Steer');
      await page.fill('#boardInput', 'steer hello');
      await page.click('#boardSend');
      await page.waitForTimeout(300);
      assert.deepEqual(postBody, { agent: 'user', text: 'steer hello', delivery: 'steer' }, 'steer delivery sends delivery: steer');

      // Keyboard navigation: ArrowUp/ArrowDown + Enter selects Auto, Escape & outside click close cleanly.
      await page.focus('#boardDelivery');
      await page.keyboard.press('Enter');
      await page.waitForSelector('#boardDeliveryMenu:not([hidden])');
      await page.keyboard.press('Escape');
      assert.equal(await page.isVisible('#boardDeliveryMenu'), false, 'Escape closes delivery menu');
      assert.equal(await page.evaluate(() => document.activeElement?.id), 'boardDelivery', 'Escape returns focus to trigger');

      await page.click('#boardDelivery');
      await page.waitForSelector('#boardDeliveryMenu:not([hidden])');
      await page.click('#boardInput');
      assert.equal(await page.isVisible('#boardDeliveryMenu'), false, 'clicking outside closes delivery menu');

      await page.focus('#boardDelivery');
      await page.keyboard.press('ArrowDown');
      await page.waitForSelector('#boardDeliveryMenu:not([hidden])');
      await page.keyboard.press('ArrowUp');
      await page.keyboard.press('Enter');
      assert.equal(await page.isVisible('#boardDeliveryMenu'), false, 'Enter selects focused option and closes menu');
      assert.equal(await page.textContent('#boardDeliveryLabel'), 'Auto', 'ArrowUp from Steer selected Auto');
      await page.fill('#boardInput', 'loud hello');
      await page.click('#boardSend');
      await page.waitForTimeout(300);
      assert.deepEqual(postBody, { agent: 'user', text: 'loud hello' }, 'auto delivery omits delivery and notify');

      // Tab switch closes an open delivery menu.
      await page.click('#boardDelivery');
      await page.waitForSelector('#boardDeliveryMenu:not([hidden])');
      await page.click('#navDashboard');
      await page.waitForTimeout(100);
      assert.equal(await page.getAttribute('#boardDelivery', 'aria-expanded'), 'false', 'switching tabs closes delivery menu');

      // 503 on POST /api/board/post transitions offline, keeps #boardSend disabled, and does not steal focus.
      await page.click('#navBoard');
      await page.waitForSelector('#boardSend:not([disabled])');
      postStatus = 503;
      await page.fill('#boardInput', 'offline trigger');
      await page.click('#boardSend');
      await page.waitForSelector('#boardOffline:not([hidden])');
      assert.equal(await page.evaluate(() => document.getElementById('boardSend').disabled), true, '503 on board post keeps #boardSend disabled while offline');
      assert.equal(await page.evaluate(() => document.activeElement?.id !== 'boardInput'), true, 'offline transition does not refocus #boardInput');

      // Offline -> online recovery via #boardRetry re-enables #boardSend and clears the offline card.
      postStatus = 200;
      await page.click('#boardRetry');
      await page.waitForSelector('#boardContent:not([hidden])');
      assert.equal(await page.evaluate(() => document.getElementById('boardOffline').hidden), true, 'offline -> online recovery hides #boardOffline');
      assert.equal(await page.evaluate(() => document.getElementById('boardSend').disabled), false, 'offline -> online recovery re-enables #boardSend');
      assert.equal(await page.evaluate(() => document.getElementById('boardClear').disabled), false, 'offline -> online recovery re-enables #boardClear');
      assert.equal(await page.evaluate(() => document.getElementById('boardSessionSend').disabled), false, 'offline -> online recovery re-enables #boardSessionSend');
      assert.equal(await page.evaluate(() => document.getElementById('boardSessionStop').disabled), false, 'offline -> online recovery re-enables #boardSessionStop');
      await context.close();
    }

    {
      // A mid-session 401 on the long poll hands the page back to the key overlay, stops the worker timer,
      // and aborts any in-flight /api/board/workers fetch without stale re-render.
      const workerCalls = [];
      let locked = false;
      let waitRelease = null;
      let workerInFlightResolve = null;
      const workerInFlight = new Promise((r) => { workerInFlightResolve = r; });
      let staleWorkerRelease = null;
      const staleWorkerGate = new Promise((r) => { staleWorkerRelease = r; });
      const srv = makeServer();
      const baseHandle = srv.handle;
      const customSrv = {
        async handle(route) {
          const p = new URL(route.request().url()).pathname;
          if (p === '/api/board/workers') {
            workerCalls.push(p);
            if (workerCalls.length === 1) {
              return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ workers: [
                { worker_id: 'w1', name: 'alice', flavor: 'omp', pid: 123, state: 'idle', turns: 1, tool_calls: 2 },
              ] }) });
            }
            workerInFlightResolve();
            await staleWorkerGate;
            try {
              await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ workers: [
                { worker_id: 'w99', name: 'stale-ghost', flavor: 'omp', pid: 999, state: 'running', turns: 9, tool_calls: 9 },
              ] }) });
            } catch {}
            return;
          }
          if (p === '/api/board/wait') {
            await new Promise((r) => { waitRelease = r; });
            return route.fulfill({ status: 401, contentType: 'application/json', body: JSON.stringify({ error: { message: 'locked' } }) });
          }
          if (locked && !/^\/(chat|dashboard|models|settings|downloads|board)?$/.test(p)) {
            return route.fulfill({ status: 401, contentType: 'application/json', body: JSON.stringify({ error: { message: 'locked' } }) });
          }
          return baseHandle(route);
        },
      };
      const { page, context, errors } = await open(browser, customSrv, '/board', { clock: true });
      const abortedWorkerUrls = [];
      page.on('requestfailed', (req) => {
        if (new URL(req.url()).pathname === '/api/board/workers') abortedWorkerUrls.push(req.url());
      });
      await page.waitForSelector('#boardWorkers .bw-row');
      // Advance clock so the 4s worker poll fires while /api/board/wait is still pending.
      await page.clock.runFor(4100);
      await workerInFlight;
      assert.equal(workerCalls.length, 2, 'the 4s worker poll is in flight');
      // Now lock the server and resolve /api/board/wait with 401 while the worker fetch is in flight.
      locked = true;
      waitRelease();
      await page.waitForFunction(() => document.getElementById('boardStatusLabel').textContent === 'Locked', null, { timeout: 5000 });
      await page.waitForSelector('#keyOverlay:not([hidden])');
      // Release the stale worker response and confirm the in-flight request was aborted and never re-rendered.
      staleWorkerRelease();
      await page.clock.runFor(4500);
      assert.ok(abortedWorkerUrls.length >= 1, 'mid-session 401 aborts the in-flight /api/board/workers fetch');
      assert.equal(workerCalls.length, 2, 'a 401 on /api/board/wait stops the worker timer');
      const workersText = await page.textContent('#boardWorkers');
      assert.ok(workersText.includes('@alice'), `initial worker remains visible (${workersText})`);
      assert.ok(!workersText.includes('stale-ghost'), `aborted worker fetch must not re-render stale workers (${workersText})`);
      assert.equal(await page.isVisible('#keyOverlay'), true, 'key overlay remains visible after 401');
      assert.deepEqual(errors, [], 'no uncaught errors from aborting in-flight worker fetch');
      await context.close();
    }

    {
      // Board Clear button: inline Yes / Cancel confirmation bar (Cancel does nothing; Yes posts /api/board/clear,
      // aborts any in-flight pre-clear /api/board/wait, clears feed, and restarts loop so post-clear #1 renders).
      let clearCalls = 0;
      let capturePreClearWait = false;
      let preClearWaitInFlightResolve = null;
      const preClearWaitInFlight = new Promise((r) => { preClearWaitInFlightResolve = r; });
      let releasePreClearWait = null;
      const preClearWaitGate = new Promise((r) => { releasePreClearWait = r; });
      let boardMsgs = [
        { seq: 1, agent: 'alice', ts_ms: Date.now(), text: 'first message' },
        { seq: 2, agent: 'bob', ts_ms: Date.now(), text: 'second message' },
      ];
      const srv = makeServer();
      const baseHandle = srv.handle;
      const customSrv = {
        async handle(route) {
          const request = route.request();
          const url = new URL(request.url());
          const p = url.pathname;
          if (p === '/api/board/messages') {
            const since = Number(url.searchParams.get('since') || '0');
            const head = boardMsgs.length ? boardMsgs[boardMsgs.length - 1].seq : 0;
            const slice = boardMsgs.filter((m) => m.seq > since);
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head, messages: slice }) });
          }
          if (p === '/api/board/wait') {
            const since = Number(url.searchParams.get('since') || '0');
            if (capturePreClearWait && since === 2 && clearCalls === 0) {
              capturePreClearWait = false;
              preClearWaitInFlightResolve();
              await preClearWaitGate;
              try {
                await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head: 1, timed_out: true, cancelled: false, messages: [] }) });
              } catch {}
              return;
            }
            const sliceNow = boardMsgs.filter((m) => m.seq > since);
            if (sliceNow.length > 0) {
              const head = boardMsgs[boardMsgs.length - 1].seq;
              return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head, timed_out: false, cancelled: false, messages: sliceNow }) });
            }
            await new Promise((r) => setTimeout(r, 150));
            const sliceAfter = boardMsgs.filter((m) => m.seq > since);
            const head = boardMsgs.length ? boardMsgs[boardMsgs.length - 1].seq : 0;
            try {
              await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head, timed_out: sliceAfter.length === 0, cancelled: false, messages: sliceAfter }) });
            } catch {}
            return;
          }
          if (p === '/api/board/clear') {
            assert.equal(request.method(), 'POST', '/api/board/clear must use POST');
            clearCalls += 1;
            const dropped = boardMsgs.length;
            boardMsgs = [];
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ cleared: true, head: 0, dropped }) });
          }
          return baseHandle(route);
        },
      };
      const { page, context, errors } = await open(browser, customSrv, '/board');
      const abortedPreClearWaits = [];
      page.on('requestfailed', (req) => {
        const u = new URL(req.url());
        if (u.pathname === '/api/board/wait' && u.searchParams.get('since') === '2') {
          abortedPreClearWaits.push(req.url());
        }
      });
      await page.waitForFunction(() => document.querySelectorAll('#boardFeed .board-msg').length === 2, null, { timeout: 5000 });
      assert.equal(await page.isHidden('#boardClearConfirm'), true, 'confirmation bar starts hidden');

      // 1. Clicking #boardClear reveals #boardClearConfirm with Yes and Cancel.
      await page.click('#boardClear');
      await page.waitForSelector('#boardClearConfirm:not([hidden])');
      assert.equal(await page.getAttribute('#boardClear', 'aria-expanded'), 'true');
      assert.equal(await page.textContent('#boardClearYes'), 'Yes');
      assert.equal(await page.textContent('#boardClearCancel'), 'Cancel');

      // 2. Clicking #boardClearCancel hides confirmation and sends 0 POST /api/board/clear requests (messages remain).
      await page.click('#boardClearCancel');
      assert.equal(await page.isHidden('#boardClearConfirm'), true, 'Cancel hides confirmation bar');
      assert.equal(await page.getAttribute('#boardClear', 'aria-expanded'), 'false');
      assert.equal(clearCalls, 0, 'Cancel sends 0 /api/board/clear requests');
      assert.equal(await page.locator('#boardFeed .board-msg').count(), 2, 'messages remain after Cancel');

      // Switching tabs hides confirmation bar cleanly.
      await page.click('#boardClear');
      await page.waitForSelector('#boardClearConfirm:not([hidden])');
      await page.click('#navDashboard');
      capturePreClearWait = true;
      await page.click('#navBoard');
      assert.equal(await page.isHidden('#boardClearConfirm'), true, 'switching tabs hides confirmation bar');
      await preClearWaitInFlight;
      const abortedBeforeClear = abortedPreClearWaits.length;

      // 3. Clicking #boardClear then #boardClearYes sends POST /api/board/clear, aborts the in-flight pre-clear wait,
      //    clears DOM messages, and restarts the loop so post-clear message #1 renders cleanly.
      await page.click('#boardClear');
      await page.waitForSelector('#boardClearConfirm:not([hidden])');
      await page.click('#boardClearYes');
      await page.waitForFunction(() => document.querySelectorAll('#boardFeed .board-msg').length === 0, null, { timeout: 5000 });
      releasePreClearWait();
      assert.equal(clearCalls, 1, 'Yes sends POST /api/board/clear once');
      assert.ok(abortedPreClearWaits.length > abortedBeforeClear, 'clearBoard aborts the in-flight pre-clear /api/board/wait');
      assert.equal(await page.isHidden('#boardClearConfirm'), true, 'confirmation bar hides after clear');
      assert.equal(await page.isVisible('#boardEmpty'), true, 'empty state shows after clear');
      assert.equal(await page.textContent('#boardFeedback'), 'Board cleared');

      // Post-clear message #1 arrives on the restarted loop (since=0) and renders without being skipped.
      boardMsgs = [{ seq: 1, agent: 'carol', ts_ms: Date.now(), text: 'post-clear #1' }];
      await page.waitForFunction(
        () => document.querySelectorAll('#boardFeed .board-msg').length === 1
          && document.getElementById('boardFeed').textContent.includes('post-clear #1'),
        null,
        { timeout: 5000 },
      );
      assert.equal(await page.isHidden('#boardEmpty'), true, 'empty state hides once post-clear #1 renders');
      assert.deepEqual(errors, [], 'no uncaught errors during board clear and restart');
      await context.close();
    }

    {
      // Live interactive Worker Session (#boardLogDrawer): clicking @name opens live session,
      // @ button inserts mention into #boardInput, thinking_preview tooltip, active_tool + KV% + last_error badges,
      // no "pid 0" noise, harness-style history cards, live thinking/assistant/active_tool streaming in #boardSessionLive,
      // 750ms fast polling while running, category filtering (?category=thinking&since=0), direct session composer
      // (#boardSessionInput), session Stop (terminate: false) vs Terminate (terminate: true), XSS safety,
      // and clean teardown on #boardLogClose & tab switch.
      const logRequests = [];
      const postedMessages = [];
      const abortRequests = [];
      const logPath1 = '/Users/dev/.sushi/logs/workers/rev-sushi-641-w1-1796654000000.jsonl';
      let extraEntries = [];
      let livePayload = {
        turn: 21,
        thinking_text: 'Inspecting lock order <img src=x onerror="window.__liveXss=1"> in queue.zig...',
        thinking_chars: 19118,
        assistant_text: 'Checking the mutex acquisition sequence now.',
        streaming_chars: 420,
        active_tool: 'bash',
        active_tool_args: 'gh pr diff 641',
      };
      let workerState = 'running';
      const baseEntries = [
        {
          seq: 1,
          ts_ms: 1796654000123,
          turn: 1,
          category: 'tool',
          kind: 'tool_end',
          tool: 'bash',
          is_error: false,
          duration_ms: 142,
          summary: 'gh pr diff 641',
          text: 'exit_code: 0\ndiff --git a/src/a.zig b/src/a.zig',
        },
        {
          seq: 2,
          ts_ms: 1796654001456,
          turn: 1,
          category: 'thinking',
          kind: 'thinking_delta',
          summary: 'Analyzing diff <img src=x onerror="window.__logXss=1">',
          text: 'Analyzing diff <img src=x onerror="window.__logXss=1">\nFull chain of thought across 3 files.',
        },
        {
          seq: 3,
          ts_ms: 1796654002100,
          turn: 1,
          category: 'assistant',
          kind: 'assistant_message',
          summary: 'Found a race in queue.zig',
          text: 'Found a race in queue.zig when draining waiters.',
        },
        {
          seq: 4,
          ts_ms: 1796654002789,
          turn: 2,
          category: 'tool',
          kind: 'tool_end',
          tool: 'read_file',
          is_error: true,
          duration_ms: 19,
          summary: 'ENOENT: missing.zig',
          text: 'ENOENT: missing.zig',
        },
        {
          seq: 5,
          ts_ms: 1796654003100,
          turn: 2,
          category: 'board',
          kind: 'board_steer',
          summary: 'Steered by @user',
          text: '@rev-sushi-641 focus on queue.zig',
        },
        {
          seq: 6,
          ts_ms: 1796654003400,
          turn: 2,
          category: 'lifecycle',
          kind: 'turn_start',
          summary: 'Turn 2 started',
        },
      ];
      const srv = makeServer();
      const baseHandle = srv.handle;
      const customSrv = {
        async handle(route) {
          const request = route.request();
          const url = new URL(request.url());
          const p = url.pathname;
          if (p === '/api/board/workers') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                workers: [
                  {
                    worker_id: 'w1',
                    name: 'rev-sushi-641',
                    flavor: 'sushi',
                    pid: 0,
                    state: workerState,
                    turns: 21,
                    tool_calls: 20,
                    thinking_chars: 19118,
                    thinking_preview: 'checking lock order in queue.zig',
                    active_tool: workerState === 'running' ? 'bash' : null,
                    prompt_tokens: 337975,
                    completion_tokens: 4529,
                    cached_tokens: 309355,
                    last_error: 'SSE read timeout',
                    log_path: logPath1,
                  },
                  {
                    worker_id: 'w2',
                    name: 'old-worker',
                    flavor: 'sushi',
                    state: 'exited',
                    turns: 4,
                    tool_calls: 5,
                    exit_code: 0,
                    log_path: '/Users/dev/.sushi/logs/workers/old-worker-w2.jsonl',
                  },
                ],
              }),
            });
          }
          if (p === '/api/board/workers/w1/log') {
            const category = url.searchParams.get('category') || 'all';
            const since = Number(url.searchParams.get('since') || '0');
            const limit = Number(url.searchParams.get('limit') || '200');
            logRequests.push({ category, since, limit, search: url.search });
            const all = [...baseEntries, ...extraEntries];
            const counts = { lifecycle: 0, thinking: 0, assistant: 0, tool: 0, board: 0, usage: 0 };
            for (const e of all) {
              if (Object.prototype.hasOwnProperty.call(counts, e.category)) counts[e.category] += 1;
            }
            const filtered = all
              .filter((e) => (category === 'all' || e.category === category) && e.seq > since)
              .slice(0, limit);
            const head = all.length ? all[all.length - 1].seq : 0;
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                worker_id: 'w1',
                name: 'rev-sushi-641',
                state: workerState,
                turns: 21,
                tool_calls: 20,
                prompt_tokens: 337975,
                completion_tokens: 4529,
                cached_tokens: 309355,
                log_path: logPath1,
                head,
                counts,
                live: livePayload,
                entries: filtered,
              }),
            });
          }
          if (p === '/api/board/workers/w2/log') {
            logRequests.push({ wid: 'w2', search: url.search });
            return route.fulfill({
              status: 404,
              contentType: 'application/json',
              body: JSON.stringify({ error: { message: 'worker not found' } }),
            });
          }
          if (p === '/api/board/workers/abort') {
            const body = request.postDataJSON();
            abortRequests.push(body);
            workerState = body.terminate ? 'exited' : 'idle';
            if (body.terminate) livePayload = null;
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({ ok: true, worker_id: body.worker_id, terminate: !!body.terminate }),
            });
          }
          if (p === '/api/board/post') {
            postedMessages.push(request.postDataJSON());
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({ seq: 55, head: 55, ts_ms: Date.now(), steered: 1, woken: 0, failed: 0 }),
            });
          }
          return baseHandle(route);
        },
      };

      const { page, context, errors } = await open(browser, customSrv, '/board', { clock: true });
      await page.waitForSelector('#boardWorkers .bw-row');

      // 1. Table-only Workers view shows active_tool, last_error, thinking_preview & token telemetry tooltip,
      //    KV cache %, zero "pid 0" noise, and quick @ mention buttons for both live & exited workers.
      const tableInfo = await page.evaluate(() => ({
        pickTexts: [...document.querySelectorAll('#boardWorkers .bw-worker-btn')].map((b) => b.textContent),
        pickTitles: [...document.querySelectorAll('#boardWorkers .bw-worker-btn')].map((b) => b.title),
        hasErrClass: document.querySelector('#boardWorkers .bw-row:first-child').classList.contains('has-error'),
        errSnippet: document.querySelector('#boardWorkers .bw-row:first-child .bw-snippet.is-err')?.textContent || null,
        toolBadge: document.querySelector('#boardWorkers .bw-row:first-child .bw-tool-chip')?.textContent || null,
        mentionTitles: [...document.querySelectorAll('#boardWorkers .bw-act-btn[data-focus-role="mention"]')].map((b) => b.title),
        firstContext: document.querySelector('#boardWorkers .bw-row:first-child td[data-col="context"]')?.textContent || '',
      }));
      assert.doesNotMatch(tableInfo.pickTitles[0], /pid 0|pid \?/, `native worker tooltip omits pid 0 (${tableInfo.pickTitles[0]})`);
      assert.doesNotMatch(tableInfo.pickTitles[1], /pid 0|pid \?/, `exited native worker tooltip omits pid ? (${tableInfo.pickTitles[1]})`);
      assert.match(tableInfo.pickTitles[0], /Thinking: …checking lock order in queue\.zig/, `thinking_preview in tooltip (${tableInfo.pickTitles[0]})`);
      assert.match(tableInfo.pickTitles[0], /Error: SSE read timeout/, `last_error in tooltip (${tableInfo.pickTitles[0]})`);
      assert.match(tableInfo.pickTitles[0], /Tokens: 338k in \(92% cache\) · 4\.5k out/, `token telemetry in tooltip (${tableInfo.pickTitles[0]})`);
      assert.equal(tableInfo.hasErrClass, true, 'last_error marks worker row with .has-error');
      assert.equal(tableInfo.toolBadge, 'bash', 'running worker shows active_tool badge');
      assert.equal(await page.isHidden('#boardLogDrawer'), true, 'session drawer starts hidden');
      assert.ok(tableInfo.firstContext.includes('92%'), `table context cell shows KV cache-hit % (${tableInfo.firstContext})`);
      assert.deepEqual(
        tableInfo.mentionTitles,
        ['Insert @rev-sushi-641 into board composer', 'Insert @old-worker into board composer'],
        'both live and exited workers offer quick @ mention buttons in table view',
      );

      // Clicking @ button inserts @mention into #boardInput without opening the session drawer.
      await page.click('#boardWorkers .bw-row:first-child .bw-act-btn[data-focus-role="mention"]');
      assert.equal(await page.inputValue('#boardInput'), '@rev-sushi-641 ', '@ button inserts mention into board composer');
      assert.equal(await page.isHidden('#boardLogDrawer'), true, 'clicking @ does not open session drawer');
      await page.fill('#boardInput', '');

      // 2. Clicking the worker's @name button (.bw-worker-btn) opens its live Session panel (#boardLogDrawer),
      //    marks .log-active, renders header counters + log_path, history cards, and live stream (zero XSS).
      await page.click('#boardWorkers .bw-row:first-child .bw-worker-btn');
      await page.waitForSelector('#boardLogDrawer:not([hidden])');
      await page.waitForFunction(() => document.querySelectorAll('#boardLogList .board-log-entry').length === 6, null, { timeout: 5000 });

      assert.equal(await page.inputValue('#boardInput'), '', 'clicking @name opens session without inserting into #boardInput');
      assert.equal(await page.evaluate(() => document.querySelector('#boardWorkers .bw-row:first-child').classList.contains('log-active')), true);
      assert.equal(await page.textContent('#boardLogTitle'), '@rev-sushi-641');
      assert.equal(await page.textContent('#boardLogStateLabel'), 'running');
      assert.match(await page.textContent('#boardLogStats'), /21t · 20c · 338k ptok \(92% cached\) · 4\.5k ctok/);
      assert.equal(await page.textContent('#boardLogPath'), logPath1);

      const initialState = await page.evaluate(() => ({
        xss: window.__logXss ?? window.__liveXss ?? null,
        imgs: document.querySelectorAll('#boardLogDrawer img').length,
        filterTexts: [...document.querySelectorAll('#boardLogFilters .board-log-filter')].map((b) => b.textContent),
        entries: [...document.querySelectorAll('#boardLogList .board-log-entry')].map((row) => ({
          cls: row.className,
          turn: row.querySelector('.board-log-turn')?.textContent || null,
          cat: row.querySelector('.board-log-cat')?.textContent || null,
          tool: row.querySelector('.board-log-tool')?.textContent || null,
          dur: row.querySelector('.board-log-dur')?.textContent || null,
          ok: row.querySelector('.board-log-ok')?.textContent || null,
          err: row.querySelector('.board-log-err')?.textContent || null,
          summary: row.querySelector('.board-log-summary')?.textContent || null,
          asstBody: row.querySelector('.board-log-assistant-body')?.textContent || null,
          detailSummary: row.querySelector('.board-log-detail > summary')?.textContent || null,
          detailText: row.querySelector('.board-log-detail pre, .board-log-detail .board-log-detail-md')?.textContent || null,
        })),
        liveHidden: document.getElementById('boardSessionLive').hidden,
        liveText: document.getElementById('boardSessionLive').textContent,
      }));
      assert.equal(initialState.xss, null, 'XSS payload in log/live stream must not execute');
      assert.equal(initialState.imgs, 0, 'HTML tags in log/live stream must render as plain text');
      assert.deepEqual(initialState.filterTexts, ['All (6)', 'Thinking (1)', 'Tool (2)', 'Compaction', 'Board (1)', 'Assistant (1)', 'Usage', 'Lifecycle (1)']);
      assert.equal(initialState.entries[0].turn, 't1');
      assert.equal(initialState.entries[0].tool, 'bash');
      assert.equal(initialState.entries[0].dur, '142ms');
      assert.equal(initialState.entries[0].ok, 'ok');
      assert.ok(initialState.entries[0].detailText.includes('diff --git'), 'tool output with distinct text renders expandable <details>');
      assert.match(initialState.entries[1].detailSummary, /^Thought · /, 'thinking entry renders collapsible Thought details block');
      assert.ok(initialState.entries[1].detailText.includes('Full chain of thought across 3 files.'));
      assert.equal(initialState.entries[2].asstBody, 'Found a race in queue.zig when draining waiters.');
      assert.equal(initialState.entries[3].err, 'error', 'is_error === true shows error badge');
      assert.equal(initialState.entries[3].detailText, null, 'tool entry where text === summary omits redundant <details>');
      assert.equal(initialState.liveHidden, false, '#boardSessionLive renders when live stream is active');
      assert.ok(initialState.liveText.includes('Running') && initialState.liveText.includes('bash') && initialState.liveText.includes('gh pr diff 641'));
      assert.ok(initialState.liveText.includes('Thinking… (19k ch · t21)') && initialState.liveText.includes('Inspecting lock order'));
      assert.ok(initialState.liveText.includes('Streaming… (420 ch)') && initialState.liveText.includes('Checking the mutex acquisition sequence now.'));

      // 3. Fast 750ms live polling while running updates #boardSessionLive and appends new history entries incrementally.
      livePayload = {
        ...livePayload,
        thinking_text: 'Updated live reasoning chunk #2',
        thinking_chars: 20500,
      };
      extraEntries = [
        {
          seq: 7,
          ts_ms: 1796654005000,
          turn: 21,
          category: 'thinking',
          kind: 'thinking_delta',
          summary: 'Follow-up thought',
          text: 'Follow-up thought\nExpanded reasoning body.',
        },
      ];
      await page.clock.runFor(850);
      await page.waitForFunction(
        () => document.querySelectorAll('#boardLogList .board-log-entry').length === 7
          && document.getElementById('boardSessionLive').textContent.includes('Updated live reasoning chunk #2'),
        null,
        { timeout: 5000 },
      );
      assert.equal(logRequests[logRequests.length - 1].since, 6, 'fast 750ms poll advances since cursor to previous head');
      assert.equal(await page.textContent('#boardLogFilters .board-log-filter[data-category="thinking"]'), 'Thinking (2)');

      // 4. Clicking the Thinking filter chip requests ?category=thinking&since=0 and renders only thinking entries with <details>.
      const reqCountBeforeFilter = logRequests.length;
      await page.click('#boardLogFilters .board-log-filter[data-category="thinking"]');
      await page.waitForFunction(() => document.querySelectorAll('#boardLogList .board-log-entry').length === 2, null, { timeout: 5000 });
      const filterReq = logRequests[reqCountBeforeFilter];
      assert.equal(filterReq.category, 'thinking', 'Thinking chip requests category=thinking');
      assert.equal(filterReq.since, 0, 'Thinking chip resets since=0');
      assert.equal(await page.evaluate(() => document.querySelector('#boardLogFilters .board-log-filter[data-category="thinking"]').classList.contains('active')), true);
      assert.equal(await page.locator('#boardLogList details.board-log-detail').count(), 2);

      // Empty category renders empty state cleanly.
      await page.click('#boardLogFilters .board-log-filter[data-category="usage"]');
      await page.waitForSelector('#boardLogList .board-log-empty');
      assert.match(await page.textContent('#boardLogList .board-log-empty'), /No usage events/);

      // 5. Direct Session composer (#boardSessionInput + #boardSessionSend) posts "@<name> <text>" to POST /api/board/post.
      await page.fill('#boardSessionInput', 'please check lock order');
      await page.click('#boardSessionSend');
      await page.waitForFunction(() => document.getElementById('boardSessionInput').value === '', null, { timeout: 5000 });
      assert.deepEqual(
        postedMessages[postedMessages.length - 1],
        { agent: 'user', text: '@rev-sushi-641 please check lock order' },
        'direct session composer prefixes message with @<name>',
      );

      // 6. Session header Stop (terminate: false) and Terminate (terminate: true) buttons.
      assert.equal(await page.isVisible('#boardSessionStop'), true, 'Stop button visible while worker is running');
      assert.equal(await page.isVisible('#boardSessionTerminate'), true, 'Terminate button visible while worker is not exited');
      await page.click('#boardSessionStop');
      await page.waitForFunction(() => document.getElementById('boardLogStateLabel').textContent === 'idle', null, { timeout: 5000 });
      assert.deepEqual(abortRequests[0], { worker_id: 'w1', terminate: false }, 'Stop sends terminate: false');
      assert.equal(await page.isHidden('#boardSessionStop'), true, 'Stop hides once worker is idle');
      assert.equal(await page.isVisible('#boardSessionTerminate'), true, 'Terminate stays visible while idle');

      await page.click('#boardSessionTerminate');
      await page.waitForSelector('#confirmDialog[open]');
      await page.click('#cdOk');
      await page.waitForFunction(() => document.getElementById('boardLogStateLabel').textContent === 'exited', null, { timeout: 5000 });
      assert.deepEqual(abortRequests[1], { worker_id: 'w1', terminate: true }, 'Terminate sends terminate: true');
      assert.equal(await page.isHidden('#boardSessionStop'), true, 'Stop hidden when exited');
      assert.equal(await page.isHidden('#boardSessionTerminate'), true, 'Terminate hidden when exited');

      // 7. Clicking #boardLogClose hides #boardLogDrawer, clears .log-active, and stops log timer polling.
      await page.click('#boardLogClose');
      assert.equal(await page.isHidden('#boardLogDrawer'), true, 'Close button hides #boardLogDrawer');
      assert.equal(await page.evaluate(() => document.querySelectorAll('#boardWorkers .bw-row.log-active').length), 0, 'Close clears .log-active');
      const reqsAfterClose = logRequests.length;
      await page.clock.runFor(4000);
      assert.equal(logRequests.length, reqsAfterClose, 'closing #boardLogDrawer stops log timer polling');

      // 8. Re-opening and leaving the Board tab also stops log timer polling.
      await page.click('#boardWorkers .bw-row:first-child .bw-worker-btn');
      await page.waitForSelector('#boardLogDrawer:not([hidden])');
      await page.waitForFunction(() => document.querySelectorAll('#boardLogList .board-log-entry').length === 7, null, { timeout: 5000 });
      await page.click('#navDashboard');
      await page.waitForSelector('#dashPanel:not([hidden])');
      const reqsAfterTabLeave = logRequests.length;
      await page.clock.runFor(4000);
      assert.equal(logRequests.length, reqsAfterTabLeave, 'switching away from Board tab stops log timer polling');

      // 9. Opening a pruned worker whose /log endpoint returns 404 shows a clear notice and stops polling.
      await page.click('#navBoard');
      await page.waitForSelector('#boardPanel:not([hidden])');
      await page.click('#boardWorkers .bw-row:nth-child(2) .bw-worker-btn');
      await page.waitForSelector('#boardLogDrawer:not([hidden])');
      await page.waitForFunction(
        () => /no longer available/i.test(document.querySelector('#boardLogList .board-log-empty')?.textContent || ''),
        null,
        { timeout: 5000 }
      );
      const reqsAfter404 = logRequests.length;
      await page.clock.runFor(5000);
      assert.equal(logRequests.length, reqsAfter404, '404 on worker log stops further log timer polling');

      assert.deepEqual(errors, [], 'no uncaught errors in live worker session flows');
      await context.close();
    }

    {
      // Board clear_gen bump: even when serverHead === headSeq after clear + repost, clear_gen mismatch
      // triggers startLoop({ reset: true }) and renders the post-clear messages cleanly.
      let clearGen = 0;
      let msgs = [
        { seq: 1, agent: 'alice', ts_ms: 1700000001000, text: 'pre-clear one' },
        { seq: 2, agent: 'bob', ts_ms: 1700000002000, text: 'pre-clear two' },
      ];
      let bumped = false;
      const srv = makeServer();
      const baseHandle = srv.handle;
      const clearGenSrv = {
        async handle(route) {
          const url = new URL(route.request().url());
          const p = url.pathname;
          if (p === '/api/board/messages') {
            const since = Number(url.searchParams.get('since') || '0');
            const head = msgs.length ? msgs[msgs.length - 1].seq : 0;
            const slice = msgs.filter((m) => m.seq > since);
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({ head, clear_gen: clearGen, messages: slice }),
            });
          }
          if (p === '/api/board/wait') {
            const since = Number(url.searchParams.get('since') || '0');
            if (!bumped && since === 2) {
              // Simulate clear + 2 immediate reposts: head stays 2 (=== headSeq!), only clear_gen bumps 0 -> 1.
              bumped = true;
              clearGen = 1;
              msgs = [
                { seq: 1, agent: 'carol', ts_ms: 1700000011000, text: 'post-clear-gen one' },
                { seq: 2, agent: 'dave', ts_ms: 1700000012000, text: 'post-clear-gen two' },
              ];
              return route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ head: 2, clear_gen: clearGen, timed_out: false, cancelled: false, messages: [] }),
              });
            }
            await new Promise((r) => setTimeout(r, 250));
            const head = msgs.length ? msgs[msgs.length - 1].seq : 0;
            const slice = msgs.filter((m) => m.seq > since);
            try {
              await route.fulfill({
                status: 200,
                contentType: 'application/json',
                body: JSON.stringify({ head, clear_gen: clearGen, timed_out: slice.length === 0, cancelled: false, messages: slice }),
              });
            } catch {}
            return;
          }
          return baseHandle(route);
        },
      };
      const { page, context, errors } = await open(browser, clearGenSrv, '/board');
      await page.waitForFunction(
        () => document.getElementById('boardFeed').textContent.includes('post-clear-gen two'),
        null,
        { timeout: 5000 },
      );
      const feedText = await page.textContent('#boardFeed');
      assert.ok(feedText.includes('post-clear-gen one') && feedText.includes('post-clear-gen two'), 'post-clear messages rendered after clear_gen reset');
      assert.ok(!feedText.includes('pre-clear one'), 'pre-clear messages were replaced on clear_gen reset');
      assert.equal(await page.locator('#boardFeed .board-msg').count(), 2);
      assert.deepEqual(errors, [], 'no uncaught errors on clear_gen reset');
      await context.close();
    }

    {
      // With --api-key and no stored key, the overlay owns the keyboard: nothing typed or tabbed reaches the page behind it.
      const { page, context } = await open(browser, makeServer({ apiKey: 'sekret' }), '/chat');
      await page.waitForSelector('#keyOverlay:not([hidden])');
      await page.waitForTimeout(500);
      assert.equal(await page.evaluate(() => document.activeElement.id), 'keyInput', 'the key box has the cursor');
      await page.keyboard.type('sek');
      assert.equal(await page.inputValue('#promptInput'), '', 'nothing typed lands in the chat prompt');
      assert.equal(await page.inputValue('#keyInput'), 'sek');
      for (let i = 0; i < 8; i++) {
        await page.keyboard.press('Tab');
        assert.equal(await page.evaluate(() => !!document.activeElement.closest('#appShell')), false, 'Tab stays out of the page behind the overlay');
      }
      await page.fill('#keyInput', '');
      await page.keyboard.press('Enter');
      assert.match(await page.textContent('#keyError'), /Enter the API key/, 'an empty key is asked for, not sent');
      assert.equal(await page.evaluate(() => document.activeElement.id), 'keyInput');
      await page.fill('#keyInput', 'sekret');
      await page.keyboard.press('Enter');
      await page.waitForSelector('#keyOverlay', { state: 'hidden' });
      await page.waitForFunction(() => document.getElementById('modelSelect').options.length === 1);
      await page.waitForFunction(() => document.activeElement.id === 'promptInput', null, { timeout: 3000 });
      assert.equal(await page.evaluate(() => document.getElementById('appShell').inert), false, 'the page works again after unlocking');
      await context.close();
    }

    {
      // With --admin-key only, Chat stays keyless (even after the 3s background /v1/downloads probe gets 401),
      // while opening Settings prompts the overlay and keyless /v1/models 200 polls do not dismiss it.
      const srv = makeServer({ adminKey: 'adm-sekret' });
      const { page, context } = await open(browser, srv, '/chat', { clock: true });
      await page.waitForFunction(() => document.getElementById('modelSelect').options.length === 1);
      const bgDone = page.waitForResponse((r) => new URL(r.url()).pathname === '/v1/downloads' && r.status() === 401);
      await page.clock.runFor(4000);
      await bgDone;
      assert.equal(await page.evaluate(() => document.getElementById('keyOverlay').hidden), true, 'keyless Chat is not blocked by background /v1/downloads 401');

      await page.click('#navSettings');
      await page.waitForSelector('#keyOverlay:not([hidden])');
      // Keyless /v1/models 200 poll must NOT close the overlay opened by admin /v1/settings 401.
      const modelsPoll = page.waitForResponse((r) => new URL(r.url()).pathname === '/v1/models' && r.status() === 200);
      await page.clock.runFor(31000);
      await modelsPoll;
      assert.equal(await page.evaluate(() => document.getElementById('keyOverlay').hidden), false, 'keyless /v1/models 200 does not dismiss admin key overlay');

      await page.fill('#keyInput', 'wrong');
      await page.keyboard.press('Enter');
      await page.waitForSelector('#keyOverlay:not([hidden])');
      assert.match(await page.textContent('#keyError'), /not accepted/);
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-api-key')), null, 'rejected admin key is cleared from localStorage on 401');
      // A follow-up keyless retry 401 while the overlay is open must not clear the rejection notice.
      const retry401 = page.waitForResponse((r) => new URL(r.url()).pathname === '/v1/settings' && r.status() === 401);
      await page.clock.runFor(4500);
      await retry401;
      assert.match(await page.textContent('#keyError'), /not accepted/, 'subsequent 401 retry preserves rejection message');

      await page.fill('#keyInput', 'adm-sekret');
      await page.keyboard.press('Enter');
      await page.waitForSelector('#keyOverlay', { state: 'hidden' });
      assert.equal(await page.evaluate(() => document.getElementById('appShell').inert), false, 'Settings unlocks with the admin key');
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-api-key')), 'adm-sekret', 'valid admin key persists in localStorage');

      // Reloading /settings reuses the persisted admin key from localStorage without prompting.
      await page.reload({ waitUntil: 'domcontentloaded' });
      await page.waitForFunction(() => document.getElementById('settingsPanel') && !document.getElementById('settingsPanel').hidden);
      assert.equal(await page.evaluate(() => document.getElementById('keyOverlay').hidden), true, 'persisted admin key unlocks Settings across reload');
      await context.close();

      // A stale stored admin key in localStorage is cleared on 401 and re-prompts cleanly.
      const stale = await open(browser, makeServer({ adminKey: 'adm-new' }), '/settings', { storage: { 'sushi-api-key': 'adm-old' } });
      await stale.page.waitForSelector('#keyOverlay:not([hidden])');
      assert.match(await stale.page.textContent('#keyError'), /not accepted/, 'stale stored admin key triggers rejection notice');
      assert.equal(await stale.page.evaluate(() => localStorage.getItem('sushi-api-key')), null, 'stale stored admin key is cleared from localStorage');
      await stale.page.fill('#keyInput', 'adm-new');
      await stale.page.keyboard.press('Enter');
      await stale.page.waitForSelector('#keyOverlay', { state: 'hidden' });
      assert.equal(await stale.page.evaluate(() => localStorage.getItem('sushi-api-key')), 'adm-new', 'replacement admin key persists in localStorage');
      await stale.context.close();

      // Both --api-key and --admin-key: inference-only --api-key works on Chat & Dashboard without /v1/tools wiping it,
      // and opening Settings prompts for --admin-key which then works for both admin and inference routes across reloads.
      const split = await open(browser, makeServer({ apiKey: 'sk-inf', adminKey: 'adm-boss' }), '/dashboard', { storage: { 'sushi-api-key': 'sk-inf' } });
      await split.page.waitForFunction(() => document.getElementById('dashStatus').textContent === 'Live');
      await split.page.waitForTimeout(200);
      assert.equal(await split.page.evaluate(() => document.getElementById('keyOverlay').hidden), true, 'stored --api-key unlocks Dashboard even when /v1/tools returns 401');
      assert.equal(await split.page.evaluate(() => localStorage.getItem('sushi-api-key')), 'sk-inf', '/v1/tools startup probe does not wipe stored --api-key');
      await split.page.click('#navSettings');
      await split.page.waitForSelector('#keyOverlay:not([hidden])');
      assert.match(await split.page.textContent('#keyError'), /not accepted/, 'using --api-key on /v1/settings triggers rejection and re-prompts');
      assert.equal(await split.page.evaluate(() => localStorage.getItem('sushi-api-key')), null, 'rejected --api-key cleared before entering --admin-key');
      await split.page.fill('#keyInput', 'adm-boss');
      await split.page.keyboard.press('Enter');
      await split.page.waitForSelector('#keyOverlay', { state: 'hidden' });
      assert.equal(await split.page.evaluate(() => localStorage.getItem('sushi-api-key')), 'adm-boss', 'admin key persists in localStorage');
      await split.page.click('#navDashboard');
      await split.page.waitForFunction(() => document.getElementById('dashStatus').textContent === 'Live');
      assert.equal(await split.page.evaluate(() => document.getElementById('keyOverlay').hidden), true, 'admin key authorizes Dashboard metrics/models/props without conflict');
      await split.context.close();

      // Admin action on Dashboard (POST /metrics/enable) under --admin-key validates submitted key immediately via /v1/settings.
      const dashAdm = await open(browser, makeServer({ metrics: 503, adminKey: 'adm-boss' }), '/dashboard');
      await dashAdm.page.waitForSelector('#dashEnableMetrics:not([hidden])');
      await dashAdm.page.click('#dashEnableMetrics');
      await dashAdm.page.waitForSelector('#keyOverlay:not([hidden])');
      await dashAdm.page.fill('#keyInput', 'wrong-key');
      await dashAdm.page.keyboard.press('Enter');
      await dashAdm.page.waitForSelector('#keyOverlay:not([hidden])');
      assert.match(await dashAdm.page.textContent('#keyError'), /not accepted/, 'wrong key submitted after Dashboard admin action is rejected immediately');
      assert.equal(await dashAdm.page.evaluate(() => localStorage.getItem('sushi-api-key')), null, 'wrong key is not left in localStorage');
      await dashAdm.page.fill('#keyInput', 'adm-boss');
      await dashAdm.page.keyboard.press('Enter');
      await dashAdm.page.waitForSelector('#keyOverlay', { state: 'hidden' });
      assert.equal(await dashAdm.page.evaluate(() => localStorage.getItem('sushi-api-key')), 'adm-boss', 'valid admin key persists after Dashboard admin unlock');
      await dashAdm.context.close();
    }

    {
      // The ⋯ menu carries Forget the API key when a key is stored.
      const { page, context } = await open(browser, makeServer({ apiKey: 'sekret' }), '/chat', { viewport: PHONE, storage: { 'sushi-api-key': 'sekret' } });
      await page.waitForSelector('#modelSelect option', { state: 'attached' });
      await page.click('#moreButton');
      const forget = page.locator('#moreMenu button', { hasText: 'Forget' });
      assert.equal(await forget.count(), 1, 'the menu offers Forget the API key');
      await forget.click();
      await page.waitForSelector('#keyOverlay:not([hidden])');
      assert.equal(await page.evaluate(() => localStorage.getItem('sushi-api-key')), null, 'the stored key is gone');
      await context.close();
      const open2 = await open(browser, makeServer(), '/chat', { viewport: PHONE });
      await open2.page.click('#moreButton');
      assert.equal(await open2.page.locator('#moreMenu button', { hasText: 'Forget' }).isVisible(), false, 'no key, nothing to forget');
      await open2.context.close();
    }

    {
      // Only the current tab is marked current; the others carry no aria-current at all.
      const { page, context } = await open(browser, makeServer(), '/chat');
      await page.click('#navDashboard');
      assert.equal(await page.evaluate(() => document.getElementById('navChat').hasAttribute('aria-current')), false);
      assert.equal(await page.getAttribute('#navDashboard', 'aria-current'), 'page');
      await context.close();
    }

    {
      // Phone drawers: closed means out of the tab order and the accessibility tree, and Escape gives focus back.
      const chat = { id: 'a', title: 'First', updated: Date.now(), messages: [{ role: 'user', content: 'hi' }] };
      const { page, context } = await open(browser, makeServer(), '/chat', { viewport: PHONE, storage: { 'sushi-chats': JSON.stringify([chat]) } });
      await page.waitForSelector('#modelSelect option', { state: 'attached' });
      await page.waitForTimeout(400);
      const reachable = await page.evaluate(() => [...document.querySelectorAll('#chatSidebar, #chatRightbar')].flatMap((drawer) => [...drawer.querySelectorAll('button, input, select, textarea, summary, [tabindex="0"]')].filter((n) => n.checkVisibility({ visibilityProperty: true })).map((n) => n.id || n.className)));
      assert.deepEqual(reachable, [], 'a closed drawer has no focusable control');
      await page.click('#sidebarToggle');
      await page.waitForTimeout(300);
      await page.keyboard.press('Escape');
      assert.equal(await page.evaluate(() => document.activeElement.id), 'sidebarToggle', 'Escape returns focus to the button that opened the drawer');
      await page.click('#sidebarToggle');
      await page.waitForTimeout(300);
      await page.hover('.conv-item');
      await page.click('[aria-label="Rename conversation"]');
      assert.equal(await page.getByRole('textbox', { name: 'Conversation title' }).count(), 1, 'the rename box is named');
      await page.keyboard.press('Escape');
      assert.equal(await page.evaluate(() => document.getElementById('chatPanel').classList.contains('left-open')), true, 'Escape while renaming only ends the rename');
      assert.equal(await page.$('.conv-item input'), null);
      // W3: closing a mobile drawer via openChat / newChat must also sync aria-expanded="false" on toggle buttons.
      assert.equal(await page.getAttribute('#sidebarToggle', 'aria-expanded'), 'true');
      await page.click('.conv-item .c-open');
      assert.equal(await page.evaluate(() => document.getElementById('chatPanel').classList.contains('left-open')), false, 'W3: opening a chat closes the mobile drawer');
      assert.equal(await page.getAttribute('#sidebarToggle', 'aria-expanded'), 'false', 'W3: openChat syncs sidebarToggle aria-expanded="false"');
      await page.click('#sidebarToggle');
      assert.equal(await page.getAttribute('#sidebarToggle', 'aria-expanded'), 'true');
      await page.click('#newChatButton');
      assert.equal(await page.evaluate(() => document.getElementById('chatPanel').classList.contains('left-open')), false, 'W3: newChat closes the mobile drawer');
      assert.equal(await page.getAttribute('#sidebarToggle', 'aria-expanded'), 'false', 'W3: newChat syncs sidebarToggle aria-expanded="false"');
      assert.equal(await page.getAttribute('#rightbarToggle', 'aria-expanded'), 'false', 'W3: rightbarToggle stays aria-expanded="false"');
      await context.close();
    }

    {
      // The top bar fits a 320 px phone, and so does the Models head with its Installed | Available switch.
      const { page, context } = await open(browser, makeServer(), '/chat', { viewport: { width: 320, height: 640 } });
      await page.waitForSelector('#modelSelect option', { state: 'attached' });
      await page.waitForTimeout(300);
      const fit = await page.evaluate(() => ({ doc: document.documentElement.scrollWidth, more: document.getElementById('moreButton').getBoundingClientRect().right, nav: [...document.querySelectorAll('#viewNav a')].map((a) => a.getBoundingClientRect().right <= 320) }));
      assert.ok(fit.doc <= 320 && fit.more <= 320 && fit.nav.every(Boolean), `top bar fits 320 px (${JSON.stringify(fit)})`);
      await page.click('#navModels');
      await page.click('#modelsTabAvailable');
      await page.waitForSelector('.dl-row');
      const head = await page.evaluate(() => ({ doc: document.documentElement.scrollWidth, tabs: document.getElementById('modelsTabs').getBoundingClientRect().right, spill: [...document.querySelectorAll('#modelsPanel .page-head *')].filter((n) => n.offsetParent && n.getBoundingClientRect().right > 320.5).map((n) => n.id || n.className) }));
      assert.ok(head.doc <= 320 && head.tabs <= 320 && head.spill.length === 0, `Models head fits 320 px (${JSON.stringify(head)})`);
      await context.close();
    }

    {
      // The composer row, Tools on, between the 881 px layout and wide: nothing past the end of the row, no clipped chip.
      for (const width of [881, 900, 960]) {
        const { page, context } = await open(browser, makeServer(), '/chat', { viewport: { width, height: 800 } });
        await page.waitForSelector('#modelSelect option', { state: 'attached' });
        await page.click('#toolsButton');
        const fit = await page.evaluate(() => {
          const row = document.querySelector('.composer-row'), edge = row.getBoundingClientRect().right;
          const parts = [...row.querySelectorAll('.chip-toggle, #sendButton')].filter((n) => n.offsetParent);
          return { spill: parts.filter((n) => n.getBoundingClientRect().right > edge + 0.5).map((n) => n.id), clipped: parts.filter((n) => n.scrollWidth > n.clientWidth).map((n) => n.id) };
        });
        assert.deepEqual(fit, { spill: [], clipped: [] }, `composer row at ${width} px`);
        await context.close();
      }
    }
    {
      // An error answer from /v1/models is the server answering: the page names the error, not an unreachable server.
      const cases = [[{ status: 500, contentType: 'application/json', body: JSON.stringify({ error: { message: 'boom' } }) }, /boom/], [{ status: 200, contentType: 'text/html', body: '<html>proxy</html>' }, /list/i]];
      for (const [reply, message] of cases) {
        const server = makeServer();
        server.state.modelsReply = reply;
        const { page, context, errors } = await open(browser, server, '/models');
        await page.waitForSelector('#modelsAlert:not([hidden])');
        const seen = await page.evaluate(() => ({ alert: document.getElementById('modelsAlert').textContent, dot: document.getElementById('serverDotLabel').textContent, title: document.getElementById('serverDot').title }));
        assert.match(seen.alert, message, `the Models alert names the server's answer (${seen.alert})`);
        assert.doesNotMatch(seen.alert + seen.dot + seen.title, /reach|unreachable|offline/i, `a server that answered is not unreachable (${JSON.stringify(seen)})`);
        assert.match(seen.dot, /error/i, 'the top bar says the server answered with an error');
        server.state.modelsReply = null;
        await page.evaluate(() => modelStore.refresh());
        await page.waitForFunction(() => document.getElementById('modelsAlert').hidden || !document.getElementById('modelsAlert').textContent);
        assert.doesNotMatch(await page.textContent('#serverDotLabel'), /error/i, 'a good answer clears it');
        assert.deepEqual(errors, []);
        await context.close();
      }
    }
    {
      // A refused load's toast stays on screen until it is dismissed, however long it takes to read; any other toast leaves.
      const refusal = 'Not enough memory to load this model.\n' + 'It needs 61.0 GB, and the GPU memory limit leaves 40.0 GB. '.repeat(12) + '\nTo load it:\n- sudo sysctl iogpu.wired_limit_mb=120000';
      const server = makeServer({ loaded: false });
      server.state.loadReply = { status: 503, contentType: 'application/json', body: JSON.stringify({ error: { message: refusal, type: 'out_of_memory', param: null, code: 503 } }) };
      const { page, context, errors } = await open(browser, server, '/chat', { viewport: PHONE, clock: true });
      await page.evaluate(() => { toast('Copy failed', 'err'); toast('Saved', 'ok'); return modelStore.act('Chat-A', 'load'); });
      await page.clock.runFor(120_000);
      const shown = await page.evaluate(() => [...document.getElementById('toastHost').children].map((n) => {
        const r = n.getBoundingClientRect();
        return { text: n.textContent, onScreen: r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth };
      }));
      assert.equal(shown.length, 1, `only the refusal is still shown after two minutes (${shown.map((t) => t.text.slice(0, 40))})`);
      assert.ok(shown[0].text.includes('sudo sysctl iogpu.wired_limit_mb=120000'), 'the refusal is whole');
      assert.ok(shown[0].onScreen, 'the refusal fits the phone screen');
      await page.click('#toastHost .toast [aria-label="Dismiss"]');
      await page.clock.runFor(1000);
      assert.equal(await page.evaluate(() => document.getElementById('toastHost').children.length), 0, 'Dismiss removes it');
      assert.deepEqual(errors, []);
      await context.close();
    }
    {
      // A failed update's toast carries the server's reason and stays until dismissed, as a refused load's does.
      const server = makeServer();
      const { page, context, errors } = await open(browser, server, '/chat', { viewport: PHONE, clock: true });
      await page.evaluate(() => {
        writeStore('sushi-update-pending', '1.0.0', true);
        reportUpdateResult({ current: '1.0.0', error: 'the download of sushi 1.0.1 failed: HTTP 404' });
      });
      await page.clock.runFor(120_000);
      const shown = await page.evaluate(() => [...document.getElementById('toastHost').children].map((n) => n.textContent));
      assert.equal(shown.length, 1, 'the failed update is still shown after two minutes');
      assert.ok(shown[0].includes('HTTP 404'), `it names the server's reason (${shown[0]})`);
      await page.click('#toastHost .toast [aria-label="Dismiss"]');
      await page.clock.runFor(1000);
      assert.equal(await page.evaluate(() => document.getElementById('toastHost').children.length), 0, 'Dismiss removes it');
      assert.deepEqual(errors, []);
      await context.close();
    }

    {
      // The @coordinator pill: a distinct pill leading #boardWorkers. Online shows a green dot and "online",
      // standby a muted dot and "standby"; either way a true boolean or a @coordinator mention keeps it present.
      // Clicking the pill or its @ button mentions the composer; it is external, so no abort and no worker count.
      for (const online of [true, false]) {
        const srv = makeServer();
        const baseHandle = srv.handle;
        const coordSrv = {
          async handle(route) {
            if (new URL(route.request().url()).pathname === '/api/board/workers') {
              return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
                coordinator_online: online,
                workers: [{ worker_id: 'w1', name: 'alice', flavor: 'omp', pid: 42, state: 'idle', turns: 1, tool_calls: 0 }],
              }) });
            }
            return baseHandle(route);
          },
        };
        const { page, context } = await open(browser, coordSrv, '/board');
        await page.waitForSelector('#boardCoordBadge:not([hidden])');
        const info = await page.evaluate(() => {
          const badge = document.getElementById('boardCoordBadge');
          return {
            hidden: badge.hidden,
            text: badge.textContent,
            state: document.getElementById('boardCoordState').textContent,
            dot: document.getElementById('boardCoordDot').className,
            aborts: badge.querySelectorAll('.board-worker-abort, .bw-act-btn.stop').length,
            terminates: badge.querySelectorAll('button[title="Terminate"], [aria-label*="erminate"], .danger').length,
            count: document.getElementById('boardWorkerCount').textContent,
          };
        });
        assert.equal(info.hidden, false, 'the coordinator badge is visible when coordinator_online is present');
        assert.ok(info.text.includes('@coordinator'), `the coordinator badge names @coordinator (${info.text})`);
        assert.equal(info.state, online ? 'online' : 'standby', `a coordinator_online=${online} badge says ${online ? 'online' : 'standby'} (${info.state})`);
        assert.ok(info.dot.includes(online ? 'ok' : 'off'), `the online dot is green, the standby dot muted (${info.dot})`);
        assert.equal(info.aborts, 0, 'the coordinator badge never offers abort');
        assert.equal(info.terminates, 0, 'the coordinator badge offers no terminate/stop button');
        assert.equal(info.count, '1 active · 0 ended', 'the coordinator is not counted as a worker');

        await page.click('#boardCoordBadge');
        assert.equal(await page.inputValue('#boardInput'), '@coordinator ', 'the coordinator badge mentions it in the composer');
        assert.equal(await page.evaluate(() => document.activeElement.id), 'boardInput', 'and focuses the composer');
        await page.fill('#boardInput', '');

        // Keyboard focus on a regular native worker row survives a worker-table re-render
        // (dispatching click without stealing focus simulates the periodic 4s worker poll).
        await page.focus('#boardWorkers .bw-row[data-worker-id="w1"] .bw-worker-btn');
        const refreshDone = page.waitForResponse((r) => new URL(r.url()).pathname === '/api/board/workers');
        await page.evaluate(() => document.getElementById('boardRefresh').dispatchEvent(new MouseEvent('click', { bubbles: true })));
        await refreshDone;
        await page.waitForFunction(() => document.getElementById('boardStatusLabel').textContent === 'Live');
        const keptFocus = await page.evaluate(() => {
          const ae = document.activeElement;
          const row = ae && ae.closest('.bw-row');
          return !!(row && row.dataset.workerId === 'w1' && ae.classList.contains('bw-worker-btn'));
        });
        assert.equal(keptFocus, true, 'keyboard focus stays on the regular worker row across refresh');
        await context.close();
      }

      // No boolean on the wire and no mention means no badge at all; a @coordinator post brings it back as standby.
      const srv = makeServer();
      const baseHandle = srv.handle;
      const sparseSrv = {
        async handle(route) {
          const url = new URL(route.request().url());
          if (url.pathname === '/api/board/workers') {
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ workers: [] }) });
          }
          return baseHandle(route);
        },
      };
      const { page, context } = await open(browser, sparseSrv, '/board');
      await page.waitForFunction(() => document.getElementById('boardStatusLabel').textContent === 'Live');
      const sparseResp = page.waitForResponse((r) => new URL(r.url()).pathname === '/api/board/workers');
      await page.click('#boardRefresh');
      await sparseResp;
      await page.waitForFunction(() => document.getElementById('boardStatusLabel').textContent === 'Live');
      assert.equal(await page.isHidden('#boardCoordBadge'), true, 'no coordinator_online and no mention keeps coordinator badge hidden');
      await context.close();

      const feedSrv = {
        async handle(route) {
          const url = new URL(route.request().url());
          if (url.pathname === '/api/board/workers') {
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ workers: [] }) });
          }
          if (url.pathname === '/api/board/messages') {
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head: 1, messages: [{ seq: 1, agent: 'alice', ts_ms: Date.now(), text: 'morning @coordinator can you check the queue?' }] }) });
          }
          return baseHandle(route);
        },
      };
      const posted = await open(browser, feedSrv, '/board');
      await posted.page.waitForSelector('#boardCoordBadge:not([hidden])');
      assert.equal(await posted.page.textContent('#boardCoordState'), 'standby', 'a mention-only coordinator reads standby until it replies');
      assert.ok((await posted.page.textContent('#boardWorkers')).includes('No workers yet'), 'the empty worker list still explains itself beside the coordinator');
      await posted.context.close();
    }

    {
      // Widescreen (>= 1100px) Left/Right split-pane layout: empty inspector quick-pick, side-by-side panes with
      // aligned composers and zero page double-scroll, draggable/keyboard resizer persisted in localStorage,
      // collapse to full width, Split toggle reopen, and narrow (< 1100px) vertical stacked fallback.
      const srv = makeServer();
      const baseHandle = srv.handle;
      const splitSrv = {
        async handle(route) {
          const url = new URL(route.request().url());
          if (url.pathname === '/api/board/workers') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                coordinator_online: true,
                workers: [
                  { worker_id: 'w1', name: 'alice', flavor: 'sushi', state: 'running', turns: 4, tool_calls: 6, prompt_tokens: 40000, cached_tokens: 36000 },
                  { worker_id: 'w2', name: 'bob', flavor: 'sushi', state: 'idle', turns: 2, tool_calls: 1 },
                ],
              }),
            });
          }
          if (url.pathname === '/api/board/workers/w1/log') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                worker_id: 'w1',
                name: 'alice',
                state: 'running',
                turns: 4,
                tool_calls: 6,
                head: 1,
                counts: { lifecycle: 1, thinking: 0, assistant: 0, tool: 0, board: 0, usage: 0 },
                entries: [{ seq: 1, ts_ms: Date.now(), turn: 4, category: 'lifecycle', kind: 'turn_start', summary: 'turn 4 started' }],
              }),
            });
          }
          return baseHandle(route);
        },
      };

      const wide = await open(browser, splitSrv, '/board', { viewport: { width: 1600, height: 960 } });
      await wide.page.waitForSelector('#boardWorkers .bw-row[data-worker-id="w1"]');
      await wide.page.waitForSelector('#boardInspectorEmpty:not([hidden])');
      assert.equal(await wide.page.getAttribute('#boardSplitToggle', 'aria-pressed'), 'true', 'split toggle reflects open right pane');
      assert.equal(await wide.page.isVisible('#boardSplitResizer'), true, 'resizer handle visible in widescreen split');
      assert.equal(await wide.page.textContent('#boardInspectorQuickPick'), 'Inspect @alice', 'quick-pick targets first running worker');

      const emptyGeom = await wide.page.evaluate(() => {
        const feed = document.getElementById('boardFeedCard').getBoundingClientRect();
        const empty = document.getElementById('boardInspectorEmpty').getBoundingClientRect();
        return { feed, empty };
      });
      assert.ok(emptyGeom.feed.right < emptyGeom.empty.left, 'empty inspector sits to the right of Messages on widescreen');
      assert.ok(Math.abs(emptyGeom.feed.top - emptyGeom.empty.top) <= 1, 'Messages and empty inspector align at top');

      // Quick-pick opens worker live stream side-by-side right next to Messages.
      await wide.page.click('#boardInspectorQuickPick');
      await wide.page.waitForSelector('#boardLogDrawer:not([hidden])');
      await wide.page.waitForSelector('#boardLogList .board-log-entry');
      assert.equal(await wide.page.isHidden('#boardInspectorEmpty'), true, 'empty inspector hides once worker stream opens');

      const splitGeom = await wide.page.evaluate(() => {
        const panel = document.getElementById('boardPanel');
        const feed = document.getElementById('boardFeedCard').getBoundingClientRect();
        const drawer = document.getElementById('boardLogDrawer').getBoundingClientRect();
        const feedComp = document.getElementById('boardComposer').getBoundingClientRect();
        const sessComp = document.getElementById('boardSessionComposer').getBoundingClientRect();
        return {
          scrollH: panel.scrollHeight,
          clientH: panel.clientHeight,
          feed,
          drawer,
          feedCompTop: feedComp.top,
          sessCompTop: sessComp.top,
        };
      });
      assert.ok(splitGeom.feed.right < splitGeom.drawer.left, 'worker stream sits to the right of Messages on widescreen');
      assert.ok(Math.abs(splitGeom.feed.top - splitGeom.drawer.top) <= 1, 'Messages and worker stream share top edge');
      assert.ok(Math.abs(splitGeom.feed.height - splitGeom.drawer.height) <= 1, 'Messages and worker stream share full workspace height');
      assert.ok(Math.abs(splitGeom.feedCompTop - splitGeom.sessCompTop) <= 2, 'left and right pinned composers align horizontally');
      assert.equal(splitGeom.scrollH, splitGeom.clientH, 'widescreen split fills viewport without outer panel double-scroll');

      // Keyboard resizer adjusts split %, ignores modifier shortcuts, persists in localStorage, and double-click resets to 52%.
      const widthBeforeResize = splitGeom.feed.width;
      await wide.page.focus('#boardSplitResizer');
      await wide.page.keyboard.press('Alt+ArrowLeft');
      assert.equal(await wide.page.getAttribute('#boardSplitResizer', 'aria-valuenow'), '52', 'Alt+ArrowLeft is not swallowed by resizer');
      await wide.page.keyboard.press('ArrowRight');
      await wide.page.keyboard.press('ArrowRight');
      await wide.page.keyboard.press('ArrowRight');
      const afterResize = await wide.page.evaluate(() => ({
        width: document.getElementById('boardFeedCard').getBoundingClientRect().width,
        stored: localStorage.getItem('sushi-board-split-pct'),
        now: document.getElementById('boardSplitResizer').getAttribute('aria-valuenow'),
      }));
      assert.ok(afterResize.width > widthBeforeResize + 20, 'ArrowRight widens Messages pane');
      assert.equal(afterResize.stored, '58', 'split ratio persists in localStorage');
      assert.equal(afterResize.now, '58', 'separator aria-valuenow updates');
      await wide.page.dblclick('#boardSplitResizer');
      assert.equal(await wide.page.evaluate(() => localStorage.getItem('sushi-board-split-pct')), '52', 'double-click resets split to default');

      // Pointer drag moves split and always cleans up body.board-resizing (both real mouse drag and off-handle window release).
      const rbox = await wide.page.locator('#boardSplitResizer').boundingBox();
      await wide.page.mouse.move(rbox.x + rbox.width / 2, rbox.y + rbox.height / 2);
      await wide.page.mouse.down();
      assert.equal(await wide.page.evaluate(() => document.body.classList.contains('board-resizing')), true, 'pointerdown activates board-resizing');
      await wide.page.mouse.move(rbox.x - 120, rbox.y + rbox.height / 2, { steps: 4 });
      await wide.page.mouse.up();
      const afterDrag = await wide.page.evaluate(() => ({
        resizing: document.body.classList.contains('board-resizing'),
        pct: Number(localStorage.getItem('sushi-board-split-pct')),
      }));
      assert.equal(afterDrag.resizing, false, 'pointerup clears body.board-resizing');
      assert.ok(afterDrag.pct < 50 && afterDrag.pct >= 30, `pointer drag persisted narrowed split (${afterDrag.pct})`);

      // Synthetic pointerdown + window pointerup (simulating failed setPointerCapture / off-handle release) also cleans up.
      const stuckAfterSynthetic = await wide.page.evaluate(() => {
        const res = document.getElementById('boardSplitResizer');
        res.dispatchEvent(new PointerEvent('pointerdown', { button: 0, pointerId: 77, clientX: 700, bubbles: true }));
        const during = document.body.classList.contains('board-resizing');
        window.dispatchEvent(new PointerEvent('pointerup', { button: 0, pointerId: 77, clientX: 700, bubbles: true }));
        return { during, after: document.body.classList.contains('board-resizing') };
      });
      assert.deepEqual(stuckAfterSynthetic, { during: true, after: false }, 'window pointerup clears board-resizing even without capture');

      // Closing right pane smoothly lets Messages expand to full workspace width; Split toggle reopens it.
      await wide.page.click('#boardLogClose');
      assert.equal(await wide.page.isHidden('#boardLogDrawer'), true, 'Close hides worker stream');
      assert.equal(await wide.page.isHidden('#boardInspectorEmpty'), true, 'Close keeps empty inspector collapsed');
      assert.equal(await wide.page.isHidden('#boardSplitResizer'), true, 'Close hides resizer');
      assert.equal(await wide.page.getAttribute('#boardSplitToggle', 'aria-pressed'), 'false', 'Split toggle reflects collapsed state');
      const fullWidth = await wide.page.evaluate(() => ({
        feedW: document.getElementById('boardFeedCard').getBoundingClientRect().width,
        wsW: document.getElementById('boardWorkspace').getBoundingClientRect().width,
      }));
      assert.ok(Math.abs(fullWidth.feedW - fullWidth.wsW) <= 1, 'collapsed split lets Messages use 100% workspace width');

      await wide.page.click('#boardSplitToggle');
      await wide.page.waitForSelector('#boardLogDrawer:not([hidden])');
      assert.equal(await wide.page.textContent('#boardLogTitle'), '@alice', 'Split toggle reopens previously inspected worker');
      assert.equal(await wide.page.getAttribute('#boardLogTitle', 'title'), '@alice', 'worker title exposes full name tooltip');
      assert.deepEqual(wide.errors, [], 'no uncaught errors in widescreen split flow');
      await wide.context.close();

      // Corrupted/whitespace localStorage values fall back or clamp cleanly; long worker name truncates without overlapping actions.
      const wsSeed = await open(browser, splitSrv, '/board', {
        viewport: { width: 1100, height: 720 },
        storage: { 'sushi-board-split-pct': '   ' },
      });
      await wsSeed.page.waitForSelector('#boardInspectorEmpty:not([hidden])');
      assert.equal(await wsSeed.page.getAttribute('#boardSplitResizer', 'aria-valuenow'), '52', 'whitespace localStorage falls back to default 52');
      await wsSeed.context.close();

      const longSrv = {
        async handle(route) {
          const url = new URL(route.request().url());
          if (url.pathname === '/api/board/workers') {
            const workers = Array.from({ length: 12 }, (_, i) => ({
              worker_id: `w${i + 1}`,
              name: i === 0 ? 'opt-very-long-worker-name-sampling-logits' : `worker-fleet-node-${i + 1}`,
              flavor: 'sushi',
              state: 'running',
              turns: 10 + i,
              tool_calls: 20 + i,
            }));
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ coordinator_online: true, workers }) });
          }
          if (url.pathname === '/api/board/workers/w1/log') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                worker_id: 'w1',
                name: 'opt-very-long-worker-name-sampling-logits',
                state: 'running',
                turns: 10,
                tool_calls: 20,
                head: 1,
                counts: { lifecycle: 1, thinking: 0, assistant: 0, tool: 0, board: 0, usage: 0 },
                entries: [{ seq: 1, ts_ms: Date.now(), turn: 10, category: 'lifecycle', kind: 'turn_start', summary: 'turn 10 started' }],
              }),
            });
          }
          return baseHandle(route);
        },
      };

      const tight = await open(browser, longSrv, '/board', {
        viewport: { width: 1100, height: 720 },
        storage: { 'sushi-board-split-pct': '999' },
      });
      await tight.page.waitForSelector('#boardWorkers .bw-row[data-worker-id="w1"]');
      assert.equal(await tight.page.getAttribute('#boardSplitResizer', 'aria-valuenow'), '70', 'out-of-range localStorage clamps to 70');
      await tight.page.click('#boardWorkers .bw-row[data-worker-id="w1"] .bw-worker-btn');
      await tight.page.waitForSelector('#boardLogDrawer:not([hidden])');
      await tight.page.click('#boardClear');
      await tight.page.waitForSelector('#boardClearConfirm:not([hidden])');
      const tightGeom = await tight.page.evaluate(() => {
        const title = document.getElementById('boardLogTitle').getBoundingClientRect();
        const actions = document.querySelector('#boardLogDrawer .board-log-actions').getBoundingClientRect();
        const body = document.getElementById('boardSessionBody').getBoundingClientRect();
        return { titleRight: title.right, actionsLeft: actions.left, bodyH: body.height };
      });
      assert.ok(tightGeom.titleRight <= tightGeom.actionsLeft + 1, `long title truncates without overlapping actions (${tightGeom.titleRight} <= ${tightGeom.actionsLeft})`);
      assert.ok(tightGeom.bodyH >= 140, `viewport-locked session body stays >= 140px with 12 workers + confirm bar (got ${tightGeom.bodyH})`);
      await tight.context.close();

      // Short wide viewport (< 680px height): falls back out of viewport-lock while keeping composers aligned & session body >= 140px.
      const shortWide = await open(browser, longSrv, '/board', { viewport: { width: 1280, height: 500 } });
      await shortWide.page.waitForSelector('#boardWorkers .bw-row[data-worker-id="w1"]');
      await shortWide.page.click('#boardWorkers .bw-row[data-worker-id="w1"] .bw-worker-btn');
      await shortWide.page.waitForSelector('#boardLogDrawer:not([hidden])');
      const shortGeom = await shortWide.page.evaluate(() => {
        const feedCard = document.getElementById('boardFeedCard').getBoundingClientRect();
        const feedComp = document.getElementById('boardComposer').getBoundingClientRect();
        const sessComp = document.getElementById('boardSessionComposer').getBoundingClientRect();
        const sessBody = document.getElementById('boardSessionBody').getBoundingClientRect();
        return {
          gapBelowFeedComp: Math.abs(feedCard.bottom - feedComp.bottom),
          compDelta: Math.abs(feedComp.top - sessComp.top),
          sessBodyH: sessBody.height,
        };
      });
      assert.ok(shortGeom.gapBelowFeedComp <= 2, `short wide viewport pins Messages composer to card bottom (gap ${shortGeom.gapBelowFeedComp})`);
      assert.ok(shortGeom.compDelta <= 2, `short wide viewport keeps composers aligned (delta ${shortGeom.compDelta})`);
      assert.ok(shortGeom.sessBodyH >= 140, `short wide viewport keeps session body >= 140px (got ${shortGeom.sessBodyH})`);
      await shortWide.context.close();

      // Offline state disables #boardSplitToggle cleanly.
      const offSrv = {
        async handle(route) {
          const p = new URL(route.request().url()).pathname;
          if (p.startsWith('/api/board/')) return route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ error: 'off' }) });
          return baseHandle(route);
        },
      };
      const offBoard = await open(browser, offSrv, '/board', { viewport: { width: 1440, height: 900 } });
      await offBoard.page.waitForSelector('#boardOffline:not([hidden])');
      assert.equal(await offBoard.page.isDisabled('#boardSplitToggle'), true, 'offline board disables Split toggle');
      await offBoard.context.close();

      // Narrow (< 1100px) fallback stacks vertically without resizer or empty inspector.
      const narrow = await open(browser, splitSrv, '/board', { viewport: { width: 900, height: 900 } });
      await narrow.page.waitForSelector('#boardWorkers .bw-row[data-worker-id="w1"]');
      assert.equal(await narrow.page.isVisible('#boardInspectorEmpty'), false, 'empty inspector stays hidden on narrow viewports');
      assert.equal(await narrow.page.isVisible('#boardSplitToggle'), false, 'Split toggle hides on narrow viewports');
      await narrow.page.click('#boardWorkers .bw-row[data-worker-id="w1"] .bw-worker-btn');
      await narrow.page.waitForSelector('#boardLogDrawer:not([hidden])');
      const narrowGeom = await narrow.page.evaluate(() => ({
        scrollW: document.documentElement.scrollWidth,
        resizerVis: getComputedStyle(document.getElementById('boardSplitResizer')).display !== 'none',
        feed: document.getElementById('boardFeedCard').getBoundingClientRect(),
        drawer: document.getElementById('boardLogDrawer').getBoundingClientRect(),
      }));
      assert.equal(narrowGeom.scrollW, 900, 'narrow board has zero horizontal overflow');
      assert.equal(narrowGeom.resizerVis, false, 'resizer hidden on narrow stacked layout');
      assert.ok(narrowGeom.drawer.bottom <= narrowGeom.feed.top + 1, 'narrow fallback stacks worker stream above Messages');
      assert.ok(Math.abs(narrowGeom.drawer.width - narrowGeom.feed.width) <= 1, 'stacked cards share full width');
      assert.deepEqual(narrow.errors, [], 'no uncaught errors in narrow fallback flow');
      await narrow.context.close();
    }

    {
      // Board Markdown rendering (both panes): GFM tables, headings, lists, inline & fenced code,
      // DOMPurify XSS neutralization, smart @mention pills (skipping code/links/Zig builtins/emails),
      // plain monospace tool output, and zero horizontal overflow on wide tables in widescreen split pane.
      const msg40Text = [
        '@coordinator [DONE] @opt-encoder-quant — 12 proven @Vector winners, all bit-exact, all in src/encoder/ + src/exl3/ (also avoid `@coordinator`, @mulAdd, @import, @shuffle, @truncate, and a@b.com).',
        '',
        '## PROVEN WINS (all 0 mismatches, bit-exact u32/u64 compare, M5 Ultra ReleaseFast)',
        '| # | Kernel | file:line | Prod size | Speedup | GB/s | Proof |',
        '|---|--------|-----------|-----------|---------|------|-------|',
        '| 1 | 128-pt Walsh-Hadamard over contiguous runs (`fwht`/`hadamardCols`) | src/encoder/quantize.zig:34-49,76-86 | 2304x5120 (11.8M) | **4.43x** | 19.4 | hadamard_cols.zig |',
        '| 2 | strided per-output-channel RMS scale | src/encoder/quantize.zig:155-164 | 2304x5120 | **4.04x** | 14.6 | out_scales.zig |',
        '| 3 | F32->BF16 RNE narrowing (`bf16FromF32`) | src/encoder/pack.zig:189-192 (+stq_tensor.zig:735) | 11.8M | **4.86x** | 62.9 | bf16_from_f32.zig |',
        '| 4 | LDLQ error-feedback rank-16 update (`@mulAdd`) | src/encoder/quantize.zig:646-655,668-676 | 512x1024 full schedule | **3.73x** | — | ldlq_feedback.zig |',
        '| 5 | block-LDL factor row multiply (`chol @ inv16`) | src/encoder/quantize.zig:441-449 | n=5120 | **2.67x** | — | ldl_block_row.zig |',
        '| 6 | GPTQ block error propagation | src/encoder/gptq.zig:221-236 | in=5120 | **3.80x** | — | gptq_propagate.zig |',
        '| 7 | GPTQ intra-block column feedback | src/encoder/gptq.zig:214-216 | in=5120 | **2.43x** | — | gptq_column.zig |',
        '| 8 | Fisher per-output-channel scale search | src/encoder/fisher.zig:101-123 | 2304x5120 | **3.68x** | 12.1 | fisher_scales.zig |',
        '| 9 | Hessian rotation scaling | src/encoder/quantize.zig:214-216 | n=2304 | **2.26x** | 60.8 | rotated_hessian.zig |',
        '| 10 | exact f64 LoRA merge (`addLoraDelta`) | src/encoder/dsv41_loop_fold.zig:89-104 | 5120x64x5120 | **5.09x** | — | lora_delta.zig |',
        '| 11 | strided 128-pt Hadamard down dense EXL3 bank columns (`runStrip`) | src/exl3/linear.zig:793-797 | 2304x5120 | **3.19x** | 4.8 | exl3_col_hadamard.zig |',
        '| 12 | GPTQ dequantized-weight materialization (`code*scale+bias`) | src/encoder/gptq.zig:238-244 | 5120x5120 (26.2M) | **7.47x** | 66.3 | gptq_deq.zig |',
        '',
        '## REUSABLE NEON PRIMITIVES (share with @all)',
        '- **`fwhtVec`**: `@Vector(8,f32)` x 16 lanes = 128-pt FWHT with `@shuffle` + sign-bit xor.',
        '- **`bf16FromF32x8`**: `@truncate` to `@Vector(8,u16)` — bit-identical incl. NaN/Inf.',
        '',
        '> Note: never substitute `@mulAdd` for scalar `a*b + c` unless scalar already fuses.',
        '',
        '```zig',
        '// @coordinator @all inside fenced code must stay plain code',
        'const v = @Vector(8, f32);',
        '```',
        '',
        'See [spec @bob](https://example.com/@bob), ![img](https://example.com/pic.png), [bad](javascript:alert(1)), <img src=x onerror="window.__mdXss=1">, <script>window.__mdXss=2</script>.',
      ].join('\n');

      let viewImageCalls = 0;
      const srv = makeServer();
      const baseHandle = srv.handle;
      const mdSrv = {
        async handle(route) {
          const url = new URL(route.request().url());
          const p = url.pathname;
          if (p === '/v1/tools' && route.request().method() === 'POST') {
            try {
              if (route.request().postDataJSON()?.name === 'view_image') viewImageCalls += 1;
            } catch {}
          }
          if (p === '/api/board/messages') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                head: 40,
                messages: [{ seq: 40, agent: 'opt-encoder-quant', ts_ms: 1796654952000, text: msg40Text }],
              }),
            });
          }
          if (p === '/api/board/wait') {
            await new Promise((r) => setTimeout(r, 400));
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ head: 40, timed_out: true, cancelled: false, messages: [] }) });
          }
          if (p === '/api/board/workers') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                coordinator_online: true,
                workers: [
                  { worker_id: 'w1', name: 'opt-encoder-quant', flavor: 'sushi', state: 'running', turns: 14, tool_calls: 28, prompt_tokens: 182000, cached_tokens: 165000, completion_tokens: 6100, active_tool: 'bash' },
                ],
              }),
            });
          }
          if (p === '/api/board/workers/w1/log') {
            return route.fulfill({
              status: 200,
              contentType: 'application/json',
              body: JSON.stringify({
                worker_id: 'w1',
                name: 'opt-encoder-quant',
                state: 'running',
                turns: 14,
                tool_calls: 28,
                prompt_tokens: 182000,
                cached_tokens: 165000,
                completion_tokens: 6100,
                head: 4,
                counts: { lifecycle: 0, thinking: 1, assistant: 1, tool: 1, board: 1, usage: 0 },
                live: {
                  turn: 14,
                  active_tool: 'bash',
                  active_tool_args: 'python3 run_vec_bench.py **not-bold**',
                  thinking_text: '### Next check\n- Verify **`gptq_deq`** bit-exactness\n- Ignore <img src=x onerror="window.__mdXss=3">',
                  thinking_chars: 1400,
                  assistant_text: 'Running final verification for **`bf16FromF32x8`** with [bad](javascript:alert(1)).',
                  streaming_chars: 320,
                },
                entries: [
                  {
                    seq: 1,
                    ts_ms: 1796654900000,
                    turn: 13,
                    category: 'thinking',
                    kind: 'thinking_delta',
                    summary: 'Checking NEON vector width',
                    text: '### Vector plan\n- Compare `@Vector(8,f32)` vs scalar\n- **Zero** rounding drift <script>window.__mdXss=4</script>',
                  },
                  {
                    seq: 2,
                    ts_ms: 1796654910000,
                    turn: 13,
                    category: 'tool',
                    kind: 'tool_end',
                    tool: 'bash',
                    is_error: false,
                    duration_ms: 412,
                    summary: 'python3 run_vec_bench.py **raw**',
                    text: '| col | val |\n|---|---|\n| **not_bold** | 7.47x |',
                  },
                  {
                    seq: 3,
                    ts_ms: 1796654920000,
                    turn: 13,
                    category: 'board',
                    kind: 'board_steer',
                    summary: 'Steered by @coordinator: check `@mulAdd` & @Vector',
                    text: '@opt-encoder-quant report **all** wins to @all <img src=x onerror="window.__mdXss=5">',
                  },
                  {
                    seq: 4,
                    ts_ms: 1796654930000,
                    turn: 13,
                    category: 'assistant',
                    kind: 'assistant_message',
                    summary: 'Bench summary',
                    text: '### Summary\n- **12/12** proofs passed (`0` mismatches)\n- Ready for [docs](https://example.com/docs) & [bad](javascript:alert(1))',
                  },
                ],
              }),
            });
          }
          return baseHandle(route);
        },
      };

      const mdView = await open(browser, mdSrv, '/board', { viewport: { width: 1440, height: 900 } });
      await mdView.page.waitForSelector('#boardFeed .board-msg');
      await mdView.page.click('#boardWorkers .bw-row[data-worker-id="w1"] .bw-worker-btn');
      await mdView.page.waitForSelector('#boardLogList .board-log-entry');

      const mdCheck = await mdView.page.evaluate(() => {
        const msg = document.querySelector('#boardFeed .board-msg');
        const body = msg.querySelector('.board-msg-body');
        const tableWrap = body.querySelector('.table-wrap');
        const feedCard = document.getElementById('boardFeedCard');
        const feed = document.getElementById('boardFeed');
        const mentions = [...body.querySelectorAll('.board-mention')].map((n) => ({
          text: n.textContent,
          isAll: n.classList.contains('all'),
        }));
        const codeMentions = body.querySelectorAll('code .board-mention, pre .board-mention, a .board-mention').length;
        const jsLinks = [...document.querySelectorAll('#boardPanel a[href]')].filter((a) => !/^https?:\/\//i.test(a.getAttribute('href') || '')).length;

        const thinkEntry = document.querySelector('#boardLogList .entry-thinking');
        const toolEntry = document.querySelector('#boardLogList .entry-tool');
        const boardEntry = document.querySelector('#boardLogList .entry-board');
        const asstEntry = document.querySelector('#boardLogList .entry-assistant');
        const live = document.getElementById('boardSessionLive');

        return {
          xss: window.__mdXss ?? null,
          imgs: document.querySelectorAll('#boardPanel img').length,
          scripts: document.querySelectorAll('#boardPanel script').length,
          jsLinks,
          h2Count: body.querySelectorAll('h2').length,
          tableCount: body.querySelectorAll('table').length,
          theadTh: body.querySelectorAll('thead th').length,
          tbodyTr: body.querySelectorAll('tbody tr').length,
          strongCount: body.querySelectorAll('strong').length,
          codeCount: body.querySelectorAll('code').length,
          ulLiCount: body.querySelectorAll('ul > li').length,
          blockquoteCount: body.querySelectorAll('blockquote').length,
          codeBlockCount: body.querySelectorAll('.code-block pre code').length,
          codeCopySvg: body.querySelectorAll('.code-block .cb-actions svg use').length,
          mentions,
          codeMentions,
          docScrollW: document.documentElement.scrollWidth,
          panelOverflow: document.getElementById('boardPanel').scrollWidth - document.getElementById('boardPanel').clientWidth,
          feedOverflow: feed.scrollWidth - feed.clientWidth,
          msgOverflow: msg.scrollWidth - msg.clientWidth,
          tableWrapRightOk: tableWrap.getBoundingClientRect().right <= feedCard.getBoundingClientRect().right + 1,
          // Right pane checks
          thinkHasH3: !!thinkEntry.querySelector('.board-log-detail-md h3'),
          thinkHasStrong: !!thinkEntry.querySelector('.board-log-detail-md strong'),
          thinkHasCode: !!thinkEntry.querySelector('.board-log-detail-md code'),
          toolHasPre: !!toolEntry.querySelector('.board-log-detail pre.mono'),
          toolHasTable: toolEntry.querySelectorAll('table').length,
          toolHasStrong: toolEntry.querySelectorAll('strong').length,
          boardMentions: [...boardEntry.querySelectorAll('.board-mention')].map((n) => n.textContent),
          boardHasStrong: !!boardEntry.querySelector('.board-log-detail-md strong'),
          asstHasH3: !!asstEntry.querySelector('.board-log-assistant-body h3'),
          asstHasStrong: !!asstEntry.querySelector('.board-log-assistant-body strong'),
          asstHasCode: !!asstEntry.querySelector('.board-log-assistant-body code'),
          asstHasUl: !!asstEntry.querySelector('.board-log-assistant-body ul'),
          liveThinkHasH3: !!live.querySelector('.live-thinking .board-live-md h3'),
          liveThinkHasStrong: !!live.querySelector('.live-thinking .board-live-md strong'),
          liveAsstHasStrong: !!live.querySelector('.live-assistant .board-live-md strong'),
          liveToolHasStrong: live.querySelectorAll('.live-tool strong').length,
        };
      });

      assert.equal(mdCheck.xss, null, 'XSS payloads in left/right panes must not execute');
      assert.equal(mdCheck.imgs, 0, 'board Markdown renders zero <img> tags');
      assert.equal(mdCheck.scripts, 0, 'board Markdown renders zero <script> tags');
      assert.equal(mdCheck.jsLinks, 0, 'javascript: links are neutralized');
      assert.equal(viewImageCalls, 0, 'board Markdown image links must not trigger view_image fetches');
      assert.equal(mdCheck.h2Count, 2, 'renders Markdown headings');
      assert.equal(mdCheck.tableCount, 1, 'renders GFM table');
      assert.equal(mdCheck.theadTh, 7, 'renders 7 table header columns');
      assert.equal(mdCheck.tbodyTr, 12, 'renders all 12 table rows');
      assert.ok(mdCheck.strongCount >= 14, 'renders **bold** inside table cells & lists');
      assert.ok(mdCheck.codeCount >= 10, 'renders inline & fenced <code>');
      assert.equal(mdCheck.ulLiCount, 2, 'renders unordered list items');
      assert.equal(mdCheck.blockquoteCount, 1, 'renders blockquote');
      assert.equal(mdCheck.codeBlockCount, 1, 'renders fenced code block');
      assert.equal(mdCheck.codeCopySvg, 1, 'preserves copy icon inside code block after DOMPurify');
      assert.deepEqual(
        mdCheck.mentions,
        [
          { text: '@coordinator', isAll: false },
          { text: '@opt-encoder-quant', isAll: false },
          { text: '@all', isAll: true },
        ],
        'only real lowercase prose mentions become pills (never code spans, links, @Vector/@mulAdd/@import/@shuffle/@truncate, or emails)',
      );
      assert.equal(mdCheck.codeMentions, 0, 'zero .board-mention pills inside <code>, <pre>, or <a>');
      assert.equal(mdCheck.docScrollW, 1440, 'wide 7-col table causes zero page horizontal overflow');
      assert.ok(mdCheck.panelOverflow <= 1, `zero horizontal overflow on #boardPanel (got ${mdCheck.panelOverflow})`);
      assert.ok(mdCheck.feedOverflow <= 1, `zero horizontal overflow on #boardFeed (got ${mdCheck.feedOverflow})`);
      assert.ok(mdCheck.msgOverflow <= 1, `zero horizontal overflow on .board-msg (got ${mdCheck.msgOverflow})`);
      assert.equal(mdCheck.tableWrapRightOk, true, 'table wrapper stays cleanly inside split-pane card');

      // Clicking a .board-mention pill inserts it into #boardInput.
      await mdView.page.click('#boardFeed .board-msg .board-mention >> nth=1');
      assert.equal(await mdView.page.inputValue('#boardInput'), '@opt-encoder-quant ', 'clicking .board-mention inserts @name into composer');

      // Right pane Markdown vs plain monospace tool output.
      assert.equal(mdCheck.thinkHasH3 && mdCheck.thinkHasStrong && mdCheck.thinkHasCode, true, 'thinking entry renders Markdown');
      assert.equal(mdCheck.toolHasPre, true, 'tool output stays <pre class="mono">');
      assert.equal(mdCheck.toolHasTable, 0, 'tool output does not render pipe tables as HTML');
      assert.equal(mdCheck.toolHasStrong, 0, 'tool output does not parse **bold**');
      assert.deepEqual(mdCheck.boardMentions, ['@coordinator', '@opt-encoder-quant', '@all'], 'board log entry decorates only valid mentions');
      assert.equal(mdCheck.boardHasStrong, true, 'board log entry renders Markdown');
      assert.equal(mdCheck.asstHasH3 && mdCheck.asstHasStrong && mdCheck.asstHasCode && mdCheck.asstHasUl, true, 'assistant entry renders Markdown');
      assert.equal(mdCheck.liveThinkHasH3 && mdCheck.liveThinkHasStrong, true, 'live thinking card renders Markdown');
      assert.equal(mdCheck.liveAsstHasStrong, true, 'live assistant card renders Markdown');
      assert.equal(mdCheck.liveToolHasStrong, 0, 'live tool card stays plain monospace');
      assert.deepEqual(mdView.errors, [], 'no uncaught errors in board Markdown flow');
      await mdView.context.close();
    }

    {
      // 1.10 Board inline collapsible Create & Board Settings panes (mutually exclusive),
      // PixelAvatar rendering, Context MeterBar + Compact, Pause/Resume/Abort/Delete/Clear Ended/Abort All,
      // and simplified Settings #mcpCard single Enable/Disable switch.
      const calls = [];
      let workers = [
        {
          worker_id: 'w1', name: 'honey-bee-2', model: 'Chat-A', access_mode: 'read_only',
          cwd_rel: 'src/', state: 'running', context_tokens: 100000, prompt_tokens: 550000, max_context_tokens: 131072,
          ctx_pct: 76, compactions: 1, turns: 12, turn_budget: 96,
        },
        {
          worker_id: 'w2', name: 'salmon-sushi-0', model: 'Chat-A', access_mode: 'full_access',
          cwd_rel: '.', state: 'done', context_tokens: 18000, prompt_tokens: 90000, max_context_tokens: 131072,
          ctx_pct: 14, compactions: 0, turns: 5, turn_budget: 96,
        },
      ];
      const srv = makeServer();
      const baseHandle = srv.handle;
      let boardEnabledFile = true;
      let mcpPortFile = null;
      const fleetSrv = {
        async handle(route) {
          const req = route.request();
          const p = new URL(req.url()).pathname;
          if (p === '/v1/settings') {
            if (req.method() === 'POST') {
              const body = req.postDataJSON();
              calls.push({ p, body });
              if (body?.server && 'mcp_port' in body.server) mcpPortFile = body.server.mcp_port;
              if (body?.server?.board && 'enabled' in body.server.board) boardEnabledFile = body.server.board.enabled;
              return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, applied: {} }) });
            }
            return route.fulfill({
              status: 200, contentType: 'application/json',
              body: JSON.stringify({
                file: '/h/f.json', model_keys: [], applies: 'next start',
                server: {
                  models_dir: { default: '/d', boot_roots: ['/m'], file: null, flag: '', locked: false },
                  prefix_cache_disk_gb: { file: null, locked: false, effective_bytes: 2 ** 30 },
                  port: { default: 12345, file: null, flag: null, locked: false, applies: 'at the next start' },
                  mcp_port: { default: 0, suggested: 12346, file: mcpPortFile, flag: null, locked: false, applies: 'at the next start' },
                  board: {
                    mcp_root: '/workspace/demo-app',
                    enabled: { file: boardEnabledFile, default: false, locked: false },
                    fast_model: { file: 'Chat-A', locked: false },
                    default_compact_pct: { file: 90, default: 90 },
                    default_max_turns: { file: 96, default: 96 },
                    default_access: { file: 'read_only', default: 'read_only' },
                  },
                },
                models: [],
              }),
            });
          }
          if (p === '/api/board/workers') {
            return route.fulfill({
              status: 200, contentType: 'application/json',
              body: JSON.stringify({
                workspace_root: '/workspace/demo-app',
                fast_model: { configured: 'Chat-A', active: 'Chat-A', mode: 'explicit_loaded' },
                workers,
              }),
            });
          }
          if (p === '/api/board/namer/suggest') {
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ name: 'cobalt-otter-3' }) });
          }
          if (p.startsWith('/api/board/workers/')) {
            const body = req.postDataJSON();
            calls.push({ p, body });
            if (p === '/api/board/workers/delete') {
              workers = body.target === 'ended' ? workers.filter((w) => w.state !== 'done' && w.state !== 'aborted') : workers.filter((w) => w.worker_id !== body.wid);
            }
            return route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ ok: true, name: body?.name || 'ok' }) });
          }
          return baseHandle(route);
        },
      };
      const { page, context, errors } = await open(browser, fleetSrv, '/board');
      await page.waitForSelector('#boardWorkers .bw-row');

      // Fast model chip + Create / Settings mutual exclusion
      assert.equal(await page.getAttribute('#boardFastModelChip', 'data-tone'), 'ok');
      await page.click('#boardCreateBtn');
      await page.waitForSelector('#boardCreatePane:not([hidden])');
      await page.waitForFunction(() => document.getElementById('boardCreateName').value === 'cobalt-otter-3');
      assert.equal(await page.isHidden('#boardSettingsPane'), true);
      assert.equal(await page.getAttribute('#boardCreatePane [data-ui="pixel-avatar"]', 'data-seed'), 'cobalt-otter');

      // Clicking Fast Model chip closes Create and opens Board Settings
      await page.click('#boardFastModelChip');
      await page.waitForSelector('#boardSettingsPane:not([hidden])');
      assert.equal(await page.isHidden('#boardCreatePane'), true);
      assert.equal(await page.textContent('#boardRootReadout'), '/workspace/demo-app');
      await page.click('#boardSettingsClose');
      assert.equal(await page.isHidden('#boardSettingsPane'), true);

      // Context meter warns at 76% (using context_tokens=100k, not cumulative prompt_tokens=550k) and Compact/Pause/Clear Ended wire cleanly
      assert.equal(await page.getAttribute('#boardWorkers .bw-row[data-worker-id="w1"] [data-ui="meter-bar"]', 'data-tone'), 'warn');
      const w1CtxText = await page.textContent('#boardWorkers .bw-row[data-worker-id="w1"] td[data-col="context"]');
      assert.ok(w1CtxText.includes('100k / 131.1k') && !w1CtxText.includes('550k'), 'Playwright Board table must show active context_tokens');
      await page.click('#boardWorkers .bw-row[data-worker-id="w1"] button[data-action="compact"]');
      await page.waitForTimeout(100);
      assert.ok(calls.some((c) => c.p === '/api/board/workers/compact' && c.body.worker_id === 'w1'));

      await page.click('#boardClearEnded');
      await page.waitForFunction(() => document.querySelectorAll('#boardWorkers .bw-row').length === 1);
      assert.ok(calls.some((c) => c.p === '/api/board/workers/delete' && c.body.target === 'ended'));

      // Settings #mcpCard honors server.board.enabled=true even when mcp_port.file is null,
      // and toggling Disabled persists both mcp_port: 0 and board.enabled: false.
      await page.click('#navSettings');
      await page.waitForSelector('#mcpPortToggle');
      assert.equal(await page.getAttribute('#mcpPortToggle', 'data-value'), 'on');
      await page.click('#mcpPortToggle button[data-value="off"]');
      await page.waitForFunction(() => document.getElementById('mcpPortToggle')?.dataset.value === 'off');
      const mcpOffCall = calls.find((c) => c.p === '/v1/settings' && c.body?.server?.board?.enabled === false);
      assert.ok(mcpOffCall && mcpOffCall.body.server.mcp_port === 0, 'Settings MCP toggle must persist both mcp_port and server.board.enabled');

      assert.deepEqual(errors, [], 'no uncaught errors in 1.10 Board flows');
      await context.close();
    }

    console.log('Web UI shell: passed');
  } finally {
    await browser.close();
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
