(() => {
  const elCache = new Map();
  const $ = id => {
    let node = elCache.get(id);
    if (node === undefined) {
      node = document.getElementById('dash' + id.replace(/(^|-)(\w)/g, (_, __, c) => c.toUpperCase()));
      if (node) elCache.set(id, node);
    }
    return node;
  };
  const store = {
    get(k, d) { try { return localStorage.getItem('sushi-dash:' + k) ?? d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem('sushi-dash:' + k, v); } catch {} }
  };
  $('interval').value = store.get('interval', '2000');
  if (!$('interval').value) $('interval').value = '2000'; // a remembered value from an older option list
  $('window').value = store.get('window', '300');
  if (!$('window').value) $('window').value = '300'; // a remembered value the list lacks
  const windowMs = () => (+$('window').value || 300) * 1000;

  let paused = false, timer = null, inflight = false, repoll = false, refetch = false, shownWindow = windowMs();
  let dashActive = false, lastData = null, bgStopped = false, lastPollAt = 0, lastServerAt = 0, failures = 0;
  let restartNote = '', restartAt = 0, metricsOff = false, prevWrites = null, prevExperts = null, feedOffline = false;
  const restarts = []; // server times the process was seen restarting, drawn on the charts

  $('interval').addEventListener('change', () => { store.set('interval', $('interval').value); restart(); });
  // A wider window asks the server for everything again (the page trimmed what lay outside the old one), also while paused.
  $('window').addEventListener('change', () => {
    store.set('window', $('window').value);
    const wider = windowMs() > shownWindow; shownWindow = windowMs();
    if (wider) { refetch = true; restart(true); } else { trim(srvNow || Date.now()); drawAll(); }
  });
  const series = { t: [], gen: [], pre: [], run: [], rep: [], wait: [], pref: [], batch: [], gpu: [], mem: [], act: [], cache: [], other: [], mhz: [], clk: [] }; // clk: the clock as a share of its top, cached on seriesVersion
  let seriesVersion = 0, clkVer = -1, clkMaxVer = -1;
  const chartCache = new Map();
  function lowerBound(arr, target) {
    let lo = 0, hi = arr.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (arr[mid] < target) lo = mid + 1; else hi = mid; }
    return lo;
  }
  function lowerBoundT(arr, target) {
    let lo = 0, hi = arr.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (arr[mid].t < target) lo = mid + 1; else hi = mid; }
    return lo;
  }
  const lastGen = new Map(); // request_id -> {gen, t}
  const finished = []; // {t, rate, tokens, restored}: the prefill speed of each finished request, drawn as the prefill chart
  const reqs = []; // {t, computed, restored}: the prompt tokens of every request that read a prompt, for the cached-vs-computed bars
  const specReqs = []; // {t, mode, rounds, drafted, accepted}: each request that speculated, for the acceptance dots
  const lastReq = { pre: null, dec: null }; // {rate, tokens, t} of the latest finished request that has a speed
  const seenReq = new Map(); // "id@t_ms" -> t_ms: the request log repeats a request until a history sample passes it
  let startedMs = 0, srvNow = 0, modelsKnown = false; // process start and the newest server time seen, both server clock
  // The server keeps the history (one sample per sampler tick); the page asks for what it has not seen, so a tab that
  // was in the background fills in on return and every point is plotted at the server's own time.
  let lastHistT = 0, histPrev = null, preRun = null, lastRates = { gen: 0, pre: 0 };
  const HIST = { t: 0, gen: 1, pre: 2, run: 3, wait: 4, pref: 5, batch: 6, gpu: 7, mem: 8, act: 9, cache: 10, mhz: 11 };
  const HIST_FIELD = { t: 't_ms', gen: 'gen_tokens', pre: 'prefill_tokens', run: 'running', wait: 'waiting', pref: 'prefilling', batch: 'batched', gpu: 'gpu_pct', mem: 'memory_mb', act: 'mlx_active', cache: 'mlx_cache', mhz: 'gpu_mhz' };
  let clockMax = 0; // gpu_clock_max_mhz; 0 when the server cannot read the GPU clock
  const GAP_MS = 3.5 * 2000; // more than this between two samples is a gap, drawn as one

  $('pause').onclick = () => {
    paused = !paused; $('pause').textContent = paused ? 'Resume' : 'Pause';
    if (paused) {
      clearTimeout(timer);
      syncServerTimer();
      put($('status'), 'Paused');
      putClass($('status'), '');
      putClass($('dot'), 'dot off');
      $('dot').title = 'Paused';
      setData($('status-pill'), 'tone', 'neutral');
    } else restart();
  };

  // Writes only what changed, so an unchanged poll touches no DOM.
  const put = (el, text) => { if (el && el.textContent !== text) el.textContent = text; };
  const putClass = (el, cls) => { if (el && el.className !== cls) el.className = cls; };
  const setAttr = (el, k, v) => {
    if (!el) return;
    if (v == null || v === false) { if (el.hasAttribute(k)) el.removeAttribute(k); }
    else { const s = String(v); if (el.getAttribute(k) !== s) el.setAttribute(k, s); }
  };
  const setData = (el, k, v) => { if (!el) return; const s = String(v); if (el.dataset[k] !== s) el.dataset[k] = s; };
  const setHidden = (el, h) => { if (el && el.hidden !== Boolean(h)) el.hidden = Boolean(h); };
  function syncPill(el, label, tone, dot) {
    if (!el) return;
    if (el._lbl === undefined || (el._lbl ? !el._lbl.isConnected : el.firstElementChild)) {
      el._lbl = el.querySelector('.ui-pill-label');
    }
    if (!el._lbl && (dot !== undefined || el._dot?.isConnected || (el.firstElementChild && el.querySelector('.dot')))) {
      el._lbl = document.createElement('span');
      el._lbl.className = 'ui-pill-label';
      el.appendChild(el._lbl);
    }
    put(el._lbl || el, label);
    if (tone != null) setData(el, 'tone', tone);
    if (dot !== undefined) {
      setData(el, 'dot', dot || 'none');
      if (el._dot === undefined || (el._dot ? !el._dot.isConnected : el.firstElementChild)) {
        el._dot = el.querySelector('.dot');
      }
      const d = el._dot;
      if (d) { setHidden(d, !dot); putClass(d, dot ? 'dot ' + dot : 'dot'); }
    }
  }
  function syncMeter(wrapEl, fillEl, value, max, thresholds, fallbackTone = 'info') {
    const m = window.SushiUI.MeterBar.sync(wrapEl, fillEl, { value, max, thresholds, tone: fallbackTone });
    return { pct: m.pct, tone: m.tone };
  }
  const fmt = (n, d = 0) => n == null || !isFinite(n) ? '-' : n.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
  const fmtInt = n => fmt(n, 0);
  const compact = n => n >= 999995000 ? fmt(n / 1e9, 2) + 'B' : n >= 999950 ? fmt(n / 1e6, 2) + 'M' : n >= 1e4 ? fmt(n / 1e3, 1) + 'k' : fmtInt(n);
  const fmtHistTok = v => {
    if (v == null || !isFinite(v)) return '-';
    if (v < 1024) return String(Math.round(v));
    if (v < 999.5 * 1024) return v < 100 * 1024 ? (v / 1024).toFixed(1).replace(/\.0$/, '') + 'k' : Math.round(v / 1024) + 'k';
    return v < 100 * 1048576 ? (v / 1048576).toFixed(1).replace(/\.0$/, '') + 'm' : Math.round(v / 1048576) + 'm';
  };
  const gib = b => b / 1073741824;
  const bytes = b => b >= 1023.95 * 1048576 ? fmt(gib(b), 2) + ' GiB' : b >= 1023.5 * 1024 ? fmt(b / 1048576, 1) + ' MiB' : fmt(b / 1024, 0) + ' KiB';
  const span = s => s < 60 ? s + 's' : s < 3600 ? Math.round(s / 60) + 'm' : Math.floor(s / 3600) + 'h' + (s % 3600 ? Math.round(s % 3600 / 60) + 'm' : '');
  // Each unit is picked after rounding, so 59.996 s reads 1m 0s and not 60.00 s.
  const secs = s => !isFinite(s) ? '-' : s < 0.9995 ? fmt(s * 1000, 0) + ' ms' : s < 59.995 ? fmt(s, 2) + ' s' : Math.floor(Math.round(s) / 60) + 'm ' + Math.round(s) % 60 + 's';
  const mean = h => h && h.count ? h.sum / h.count : NaN;
  // Standard Prometheus linear histogram_quantile interpolation over cumulative bucket_counts.
  function histogramQuantile(h, q) {
    if (!h || !h.count || !Number.isFinite(q) || !Array.isArray(h.bounds) || !Array.isArray(h.bucket_counts) || !h.bounds.length || h.bucket_counts.length < h.bounds.length) return null;
    const total = h.bucket_counts[h.bucket_counts.length - 1] || h.count;
    if (!(total > 0)) return null;
    const rank = Math.max(0, Math.min(1, q)) * total;
    if (rank <= 0) return { value: 0, overflow: false };
    const n = h.bounds.length;
    let lo = 0, hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (h.bucket_counts[mid] < rank) lo = mid + 1; else hi = mid;
    }
    if (lo >= n) return { value: h.bounds[n - 1], overflow: true };
    const hiCount = h.bucket_counts[lo];
    const loCount = lo ? h.bucket_counts[lo - 1] : 0;
    const loBound = lo ? h.bounds[lo - 1] : 0;
    const hiBound = h.bounds[lo];
    const delta = hiCount - loCount;
    const frac = delta > 0 ? Math.max(0, Math.min(1, (rank - loCount) / delta)) : 1;
    return { value: loBound + (hiBound - loBound) * frac, overflow: false };
  }
  const fmtLatQ = r => !r ? '-' : (r.overflow ? '>' : '') + secs(r.value);
  const fmtTokQ = r => !r ? '-' : (r.overflow ? '>' : '') + compact(Math.round(r.value));

  // tone: false = live, true = an error, 'off' = nothing is wrong, the feed is just not running.
  function setStatus(msg, tone, title) {
    if (paused) return;
    const dot = $('dot'), t = title || msg;
    if (dot.title !== t) dot.title = t;
    put($('status'), msg);
    putClass($('status'), tone === true ? 'err' : '');
    putClass(dot, 'dot ' + (tone === true ? 'err' : tone === 'off' ? 'off' : 'ok'));
    setData($('status-pill'), 'tone', tone === true ? 'err' : tone === 'off' ? 'neutral' : 'ok');
  }

  // The server answers 503 on /metrics.json exactly while metrics are off; POST /metrics/enable turns them on.
  const offBanner = window.SushiUI?.Banner?.bind($('off-error')) || null;
  function syncEnableButton() {
    setHidden($('off'), !metricsOff);
    const feed = metricsOff ? 'off' : 'on';
    setData($('panel'), 'feed', feed);
    if (!metricsOff && !$('off-error').hidden) {
      if (offBanner) offBanner.clear(); else { $('off-error').hidden = true; setData($('off-error'), 'visible', 'false'); }
    }
  }
  $('enable-metrics').onclick = async () => {
    const button = $('enable-metrics');
    button.disabled = true;
    try {
      const r = await api('/metrics/enable', { method: 'POST' });
      if (!r.ok) {
        const why = await r.json().then(j => j.error?.message, () => '');
        throw new Error(r.status === 401 ? 'the server wants an API key' : why || 'the server answered with error ' + r.status);
      }
      metricsOff = false; bgStopped = false; failures = 0;
      syncEnableButton();
      restart();
    } catch (e) {
      const why = 'Could not turn on live statistics: ' + (e instanceof TypeError ? 'cannot reach the server' : e.message) + '.';
      setStatus(why, true);
      if (offBanner) offBanner.show(why, { tone: 'err' });
      else { $('off-error').textContent = why; $('off-error').hidden = false; setData($('off-error'), 'visible', 'true'); }
    } finally { button.disabled = false; }
  };

  // A poll in flight keeps its place: the change is polled for the moment it lands. `force` polls once even when paused.
  function restart(force) { clearTimeout(timer); propsAt = 0; if (typeof syncServerTimer === 'function') syncServerTimer(); if (inflight) repoll = true; else if (!paused || force) tick(force); }

  // Switching views and tab visibility ask for an immediate poll; the 2 s minimum still holds across them.
  function pollSoon() {
    clearTimeout(timer);
    if (inflight) { repoll = true; return; }
    const wait = Math.max(0, MIN_GAP - (Date.now() - lastPollAt));
    if (wait) timer = setTimeout(tick, wait); else tick();
  }

  const interval = () => Math.max(MIN_GAP, +$('interval').value || MIN_GAP);
  async function tick(force) {
    clearTimeout(timer);
    if (inflight) return; // the poll in flight re-arms the timer when it ends
    let delay = interval();
    // A hidden dashboard polls only when the chat is idle, so background polling never competes with a chat request.
    const quiet = !dashActive && (chatAbort || bgStopped);
    if ((!paused || force === true) && !document.hidden && !quiet) {
      inflight = true; lastPollAt = Date.now();
      const full = refetch; refetch = false;
      let permanent = false;
      try {
        const ctl = new AbortController(); const to = setTimeout(() => ctl.abort(), Math.max(3000, delay * 2));
        let r;
        try { r = await api('/metrics.json?since=' + (full ? 0 : lastHistT), { signal: ctl.signal }); } finally { clearTimeout(to); }
        permanent = r.status === 503 || r.status === 401;
        metricsOff = r.status === 503;
        syncEnableButton();
        if (r.status === 503) throw new Error('Live statistics are off');
        if (r.status === 401) throw new Error('This server needs its API key. Reload the page and enter it.');
        if (!r.ok) throw new Error('The server answered with error ' + r.status + '. Retrying…');
        update(await r.json(), full);
        failures = 0;
        feedOffline = false;
        setStatus(restartNote && Date.now() - restartAt < RESTART_NOTE_MS ? 'Live. ' + restartNote : 'Live', false, 'Updated ' + new Date().toLocaleTimeString());
      } catch (e) {
        if (full) refetch = true;
        const unreachable = e.name !== 'AbortError' && (e.message === 'Failed to fetch' || e instanceof TypeError);
        const m = e.name === 'AbortError' ? 'Timed out. Retrying…' : unreachable ? 'Offline: cannot reach the server. Check that sushi is running.' : e.message;
        feedOffline = unreachable;
        setStatus(m, metricsOff ? 'off' : true);
        if (dashActive) { if (feedOffline && lastData) render(lastData); else renderCompact(); }
        // Metrics off or a missing key will not fix itself while hidden; other errors back off and retry.
        if (permanent) { if (!dashActive) bgStopped = true; } else { failures += 1; delay = Math.max(interval(), Math.min(30000, 2000 * 2 ** (failures - 1))); }
      } finally { inflight = false; }
      if (repoll) { repoll = false; delay = 0; } else if (!failures) delay = interval();
    }
    // A hidden or paused page re-arms nothing; coming back runs pollSoon or restart.
    clearTimeout(timer);
    if (!document.hidden && !paused) timer = setTimeout(tick, delay);
  }
  const RESTART_NOTE_MS = 60000;
  document.addEventListener('visibilitychange', () => { syncServerTimer(); if (!document.hidden) pollSoon(); });

  const WRITE_TERMS = { kv: 'kv (KV chunks)', ssm: 'ssm (recurrent state restore points)', qsa: 'qsa (QSA history)', spec: 'spec (speculative state)', ring: 'ring (ring points)', meta: 'meta (manifests and token records)' };
  const WRITE_KINDS = { kv: 'Attention memory', ssm: 'Restore points', qsa: 'Long-context index', spec: 'Draft state', ring: 'Sliding-window points', meta: 'Indexes and token lists' };
  // The cache's write counters as the card shows them: the rate since the previous poll (null on the first poll
  // and across a restart) and the bytes written per byte now on disk (null while nothing is on disk).
  function prefixWrites(w, prev, now, onDisk) {
    if (!w || !w.written_bytes) return null;
    const total = Object.values(w.written_bytes).reduce((a, b) => a + b, 0);
    const dt = prev ? (now - prev.t) / 1000 : 0;
    return { t: now, total, kinds: w.written_bytes, failed: w.failed_bytes || 0,
      rate: prev && dt > 0 && total >= prev.total ? (total - prev.total) / dt : null,
      amplification: onDisk > 0 ? total / onDisk : null };
  }
  // The streamed-expert counters as the card shows them: hit rates since the server started and since the previous poll,
  // the SSD read rate between polls (null on the first poll, across a restart, and for the hit rate when nothing ran).
  function expertStream(e, prev, now) {
    if (!e) return null;
    const dt = prev ? (now - prev.t) / 1000 : 0, same = prev && dt > 0 && e.routes >= prev.routes && e.ssd_read_bytes >= prev.ssd;
    return { t: now, routes: e.routes, hits: e.hits, misses: Math.max(0, e.routes - e.hits), ssd: e.ssd_read_bytes, cacheBytes: e.cache_bytes,
      streaming: e.engines > 0 || e.routes > 0, hitRate: e.routes ? e.hits / e.routes : null,
      recent: same && e.routes > prev.routes ? (e.hits - prev.hits) / (e.routes - prev.routes) : null,
      readRate: same ? (e.ssd_read_bytes - prev.ssd) / dt : null, waitShare: e.forward_ns ? e.fill_ns / e.forward_ns : null };
  }
  function push(k, v) { series[k].push(v); }
  // Appends the server samples newer than the last one seen; returns the latest decode and prefill rates (tok/s).
  function ingestHistory(samples, fields) {
    if (fields) {
      let changed = false;
      for (const k in HIST) {
        const i = fields.indexOf(HIST_FIELD[k]);
        if (HIST[k] !== i) { HIST[k] = i; changed = true; }
      }
      if (changed) { histPrev = null; preRun = null; }
    }
    const at = (r, k) => (HIST[k] >= 0 ? r[HIST[k]] : 0) || 0;
    let rates = lastRates, added = false;
    for (const r of samples) {
      const t = at(r, 't');
      if (!(t > lastHistT)) continue;
      const { gen: g, pre: stepPre } = historyRates(histPrev, r, GAP_MS, HIST);
      const tracked = nextPrefillRun(preRun, histPrev, r, stepPre, GAP_MS, HIST);
      preRun = tracked.run;
      const p = tracked.rate;
      const run = at(r, 'run'), pref = at(r, 'pref'), wait = at(r, 'wait'), mem = at(r, 'mem') / 1024, act = gib(at(r, 'act')), cache = gib(at(r, 'cache'));
      push('t', t); push('gen', g); push('pre', p);
      push('run', run); push('rep', Math.max(0, run - pref)); push('wait', wait); push('pref', pref); push('batch', at(r, 'batch'));
      push('gpu', at(r, 'gpu')); push('mem', mem); push('act', act); push('cache', cache); push('other', Math.max(0, mem - act - cache)); push('mhz', at(r, 'mhz'));
      if (run + wait > 0) lively = true;
      lastHistT = t; histPrev = r; rates = { gen: g, pre: p }; added = true;
    }
    if (added) seriesVersion += 1;
    return rates;
  }
  function trim(now) {
    const cut = now - windowMs();
    const rIdx = lowerBound(restarts, now - 3600000);
    if (rIdx > 0) restarts.splice(0, rIdx);
    const fIdx = lowerBoundT(finished, cut);
    if (fIdx > 0) finished.splice(0, fIdx);
    const qIdx = lowerBoundT(reqs, cut);
    if (qIdx > 0) reqs.splice(0, qIdx);
    const sIdx = lowerBoundT(specReqs, cut);
    if (sIdx > 0) specReqs.splice(0, sIdx);
    for (const [k, t] of seenReq) if (t < cut) seenReq.delete(k);
    const tIdx = lowerBound(series.t, cut);
    if (tIdx > 0) {
      for (const k in series) if (series[k].length) series[k].splice(0, tIdx);
      seriesVersion += 1;
    }
  }

  // One entry per finished request from the server's log. A prefill speed needs an "ok" request with prefill time; a
  // request that restored more than it computed is kept (hollow dot, its own label) but never feeds the tile.
  function ingestRequests(list) {
    let finAdded = false, finOut = false, reqAdded = false, reqOut = false, specAdded = false, specOut = false;
    for (const r of list) {
      const key = r.request_id + '@' + r.t_ms;
      if (seenReq.has(key)) continue;
      seenReq.set(key, r.t_ms); lively = true;
      if (r.spec?.drafted > 0) {
        if (specReqs.length && specReqs[specReqs.length - 1].t > r.t_ms) specOut = true;
        specReqs.push({ t: r.t_ms, ...r.spec });
        specAdded = true;
      }
      if (r.outcome !== 'rejected' && r.prompt_tokens + (r.cached_tokens || 0) > 0) {
        if (reqs.length && reqs[reqs.length - 1].t > r.t_ms) reqOut = true;
        reqs.push({ t: r.t_ms, computed: r.prompt_tokens, restored: r.cached_tokens || 0 });
        reqAdded = true;
      }
      if (r.outcome === 'ok' && r.prefill_seconds > 0 && r.prompt_tokens > 0) {
        const ev = { t: r.t_ms, rate: r.prompt_tokens / r.prefill_seconds, tokens: r.prompt_tokens, restored: r.cached_tokens || 0 };
        if (finished.length && finished[finished.length - 1].t > ev.t) finOut = true;
        finished.push(ev);
        finAdded = true;
        if (ev.restored <= ev.tokens && (!lastReq.pre || ev.t >= lastReq.pre.t)) lastReq.pre = ev;
      }
      if (r.outcome !== 'rejected' && r.generated_tokens > 0 && r.decode_seconds > 0 && (!lastReq.dec || r.t_ms >= lastReq.dec.t)) lastReq.dec = { rate: r.generated_tokens / r.decode_seconds, tokens: r.generated_tokens, t: r.t_ms };
    }
    if (finAdded && finOut) finished.sort((a, b) => a.t - b.t);
    if (reqAdded && reqOut) reqs.sort((a, b) => a.t - b.t);
    if (specAdded && specOut) specReqs.sort((a, b) => a.t - b.t);
  }
  // A new process: its counters, request log and history start over, so nothing derived from the old one is kept.
  function forgetProcess() {
    histPrev = null; preRun = null; lastGen.clear(); propsAt = 0; prevWrites = null; prevExperts = null;
    finished.length = 0; reqs.length = 0; specReqs.length = 0; seenReq.clear(); lastReq.pre = lastReq.dec = null;
  }
  // Mean speed since the server started, shown until a request has finished while the page was watching.
  const meanRate = (c, h, tok, hist) => h[hist]?.sum > 0 && c[tok] > 0 ? { rate: c[tok] / h[hist].sum, tokens: c[tok], avg: true } : null;

  function update(d, full) {
    const now = Date.now();
    lively = false;
    // The process start is the server's own: a different one is a restart, whatever its counters say.
    const started = d.history?.started_ms || 0;
    if (full) {
      for (const k in series) series[k].length = 0;
      seriesVersion += 1;
      finished.length = 0; reqs.length = 0; specReqs.length = 0; seenReq.clear(); lastHistT = 0; histPrev = null; preRun = null;
    }
    if (startedMs && started && started !== startedMs) {
      restarts.push(started); forgetProcess();
      restartNote = 'Server restarted at ' + new Date(started).toLocaleTimeString(); restartAt = now;
    }
    if (started) startedMs = started;
    // The server's history ring is the only source of the rates; a page that missed samples gets them in this poll.
    const { gen, pre } = lastRates = ingestHistory(d.history?.samples ?? [], d.history?.fields);
    clockMax = d.gauges?.gpu_clock_max_mhz || 0;
    const mc = d.gauges?.max_concurrent;
    if (Number.isFinite(mc) && mc >= 1) maxConcurrent = Math.round(mc);
    syncGpuLegend();
    ingestRequests(d.requests ?? []);
    const lastFinT = finished.length ? finished[finished.length - 1].t : 0;
    srvNow = Math.max(lastHistT, lastFinT, 0) || now;
    trim(srvNow);
    let onDisk = 0;
    for (const p of modelProps.values()) if (p && typeof p === 'object') onDisk += p.settings?.prefix_cache?.disk_used_bytes || 0;
    const writes = prefixWrites(d.prefix_cache_writes, prevWrites, now, onDisk);
    prevWrites = writes || prevWrites;
    const experts = expertStream(d.expert_stream, prevExperts, now);
    prevExperts = experts || prevExperts;
    lastData = { d, now, gen, pre, writes, experts };
    if (dashActive) render(lastData);
  }

  function renderPrimaryCardPills(d, gen, pre) {
    const c = d.counters || {}, g = d.gauges || {}, h = d.histograms || {};
    const sesPre = liveSessionPrefillRate(d.sessions);
    const livePreRate = sesPre > 0 ? sesPre : pre;
    const livePre = (g.requests_prefilling || 0) > 0 && livePreRate > 0;
    const lastPre = lastReq.pre || meanRate(c, h, 'prefill_tokens_total', 'prefill_time_seconds');
    syncPill($('card-pill-prefill'), livePre ? fmt(livePreRate, 0) + ' tok/s' : lastPre ? fmt(lastPre.rate, 0) + ' tok/s' : 'Idle', livePre ? 'info' : 'neutral');

    const dec = gen > 0 ? { rate: gen, live: true } : lastReq.dec || meanRate(c, h, 'generation_tokens_total', 'decode_time_seconds');
    syncPill($('card-pill-decode'), dec ? fmt(dec.rate, 1) + ' tok/s' : 'Idle', dec?.live ? 'ok' : 'neutral');

    const gpuPct = g.gpu_utilization_pct;
    const gpuTone = gpuPct >= 92 ? 'err' : gpuPct >= 75 ? 'warn' : 'ok';
    const gpuTxt = gpuPct == null ? '-' : fmtInt(gpuPct) + '%' + (clockMax && g.gpu_clock_mhz ? ` · ${fmtInt(g.gpu_clock_mhz)} MHz` : '');
    syncPill($('card-pill-gpu'), gpuTxt, gpuPct == null ? 'neutral' : gpuTone);

    const used = (g.memory_mb || 0) / 1024, ceil = memCeiling();
    const memPct = ceil && ceil.gib > 0 ? 100 * used / ceil.gib : 0;
    const memTone = !ceil ? 'neutral' : memPct >= 92 ? 'err' : memPct >= 80 ? 'warn' : 'ok';
    syncPill($('card-pill-memory'), g.memory_mb != null ? (ceil ? `${fmt(used, 1)} / ${fmt(ceil.gib, 0)} GiB` : `${fmt(used, 1)} GiB`) : '-', memTone);

    const runN = g.requests_running || 0, waitN = g.requests_waiting || 0;
    const reqTxt = runN || waitN ? [runN && `${fmtInt(runN)} active`, waitN && `${fmtInt(waitN)} queued`].filter(Boolean).join(' · ') : 'Idle';
    syncPill($('card-pill-requests'), reqTxt, runN || waitN ? 'info' : 'neutral');
  }

  function render({ d, now, gen, pre, writes, experts }) {
    renderCompact();
    if (!feedOffline) {
      renderPrimaryCardPills(d, gen, pre);
      renderCards(d, writes, experts);
    }
    // The Advanced cards are display:none in Compact; they are filled when the toggle shows them.
    if (document.body.dataset.mode === 'compact') { drawAll(); return; }
    if (feedOffline) {
      speedTiles({ d, now, gen, pre }, 't-gen', 't-pre');
      for (const id of ['t-req', 't-gpu', 't-mem', 't-ttft', 't-cache', 't-served']) setValue($(id), '-', '');
      syncMeter($('t-gpu-meter'), $('t-gpu-bar'), 0, 100, { warn: 75, err: 92 });
      syncMeter($('t-mem-meter'), $('t-mem-bar'), 0, 100, { warn: 80, err: 92 });
      syncMeter($('t-cache-meter'), $('t-cache-bar'), 0, 100, null, 'info');
      syncPill($('kpi-throughput-pill'), 'Offline', 'err');
      drawAll(); return;
    }
    const c = d.counters || {}, g = d.gauges || {}, h = d.histograms || {};

    speedTiles({ d, now, gen, pre }, 't-gen', 't-pre');
    const runN = g.requests_running || 0, waitN = g.requests_waiting || 0;
    put($('t-req'), `${runN} / ${waitN}`);
    put($('t-req-s'), g.batched_group_size > 1 ? `running / waiting, ${g.batched_group_size} together` : 'running / waiting');
    const tpLabel = runN || waitN ? [runN && `${runN} running`, waitN && `${waitN} queued`].filter(Boolean).join(' · ') : 'Idle';
    syncPill($('kpi-throughput-pill'), tpLabel, runN || waitN ? 'info' : 'neutral');

    put($('t-gpu'), fmtInt(g.gpu_utilization_pct) + '%');
    put($('t-gpu-s'), clockMax ? `busy, ${fmtInt(g.gpu_clock_mhz)} MHz` : 'busy');
    syncMeter($('t-gpu-meter'), $('t-gpu-bar'), g.gpu_utilization_pct || 0, 100, { warn: 75, err: 92 });

    const usedGib = (g.memory_mb || 0) / 1024, ceil = memCeiling();
    put($('t-mem'), fmt(usedGib, 1) + ' GiB');
    syncMeter($('t-mem-meter'), $('t-mem-bar'), usedGib, ceil?.gib || 0, { warn: 80, err: 92 });
    put($('kpi-hw-meta'), ceil ? `${fmt(ceil.gib, 0)} GiB ${ceil.machine ? 'unified' : 'limit'}` : '');
    lastGauges = g;
    if (serverInfo.free == null) put($('t-mem-s'), `${fmt(gib(g.mlx_active_bytes || 0), 1)} GiB in use, ${fmt(gib(g.mlx_cache_bytes || 0), 1)} reusable cache`);

    put($('t-ttft'), secs(mean(h.time_to_first_token_seconds)));
    put($('t-ttft-s'), `average wait, ${fmtInt(h.time_to_first_token_seconds?.count || 0)} requests`);
    const pt = c.prompt_tokens_total || 0, pctCache = pt ? 100 * (c.prefix_cache_tokens_total || 0) / pt : 0;
    put($('t-cache'), pt ? fmt(pctCache, 0) + '%' : '-');
    put($('t-cache-s'), 'of prompt tokens came from cache');
    syncMeter($('t-cache-meter'), $('t-cache-bar'), pt ? pctCache : 0, 100, null, pctCache >= 60 ? 'ok' : 'info');
    const ct = cacheTiers();
    put($('kpi-cache-meta'), [ct.ramOn && (ct.ramBudget ? `${bytes(ct.ramBudget)} RAM` : 'RAM on'), ct.cap && `${bytes(ct.cap)} SSD`].filter(Boolean).join(' + '));
    put($('t-served'), compact(g.generation_tokens_live || c.generation_tokens_total || 0));
    put($('t-served-s'), `output tokens, ${compact(pt)} input`);
    sessions(d.sessions || [], now, g, c, d.prefix_cache_tiers || {});
    drawAll();
  }

  // The consolidated lower-tier reporting cards (5 cards). A card that is hidden is not filled until it is shown.
  function renderCards(d, writes, experts) {
    const c = d.counters || {}, h = d.histograms || {}, on = cardOn;
    const tip = (t, rows, help, term) => ({ t, rows, h: help, term });
    const tc = d.prefix_cache_tiers || {};

    if (on('latency')) {
      latency(c, h);
      outcomesSummary(c);
      serialHealth(d.decode_serial, tip);
    }
    if (on('cachereuse')) {
      stacked();
      reuse(c, tc);
      tiers(d.sessions || [], tc);
      cacheWritesSection(writes, tip);
    }
    if (on('length')) {
      lengthCard(h);
    }
    if (on('specaccept')) {
      specCard(d.speculative);
    }
    if (on('experts')) {
      expertsCard(experts, tip);
    }
  }

  function outcomesSummary(c) {
    const items = [
      ['Succeeded', c.requests_success_total || 0, '--ok', 'Finished and answered.', 'requests_success_total'],
      ['Cancelled', c.requests_cancelled_total || 0, '--warn', 'Stopped by the client or by Cancel before they finished.', 'requests_cancelled_total'],
      ['Failed', c.requests_failed_total || 0, '--err', 'Ended with an error.', 'requests_failed_total'],
      ['Refused', c.requests_rejected_total || 0, '--text-3', 'Refused before running, for instance a prompt that does not fit.', 'requests_rejected_total'],
    ];
    const total = items.reduce((a, x) => a + x[1], 0);
    const succ = items[0][1];
    if (total > 0) {
      const okPct = 100 * succ / total;
      const tone = okPct >= 98 ? 'ok' : okPct >= 90 ? 'warn' : 'err';
      syncPill($('card-pill-latency'), `${fmt(okPct, 1)}% ok · ${fmtInt(total)} req`, tone);
      const bar = items.filter(x => x[1] > 0).map(([, n, col]) => `<i style="flex-grow:${n};background:var(${col})"></i>`).join('');
      const leg = items.map(([l, n, col, help, term], i) => `<span tabindex="${i ? -1 : 0}" data-tip="${esc(tipText({ t: l, rows: [['Requests', fmtInt(n)]], h: help }))}"${termAttr(term)}><i style="background:var(${col})"></i><b>${fmtInt(n)}</b> ${esc(l)}</span>`).join('');
      setHtml($('outcomes'), `<div class="dash-sub-head"><span>Outcomes (since start)</span><span class="num">${fmtInt(total)} total</span></div><div class="dash-prop-bar" role="img" aria-label="Request outcomes breakdown">${bar}</div><div class="dash-inline-legend">${leg}</div>`);
    } else {
      syncPill($('card-pill-latency'), 'No requests', 'neutral');
      setHtml($('outcomes'), `<div class="dash-sub-head"><span>Outcomes (since start)</span><span class="num">No requests yet</span></div>`);
    }
  }

  function serialHealth(serialMap, tip) {
    const entries = Object.entries(serialMap || {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]);
    const total = entries.reduce((a, [, v]) => a + v, 0);
    const rows = entries.map(([k, v]) => {
      const l = SERIAL_REASON[k] ?? k.replace(/_/g, ' ');
      return [l, v, fmtInt(v), '--warn', tip(l, [['Steps', fmtInt(v)]], 'Steps this reason kept a request out of the shared pass, so it ran on its own.', k)];
    });
    bars('serial', rows, 'No request had to run alone');
    if (total > 0) {
      const topName = SERIAL_REASON[entries[0][0]] ?? entries[0][0].replace(/_/g, ' ');
      syncPill($('serial-pill'), `${fmtInt(total)} unbatched · ${topName}`, 'warn');
    } else {
      syncPill($('serial-pill'), 'All batched cleanly', 'ok');
    }
  }

  function cacheWritesSection(writes, tip) {
    const share = v => writes.total ? ` (${fmt(100 * v / writes.total, 0)}%)` : '';
    const rows = writes ? [...Object.entries(writes.kinds).map(([k, v]) => [WRITE_KINDS[k] || k, v, bytes(v), '--c4', tip(WRITE_KINDS[k] || k, [['Written', bytes(v) + share(v)]], 'Bytes the prompt cache wrote to the SSD for this kind since the server started.', WRITE_TERMS[k])]),
      ...(writes.failed ? [['Failed or dropped', writes.failed, bytes(writes.failed), '--err', tip('Failed or dropped', [['Bytes', bytes(writes.failed)]], 'Writes that failed or were dropped before they reached the disk.', 'failed_bytes')]] : [])] : [];
    bars('writes', rows, writes ? 'Nothing written yet' : NOT_REPORTED);
    const known = writes ? [writes.rate != null && 'SSD writes ' + bytes(writes.rate) + '/s', writes.amplification != null && fmt(writes.amplification, 1) + 'x written per byte kept'].filter(Boolean) : [];
    put($('writes-foot'), (known.length ? known.join(', ') + '. ' : '') + 'A file written again counts again; this does not measure SSD wear.');
    const sumParts = writes ? [writes.rate != null && bytes(writes.rate) + '/s', writes.amplification != null && fmt(writes.amplification, 1) + '× amp'].filter(Boolean) : [];
    put($('writes-summary'), sumParts.length ? 'SSD writes · ' + sumParts.join(' · ') : 'SSD writes');
    if (!writes) syncPill($('writes-pill'), 'Not reported', 'neutral');
    else if (writes.failed > 0) syncPill($('writes-pill'), bytes(writes.failed) + ' failed', 'err');
    else syncPill($('writes-pill'), '0 errors', 'ok');
  }

  function lengthCard(h) {
    hist('len', [h.prompt_tokens, h.output_tokens]);
    const ph = h.prompt_tokens, oh = h.output_tokens;
    const pMean = mean(ph), oMean = mean(oh);
    const hasCount = Boolean(ph?.count || oh?.count);
    setHidden($('len-summary'), !hasCount);
    if (hasCount) {
      const p50 = histogramQuantile(ph, 0.5), p95 = histogramQuantile(ph, 0.95);
      const o50 = histogramQuantile(oh, 0.5), o95 = histogramQuantile(oh, 0.95);
      const topBound = Math.max(1, ...(ph?.bounds || [1]), ...(oh?.bounds || [1]));
      const logPct = r => !r || !(r.value > 0) ? 0 : Math.min(100, Math.max(4, Math.round(100 * Math.log10(1 + r.value) / Math.log10(1 + topBound))));
      const box = (label, avgVal, q50, q95, col) => `<div class="dash-len-box"><div class="dash-len-top"><span>${esc(label)}</span><b>${isFinite(avgVal) ? compact(Math.round(avgVal)) + ' avg' : '-'}</b></div><div class="dash-range-track"><span class="dash-range-span" style="width:${logPct(q95)}%;background:var(${col})"></span><span class="dash-range-p50" style="width:${logPct(q50)}%;background:var(${col})"></span></div><div class="dash-len-meta"><span>p50 ${esc(fmtTokQ(q50))}</span><span>p95 ${esc(fmtTokQ(q95))}</span></div></div>`;
      setHtml($('len-summary'), box('Prompt tokens', pMean, p50, p95, '--c2') + box('Generated tokens', oMean, o50, o95, '--c1'));
      if (pMean > 0 && oMean > 0) {
        const ratio = pMean / oMean;
        const lbl = ratio >= 1 ? `${fmt(ratio, ratio < 10 ? 1 : 0)}:1 in/out` : `1:${fmt(1 / ratio, 1 / ratio < 10 ? 1 : 0)} in/out`;
        syncPill($('card-pill-length'), lbl, 'neutral');
      } else {
        syncPill($('card-pill-length'), `${fmtInt(ph?.count || oh?.count || 0)} req`, 'neutral');
      }
      put($('len-foot'), `${fmtInt(ph?.count || oh?.count || 0)} finished requests · Average: ${fmtInt(pMean)} prompt tokens, ${fmtInt(oMean)} generated tokens.`);
    } else {
      syncPill($('card-pill-length'), 'No requests', 'neutral');
      put($('len-foot'), '');
    }
  }

  function specCard(sp) {
    specModes(sp);
    const bRows = sp && blockRows(sp);
    specRows(bRows);
    const card = cardOf('specaccept');
    let totRounds = 0, totDraft = 0, totAcc = 0;
    if (sp) {
      for (const [k] of SPEC_MODES) {
        const m = sp[k];
        if (m?.rounds) { totRounds += m.rounds; totDraft += m.drafted || 0; totAcc += m.accepted || 0; }
      }
    }
    const active = totRounds > 0 || specReqs.length > 0;
    setData(card, 'inactive', String(!active));
    if (!sp) syncPill($('card-pill-spec'), 'Not reported', 'neutral');
    else if (totRounds > 0 && totDraft > 0) syncPill($('card-pill-spec'), `${fmt(100 * totAcc / totDraft, 0)}% avg · ${fmt(totAcc / totRounds, 1)} tok/rd`, 'ok');
    else syncPill($('card-pill-spec'), 'Inactive', 'neutral');

    if (!sp) {
      syncPill($('spec-rows-pill'), 'Not reported', 'neutral');
    } else {
      const list = Object.entries(bRows || {}).map(([r, n]) => [+r, n]);
      const rdTotal = list.reduce((a, [, n]) => a + n, 0);
      const tokTotal = list.reduce((a, [r, n]) => a + r * n, 0);
      if (rdTotal > 0) syncPill($('spec-rows-pill'), `avg ${fmt(tokTotal / rdTotal, 2)} tok/rd · ${fmtInt(rdTotal)} rounds`, 'info');
      else syncPill($('spec-rows-pill'), 'No rounds', 'neutral');
    }
  }

  function expertsCard(x, tip) {
    const card = cardOf('experts');
    const pct = v => v == null ? '-' : fmt(100 * v, 0) + '%';
    const inactive = Boolean(x && !x.streaming);
    setData(card, 'inactive', String(inactive));
    if (!x) {
      syncPill($('card-pill-experts'), 'Not reported', 'neutral');
      setHidden($('experts-stats'), true);
      bars('experts', [], NOT_REPORTED, 0);
      put($('experts-foot'), 'Counts each layer\'s distinct experts once per forward.');
      return;
    }
    if (!x.streaming) {
      syncPill($('card-pill-experts'), 'Resident (100% RAM)', 'neutral');
      setHidden($('experts-stats'), true);
      setHtml($('experts'), '<div class="dash-empty-box"><strong>Resident (100% RAM)</strong><p>All routed experts fit in unified memory — no loaded model streams its experts from the SSD.</p></div>');
      put($('experts-foot'), 'Counts each layer\'s distinct experts once per forward.');
      return;
    }
    if (!x.routes) {
      syncPill($('card-pill-experts'), 'Streaming · idle', 'info');
      setHidden($('experts-stats'), true);
      bars('experts', [], 'No streamed forward yet', 0);
      put($('experts-foot'), 'Counts each layer\'s distinct experts once per forward.');
      return;
    }
    const hitPct = Math.min(100, Math.max(0, Math.round(100 * x.hits / x.routes)));
    const hitTone = hitPct >= 85 ? 'ok' : hitPct >= 65 ? 'warn' : 'err';
    syncPill($('card-pill-experts'), `Streaming · ${hitPct}% RAM hit`, hitTone);
    setHidden($('experts-stats'), false);
    const waitPct = x.waitShare != null ? 100 * x.waitShare : null;
    const waitTone = waitPct == null ? '' : waitPct < 10 ? 'ok' : waitPct <= 25 ? 'warn' : 'err';
    const statsHtml = `<div class="ui-meter" data-ui="meter-bar" data-value="${x.hits}" data-max="${x.routes}" data-pct="${hitPct}" data-tone="${hitTone}"><div class="ui-meter-head"><span class="ui-meter-left">In-memory expert hit rate</span><span class="ui-meter-right ui-meter-pct num">${hitPct}%</span></div><div class="ui-meter-track" role="meter" aria-label="In-memory expert hit rate" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${hitPct}"><span class="ui-meter-fill" style="width:${hitPct}%"></span></div></div>`
      + `<div class="dash-stat-row">`
      + `<div class="dash-stat-box"><span class="dash-stat-lab">SSD read rate</span><span class="dash-stat-val num">${x.readRate != null ? esc(bytes(x.readRate) + '/s') : '-'}</span><span class="dash-stat-sub num">${x.recent != null ? esc(pct(x.recent) + ' hit lately') : 'measuring…'}</span></div>`
      + `<div class="dash-stat-box"><span class="dash-stat-lab">SSD wait share</span><span class="dash-stat-val num"${waitTone ? ` data-tone="${waitTone}"` : ''}>${esc(pct(x.waitShare))}</span><span class="dash-stat-sub">of forward time</span></div>`
      + `<div class="dash-stat-box"><span class="dash-stat-lab">Expert RAM cache</span><span class="dash-stat-val num">${x.cacheBytes > 0 ? esc(bytes(x.cacheBytes)) : '-'}</span><span class="dash-stat-sub num">${compact(x.hits)} hits · ${compact(x.misses)} SSD</span></div>`
      + `</div>`;
    setHtml($('experts-stats'), statsHtml);
    const rows = [
      ['In memory', x.hits, `${pct(x.hits / x.routes)} · ${compact(x.hits)}`, '--ok', tip('In memory', [['Experts', fmtInt(x.hits)], ['Share', pct(x.hits / x.routes)]], 'Routed experts a forward found already in the expert cache in memory.', 'expert cache hits')],
      ['Read from the SSD', x.misses, `${pct(x.misses / x.routes)} · ${compact(x.misses)}`, '--warn', tip('Read from the SSD', [['Experts', fmtInt(x.misses)], ['Share', pct(x.misses / x.routes)]], 'Routed experts a forward had to read from the SSD before it could run them.', 'expert cache misses')],
    ];
    bars('experts', rows, 'No streamed forward yet', x.routes);
    const known = [x.recent != null && `${pct(x.recent)} in memory lately`, x.readRate != null && 'SSD reads ' + bytes(x.readRate) + '/s',
      x.waitShare != null && `${pct(x.waitShare)} of forward time waiting on the SSD`, x.cacheBytes > 0 && `cache ${bytes(x.cacheBytes)}`].filter(Boolean);
    put($('experts-foot'), known.length ? known.join(', ') + '.' : 'Counts each layer\'s distinct experts once per forward.');
  }

  // The server's reasons a request decoded alone, in words.
  const SERIAL_REASON = { spec_active: 'Speculative decoding', head_release_pending: 'Draft head still busy', grammar: 'Structured output (JSON)', forced_call: 'Forced tool call',
    penalty: 'Repetition penalty', arch: 'Model cannot share a pass', pad_waste: 'Too uneven to share', row_cap: 'Shared pass full', exclusive: 'Model runs one at a time' };
  function setNone(node, text, tag = 'div') {
    const key = 'NONE:' + tag + ':' + text;
    if (node._html === key) return;
    node._html = key;
    node.replaceChildren(window.SushiUI.el(tag, { class: 'none', text }));
  }
  // Horizontal bars with the exact value beside each. rows: [label, value, text, colour var, tip]. The rows are one Tab stop.
  function bars(id, rows, none, full) {
    const max = full ?? Math.max(0, ...rows.map(r => r[1]));
    if (!(rows.length && (full || max > 0))) { setNone($(id), none); return; }
    setHtml($(id), rows.map(([l, v, text, color, tp], i) =>
      `<div class="hb" tabindex="${i ? -1 : 0}" data-tip="${esc(tipText(tp))}"${termAttr(tp.term)}><span>${esc(l)}</span><span class="tr"><i style="width:${(100 * Math.min(1, v / max)).toFixed(1)}%;background:var(${color})"></i></span><b>${esc(text)}</b></div>`).join(''));
  }
  const NOT_REPORTED = 'Not reported by this server';

  // One stacked bar per recent request: tokens restored from the cache on top of the tokens computed.
  function stacked() {
    const list = reqs.slice(-60), max = Math.max(0, ...list.map(r => r.computed + r.restored));
    if (!list.length) setNone($('stk'), 'No request in this window yet');
    else setHtml($('stk'), list.map((r, i) => {
      const tot = r.computed + r.restored;
      return `<div style="height:${(100 * tot / max).toFixed(1)}%" tabindex="${i ? -1 : 0}" role="img" aria-label="${fmtInt(r.restored)} reused, ${fmtInt(r.computed)} read now" data-tip="${esc(tipText({ t: new Date(r.t).toLocaleTimeString(), rows: [['Prompt tokens', fmtInt(tot)], ['Reused from cache', `${fmtInt(r.restored)} (${fmt(100 * r.restored / tot, 0)}%)`], ['Read now', fmtInt(r.computed)]] }))}"${termAttr('restored (prefix cache hit) and computed (prefill) prompt tokens')}><i style="flex:${r.restored}"></i><i style="flex:${r.computed}"></i></div>`;
    }).join(''));
    const rest = list.reduce((a, r) => a + r.restored, 0), comp = list.reduce((a, r) => a + r.computed, 0);
    put($('stk-foot'), list.length ? `Last ${list.length} request${list.length === 1 ? '' : 's'}: ${fmtInt(rest)} of ${fmtInt(rest + comp)} prompt tokens reused (${fmt(100 * rest / (rest + comp), 0)}%). Tallest bar: ${fmtInt(max)} tokens.` : '');
  }

  // The share of prompt tokens served from the cache since start, then a compact hit-source proportional bar.
  function reuse(c, tc) {
    const comp = c.prefill_tokens_total || 0, rest = c.prefix_cache_tokens_total || 0, tot = comp + rest, f = tot ? rest / tot : 0;
    const hits = c.prefix_cache_hits_total || 0, qs = c.prefix_cache_queries_total || 0;
    const hot = tc.hits?.hot || 0, held = tc.hits?.held || 0, ssd = tc.hits?.ssd || 0, byTier = hot + held + ssd, hero = $('reuse-hero');
    const tip = tot ? `${fmtInt(rest)} of ${fmtInt(tot)} prompt tokens were reused from the prompt cache; the model read ${fmtInt(comp)}.` : 'No prompt read yet.';
    const tipChanged = hero.dataset.tip !== tip;
    if (tipChanged) { hero.dataset.tip = tip; hero.dataset.term = 'prefix_cache_tokens_total / (prefill + prefix cache tokens)'; }
    setHtml(hero, tot ? `<b>${fmt(100 * f, 0)}%</b><span>of prompt tokens came from the cache since the server started</span>` : '<b>-</b><span>no prompt read since the server started</span>');
    if (tipChanged && (tipState.anchor === hero || (document.activeElement === hero && hero.matches?.('[data-tip]:focus-visible')))) tipOpen(hero);
    syncPill($('card-pill-cache'), tot ? `${fmt(100 * f, 0)}% reused` : 'No prompts', !tot ? 'neutral' : f >= 0.6 ? 'ok' : 'info');

    const hitText = qs ? `${fmtInt(hits)} of ${fmtInt(qs)} requests hit` : (byTier ? `${fmtInt(byTier)} hits` : 'No cache lookups yet');
    if (tc.hits && byTier > 0) {
      const srcs = [
        ['RAM', hot, '--c4', 'Requests that reused a conversation kept in memory.', 'hot tier hits'],
        ['Held', held, '--c1', 'Requests that reused a restore point of a saved conversation that was still in memory, not yet written to the SSD.', 'held restore point hits'],
        ['SSD', ssd, '--c2', 'Requests that reused a conversation saved on the SSD.', 'SSD tier hits'],
      ];
      const segs = srcs.filter(s => s[1] > 0).map(([, n, col]) => `<i style="flex-grow:${n};background:var(${col})"></i>`).join('');
      const leg = srcs.map(([lbl, n, col, help, term], i) => `<span tabindex="${i ? -1 : 0}" data-tip="${esc(tipText({ t: lbl, rows: [['Hits', fmtInt(n)], ['Share', fmt(100 * n / byTier, 0) + '%']], h: help }))}"${termAttr(term)}><i style="background:var(${col})"></i>${esc(lbl)} <b>${fmt(100 * n / byTier, 0)}%</b> (${fmtInt(n)})</span>`).join('');
      setHtml($('reuse-bars'), `<div class="dash-sub-head"><span>Where cache hits came from</span><span class="num">${esc(hitText)}</span></div><div class="dash-prop-bar" role="img" aria-label="Prompt cache hit sources">${segs}</div><div class="dash-inline-legend">${leg}</div>`);
    } else {
      setHtml($('reuse-bars'), `<div class="dash-sub-head"><span>Where cache hits came from</span><span class="num">${esc(hitText)}</span></div>`);
    }
  }

  // Paired Memory (RAM) and SSD storage tier cards with MeterBars and eviction summaries.
  function tiers(rows, tc) {
    const t = cacheTiers(), hot = rows.filter(r => r.phase === 'cached'), hotBytes = tc.hot_bytes ?? hot.reduce((a, r) => a + (r.state_bytes || 0), 0);
    const noun = n => `${fmtInt(n)} ${n === 1 ? 'entry' : 'entries'}`;
    const ev = tc.evictions, evBytes = tc.evicted_bytes || {};

    const ramPct = t.ramOn && t.ramBudget > 0 ? Math.min(100, Math.round(100 * hotBytes / t.ramBudget)) : 0;
    const ramUsedTxt = t.ramOn ? `${bytes(hotBytes)}${t.ramBudget ? ' / ' + bytes(t.ramBudget) : ''}` : t.known ? 'off' : '-';
    const ramEvTxt = ev ? ` · Dropped ${fmtInt(ev.hot || 0)} (${bytes(evBytes.hot || 0)})` : '';
    const ramMeta = t.ramOn ? `${noun(hot.length)}${ramEvTxt}` : (ev && (ev.hot || 0) > 0 ? `Dropped ${fmtInt(ev.hot)} (${bytes(evBytes.hot || 0)})` : (t.known ? 'Memory cache off (--prefix-cache-mem)' : 'Waiting for model info'));
    const ramTip = tipText({ t: 'Memory (RAM) tier', rows: [['Used', ramUsedTxt], ['Entries', noun(hot.length)], ...(ev ? [['Dropped', `${fmtInt(ev.hot || 0)} (${bytes(evBytes.hot || 0)})`]] : [])], h: 'Conversations kept in memory for the fastest reuse.' });

    const ssdPct = t.cap > 0 ? Math.min(100, Math.round(100 * t.ssd / t.cap)) : 0;
    const ssdTone = !t.cap ? 'info' : ssdPct >= 95 ? 'err' : ssdPct >= 85 ? 'warn' : 'info';
    const ssdUsedTxt = t.cap ? `${bytes(t.ssd)} / ${bytes(t.cap)}` : t.known ? 'off' : '-';
    const ssdEvTxt = ev ? ` · Dropped ${fmtInt(ev.ssd || 0)} (${bytes(evBytes.ssd || 0)})` : '';
    const ssdMeta = t.cap ? `${noun(t.entries)}${ssdEvTxt}` : (ev && (ev.ssd || 0) > 0 ? `Dropped ${fmtInt(ev.ssd)} (${bytes(evBytes.ssd || 0)})` : (t.known ? 'SSD cache off' : 'Waiting for model info'));
    const ssdTip = tipText({ t: 'SSD cache tier', rows: [['Used', ssdUsedTxt], ['Entries', noun(t.entries)], ...(ev ? [['Dropped', `${fmtInt(ev.ssd || 0)} (${bytes(evBytes.ssd || 0)})`]] : [])], h: 'Conversations saved on the SSD, against the space assigned to the cache.' });

    const tierBox = (title, usedTxt, pct, tone, meta, tipStr, termStr, tab) =>
      `<div class="dash-tier-box" tabindex="${tab}" data-tip="${esc(tipStr)}"${termAttr(termStr)}>`
      + `<div class="dash-tier-top"><span class="dash-tier-name">${esc(title)}</span><span class="dash-tier-val">${esc(usedTxt)}</span></div>`
      + `<div class="ui-meter" data-ui="meter-bar" data-value="${pct}" data-max="100" data-pct="${pct}" data-tone="${tone}"><div class="ui-meter-track" role="meter" aria-label="${esc(title)}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><span class="ui-meter-fill" style="width:${pct}%"></span></div></div>`
      + `<span class="dash-tier-meta">${esc(meta)}</span></div>`;

    setHtml($('tiers'),
      tierBox('In memory (RAM)', ramUsedTxt, ramPct, 'accent', ramMeta, ramTip, 'hot tier (--prefix-cache-mem), evicted (hot tier evictions)', 0)
      + tierBox('SSD cache', ssdUsedTxt, ssdPct, ssdTone, ssdMeta, ssdTip, 'SSD tier (prefix_cache_disk_gb), evicted (SSD tier evictions)', -1));
    put($('tiers-foot'), t.cap ? cacheVolumeText(t.volume) : '');
  }

  const SPEC_MODES = [['mtp', 'MTP'], ['dflash', 'DFlash2'], ['dspark', 'DSpark'], ['dfly2', 'DFly2']];
  // The block drafters, each its own model's: DeepSeek's DSpark, Hy4-Flash's DFly2.
  const BLOCK_MODES = [['dspark', 'DSpark'], ['dfly2', 'DFly2']];
  // The verifier rows of the block drafter that ran, else the first one's (empty).
  const blockRows = (sp) => (BLOCK_MODES.map(([k]) => sp[k]).find((m) => m?.rounds) || sp.dspark)?.rows || {};
  // Share of drafted tokens the verifier kept, per drafting mode, with the mean it accepted per round.
  function specModes(sp) {
    if (!sp) { setHtml($('spec-modes'), ''); put($('spec-modes-foot'), ''); return; }
    const rows = [];
    for (const [k, name] of SPEC_MODES) {
      const m = sp[k]; if (!m?.rounds) continue;
      const acc = m.drafted ? m.accepted / m.drafted : 0, per = m.accepted / m.rounds;
      rows.push([name, acc, `${fmt(100 * acc, 0)}%, ${fmt(per, 1)} per round`, '--c3', { t: name, rows: [['Acceptance', `${fmt(100 * acc, 1)}%`], ['Accepted / drafted', `${fmtInt(m.accepted)} / ${fmtInt(m.drafted)}`], ['Rounds', fmtInt(m.rounds)], ['Kept per round', fmt(per, 2)], ['Requests', fmtInt(m.requests)]], h: 'Drafted tokens the model kept after verifying them. Each round also writes one token of its own, which is not counted here.', term: `${k} draft acceptance (accepted / drafted, per round)` }]);
    }
    for (const [k, name] of BLOCK_MODES) {
      const ds = sp[k];
      if (ds?.rounds) rows.push([`${name} rounds without a draft`, ds.plain_rounds / ds.rounds, `${fmt(100 * ds.plain_rounds / ds.rounds, 0)}%`, '--warn', { t: `${name} rounds without a draft`, rows: [['Without a draft / rounds', `${fmtInt(ds.plain_rounds)} / ${fmtInt(ds.rounds)}`]], h: 'Rounds that wrote one token the normal way, with no draft to verify.', term: 'plain_rounds (rounds without a draft)' }]);
    }
    if (rows.length) bars('spec-modes', rows, '', 1); else setHtml($('spec-modes'), ''); // the chart above says nothing drafted
    const mtp = sp.mtp;
    put($('spec-modes-foot'), mtp?.plain_rounds ? `MTP: ${fmtInt(mtp.plain_rounds)} rounds ran without a draft.` : '');
  }
  function specRows(rows) {
    if (!rows) { bars('spec-rows', [], NOT_REPORTED); return; }
    const list = Object.entries(rows).map(([r, n]) => [+r, n]).sort((a, b) => a[0] - b[0]), total = list.reduce((a, [, n]) => a + n, 0);
    bars('spec-rows', list.map(([r, n]) => [r === 1 ? '1 token (no draft)' : `${r} tokens`, n, fmtInt(n), '--c4', { t: r === 1 ? '1 token verified (no draft)' : `${r} tokens verified`, rows: [['Rounds', `${fmtInt(n)} (${fmt(100 * n / total, 0)}%)`]], h: "One token is the model's own; every extra one is a drafted token being verified.", term: 'verifier rows per round' }]), 'No DSpark or DFly2 round yet');
  }

  // Acceptance of each request that drafted: accepted over drafted, one dot per request at the time it finished.
  function acceptChart(id, evs, tEnd, size) {
    const f = frame(id, 100, { tEnd, plain: true, dec: 0, unit: '%', size }), { cv, ctx, w, hgt, padL, padR, padT, padB, X, Y, tStart, win } = f;
    charts[id] = { len: evs.length, xAt: j => X(evs[j].t), y: (padT + hgt - padB) / 2 };
    if (!evs.length) { emptyNote(f, lastData && !lastData.d.speculative ? NOT_REPORTED : 'No request used speculative decoding in this window yet'); if (tipOwner === cv.id) hideTip(); return; }
    const hv = hover[id], pct = e => 100 * e.accepted / e.drafted;
    let near = -1, best = 24;
    if (hv) {
      const plotW = w - padL - padR;
      const targetT = plotW > 0 ? tStart + (hv.x - padL) * win / plotW : tStart;
      const pos = lowerBoundT(evs, targetT);
      for (let j = Math.max(0, pos - 1); j <= Math.min(evs.length - 1, pos); j++) {
        const dx = Math.abs(X(evs[j].t) - hv.x);
        if (dx < best) { best = dx; near = j; }
      }
    }
    const col = css('--c3'), surf = css('--surface'), y0 = Y(0);
    ctx.save(); ctx.strokeStyle = col; ctx.globalAlpha = .35; ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < evs.length; i++) {
      const x = Math.round(X(evs[i].t)) + .5;
      ctx.moveTo(x, y0); ctx.lineTo(x, Y(pct(evs[i])));
    }
    ctx.stroke(); ctx.restore();
    ctx.fillStyle = col; ctx.strokeStyle = surf; ctx.lineWidth = 1.5;
    for (let i = 0; i < evs.length; i++) {
      const x = Math.round(X(evs[i].t)) + .5, y = Y(pct(evs[i]));
      ctx.beginPath(); ctx.arc(x, y, i === near ? 6 : 4.5, 0, 2 * Math.PI);
      ctx.fill(); ctx.stroke();
    }
    if (near < 0) { if (tipOwner === cv.id) hideTip(); return; }
    const e = evs[near], r = cv.getBoundingClientRect();
    placeTip(r.left + X(e.t), r.top + hv.y, {
      title: new Date(e.t).toLocaleTimeString(),
      rows: [
        { label: 'Acceptance', val: `${fmt(pct(e), 1)}%`, near: true, wide: true },
        { label: 'Method', val: SPEC_MODES.find(m => m[0] === e.mode)?.[1] ?? e.mode, near: true, wide: true },
        { label: 'Accepted / drafted', val: `${fmtInt(e.accepted)} / ${fmtInt(e.drafted)}`, near: true, wide: true },
        { label: 'Per round', val: `${fmt(e.accepted / e.rounds, 2)} over ${fmtInt(e.rounds)} rounds`, near: true, wide: true },
      ],
      help: 'Drafted tokens the model kept after verifying, of all this request drafted.',
      term: 'draft acceptance (accepted / drafted)',
    }, cv.id);
  }
  window.addEventListener('sushi-mode', () => { topbarBottom = -1; applyLayout(); if (dashActive && lastData) render(lastData); });

  // The average request as one bar (waiting, reading the prompt, generating); under it the first-token and end times per bucket.
  function latency(c, h) {
    hist('lat', [h.time_to_first_token_seconds, h.e2e_request_latency_seconds]);
    const ttft = mean(h.time_to_first_token_seconds), pre = mean(h.prefill_time_seconds), dec = mean(h.decode_time_seconds), e2e = mean(h.e2e_request_latency_seconds);
    const ptime = h.prefill_time_seconds?.sum || 0, dtime = h.decode_time_seconds?.sum || 0;
    const preRate = ptime ? fmt((c.prefill_tokens_total || 0) / ptime, 0) + ' tok/s' : '-';
    const genRate = dtime ? fmt((c.generation_tokens_total || 0) / dtime, 1) + ' tok/s' : '-';
    const ttft50 = histogramQuantile(h.time_to_first_token_seconds, 0.5);
    const ttft95 = histogramQuantile(h.time_to_first_token_seconds, 0.95);
    const e2e95 = histogramQuantile(h.e2e_request_latency_seconds, 0.95);
    const hasStats = Boolean(h.time_to_first_token_seconds?.count || h.e2e_request_latency_seconds?.count);
    setHidden($('lat-stats'), !hasStats);
    if (hasStats) {
      setHtml($('lat-stats'),
        `<div class="dash-stat-box"><span class="dash-stat-lab">First token (p50)</span><span class="dash-stat-val num">${esc(ttft50 ? fmtLatQ(ttft50) : secs(ttft))}</span><span class="dash-stat-sub num">p95 ${esc(fmtLatQ(ttft95))}</span></div>`
        + `<div class="dash-stat-box"><span class="dash-stat-lab">Avg total</span><span class="dash-stat-val num">${esc(secs(e2e))}</span><span class="dash-stat-sub num">p95 ${esc(fmtLatQ(e2e95))}</span></div>`
        + `<div class="dash-stat-box"><span class="dash-stat-lab">Avg speed</span><span class="dash-stat-val num">${esc(genRate)}</span><span class="dash-stat-sub num">prompt ${esc(preRate)}</span></div>`);
    }
    if (!(e2e > 0)) { setHtml($('lat'), ''); put($('lat-foot'), ''); return; }
    const parts = [['Waiting', Math.max(0, (ttft || 0) - (pre || 0)), '--text-3', 'Time to first token less reading the prompt: waiting in line and the first generated token.', 'TTFT minus prefill'],
      ['Reading prompt', pre || 0, '--c2', 'Time spent reading the prompt.', 'prefill (prefill_time_seconds)'], ['Generating', dec || 0, '--c1', 'Time spent generating, thinking included.', 'decode (decode_time_seconds)']];
    const n = fmtInt(h.e2e_request_latency_seconds?.count || 0);
    setHtml($('lat'), `<div class="k" tabindex="0" data-tip="${esc(tipText({ t: 'Average request', rows: [['Total', secs(e2e)], ['First token', secs(ttft)], ['Requests', n]], h: 'From arrival to the last generated token.' }))}"${termAttr('e2e (e2e_request_latency_seconds)')}><span>Average request</span><b>${secs(e2e)}</b></div>`
      + `<div class="seg">${parts.map(([l, v, color, help, term], i) => `<i style="flex-grow:${v.toFixed(4)};background:var(${color})" tabindex="${i ? -1 : 0}" data-tip="${esc(tipText({ t: l, rows: [['Average', secs(v)]], h: help }))}"${termAttr(term)}></i>`).join('')}</div>`
      + `<div class="parts">${parts.map(([l, v, color]) => `<span><i style="background:var(${color})"></i>${l} ${secs(v)}</span>`).join('')}</div>`);
    put($('lat-foot'), `Average speed: prompt ${ptime ? fmt((c.prefill_tokens_total || 0) / ptime, 0) : '-'} tokens/s, generation ${dtime ? fmt((c.generation_tokens_total || 0) / dtime, 1) : '-'} tokens/s.`);
  }

  const histData = {}, histHover = {};
  const HIST_META = {
    lat: { unit: v => v < 1 ? fmt(v * 1000, 0) + ' ms' : fmt(v, v % 1 ? 1 : 0) + ' s', label: v => v < 1 ? Math.round(v * 1000) + 'ms' : v + 's',
      series: [['First token', '--c4', 'got their first token within'], ['Last token', '--c3', 'got their last token within']],
      help: 'Successful requests since the server started, by how long they took to their first and their last token. Waiting in line and reading the prompt count toward both.', term: 'time_to_first_token_seconds, e2e_request_latency_seconds' },
    len: { unit: v => fmtInt(v) + ' tokens', label: fmtHistTok, series: [['Prompt', '--c2', 'sent at most'], ['Generated', '--c1', 'generated at most']],
      help: 'Prompt length (cached tokens included) and generated length (thinking included) of each successful request since the server started.', term: 'prompt_tokens, output_tokens' },
  };

  // Columns per bucket, one per series side by side; the series share their bounds.
  function hist(id, hgs) {
    const el = $('h-' + id), lb = $('hl-' + id), m = HIST_META[id], known = hgs.filter(hg => hg?.bucket_counts);
    if (!known.some(hg => hg.count)) { setNone(el, known.length ? 'No finished request yet' : NOT_REPORTED, 'span'); setHtml(lb, ''); delete histData[id]; delete histHover[id]; return; }
    const bounds = known[0].bounds, per = hgs.map(hg => hg?.bucket_counts?.map((v, i) => v - (i ? hg.bucket_counts[i - 1] : 0)));
    const max = Math.max(1, ...per.flatMap(p => p ?? []));
    histData[id] = { bounds, per, cum: hgs.map(hg => hg?.bucket_counts), totals: hgs.map(hg => hg?.count || 0) };
    const on = histHover[id]?.i;
    setHtml(el, [...bounds, 0].map((_, i) => `<div class="${i === on ? 'on' : ''}">${per.map((p, k) => p ? `<i style="height:${(100 * p[i] / max).toFixed(1)}%;background:var(${m.series[k][1]})"></i>` : '').join('')}</div>`).join(''));
    setHtml(lb, [...bounds.map(b => '≤' + m.label(b)), '>' + m.label(bounds[bounds.length - 1])].map(l => `<span>${esc(l)}</span>`).join(''));
    if (histHover[id]) histTip(id);
  }

  function histTip(id) {
    const d = histData[id], hv = histHover[id], m = HIST_META[id];
    if (!d || !hv) return;
    const { bounds: b, per, cum, totals } = d, i = hv.i;
    const range = i === 0 ? `Up to ${m.unit(b[0])}` : i === b.length ? `Over ${m.unit(b[b.length - 1])}` : `${m.unit(b[i - 1])} to ${m.unit(b[i])}`;
    const pct = (v, t) => t ? fmt(100 * v / t, 0) + '%' : '-';
    const rows = [];
    m.series.forEach(([name, color, noun], k) => {
      if (!per[k]) return;
      rows.push({ label: name, val: `${fmtInt(per[k][i])} (${pct(per[k][i], totals[k])})`, color, near: true });
      if (i < b.length) rows.push({ label: `${pct(cum[k][i], totals[k])} ${noun} ${m.unit(b[i])}`, val: '' });
    });
    placeTip(hv.cx, hv.cy, { title: range, rows, help: m.help, term: m.term }, 'h-' + id);
  }

  for (const id of ['lat', 'len']) {
    const el = $('h-' + id);
    el.addEventListener('pointermove', e => {
      const d = histData[id]; if (!d) return;
      const r = el.getBoundingClientRect(), n = d.bounds.length + 1;
      const i = Math.max(0, Math.min(n - 1, Math.floor((e.clientX - r.left) / r.width * n)));
      const changed = histHover[id]?.i !== i;
      histHover[id] = { i, cx: e.clientX, cy: e.clientY };
      if (changed) [...el.children].forEach((c, j) => c.classList.toggle('on', j === i));
      histTip(id);
    });
    const leaveHist = () => { if (!histHover[id]) return; delete histHover[id]; [...el.children].forEach(c => c.classList.remove('on')); hideTip(); };
    el.addEventListener('pointerleave', leaveHist);
    el.addEventListener('blur', leaveHist);
    // The arrow keys, Home and End step through the buckets like a pointer would.
    el.addEventListener('keydown', e => {
      const d = histData[id]; if (!d) return;
      if (e.key === 'Escape') { leaveHist(); return; }
      const n = d.bounds.length + 1, cur = histHover[id]?.i, to = { ArrowRight: (cur ?? -1) + 1, ArrowLeft: (cur ?? n) - 1, Home: 0, End: n - 1 }[e.key];
      if (to == null) return;
      e.preventDefault();
      const i = Math.max(0, Math.min(n - 1, to)), r = el.children[i].getBoundingClientRect();
      histHover[id] = { i, cx: r.left + r.width / 2, cy: r.top };
      [...el.children].forEach((c, j) => c.classList.toggle('on', j === i));
      histTip(id);
    });
  }

  // innerHTML only through DOMPurify; a TBODY is wrapped in a table because a bare <tr> is dropped by the HTML parser.
  // New content of the same shape is copied into the nodes already there, so the focus stays and the bars' and
  // columns' CSS transitions play; other content replaces them.
  function setHtml(node, html) {
    if (!window.DOMPurify?.isSupported) { node.textContent = ''; return; }
    if (node._html === html) return;
    node._html = html;
    if (!html) { node.replaceChildren(); return; }
    const tbody = node.tagName === 'TBODY', t = document.createElement('template');
    t.innerHTML = DOMPurify.sanitize(tbody ? '<table><tbody>' + html + '</tbody></table>' : html);
    const src = tbody ? t.content.querySelector('tbody') ?? t.content : t.content;
    if (node.firstChild && sameShape(node, src)) {
      copyInto(node, src);
      // The focused or hovered row's tip follows its new value, as the refocus of a rebuilt row would.
      const f = document.activeElement, at = node.contains(f) && f.matches('[data-tip]:focus-visible') ? f : tipState.anchor;
      if (at && node.contains(at)) tipOpen(at);
      return;
    }
    // A focused bar keeps the keyboard: the same place in the new content takes the focus; a focused Cancel follows its request.
    const f = node.contains(document.activeElement) ? document.activeElement : null;
    const items = () => [...node.querySelectorAll('[data-tip][tabindex]')], at = f ? items().indexOf(f) : -1;
    node.replaceChildren(...src.childNodes);
    if (at >= 0) { const now = items(); rove(now[Math.min(at, now.length - 1)]); }
    else if (f?.dataset.cancel) node.querySelector(`[data-cancel="${CSS.escape(f.dataset.cancel)}"]`)?.focus({ preventScroll: true });
  }
  // A Cancel button names its request, so a row that now holds another request is not the same shape.
  const sameShape = (a, b) => a.childNodes.length === b.childNodes.length && [...a.childNodes].every((x, i) => { const y = b.childNodes[i];
    return x.nodeName === y.nodeName && (x.nodeType !== 1 || (x.getAttribute('data-cancel') === y.getAttribute('data-cancel') && sameShape(x, y))); });
  function copyInto(a, b) {
    a.childNodes.forEach((x, i) => {
      const y = b.childNodes[i];
      if (x.nodeType !== 1) { if (x.nodeValue !== y.nodeValue) x.nodeValue = y.nodeValue; return; }
      for (const { name } of [...x.attributes]) if (!y.hasAttribute(name) && name !== 'tabindex' && name !== 'aria-describedby') x.removeAttribute(name);
      for (const { name, value } of y.attributes) if (x.getAttribute(name) !== value && name !== 'tabindex') x.setAttribute(name, value);
      copyInto(x, y);
    });
  }
  // One item of a row of tips takes Tab (tabindex 0); the arrow keys move it along.
  function rove(el) {
    if (!el) return;
    for (const x of el.parentNode.children) if (x.hasAttribute('tabindex')) x.tabIndex = x === el ? 0 : -1;
    el.focus({ preventScroll: true });
  }
  const esc = s => String(s).replace(/[&<>"]/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));

  // Fly-over help for the phase chips and the prefill percentage.
  const PHASE_HELP = {
    prefill: ['Reading prompt', 'The model is reading the prompt before it can answer. Text reused from the prompt cache is skipped, so only the new part is read here. The percentage beside it shows how much is done.'],
    decode: ['Generating', 'The model is generating tokens, thinking and answer alike, one step at a time. It stops at the end of its answer or at the request\'s token limit.'],
    waiting: ['Waiting', 'The request is queued waiting for a free execution slot.'],
    finishing: ['Finishing', 'The request has finished generating and is committing its state.'],
    cached: ['Cached', 'Not a running request: a finished conversation kept in memory, so a follow-up can continue without reading the whole prompt again. It leaves this list while a new request uses it.'],
  };
  const PHASE_TONE = { prefill: 'info', decode: 'ok', waiting: 'neutral', finishing: 'ok', cached: 'neutral' };
  const sess = $('sessions');
  // The whole Active Requests card holds the phase chips: the active table, the cached toggle and the cached table.
  const sessCard = sess.closest('section');
  let phasePtr = null; // last pointer position over the card, to re-check after each re-render
  function phaseTip(el) {
    const k = el.dataset.phase, r = el.getBoundingClientRect();
    let spec;
    if (k === 'progress') spec = { title: 'Reading progress', body: `${fmtInt(+el.dataset.done)} of ${fmtInt(+el.dataset.exp)} prompt tokens read.`, term: 'prefill progress (prefill_done / prefill_expected)' };
    else if (PHASE_HELP[k]) spec = { title: PHASE_HELP[k][0], body: PHASE_HELP[k][1], term: `${k} (phase)` };
    else return;
    placeTip(r.left + r.width / 2, r.top, spec, 'phase', r.bottom + 12);
  }
  const PHASE_SEL = '.phase[data-phase], [data-phase="progress"]';
  // Called after the tables are rebuilt: the hovered chip may have changed or its row may be gone.
  function refreshPhaseTip() {
    if (!phasePtr) return;
    const el = document.elementFromPoint(phasePtr.x, phasePtr.y)?.closest(PHASE_SEL);
    if (el && sessCard.contains(el)) phaseTip(el); else if (tipOwner === 'phase') hideTip();
  }
  sessCard.addEventListener('pointermove', e => { phasePtr = { x: e.clientX, y: e.clientY }; });
  sessCard.addEventListener('pointerover', e => { phasePtr = { x: e.clientX, y: e.clientY }; const el = e.target.closest(PHASE_SEL); if (el) phaseTip(el); });
  sessCard.addEventListener('pointerout', e => { if (e.target.closest(PHASE_SEL) && !e.relatedTarget?.closest?.(PHASE_SEL) && tipOwner === 'phase') hideTip(); });
  sessCard.addEventListener('pointerleave', () => { phasePtr = null; if (tipOwner === 'phase') hideTip(); });


  // Each prefilling request's last report, carried on between polls (`carriedRead`).
  const readAnchors = new Map();
  // The cached conversations bar: closed by default, and its open state survives the poll re-renders.
  let cachedOpen = false, cachedCount = 0;
  function syncCached() {
    const open = cachedOpen && cachedCount > 0, expanded = open ? 'true' : 'false', st = open ? 'open' : 'closed';
    const bar = $('cached-bar'), wrap = $('cached-wrap'), toggle = $('cached-toggle'), quick = $('req-cached-quick');
    setHidden(bar, cachedCount === 0);
    setHidden(wrap, !open);
    setData(wrap, 'state', st);
    setAttr(toggle, 'aria-expanded', expanded);
    setData(toggle, 'state', st);
    if (quick) {
      setHidden(quick, cachedCount === 0);
      setAttr(quick, 'aria-expanded', expanded);
      setData(quick, 'state', st);
      if (cachedCount > 0) put($('req-cached-quick-label'), `${fmtInt(cachedCount)} cached ${open ? '▴' : '▾'}`);
    }
  }
  const toggleCached = () => { cachedOpen = !cachedOpen; syncCached(); refreshPhaseTip(); };
  $('cached-toggle').addEventListener('click', toggleCached);
  $('req-cached-quick')?.addEventListener('click', toggleCached);
  $('cached-wrap').addEventListener('scroll', () => { if (tipOwner === 'phase') hideTip(); }, { passive: true });

  // Per-request_id cancel button state so 2s polls never clobber in-flight Stopping… / Cancelled / Failed feedback.
  const cancelStates = new Map(); // reqKey -> { label, title, disabled, busy, timer }
  function createSessionRow() {
    const tr = document.createElement('tr');
    const td0 = document.createElement('td'); td0.className = 'rid';
    const idChip = document.createElement('span'); idChip.className = 'req-id-chip mono';
    const td1 = document.createElement('td'); td1.className = 'req-model-name';
    const td2 = document.createElement('td');
    const phaseSpan = document.createElement('span'); phaseSpan.dataset.ui = 'status-pill';
    td2.appendChild(phaseSpan);
    const readSpace = document.createTextNode(' ');
    const pbar = document.createElement('span'); pbar.className = 'pbar'; pbar.dataset.phase = 'progress';
    const pbarTrack = document.createElement('span'); pbarTrack.className = 'pbar-track';
    const pbarFill = document.createElement('span'); pbarFill.className = 'pbar-fill';
    pbarTrack.appendChild(pbarFill);
    const pbarLeft = document.createElement('span'); pbarLeft.className = 'pbar-left';
    pbar.append(pbarTrack, pbarLeft);
    const dLeft = document.createElement('span'); dLeft.className = 'd-left'; dLeft.dataset.phase = 'progress';
    const td3 = document.createElement('td');
    const ctxText = document.createTextNode(''); td3.appendChild(ctxText);
    const ctxDim = document.createElement('span'); ctxDim.className = 'req-dim';
    const td4 = document.createElement('td');
    const bar = document.createElement('div'); bar.className = 'bar';
    const barCached = document.createElement('span'); barCached.className = 'cached';
    const barUsed = document.createElement('span'); barUsed.className = 'used';
    const barGen = document.createElement('span'); barGen.className = 'gen';
    bar.append(barCached, barUsed, barGen); td4.appendChild(bar);
    const td5 = document.createElement('td');
    const cachedText = document.createTextNode(''); td5.appendChild(cachedText);
    const reuseSpan = document.createElement('span'); reuseSpan.className = 'req-reuse-pct num';
    const td6 = document.createElement('td');
    const genText = document.createTextNode(''); td6.appendChild(genText);
    const genDim = document.createElement('span'); genDim.className = 'req-dim';
    const td7 = document.createElement('td');
    const td8 = document.createElement('td');
    const td9 = document.createElement('td');
    const td10 = document.createElement('td'); td10.className = 'n';
    const cancelBtn = document.createElement('button');
    cancelBtn.className = 'btn xs danger ui-btn req-cancel-btn';
    cancelBtn.dataset.ui = 'action-button';
    cancelBtn.dataset.variant = 'danger';
    cancelBtn.dataset.busy = 'false';
    tr.append(td0, td1, td2, td3, td4, td5, td6, td7, td8, td9, td10);
    tr._c = { td0, idChip, td1, td2, phaseSpan, readSpace, pbar, pbarFill, pbarLeft, dLeft, td3, ctxText, ctxDim, barCached, barUsed, barGen, td5, cachedText, reuseSpan, td6, genText, genDim, td7, td8, td9, td10, cancelBtn };
    return tr;
  }
  function createEmptySessionRow() {
    const tr = document.createElement('tr'); tr.className = 'req-empty-row';
    const td = document.createElement('td'); td.setAttribute('colspan', '11'); td.className = 'empty';
    const wrap = document.createElement('div'); wrap.className = 'req-empty-state';
    const iconWrap = document.createElement('span'); iconWrap.className = 'req-empty-icon'; iconWrap.setAttribute('aria-hidden', 'true');
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.setAttribute('width', '16'); svg.setAttribute('height', '16');
    const use = document.createElementNS('http://www.w3.org/2000/svg', 'use'); use.setAttribute('href', '#i-pulse');
    svg.appendChild(use); iconWrap.appendChild(svg);
    const copy = document.createElement('div'); copy.className = 'req-empty-copy';
    const title = document.createElement('span'); title.className = 'req-empty-title'; title.textContent = 'Server ready — no active requests';
    const sub = document.createElement('span'); sub.className = 'req-empty-sub num';
    copy.append(title, sub); wrap.append(iconWrap, copy); td.appendChild(wrap); tr.appendChild(td);
    return { tr, sub };
  }

  function sessions(rows, now, g = {}, c = {}, tc = {}) {
    // Single-pass classification: active vs cached, prefill/running/waiting counts, and cached totals.
    const active = [], cached = [], reading = new Set(), activeCancelKeys = new Set();
    let prefilling = 0, activeRunning = 0, activeWaiting = 0, cachedMem = 0, cachedToks = 0;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (r.phase === 'cached') {
        cached.push(r);
        cachedMem += r.state_bytes || 0;
        cachedToks += r.cached_tokens || 0;
      } else {
        active.push(r);
        if (r.phase === 'prefill') { prefilling += 1; reading.add(r.request_id); }
        if (r.phase === 'waiting') activeWaiting += 1; else activeRunning += 1;
        if (r.request_id) activeCancelKeys.add(String(r.request_id));
      }
    }
    for (const id of readAnchors.keys()) if (!reading.has(id)) readAnchors.delete(id);
    for (const [reqKey, st] of cancelStates) {
      if (!activeCancelKeys.has(reqKey)) {
        if (st.timer) clearTimeout(st.timer);
        cancelStates.delete(reqKey);
      }
    }
    // The server tracks one in-flight prefill at a time, as two global gauges, so a
    // percentage can only be pinned to a row when exactly one row is prefilling.
    const exp = g.prefill_tokens_expected || 0, done = Math.min(g.prefill_tokens_live || 0, exp);
    const prefillDone = prefilling === 1 && exp > 0 ? 100 * done / exp : null;
    // Header status pill & summary stat
    const runN = activeRunning || (g.requests_running || 0);
    const waitN = Math.max(activeWaiting, g.requests_waiting || 0);
    if (runN > 0 || waitN > 0) {
      const parts = [runN && `${fmtInt(runN)} running`, waitN && `${fmtInt(waitN)} queued`].filter(Boolean);
      syncPill($('req-status-pill'), parts.join(' · '), 'info', 'busy');
    } else {
      syncPill($('req-status-pill'), 'Idle', 'neutral', 'off');
    }
    const servedN = (c.requests_success_total || 0) + (c.requests_cancelled_total || 0) + (c.requests_failed_total || 0) + (c.requests_rejected_total || 0);
    const metaParts = [servedN ? `${fmtInt(servedN)} served` : '', cached.length ? `${fmtInt(cached.length)} cached` : ''].filter(Boolean);
    put($('req-meta'), metaParts.join(' · '));

    // A row the server reports its own read for draws that read: its bar and seconds, never the shared percentage.
    const ownRead = (p, id) => {
      const total = Math.max(0, Number(p?.total) || 0);
      if (!total) return null;
      const cache0 = Math.max(0, Number(p.cache) || 0), processed0 = Math.min(total, Math.max(0, Number(p.processed) || 0)), time0 = Math.max(0, Number(p.time_ms) || 0);
      // A poll that repeats the anchor's numbers keeps the anchor and re-uses it as the report: no allocation, same math.
      let anchor = readAnchors.get(id), reported = anchor;
      if (!(anchor && anchor.total === total && anchor.cache === cache0 && anchor.processed === processed0 && anchor.time_ms === time0)) {
        reported = { total, cache: cache0, processed: processed0, time_ms: time0 };
        anchor = reanchorRead(anchor, reported, now);
        readAnchors.set(id, anchor);
      }
      const cr = carriedRead(anchor, now), cache = cr.cache, read = cr.processed;
      const work = total - cache;
      const pct = work > 0 ? Math.max(0, Math.min(100, 100 * (read - cache) / work)) : 100;
      return { read, total, pct, text: readMeterText(reported, cr) };
    };
    const seen = new Set();
    const patchRow = (tr, s) => {
      const cells = tr._c;
      const len = s.context_length || 0, ctx = s.context_tokens || 0;
      const phaseKey = s.phase || 'decode';
      const isCached = phaseKey === 'cached';
      const genToks = isCached ? 0 : Math.min(ctx, Math.max(0, s.generated_tokens || 0));
      const promptToks = Math.max(0, ctx - genToks);
      const effCached = Math.min(promptToks, Math.max(0, s.cached_tokens || 0));
      const freshToks = Math.max(0, promptToks - effCached);
      const cachePct = len ? Math.min(100, 100 * effCached / len) : 0;
      const freshPct = len ? Math.min(100 - cachePct, 100 * freshToks / len) : 0;
      const genPct = len ? Math.min(100 - cachePct - freshPct, 100 * genToks / len) : 0;
      const reuseShare = promptToks > 0 && effCached > 0 ? Math.round(100 * effCached / promptToks) : 0;
      let rate = '';
      if (phaseKey === 'decode' && s.request_id) {
        seen.add(s.request_id);
        const p = lastGen.get(s.request_id);
        if (p && now > p.t && s.generated_tokens >= p.gen) rate = fmt((s.generated_tokens - p.gen) / ((now - p.t) / 1000), 1) + ' tok/s';
        lastGen.set(s.request_id, { gen: s.generated_tokens, t: now });
      }
      const idText = s.request_id && String(s.request_id) !== '0' ? String(s.request_id) : '';
      const tone = PHASE_TONE[phaseKey] || 'neutral';
      const readInfo = phaseKey === 'prefill' ? ownRead(s.prefill, s.request_id) : null;

      setData(tr, 'rowPhase', phaseKey);
      if (idText) {
        setAttr(cells.td0, 'title', 'Request ' + idText);
        put(cells.idChip, idText);
        if (cells.idChip.parentNode !== cells.td0) cells.td0.appendChild(cells.idChip);
      } else {
        setAttr(cells.td0, 'title', null);
        if (cells.idChip.parentNode === cells.td0) cells.idChip.remove();
      }
      const modelStr = String(s.model);
      setAttr(cells.td1, 'title', modelStr);
      put(cells.td1, shortName(modelStr));

      putClass(cells.phaseSpan, 'phase ui-pill ' + phaseKey);
      setData(cells.phaseSpan, 'tone', tone);
      setData(cells.phaseSpan, 'phase', phaseKey);
      put(cells.phaseSpan, PHASE_HELP[phaseKey]?.[0] ?? phaseKey);
      if (readInfo) {
        if (cells.dLeft.parentNode === cells.td2) cells.dLeft.remove();
        if (cells.readSpace.parentNode !== cells.td2) cells.td2.appendChild(cells.readSpace);
        if (cells.pbar.parentNode !== cells.td2) cells.td2.appendChild(cells.pbar);
        setData(cells.pbar, 'done', readInfo.read);
        setData(cells.pbar, 'exp', readInfo.total);
        setAttr(cells.pbarFill, 'style', 'width:' + readInfo.pct.toFixed(1) + '%');
        put(cells.pbarLeft, readInfo.text);
      } else if (phaseKey === 'prefill' && prefillDone != null) {
        if (cells.pbar.parentNode === cells.td2) cells.pbar.remove();
        if (cells.readSpace.parentNode !== cells.td2) cells.td2.appendChild(cells.readSpace);
        if (cells.dLeft.parentNode !== cells.td2) cells.td2.appendChild(cells.dLeft);
        setData(cells.dLeft, 'done', done);
        setData(cells.dLeft, 'exp', exp);
        put(cells.dLeft, fmt(prefillDone, 0) + '%');
      } else {
        if (cells.readSpace.parentNode === cells.td2) cells.readSpace.remove();
        if (cells.pbar.parentNode === cells.td2) cells.pbar.remove();
        if (cells.dLeft.parentNode === cells.td2) cells.dLeft.remove();
      }

      const ctxStr = fmtInt(ctx);
      if (cells.ctxText.nodeValue !== ctxStr) cells.ctxText.nodeValue = ctxStr;
      if (len) {
        put(cells.ctxDim, ' / ' + compact(len));
        if (cells.ctxDim.parentNode !== cells.td3) cells.td3.appendChild(cells.ctxDim);
      } else if (cells.ctxDim.parentNode === cells.td3) {
        cells.ctxDim.remove();
      }

      setAttr(cells.barCached, 'style', 'width:' + cachePct.toFixed(1) + '%');
      setAttr(cells.barUsed, 'style', 'left:' + cachePct.toFixed(1) + '%;width:' + freshPct.toFixed(1) + '%');
      setAttr(cells.barGen, 'style', 'left:' + (cachePct + freshPct).toFixed(1) + '%;width:' + genPct.toFixed(1) + '%');

      const cachedStr = fmtInt(s.cached_tokens);
      if (cells.cachedText.nodeValue !== cachedStr) cells.cachedText.nodeValue = cachedStr;
      if (reuseShare > 0) {
        put(cells.reuseSpan, reuseShare + '%');
        if (cells.reuseSpan.parentNode !== cells.td5) cells.td5.appendChild(cells.reuseSpan);
      } else if (cells.reuseSpan.parentNode === cells.td5) {
        cells.reuseSpan.remove();
      }

      if (isCached) {
        if (cells.genText.nodeValue !== '') cells.genText.nodeValue = '';
        if (cells.genDim.parentNode === cells.td6) cells.genDim.remove();
      } else {
        const genStr = fmtInt(s.generated_tokens);
        if (cells.genText.nodeValue !== genStr) cells.genText.nodeValue = genStr;
        if (s.max_tokens) {
          put(cells.genDim, ' / ' + fmtInt(s.max_tokens));
          if (cells.genDim.parentNode !== cells.td6) cells.td6.appendChild(cells.genDim);
        } else if (cells.genDim.parentNode === cells.td6) {
          cells.genDim.remove();
        }
      }

      put(cells.td7, isCached ? '' : secs(s.elapsed_seconds));
      putClass(cells.td8, rate ? 'req-speed-live' : '');
      put(cells.td8, rate);
      put(cells.td9, bytes(s.state_bytes || 0));

      const canCancel = (phaseKey === 'prefill' || phaseKey === 'decode' || phaseKey === 'waiting') && s.request_id;
      if (canCancel) {
        const reqKey = String(s.request_id);
        const cs = cancelStates.get(reqKey);
        const btn = cells.cancelBtn;
        setData(btn, 'cancel', reqKey);
        const lbl = cs?.label ?? 'Cancel';
        const ttl = cs?.title ?? 'Cancel this in-flight request';
        const dis = Boolean(cs?.disabled);
        const busy = Boolean(cs?.busy);
        put(btn, lbl);
        if (btn.title !== ttl) btn.title = ttl;
        if (btn.disabled !== dis) btn.disabled = dis;
        setAttr(btn, 'aria-busy', busy ? 'true' : null);
        setData(btn, 'busy', busy ? 'true' : 'false');
        if (btn.parentNode !== cells.td10) cells.td10.appendChild(btn);
      } else if (cells.cancelBtn.parentNode === cells.td10) {
        cells.cancelBtn.remove();
      }
    };
    const patchTbody = (tbody, list, emptySub) => {
      if (!tbody._rows) tbody._rows = new Map();
      const map = tbody._rows;
      const held = tbody.contains(document.activeElement) ? document.activeElement : null;
      if (!list.length) {
        if (map.size) {
          for (const tr of map.values()) tr.remove();
          map.clear();
        }
        if (emptySub != null) {
          if (!tbody._empty) tbody._empty = createEmptySessionRow();
          put(tbody._empty.sub, emptySub);
          if (tbody._empty.tr.parentNode !== tbody) tbody.appendChild(tbody._empty.tr);
        } else if (tbody.firstChild) {
          tbody.replaceChildren();
        }
        if (held && (!document.activeElement || document.activeElement === document.body || !document.activeElement.isConnected)) {
          const fallback = tbody._empty?.tr || $('req-status-pill');
          if (fallback) {
            if (!fallback.hasAttribute('tabindex')) {
              fallback.tabIndex = -1;
              fallback.setAttribute('tabindex', '-1');
            }
            fallback.focus({ preventScroll: true });
          }
        }
        return;
      }
      if (tbody._empty?.tr.parentNode === tbody) tbody._empty.tr.remove();
      const liveKeys = new Set();
      const keys = new Array(list.length);
      for (let i = 0; i < list.length; i++) {
        const s = list[i];
        const rawKey = s.request_id && String(s.request_id) !== '0' ? 'id:' + s.request_id : 'idx:' + i;
        const key = liveKeys.has(rawKey) ? rawKey + '#' + i : rawKey;
        liveKeys.add(key);
        keys[i] = key;
      }
      // Prune removed rows before positioning surviving rows so moving rows up never disturbs focus.
      for (const [k, tr] of map) {
        if (!liveKeys.has(k)) { tr.remove(); map.delete(k); }
      }
      let cursor = tbody.firstChild;
      for (let i = 0; i < list.length; i++) {
        const key = keys[i], s = list[i];
        let tr = map.get(key);
        if (!tr) { tr = createSessionRow(); map.set(key, tr); }
        patchRow(tr, s);
        while (cursor && cursor.nodeType !== 1) cursor = cursor.nextSibling;
        if (cursor === tr) {
          cursor = cursor.nextSibling;
        } else {
          tbody.insertBefore(tr, cursor ?? null);
        }
      }
      if (held?.isConnected && document.activeElement !== held) held.focus({ preventScroll: true });
    };
    const emptySub = cached.length
      ? `${cached.length === 1 ? '1 cached conversation' : fmtInt(cached.length) + ' cached conversations'} ready for instant reuse${servedN ? ` · ${fmtInt(servedN)} served since start` : ''}`
      : servedN
        ? `No saved conversations · ${fmtInt(servedN)} served since start`
        : 'No saved conversations yet — send a prompt to inspect live request activity.';
    patchTbody(sess, active, emptySub);
    patchTbody($('cached-sessions'), cached, null);
    for (const id of lastGen.keys()) if (!seen.has(id)) lastGen.delete(id);
    cachedCount = cached.length;
    const tiersHost = $('cached-tiers');
    if (cachedCount) {
      put($('cached-summary'), `${cachedCount === 1 ? '1 cached conversation' : fmtInt(cachedCount) + ' cached conversations'} · ${bytes(cachedMem)} · ${compact(cachedToks)} tokens`);
      const ct = cacheTiers();
      const badges = [];
      if (ct.ramOn || cachedMem > 0) badges.push(['accent', 'RAM ' + bytes(cachedMem)]);
      if (tc.hits?.held > 0) badges.push(['info', 'Held ' + fmtInt(tc.hits.held)]);
      if (ct.cap > 0) badges.push(['neutral', 'SSD ' + bytes(ct.ssd)]);
      const sig = badges.map(b => b[0] + ':' + b[1]).join('|');
      if (tiersHost._sig !== sig) {
        tiersHost._sig = sig;
        tiersHost.replaceChildren(...badges.map(([tone, text]) => {
          const sp = document.createElement('span');
          sp.className = 'ui-pill';
          sp.dataset.ui = 'status-pill';
          sp.dataset.tone = tone;
          sp.textContent = text;
          return sp;
        }));
      }
    } else if (tiersHost._sig !== '') {
      tiersHost._sig = '';
      tiersHost.replaceChildren();
    }
    syncCached();
    refreshPhaseTip();
  }

  async function cancelSlot(btn) {
    const reqKey = String(btn.dataset.cancel || '');
    if (!reqKey) return;
    const prev = cancelStates.get(reqKey);
    if (prev?.timer) clearTimeout(prev.timer);
    const applyState = (st) => {
      if (st) cancelStates.set(reqKey, st);
      else cancelStates.delete(reqKey);
      const liveBtn = sess.querySelector(`button[data-cancel="${CSS.escape(reqKey)}"]`) || (btn.isConnected ? btn : null);
      if (!liveBtn) return;
      const label = st?.label ?? 'Cancel';
      const title = st?.title ?? 'Cancel this in-flight request';
      const disabled = Boolean(st?.disabled);
      const busy = Boolean(st?.busy);
      put(liveBtn, label);
      if (liveBtn.title !== title) liveBtn.title = title;
      if (liveBtn.disabled !== disabled) liveBtn.disabled = disabled;
      setAttr(liveBtn, 'aria-busy', busy ? 'true' : null);
      setData(liveBtn, 'busy', busy ? 'true' : 'false');
    };
    applyState({ label: 'Stopping…', title: 'Cancelling request…', disabled: true, busy: true, timer: null });
    try {
      const res = await api('/v1/slots/cancel', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: Number(reqKey) }) });
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.error?.message || `HTTP ${res.status}`);
      const t = setTimeout(() => { if (cancelStates.get(reqKey)?.timer === t) applyState(null); }, 2000);
      applyState({ label: 'Cancelled', title: 'Cancellation requested', disabled: true, busy: false, timer: t });
      setTimeout(pollSoon, 100);
    } catch (e) {
      const t = setTimeout(() => { if (cancelStates.get(reqKey)?.timer === t) applyState(null); }, 2000);
      applyState({ label: 'Failed', title: e.message || 'Cancel failed', disabled: true, busy: false, timer: t });
    }
  }
  sess.addEventListener('click', e => { const btn = e.target.closest('button[data-cancel]'); if (btn && !btn.disabled) cancelSlot(btn); });

  const ago = ms => { const s = Math.max(0, Math.round(ms / 1000)); return s < 5 ? 'just now' : s < 60 ? s + ' s ago' : s < 3600 ? Math.floor(s / 60) + ' min ago' : Math.floor(s / 3600) + ' h ago'; };
  const upFor = ms => { const m = Math.floor(ms / 60000), d = Math.floor(m / 1440), h = Math.floor(m % 1440 / 60); return d ? `${d}d ${h}h` : h ? `${h}h ${m % 60}m` : `${m}m`; };
  // The tile value with its unit beside it, built as nodes so no markup is parsed; rewritten only when it changed.
  function setValue(el, value, unit) {
    const key = value + '\0' + (unit || '');
    if (el._key === key) return;
    el._key = key;
    el.textContent = value;
    if (unit) { const u = document.createElement('small'); u.textContent = ' ' + unit; el.append(u); }
  }
  const setWidth = (el, pct) => { const w = pct + '%'; if (el.style.width !== w) el.style.width = w; };
  // The memory the Memory chart and tile measure against: the machine's, or what sushi can reach on a server that does not say.
  function memCeiling() {
    if (serverInfo.total > 0) return { gib: gib(serverInfo.total), machine: true };
    if (serverInfo.free == null) return null;
    const used = (lastData?.d.gauges?.memory_mb || 0) / 1024;
    const totalGib = used + gib(serverInfo.free);
    return Number.isFinite(totalGib) && totalGib > 0 ? { gib: totalGib, machine: false } : null;
  }
  const UNREACHABLE = 'server unreachable';
  function offlineTile(id) { setValue($(id), '-', ''); put($(id + '-s'), UNREACHABLE); putClass($(id + '-s'), 's'); }

  // Decode and Prefill tiles, shared by both views: live while running, else the last request's rate, else the mean since start.
  // The unit is short (`tok/s`) because the eight-tile row wraps `tokens/s`; the tile's tip spells it out.
  function speedTiles({ d, now, gen, pre }, decId, preId) {
    if (feedOffline) { offlineTile(decId); offlineTile(preId); return; }
    const c = d.counters || {}, g = d.gauges || {}, h = d.histograms || {};
    const since = r => 'last request, ' + ago(srvNow - r.t);
    const dec = gen > 0 ? { rate: gen, live: true } : lastReq.dec || meanRate(c, h, 'generation_tokens_total', 'decode_time_seconds');
    setValue($(decId), dec ? fmt(dec.rate, 1) : '-', dec ? 'tok/s' : '');
    put($(decId + '-s'), !dec ? 'nothing generated yet' : dec.live ? 'live' : dec.avg ? 'average since start' : since(dec));
    putClass($(decId + '-s'), 's' + (dec?.live ? ' live' : ''));
    const sesPre = liveSessionPrefillRate(d.sessions);
    const livePreRate = sesPre > 0 ? sesPre : pre;
    const livePre = (g.requests_prefilling || 0) > 0 && livePreRate > 0;
    const last = lastReq.pre || meanRate(c, h, 'prefill_tokens_total', 'prefill_time_seconds');
    setValue($(preId), livePre ? fmt(livePreRate, 0) : last ? fmt(last.rate, 0) : '-', livePre || last ? 'tok/s' : '');
    put($(preId + '-s'), livePre ? (g.prefill_tokens_expected ? `live, ${compact(g.prefill_tokens_live)} / ${compact(g.prefill_tokens_expected)} tokens` : 'live')
      : !last ? 'no prompt read yet' : last.avg ? 'average since start' : `${since(last)}, ${fmtInt(last.tokens)} tokens${last.restored ? `, ${fmtInt(last.restored)} reused` : ''}`);
    putClass($(preId + '-s'), 's' + (livePre ? ' live' : ''));
  }

  const setOffline = on => { if ($('panel').hasAttribute('data-offline') !== on) $('panel').toggleAttribute('data-offline', on); };

  // The prefix cache as the loaded models report it in /props: SSD use, the RAM tier's budget, the cache volume.
  function cacheTiers() {
    const t = { ssd: 0, cap: 0, entries: 0, known: false, volume: null, ramOn: false, ramBudget: 0 };
    for (const m of modelList) {
      const p = m.state === 'ready' ? modelProps.get(m.id) : null;
      if (!p || typeof p !== 'object') continue;
      const pc = p.settings?.prefix_cache || {};
      t.known = true; t.ssd += pc.disk_used_bytes || 0; t.cap += pc.disk_bytes || 0; t.entries += pc.disk_entries || 0;
      t.ramOn ||= !!pc.ram_enabled; t.ramBudget += pc.mem_bytes || 0;
      if (pc.volume) t.volume = pc.volume;
    }
    return t;
  }

  // The Compact view: status strip, tiles.
  function renderCompact() {
    const { d, now, gen, pre } = lastData ?? { d: {}, now: Date.now() }, g = d.gauges || {}, c = d.counters || {}, h = d.histograms || {};
    const ready = modelList.filter(m => m.state === 'ready').map(m => shortName(m.id));
    const busy = (g.requests_running || 0) + (g.requests_waiting || 0) > 0;
    const [state, cls, tone] = feedOffline || modelStore.online === false ? ['Offline', 'err', 'err'] : !modelsKnown ? ['Connecting', '', 'neutral'] : modelList.some(m => m.state === 'loading') ? ['Loading', 'busy', 'info']
      : !ready.length ? ['Not loaded', '', 'neutral'] : metricsOff ? ['Ready', '', 'ok'] : !busy ? ['Idle', 'idle', 'ok'] : g.requests_prefilling ? ['Reading prompt', 'busy', 'info']
      : g.requests_running ? ['Generating', 'busy', 'info'] : ['Waiting', '', 'warn'];
    put($('cm-state'), state); putClass($('cm-state'), 'badge ui-pill' + (cls ? ' ' + cls : '')); setData($('cm-state'), 'tone', tone);
    const stateTitle = metricsOff && cls === '' && state === 'Ready' ? 'Live statistics are off, so idle or busy is unknown' : '';
    if ($('cm-state').title !== stateTitle) $('cm-state').title = stateTitle;
    put($('cm-model'), ready.length ? ready[0] + (ready.length > 1 ? ` +${ready.length - 1}` : '') : modelsKnown ? 'No model loaded' : '-');
    if ($('cm-model').title !== ready.join('\n')) $('cm-model').title = ready.join('\n');
    put($('cm-up'), startedMs ? 'up ' + upFor((srvNow || now) - startedMs) : '');
    setOffline(feedOffline);
    if (!lastData) return;

    speedTiles(lastData, 'cm-dec', 'cm-pre');
    if (feedOffline) {
      setValue($('cm-mem'), '-', ''); syncMeter($('cm-mem-meter'), $('cm-mem-bar'), 0, 100, { warn: 80, err: 92 }); put($('cm-mem-s'), UNREACHABLE);
      setValue($('cm-ssd'), '-', ''); syncMeter($('cm-ssd-meter'), $('cm-ssd-bar'), 0, 100, { warn: 85, err: 95 }); put($('cm-ssd-s'), UNREACHABLE);
      put($('cm-ssd-volume'), ''); if ($('cm-ssd-volume').title) $('cm-ssd-volume').title = '';
      setValue($('cm-req'), '-', ''); put($('cm-req-s'), UNREACHABLE);
      return;
    }

    const used = (g.memory_mb || 0) / 1024, ceil = memCeiling();
    setValue($('cm-mem'), fmt(used, 1) + (ceil ? ' / ' + fmt(ceil.gib, 0) : ''), 'GiB');
    syncMeter($('cm-mem-meter'), $('cm-mem-bar'), used, ceil?.gib || 0, { warn: 80, err: 92 });
    put($('cm-mem-s'), serverInfo.free != null ? bytes(serverInfo.free) + ' available' : 'in use by sushi');

    const { ssd, cap, entries, known, volume } = cacheTiers();
    // "off" is a claim about a loaded model's settings; without one (or before /props answers) there is nothing to say.
    setValue($('cm-ssd'), cap ? bytes(ssd) : known ? 'off' : '-', cap ? '/ ' + bytes(cap) : '');
    syncMeter($('cm-ssd-meter'), $('cm-ssd-bar'), ssd, cap, { warn: 85, err: 95 });
    put($('cm-ssd-s'), cap ? `${fmtInt(entries)} ${entries === 1 ? 'entry' : 'entries'}` : known ? 'Prompt cache is off' : modelsKnown && !ready.length ? 'no model loaded' : '');
    put($('cm-ssd-volume'), cap ? cacheVolumeText(volume) : '');
    const ssdTitle = volume?.path || '';
    if ($('cm-ssd-volume').title !== ssdTitle) $('cm-ssd-volume').title = ssdTitle;

    setValue($('cm-req'), String(g.requests_running || 0), 'running');
    put($('cm-req-s'), `${g.requests_waiting || 0} waiting` + (g.requests_prefilling ? ', reading prompt' : ''));
    put($('cm-ceil-l'), ceil ? (ceil.machine ? 'machine memory' : 'available to sushi') : 'ceiling unknown');
  }

  // Each theme colour is resolved once per theme (a probe element turns var() into a plain colour), not once per stroke.
  const palette = new Map(), probe = $('panel').appendChild(document.createElement('span'));
  probe.hidden = true;
  const css = n => {
    let v = palette.get(n);
    if (v === undefined) { probe.style.color = 'var(' + n + ')'; v = getComputedStyle(probe).color; palette.set(n, v); }
    return v;
  };
  // Pointer moves ask for a redraw; one frame draws it once however many moves arrived.
  const drawIds = new Set();
  function drawSoon(id) { const idle = !drawIds.size; drawIds.add(id); if (idle) requestAnimationFrame(() => { const ids = new Set(drawIds); drawIds.clear(); drawAll(ids); }); }

  const CHART_NAME = { 'c-cpre': 'Prompt speed', 'c-cdec': 'Generation speed', 'c-mem': 'Memory', 'c-req': 'Requests', 'c-spec': 'Draft acceptance', 'c-gpuc': 'GPU speed and load' };

  // One clock for chart motion: a value eases to a new target over EASE_MS, and the charts redraw each frame until it
  // lands. Only a poll that brought activity moves; reduced motion or a hidden tab jumps, so neither pays for a frame.
  const EASE_MS = 400, easing = new Map(), calm = matchMedia('(prefers-reduced-motion: reduce)');
  let lively = false, easeFrame = 0;
  function eased(key, to) {
    const e = easing.get(key), now = performance.now();
    if (!e || !lively || calm.matches || document.hidden) { easing.set(key, { v: to, to, from: to, t0: 0 }); return to; }
    if (e.to !== to) Object.assign(e, { from: e.v, to, t0: now });
    const p = Math.min(1, (now - e.t0) / EASE_MS);
    e.v = e.from + (to - e.from) * (1 - (1 - p) ** 3);
    if (p < 1 && !easeFrame) easeFrame = requestAnimationFrame(() => { easeFrame = 0; drawAll(); });
    return e.v;
  }
  const hover = {}; // canvas id -> mouse x/y in CSS px while the pointer is over it
  const charts = {}; // canvas id -> last draw geometry, for hit-testing

  const canvasSizes = new Map();
  const hasRO = typeof ResizeObserver === 'function';
  const canvasRO = hasRO ? new ResizeObserver(entries => {
    let changed = false;
    for (const entry of entries) {
      const id = entry.target._dashChartId;
      if (!id) continue;
      const w = entry.contentRect.width, h = entry.contentRect.height;
      const prev = canvasSizes.get(id);
      if (!prev || prev.w !== w || prev.h !== h) {
        canvasSizes.set(id, { w, h });
        changed = true;
      }
    }
    if (changed && dashActive) drawAll();
  }) : null;

  // Sizes the canvas and draws the grid, axis labels and restart markers; returns what a chart needs to plot on it.
  function frame(id, max, opts) {
    const cv = $(id), dpr = window.devicePixelRatio || 1;
    const sz = opts.size || canvasSizes.get(id);
    const w = sz ? sz.w : cv.clientWidth, hgt = sz ? sz.h : cv.clientHeight;
    const pw = Math.round(w * dpr), ph = Math.round(hgt * dpr);
    if (cv.width !== pw || cv.height !== ph) { cv.width = pw; cv.height = ph; }
    const ctx = cv.getContext('2d');
    if (cv._clipped) ctx.restore();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, hgt);
    const padL = 40, padR = 8, padT = 8, padB = 18;
    const win = windowMs();
    const safeMax = Number.isFinite(max) && max > 0 ? max : 1;
    const name = `${CHART_NAME[id]}, last ${span(win / 1000)}: scale up to ${axis(safeMax, opts.dec, opts.plain)}${opts.unit || ''}`;
    if (cv.getAttribute('aria-label') !== name) cv.setAttribute('aria-label', name);
    // The scale eases to a new top: the gridlines keep their round values and move with it.
    const rawTop = eased(id, safeMax), top = Number.isFinite(rawTop) && rawTop > 0 ? rawTop : safeMax, tEnd = opts.tEnd, tStart = tEnd - win;
    const X = tm => padL + (w - padL - padR) * (tm - tStart) / win, Y = v => padT + (hgt - padT - padB) * (1 - v / top);
    ctx.font = '11px ui-sans-serif, system-ui, sans-serif'; ctx.fillStyle = css('--chart-axis'); ctx.strokeStyle = css('--chart-grid'); ctx.lineWidth = 1;
    const lines = opts.step > 0 ? Math.max(1, Math.round(safeMax / opts.step)) : 4;
    for (let i = 0; i <= lines; i++) {
      const v = safeMax * i / lines, y = Math.round(Y(v)) + .5;
      if (y < padT - 1) continue;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillText(axis(v, opts.dec, opts.plain) + (opts.unit || ''), padL - 6, y);
    }
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillText('-' + span(win / 1000), padL, hgt - 4);
    ctx.textAlign = 'right'; ctx.fillText('now', w - padR, hgt - 4);
    for (const rt of restarts) { // server restart markers
      if (rt < tStart) continue;
      const x = Math.round(X(rt)) + .5;
      ctx.save(); ctx.strokeStyle = css('--warn'); ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, hgt - padB); ctx.stroke(); ctx.restore();
      ctx.fillStyle = css('--warn'); ctx.textAlign = x > w - 60 ? 'right' : 'left'; ctx.textBaseline = 'top';
      ctx.fillText('restart', x + (x > w - 60 ? -4 : 4), padT); ctx.fillStyle = css('--text-2');
    }
    // Marks stay inside the plot (plus a dot's radius) while the time axis slides; the next frame() restores.
    ctx.save(); ctx.beginPath(); ctx.rect(padL, 0, w - padL, hgt - padB + 1); ctx.clip(); cv._clipped = true;
    return { cv, ctx, w, hgt, padL, padR, padT, padB, X, Y, tStart, win };
  }

  function emptyNote(f, text) {
    f.ctx.fillStyle = css('--text-2'); f.ctx.textAlign = 'center'; f.ctx.textBaseline = 'middle';
    f.ctx.fillText(text, (f.padL + f.w - f.padR) / 2, (f.padT + f.hgt - f.padB) / 2);
  }

  // Runs of consecutive samples to draw as one line; with `skipZero` a sample at 0 ends the run (idle is a gap, not a floor).
  function runsOf(s, skipZero) {
    const t = series.t, n = t.length, runs = [], ok = i => !skipZero || s[i] > 0;
    for (let a = 0; a < n;) {
      if (!ok(a)) { a++; continue; }
      let b = a; while (b + 1 < n && ok(b + 1) && t[b + 1] - t[b] <= GAP_MS) b++;
      runs.push([a, b]); a = b + 1;
    }
    return runs;
  }

  // opts: tEnd, max (+ exact: use it as the axis top), dec, smooth (3-sample mean within a run), gapZero (idle samples are
  // gaps), stack (+ over: keys drawn as lines over the stack), ceiling (+ ceilingLabel: a dashed line), empty (text shown
  // when nothing is drawn), extra (tooltip rows for sample i).
  function sameLineKeys(keys, lines) {
    if (keys.length !== lines.length) return false;
    for (let i = 0; i < keys.length; i++) if (keys[i] !== lines[i][0]) return false;
    return true;
  }
  function chart(id, lines, opts = {}) {
    const t = series.t, n = t.length;
    // Cached geometry depends on the series (seriesVersion), the clock ceiling that scales the clk series, and which lines draw.
    let cached = chartCache.get(id);
    if (!cached || cached.version !== seriesVersion || cached.clockMax !== clockMax || !sameLineKeys(cached.keys, lines)) {
      const runs = {}, data = {};
      for (const [k] of lines) {
        const s = series[k]; runs[k] = runsOf(s, opts.gapZero || opts.gapKeys?.includes(k)); data[k] = s;
        if (opts.smooth) {
          const sm = s.slice();
          for (const [a, b] of runs[k]) for (let i = a; i <= b; i++) { const lo = Math.max(a, i - 1), hi = Math.min(b, i + 1); let sum = 0; for (let j = lo; j <= hi; j++) sum += s[j]; sm[i] = sum / (hi - lo + 1); }
          data[k] = sm;
        }
      }
      // A stacked chart plots each series on top of the ones before it; the tooltip keeps the series' own values.
      const plot = { ...data }, under = {};
      if (opts.stack) { let below = null; for (const [k] of lines) if (!opts.over?.includes(k)) { under[k] = below; plot[k] = below ? data[k].map((v, i) => v + below[i]) : data[k]; below = plot[k]; } }
      let dataMax = 0;
      for (const [k] of lines) { const pk = plot[k]; for (let i = 0; i < pk.length; i++) if (pk[i] > dataMax) dataMax = pk[i]; }
      let activeIdx = null;
      if (opts.gapZero) {
        activeIdx = [];
        for (let i = 0; i < n; i++) if (lines.some(([k]) => series[k][i] > 0)) activeIdx.push(i);
      }
      cached = { version: seriesVersion, clockMax, keys: lines.map(l => l[0]), runs, data, plot, under, dataMax, activeIdx };
      chartCache.set(id, cached);
    }
    const { runs, data, plot, under, dataMax, activeIdx } = cached;
    let max = opts.exact ? opts.max : opts.max || 0;
    if ((!opts.max || opts.exact) && dataMax > max) max = dataMax;
    if (opts.count) { const step = countStep(max); max = step * Math.max(1, Math.ceil((max > 0 ? max : 0) / step)); opts = { ...opts, step }; } else if (!opts.exact || !(max > 0)) max = niceMax(max || (opts.empty ? 100 : 1));
    const f = frame(id, max, opts), { cv, ctx, w, hgt, padL, padR, padT, padB, X, Y, tStart, win } = f;
    charts[id] = {
      len: activeIdx ? activeIdx.length : n,
      xAt: activeIdx ? j => X(t[activeIdx[j]]) : j => X(t[j]),
      y: (padT + hgt - padB) / 2,
    };
    if (opts.ceiling) {
      ctx.save(); ctx.strokeStyle = css('--warn'); ctx.fillStyle = css('--warn'); ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]);
      const y = Math.round(Y(opts.ceiling)) + .5;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke(); ctx.restore();
      ctx.fillStyle = css('--warn'); ctx.textAlign = 'right'; ctx.textBaseline = 'top'; ctx.fillText(opts.ceilingLabel || '', w - padR - 4, y + 4);
    }
    if (opts.empty && lines.every(([k]) => !runs[k].length)) emptyNote(f, opts.empty);

    // Nearest drawn sample to the pointer via O(log N) binary search, and the line closest to it vertically.
    const hv = hover[id];
    let hi = -1, near = null;
    if (hv && n && hv.x >= padL - 4) {
      const plotW = w - padL - padR;
      const targetT = plotW > 0 ? tStart + (hv.x - padL) * win / plotW : tStart;
      let best = Infinity;
      if (activeIdx) {
        let lo = 0, hiB = activeIdx.length;
        while (lo < hiB) { const mid = (lo + hiB) >>> 1; if (t[activeIdx[mid]] < targetT) lo = mid + 1; else hiB = mid; }
        for (let j = Math.max(0, lo - 1); j <= Math.min(activeIdx.length - 1, lo); j++) {
          const idx = activeIdx[j], dx = Math.abs(X(t[idx]) - hv.x);
          if (dx < best) { best = dx; hi = idx; }
        }
      } else {
        const pos = lowerBound(t, targetT);
        for (let j = Math.max(0, pos - 1); j <= Math.min(n - 1, pos); j++) {
          const dx = Math.abs(X(t[j]) - hv.x);
          if (dx < best) { best = dx; hi = j; }
        }
      }
      if (best > 24) hi = -1;
      if (hi >= 0) { let bd = Infinity; for (const [k] of lines) { const d = Math.abs(Y(plot[k][hi]) - hv.y); if (d < bd) { bd = d; near = k; } } }
    }

    lines.forEach(([k, color, fill], li) => {
      const s = plot[k], Yv = Y, low = under[k]; if (!n) return;
      if (fill || k in under) { // one fill per run; a gap is not bridged
        ctx.save(); ctx.globalAlpha = k in under ? .35 : .12; ctx.fillStyle = css(color);
        for (const [a, b] of runs[k]) {
          if (a === b) continue;
          ctx.beginPath(); ctx.moveTo(X(t[a]), low ? Y(low[a]) : Y(0));
          for (let i = a; i <= b; i++) ctx.lineTo(X(t[i]), Yv(s[i]));
          for (let i = b; i >= a; i--) ctx.lineTo(X(t[i]), low ? Y(low[i]) : Y(0));
          ctx.closePath(); ctx.fill();
        }
        ctx.restore();
      }
      ctx.save();
      if (near && near !== k) ctx.globalAlpha = .45;
      ctx.strokeStyle = ctx.fillStyle = css(color); ctx.lineWidth = near === k ? 3 : 2; ctx.lineJoin = 'round';
      if (opts.dashed?.includes(k)) ctx.setLineDash([6, 4]);
      for (const [a, b] of runs[k]) {
        if (a === b) { ctx.beginPath(); ctx.arc(X(t[a]), Yv(s[a]), 2.5, 0, 2 * Math.PI); ctx.fill(); continue; }
        ctx.beginPath();
        for (let i = a; i <= b; i++) i === a ? ctx.moveTo(X(t[i]), Yv(s[i])) : ctx.lineTo(X(t[i]), Yv(s[i]));
        ctx.stroke();
      }
      ctx.restore();
    });

    if (hi >= 0) {
      const x = Math.round(X(t[hi])) + .5;
      ctx.strokeStyle = css('--text-2'); ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, hgt - padB); ctx.stroke(); ctx.setLineDash([]);
      const surf = css('--surface');
      for (const [k, color] of lines) {
        ctx.beginPath(); ctx.arc(x, Y(plot[k][hi]), near === k ? 4.5 : 3, 0, 2 * Math.PI);
        ctx.fillStyle = css(color); ctx.fill(); ctx.strokeStyle = surf; ctx.lineWidth = 1.5; ctx.stroke();
      }
      showTip(cv, x, hv.y, t[hi], lines, hi, near, { ...opts, data });
    } else if (tipOwner === cv.id) hideTip();
  }

  let genView = store.get('gen-view', 'aggregate') === 'batch' ? 'batch' : 'aggregate', maxConcurrent = 1;
  const hexRGB = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const batchHue = (b, maxC, lo, hi) => { const m = Number.isFinite(maxC) && maxC >= 1 ? maxC : 1, cl = Number.isFinite(b) ? Math.min(m, Math.max(1, b)) : 1, t = m <= 1 ? .5 : (cl - 1) / (m - 1), a = hexRGB(lo), c = hexRGB(hi); return `rgb(${a.map((v, i) => Math.round(v + (c[i] - v) * t)).join(', ')})`; };
  const batchColor = (b, m) => batchHue(b, m, css('--batch-lo'), css('--batch-hi')), BATCH_PREFILL = '#f97316';
  const batchSplit = i => (series.pref[i] || 0) > 0 && (series.rep[i] || 0) > 0;
  const bRow = (label, val, color, near) => ({ label, val, color, near, wide: true });
  function batchChart(id, tEnd, size) {
    const t = series.t, lo = css('--batch-lo'), hi = css('--batch-hi'), pf = css('--batch-prefill') || BATCH_PREFILL;
    let dm = 0; for (const v of series.gen) if (v > dm) dm = v;
    const f = frame(id, niceMax(dm || 100), { tEnd, size, dec: 0 }), { cv, ctx, w, hgt, padL, padR, padT, padB, X, Y, tStart, win } = f;
    const runs = runsOf(series.gen, true), act = [];
    for (const [a, b] of runs) for (let i = a; i <= b; i++) act.push(i);
    charts[id] = { len: act.length, xAt: j => X(t[act[j]]), y: (padT + hgt - padB) / 2 };
    if (!runs.length) emptyNote(f, 'Nothing generated in this window');
    const colAt = i => batchSplit(i) ? pf : batchHue(Math.max(1, Math.round(series.rep[i] || 1)), maxConcurrent, lo, hi);
    for (const [a, b] of runs) for (let i = a; i <= b;) {
      const col = colAt(i), sp = batchSplit(i); let j = i + 1; while (j <= b && colAt(j) === col) j++;
      const e = Math.min(j, b);
      ctx.save(); ctx.globalAlpha = sp ? .42 : .34; ctx.fillStyle = col; ctx.beginPath(); ctx.moveTo(X(t[i]), Y(0));
      for (let k = i; k <= e; k++) ctx.lineTo(X(t[k]), Y(series.gen[k]));
      ctx.lineTo(X(t[e]), Y(0)); ctx.closePath(); ctx.fill(); ctx.restore();
      ctx.save(); ctx.lineJoin = 'round'; ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.beginPath();
      for (let k = i; k <= e; k++) k === i ? ctx.moveTo(X(t[k]), Y(series.gen[k])) : ctx.lineTo(X(t[k]), Y(series.gen[k]));
      ctx.stroke(); ctx.restore(); i = j;
    }
    const hv = hover[id]; let hi2 = -1, best = Infinity;
    if (hv && act.length && hv.x >= padL - 4) { const p = lowerBound(t, tStart + (hv.x - padL) * win / Math.max(1, w - padL - padR)); for (let j = Math.max(0, p - 1); j <= Math.min(t.length - 1, p + 1); j++) if (series.gen[j] > 0) { const dx = Math.abs(X(t[j]) - hv.x); if (dx < best) { best = dx; hi2 = j; } } if (best > 24) hi2 = -1; }
    if (hi2 < 0) { if (tipOwner === cv.id) hideTip(); return; }
    const x = Math.round(X(t[hi2])) + .5, dec = Math.round(series.rep[hi2] || 0), agg = series.gen[hi2] || 0, sp = batchSplit(hi2), r = cv.getBoundingClientRect();
    ctx.strokeStyle = css('--text-2'); ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, hgt - padB); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(x, Y(agg), 4.5, 0, 2 * Math.PI); ctx.fillStyle = sp ? pf : batchHue(Math.max(1, dec), maxConcurrent, lo, hi); ctx.fill(); ctx.strokeStyle = css('--surface'); ctx.lineWidth = 1.5; ctx.stroke();
    placeTip(r.left + x, r.top + hv.y, { title: new Date(t[hi2]).toLocaleTimeString(), term: 'decode by batch', help: 'Aggregate decode by active batch size.', rows: [bRow('Aggregate', tps(agg), sp ? '--batch-prefill' : '--batch-hi', true), bRow('Batch', dec ? `${dec}×` : 'idle', '', false), bRow('Per stream', dec ? tps(agg / dec) : '-', '', false), bRow('Prefill', sp ? 'split ✓' : (series.pref[hi2] > 0 ? 'only' : 'none'), sp ? '--batch-prefill' : '', sp)] }, cv.id);
  }
  function drawBatchMix(tEnd) {
    const cv = $('batch-mix'); if (!cv || !cv.offsetParent) return;
    const dpr = window.devicePixelRatio || 1, cw = cv.clientWidth, ch = cv.clientHeight; if (!cw || !ch) return;
    if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) { cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr); }
    const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, cw, ch);
    const t = series.t, wMs = windowMs(), tS = tEnd - wMs, pW = Math.max(1, cw - 2), X = i => 1 + (t[i] - tS) / wMs * pW, pf = css('--batch-prefill') || BATCH_PREFILL;
    charts['batch-mix'] = { len: t.length, xAt: X, y: ch / 2 };
    ctx.fillStyle = css('--surface-2'); ctx.beginPath(); ctx.roundRect(1, 1, pW, ch - 2, 6); ctx.fill();
    const dH = Math.max(4, Math.round((ch - 4) * .62)), pH = Math.max(3, ch - 6 - dH);
    for (let i = 0; i < t.length; i++) { const x = X(i), dec = Math.round(series.rep[i] || 0); if (x < 1 || x > cw - 1) continue; if (dec > 0) { ctx.fillStyle = batchColor(dec, maxConcurrent); ctx.fillRect(x, 2, 1.5, dH); } if (batchSplit(i)) { ctx.fillStyle = pf; ctx.fillRect(x, dH + 4, 1.5, pH); } }
    const hv = hover['batch-mix']; if (!hv || !t.length) return;
    const p = lowerBound(t, tS + (hv.x - 1) / pW * wMs); let bi = -1, bd = Infinity;
    for (let j = Math.max(0, p - 1); j <= Math.min(t.length - 1, p); j++) { const dx = Math.abs(X(j) - hv.x); if (dx < bd) { bd = dx; bi = j; } }
    if (bi < 0 || bd > 24) { if (tipOwner === cv.id) hideTip(); return; }
    const x = Math.round(X(bi)) + .5, r = cv.getBoundingClientRect(), dec = Math.round(series.rep[bi] || 0), pre = Math.round(series.pref[bi] || 0);
    ctx.strokeStyle = css('--text-2'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, 1); ctx.lineTo(x, ch - 1); ctx.stroke();
    placeTip(r.left + x, r.top + hv.y, { title: new Date(t[bi]).toLocaleTimeString(), term: 'activity mix', help: pre && dec ? 'Split prefill alongside decode.' : '', rows: [bRow('Decoding', dec ? `${dec}×` : 'idle', batchColor(Math.max(1, dec), maxConcurrent), dec > 0), bRow('Prefill', pre ? (dec ? 'split ✓' : 'only') : 'none', pre ? '--batch-prefill' : '', pre > 0)] }, cv.id);
  }
  function syncBatchLegend() {
    const on = genView === 'batch', leg = $('batch-legend'), wrap = $('batch-mix-wrap'); if (!leg || !wrap) return;
    setHidden(leg, !on); setHidden(wrap, !on); if (!on || leg._sig === `${maxConcurrent}`) return; leg._sig = `${maxConcurrent}`;
    const mk = t => Object.assign(document.createElement('span'), { textContent: t }), sw = c => Object.assign(document.createElement('i'), { className: c });
    leg.replaceChildren(mk('1×'), sw('dash-batch-ramp'), mk(maxConcurrent + '×'), mk('·'), sw('dash-batch-prefill-sw'), mk('Split prefill'));
  }
  function syncGenView() { for (const b of $('gen-view').querySelectorAll('[data-gen-view]')) b.setAttribute('aria-pressed', b.dataset.genView === genView); syncBatchLegend(); }
  $('gen-view').addEventListener('click', e => { const b = e.target.closest('[data-gen-view]'); if (!b || b.dataset.genView === genView) return; genView = b.dataset.genView; store.set('gen-view', genView); syncGenView(); drawAll(); });
  syncGenView();

  const mostlyRestored = e => e.restored > e.tokens;
  // One dot (on a stem) per finished request, at the time it finished and the speed it prefilled at.
  function eventChart(id, evs, color, tEnd, size) {
    let maxRate = evs.length ? 1 : 100;
    for (let i = 0; i < evs.length; i++) if (evs[i].rate > maxRate) maxRate = evs[i].rate;
    const f = frame(id, niceMax(maxRate), { tEnd, size }), { cv, ctx, w, hgt, padL, padR, padT, padB, X, Y, tStart, win } = f;
    charts[id] = { len: evs.length, xAt: j => X(evs[j].t), y: (padT + hgt - padB) / 2 };
    if (!evs.length) { emptyNote(f, 'No request finished in this window yet'); if (tipOwner === cv.id) hideTip(); return; }
    const hv = hover[id];
    let near = -1, best = 24;
    if (hv) {
      const plotW = w - padL - padR;
      const targetT = plotW > 0 ? tStart + (hv.x - padL) * win / plotW : tStart;
      const pos = lowerBoundT(evs, targetT);
      for (let j = Math.max(0, pos - 1); j <= Math.min(evs.length - 1, pos); j++) {
        const dx = Math.abs(X(evs[j].t) - hv.x);
        if (dx < best) { best = dx; near = j; }
      }
    }
    const col = css(color), surf = css('--surface'), y0 = Y(0);
    ctx.save(); ctx.strokeStyle = col; ctx.globalAlpha = .35; ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < evs.length; i++) {
      const x = Math.round(X(evs[i].t)) + .5;
      ctx.moveTo(x, y0); ctx.lineTo(x, Y(evs[i].rate));
    }
    ctx.stroke(); ctx.restore();
    for (let i = 0; i < evs.length; i++) {
      const e = evs[i], x = Math.round(X(e.t)) + .5, y = Y(e.rate);
      ctx.beginPath(); ctx.arc(x, y, i === near ? 6 : 4.5, 0, 2 * Math.PI);
      if (mostlyRestored(e)) { ctx.fillStyle = surf; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke(); } // hollow: not a plain prefill speed
      else { ctx.fillStyle = col; ctx.fill(); ctx.strokeStyle = surf; ctx.lineWidth = 1.5; ctx.stroke(); }
    }
    if (near < 0) { if (tipOwner === cv.id) hideTip(); return; }
    const e = evs[near], r = cv.getBoundingClientRect();
    const help = mostlyRestored(e) ? 'Mostly reused from the prompt cache. The time includes loading the saved part, so this is not a reading speed.'
      : e.restored ? 'New prompt tokens divided by the time spent reading. That time includes loading the reused part, so the true speed is at least this.'
      : 'The speed of one request: its prompt tokens divided by the time spent reading them.';
    const rows = [];
    if (!mostlyRestored(e)) rows.push({ label: 'Prompt speed', val: `${fmtInt(e.rate)} tokens/s`, near: true, wide: true });
    rows.push({ label: e.restored ? 'Prompt tokens' : 'Prompt tokens read', val: e.restored ? `${fmtInt(e.tokens)} read, ${fmtInt(e.restored)} reused` : fmtInt(e.tokens), near: true, wide: true });
    placeTip(r.left + X(e.t), r.top + hv.y, {
      title: new Date(e.t).toLocaleTimeString(),
      rows,
      help,
      term: 'prefill (tok/s)',
    }, cv.id);
  }

  const tip = document.createElement('div'); tip.id = 'dashTip'; $('panel').appendChild(tip);
  let tipOwner = null, topbarBottom = -1;
  const getTopbarBottom = () => {
    if (topbarBottom < 0) topbarBottom = document.getElementById('appTopbar')?.getBoundingClientRect().bottom ?? 0;
    return topbarBottom;
  };
  function tipSpecSig(spec) {
    let s = `${spec.title ?? ''}\0${spec.titleSub ?? ''}\0${spec.body ?? ''}\0${spec.help ?? ''}\0${spec.term ?? ''}`;
    if (spec.rows) {
      for (let i = 0; i < spec.rows.length; i++) {
        const r = spec.rows[i];
        s += `\x01${r.label ?? ''}\0${r.val ?? ''}\0${r.color ?? ''}\0${r.near ? 1 : 0}\0${r.wide ? 1 : 0}`;
      }
    }
    return s;
  }
  // Builds #dashTip with safe DOM nodes (textContent, 0 DOMPurify calls on 60Hz hover).
  function renderDashTip(spec) {
    const sig = tipSpecSig(spec);
    if (tip._sig === sig) return;
    tip._sig = sig;
    tip._w = 0;
    tip._h = 0;
    const frag = document.createDocumentFragment();
    if (spec.title != null) {
      const t = document.createElement('div'); t.className = 't';
      t.appendChild(document.createTextNode(String(spec.title)));
      if (spec.titleSub) {
        t.appendChild(document.createTextNode(' '));
        const sub = document.createElement('span'); sub.textContent = spec.titleSub;
        t.appendChild(sub);
      }
      frag.appendChild(t);
    }
    if (spec.body) {
      const b = document.createElement('div'); b.style.lineHeight = '1.4'; b.textContent = spec.body;
      frag.appendChild(b);
    }
    if (spec.rows) {
      for (const row of spec.rows) {
        const r = document.createElement('div');
        r.className = row.near ? 'r near' : 'r';
        if (row.wide) r.style.gridTemplateColumns = '1fr auto';
        else {
          const sw = document.createElement('i');
          if (row.color) sw.style.background = `var(${row.color})`;
          r.appendChild(sw);
        }
        const sp = document.createElement('span'); sp.textContent = String(row.label ?? '');
        r.appendChild(sp);
        if (row.val !== '' && row.val != null) {
          const bv = document.createElement('b'); bv.textContent = String(row.val);
          r.appendChild(bv);
        }
        frag.appendChild(r);
      }
    }
    if (spec.help) {
      const h = document.createElement('div'); h.className = 'h'; h.textContent = spec.help;
      frag.appendChild(h);
    }
    if (spec.term) {
      const tm = document.createElement('div'); tm.className = 'term';
      tm.appendChild(document.createTextNode('Technical name: '));
      const tv = document.createElement('span'); tv.className = 'tip-term-v'; tv.textContent = spec.term;
      tm.appendChild(tv);
      frag.appendChild(tm);
    }
    tip.replaceChildren(frag);
  }
  function measureTip() {
    if (!tip._w || !tip._h) {
      tip._w = tip.offsetWidth;
      tip._h = tip.offsetHeight;
    }
    return [tip._w, tip._h];
  }
  function showTip(cv, x, y, tm, lines, i, near, opts) {
    const r = cv.getBoundingClientRect();
    const ago = Math.round((series.t[series.t.length - 1] - tm) / 1000);
    const rows = [];
    for (let j = lines.length - 1; j >= 0; j--) {
      const [k, color] = lines[j];
      const meta = LABELS[k], v = (opts.data?.[k] ?? series[k])[i];
      rows.push({ label: meta.name, val: meta.fmt(v), color, near: near === k });
    }
    if (opts.extra) {
      for (const [k, v] of opts.extra(i)) rows.push({ label: k, val: v });
    }
    renderDashTip({
      title: new Date(tm).toLocaleTimeString(),
      titleSub: ago ? `(${ago}s ago)` : '(latest)',
      rows,
      help: near && LABELS[near].help ? LABELS[near].help : '',
      term: near && LABELS[near].help ? LABELS[near].term : '',
    });
    if (tip.style.display !== 'block') tip.style.display = 'block';
    tipOwner = cv.id;
    const [tw, th] = measureTip();
    let left = r.left + x + 14; if (left + tw > window.innerWidth - 8) left = r.left + x - tw - 14;
    const top = tipTop(th, r.top + y - th / 2, r.top + y - th / 2);
    tip.style.left = Math.max(8, Math.min(left, window.innerWidth - tw - 8)) + 'px'; tip.style.top = top + 'px';
  }
  // Above the anchor when it fits under the top bar, else below; always inside the viewport.
  function tipTop(th, above, below) {
    const min = getTopbarBottom() + 8;
    return Math.max(min, Math.min(above >= min ? above : below, window.innerHeight - th - 8));
  }
  function placeTip(cx, cy, spec, owner, below = cy + 24) {
    renderDashTip(spec);
    if (tip.style.display !== 'block') tip.style.display = 'block';
    tipOwner = owner;
    const [tw, th] = measureTip();
    let left = cx + 14; if (left + tw > window.innerWidth - 8) left = cx - tw - 14;
    tip.style.left = Math.max(8, Math.min(left, window.innerWidth - tw - 8)) + 'px'; tip.style.top = tipTop(th, cy - th - 12, below) + 'px';
  }
  function hideTip() { if (tip.style.display !== 'none') tip.style.display = 'none'; tipOwner = null; }
  // The bar charts hand the page's one tooltip (any [data-tip], plain text) a title, a line per figure and a note.
  const tipText = ({ t, rows = [], h }) => [t, ...rows.map(([k, v]) => `${k}: ${v}`), h].filter(Boolean).join('\n');
  const termAttr = term => term ? ` data-term="${esc(term)}"` : '';

  const tps = v => fmt(v, v < 100 ? 1 : 0) + ' tokens/s', cnt = v => fmtInt(v), gb = v => fmt(v, 2) + ' GiB';
  const LABELS = {
    gen: { name: 'Generation speed', fmt: tps, help: 'Tokens generated per second across all requests, thinking included.', term: 'decode (tok/s)' },
    pre: { name: 'Prompt speed', fmt: tps, help: 'Prompt tokens read per second. Text reused from the prompt cache is not counted.', term: 'prefill (tok/s)' },
    rep: { name: 'Generating', fmt: cnt, help: 'Requests generating tokens.', term: 'running minus prefilling requests' },
    pref: { name: 'Reading prompt', fmt: cnt, help: 'Requests reading their prompt before they start generating.', term: 'prefilling requests' },
    wait: { name: 'Waiting', fmt: cnt, help: 'Requests waiting their turn. Waiting that does not clear means more requests arrive than the server can answer at once.', term: 'waiting (queued) requests' },
    batch: { name: 'Answered together', fmt: cnt, help: 'Requests written together in one shared pass through the model, at the last step. 0 means none shared a pass.', term: 'batched requests' },
    clk: { name: 'GPU clock', fmt: v => v ? `${fmtInt(v * clockMax / 100)} MHz (${fmtInt(v)}%)` : 'idle', help: 'Average GPU clock speed while it was working since the previous sample, as a share of its top speed; idle when the GPU was off.', term: 'gpu_clock_mhz / gpu_clock_max_mhz' },
    gpu: { name: 'Busy', fmt: v => fmtInt(v) + '%', help: 'How busy the whole Mac GPU was, as the Mac reports it (not only sushi).', term: 'gpu_utilization_pct' },
    mem: { name: 'Used by sushi', fmt: gb, help: 'All the memory sushi holds, GPU buffers included.', term: 'process footprint (memory_mb)' },
    act: { name: 'In use', fmt: gb, help: 'Memory in active use: the model, the conversations it is working on and working space.', term: 'MLX active (mlx_active_bytes)' },
    other: { name: 'Other', fmt: gb, help: 'The rest of what sushi holds: neither in use nor reusable cache.', term: 'footprint minus MLX active and MLX cache' },
    cache: { name: 'Reusable cache', fmt: gb, help: 'Freed memory kept ready for the next request. Held by sushi but not in use; a steady climb here explains growing memory use.', term: 'MLX cache (mlx_cache_bytes)' },
  };

  const CHART_IDS = ['c-req', 'c-spec', 'c-mem', 'c-cpre', 'c-cdec', 'c-gpuc', 'batch-mix'];
  const leave = id => { if (!hover[id]) return; delete hover[id]; if (tipOwner === $(id).id) hideTip(); drawSoon(id); };
  for (const id of CHART_IDS) {
    const cv = $(id);
    cv._dashChartId = id;
    canvasRO?.observe(cv);
    cv.tabIndex = 0; // the arrow keys step through its points
    const point = e => { const r = cv.getBoundingClientRect(); hover[id] = { x: e.clientX - r.left, y: e.clientY - r.top }; drawSoon(id); };
    cv.addEventListener('pointermove', point);
    cv.addEventListener('pointerdown', point); // a touch fires no move over a still finger
    cv.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') leave(id); }); // a touch "leaves" the moment it lifts
    cv.addEventListener('blur', () => leave(id));
    cv.addEventListener('keydown', e => {
      if (e.key === 'Escape') { leave(id); return; }
      const dir = e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0, ch = charts[id];
      if (!dir || !ch?.len) return;
      let i = dir < 0 ? ch.len : -1;
      if (hover[id]) {
        const hx = hover[id].x;
        let lo = 0, hi = ch.len;
        while (lo < hi) { const mid = (lo + hi) >>> 1; if (ch.xAt(mid) < hx) lo = mid + 1; else hi = mid; }
        if (lo === 0) i = 0;
        else if (lo >= ch.len) i = ch.len - 1;
        else i = Math.abs(ch.xAt(lo - 1) - hx) <= Math.abs(ch.xAt(lo) - hx) ? lo - 1 : lo;
      }
      i = Math.max(0, Math.min(ch.len - 1, i + dir));
      hover[id] = { x: ch.xAt(i), y: ch.y }; drawSoon(id); e.preventDefault();
    });
  }
  // A tap anywhere else puts the tooltip away.
  document.addEventListener('pointerdown', e => { if (!dashActive) return; for (const id of CHART_IDS) if (e.target !== $(id)) leave(id); });

  // Utilization and the clock share one 0-100% scale: the clock as a share of its top speed.
  const gpuLines = () => clockMax ? [['gpu', '--c3', true], ['clk', '--c1']] : [['gpu', '--c3', true]];
  function syncGpuLegend() {
    put($('c-gpuc-l'), clockMax ? '' : 'Clock speed not reported on this Mac');
    if ($('c-gpuc-k').hidden !== !clockMax) $('c-gpuc-k').hidden = !clockMax;
  }
  // Whole-number gridlines for a count: a step of 1, 2, 5, 10, 20, 50 ... with at most four of them.
  function countStep(max) {
    if (!Number.isFinite(max) || max <= 0) return 1;
    for (let i = 0; ; i++) {
      const step = [1, 2, 5][i % 3] * 10 ** Math.floor(i / 3);
      if (!Number.isFinite(step)) return max;
      if (Math.ceil(max / step) <= 4) return step;
    }
  }
  function niceMax(v) {
    if (!Number.isFinite(v) || v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v))), m = v / p;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
  }
  // The fewest decimals, up to three, that print a gridline's value exactly: 1.875k, not 1.9k.
  const places = x => [0, 1, 2].find(d => Math.abs(x * 10 ** d - Math.round(x * 10 ** d)) < 1e-6) ?? 3;
  function axis(v, dec, plain) { return v >= 1000 && !plain ? fmt(v / 1000, places(v / 1000)) + 'k' : fmt(v, dec ?? places(v)); }

  function ensureClk() {
    if (clkVer === seriesVersion && clkMaxVer === clockMax) return;
    clkVer = seriesVersion; clkMaxVer = clockMax;
    const mhz = series.mhz, out = new Array(mhz.length);
    const scale = clockMax ? 100 / clockMax : 0;
    for (let i = 0; i < mhz.length; i++) out[i] = scale ? mhz[i] * scale : 0;
    series.clk = out;
  }

  function drawAll(only) {
    if (!dashActive) return;
    // Batch any uncached canvas geometry reads before any canvas writes so drawAll causes zero forced reflows.
    const sizes = {};
    for (let i = 0; i < CHART_IDS.length; i++) {
      const id = CHART_IDS[i];
      if (only && !only.has(id)) continue;
      const cached = canvasSizes.get(id);
      if (cached) {
        if (cached.w > 0 && cached.h > 0) sizes[id] = cached;
      } else {
        const cv = $(id);
        const w = cv.offsetWidth > 0 ? cv.clientWidth : 0;
        const h = w > 0 ? cv.clientHeight : 0;
        if (w > 0 && h > 0) {
          sizes[id] = { w, h };
          if (hasRO) canvasSizes.set(id, sizes[id]);
        }
      }
    }
    const ceil = memCeiling();
    const memOpts = ceil ? { max: ceil.gib, exact: true, dec: ceil.gib % 4 ? 1 : 0, ceiling: ceil.gib, ceilingLabel: `${fmt(ceil.gib, 0)} GiB ${ceil.machine ? 'machine memory' : 'available to sushi'}` } : { dec: 1 };
    // Every time chart ends at the newest server time seen; a busy poll slides it there.
    const tEnd = eased('t', Math.max(series.t[series.t.length - 1] ?? 0, finished[finished.length - 1]?.t ?? 0, specReqs[specReqs.length - 1]?.t ?? 0) || Date.now());
    if (sizes['c-cpre']) eventChart('c-cpre', finished, '--c2', tEnd, sizes['c-cpre']);
    if (sizes['c-cdec']) {
      if (genView === 'batch') batchChart('c-cdec', tEnd, sizes['c-cdec']);
      else chart('c-cdec', [['gen', '--c1', true]], { tEnd, smooth: true, gapZero: true, empty: 'Nothing generated in this window', size: sizes['c-cdec'] });
      if (genView === 'batch') { syncBatchLegend(); drawBatchMix(tEnd); }
    }
    if (sizes['c-req']) chart('c-req', [['rep', '--c1'], ['pref', '--c2'], ['wait', '--text-3'], ['batch', '--c4']], { tEnd, count: true, stack: true, over: ['batch'], size: sizes['c-req'] });
    if (sizes['c-gpuc']) { ensureClk(); chart('c-gpuc', gpuLines(), { tEnd, max: 100, exact: true, dec: 0, unit: '%', gapKeys: ['clk'], size: sizes['c-gpuc'] }); }
    if (sizes['c-spec']) acceptChart('c-spec', specReqs, tEnd, sizes['c-spec']);
    if (sizes['c-mem']) chart('c-mem', [['act', '--c2'], ['cache', '--c4'], ['other', '--c1']], { ...memOpts, tEnd, stack: true, size: sizes['c-mem'],
      extra: i => [['Used by sushi', gb(series.mem[i])], ...(serverInfo.peak ? [['Highest since start', bytes(serverInfo.peak)]] : [])] });
  }
  window.addEventListener('resize', () => { topbarBottom = -1; tip._w = 0; tip._h = 0; canvasSizes.clear(); drawAll(); });
  // A new device pixel ratio (a window dragged to another screen, browser zoom) needs a sharper canvas without a poll or resize.
  let dprQuery = null;
  const onDpr = () => { watchDpr(); drawAll(); };
  function watchDpr() { dprQuery?.removeEventListener('change', onDpr); dprQuery = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`); dprQuery.addEventListener('change', onDpr); }
  watchDpr();
  const themeChanged = () => { tip._w = 0; tip._h = 0; palette.clear(); drawAll(); };
  matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', themeChanged);

  // Which charts show and in what order is a preference of this browser. Until one is made, Compact shows four and
  // Advanced shows all 10 balanced reporting cards (2x5 grid).
  const CHART_DOMAINS = [
    ['throughput', 'Speed & Latency'],
    ['hardware', 'Hardware & Memory'],
    ['cache', 'Prompt Cache & Volume'],
    ['engine', 'Engine Accelerators'],
  ];
  const CHARTS = [
    ['prefill', 'Prompt speed', 'throughput'],
    ['decode', 'Generation speed', 'throughput'],
    ['gpu', 'GPU speed and load', 'hardware'],
    ['memory', 'Memory', 'hardware'],
    ['requests', 'Requests', 'throughput'],
    ['latency', 'Request latency & health', 'throughput'],
    ['cachereuse', 'Prompt cache health', 'cache'],
    ['length', 'Prompt & output length', 'cache'],
    ['specaccept', 'Speculative drafting', 'engine'],
    ['experts', 'Expert streaming', 'engine'],
  ];
  const COMPACT_SET = new Set(['prefill', 'decode', 'gpu', 'memory']), ADVANCED_OFF = [], ALL = CHARTS.map(c => c[0]), ALL_SET = new Set(ALL);
  const CHART_META = new Map(CHARTS.map(c => [c[0], c]));
  // Cards merged into another: a stored choice that names them reads as the card that replaced them.
  const MERGED = {
    memsplit: 'memory', specmodes: 'specaccept', cachetok: 'cachereuse', ttft: 'latency', e2e: 'latency', ptok: 'length', otok: 'length',
    cachetiers: 'cachereuse', cachewrites: 'cachereuse', outcomes: 'latency', serial: 'latency', specrows: 'specaccept',
  };
  let layout = null; // {order, hidden} once chosen
  try { const j = JSON.parse(store.get('charts', 'null')); if (Array.isArray(j?.order) && Array.isArray(j?.hidden)) layout = migrateLayout(j); } catch { /* a stale value */ }
  // Old ids map to their merged card, which keeps the first place of any part and hides only when every part was hidden.
  function migrateLayout({ order, hidden }) {
    const was = [...new Set([...order, ...hidden])], to = id => MERGED[id] ?? id;
    if (!was.some(id => id in MERGED || !ALL_SET.has(id))) return { order, hidden };
    const hidSet = new Set(hidden);
    const next = { order: [...new Set(order.map(to).filter(id => ALL_SET.has(id)))], hidden: ALL.filter(id => { const parts = was.filter(p => to(p) === id); return parts.length && parts.every(p => hidSet.has(p)); }) };
    store.set('charts', JSON.stringify(next));
    return next;
  }
  const order = () => [...new Set([...(layout?.order ?? []).filter(id => ALL_SET.has(id)), ...ALL])];
  let hiddenSet = layout ? new Set(layout.hidden) : null;
  const grid = $('charts'), cardMap = new Map([...grid.children].map(c => [c.dataset.chart, c])), cardOf = id => cardMap.get(id);
  const cardOn = id => hiddenSet ? !hiddenSet.has(id) : document.body.dataset.mode === 'advanced' ? true : COMPACT_SET.has(id);
  const domOrder = () => [...grid.children].map(c => c.dataset.chart);
  const keep = hidden => { layout = { order: domOrder(), hidden }; hiddenSet = new Set(hidden); store.set('charts', JSON.stringify(layout)); };

  function syncPickerCount() {
    const shown = ALL.filter(cardOn).length;
    syncPill($('pick-count'), `${shown} / ${ALL.length} shown`, shown === ALL.length ? 'ok' : 'accent');
  }
  function applyLayout() {
    order().forEach((id, i) => { const c = cardOf(id); if (grid.children[i] !== c) grid.insertBefore(c, grid.children[i] ?? null); c.hidden = !cardOn(id); });
    for (const box of $('pick-list').querySelectorAll('input')) box.checked = cardOn(box.dataset.chart);
    syncPickerCount();
    markEnds();
    canvasSizes.clear();
    if (dashActive && lastData && !feedOffline) renderCards(lastData.d, lastData.writes, lastData.experts);
    drawAll();
  }
  grid.addEventListener('keydown', e => {
    const el = e.target, row = el.matches('[data-tip][tabindex]') ? [...el.parentNode.children].filter(x => x.matches('[data-tip][tabindex]')) : null;
    const i = row?.indexOf(el), to = row && { ArrowDown: i + 1, ArrowRight: i + 1, ArrowUp: i - 1, ArrowLeft: i - 1, Home: 0, End: row.length - 1 }[e.key];
    if (to == null) return;
    e.preventDefault(); rove(row[Math.max(0, Math.min(row.length - 1, to))]);
  });
  for (const [id, title] of CHARTS) {
    const card = cardOf(id);
    card.setAttribute('role', 'group'); card.setAttribute('aria-label', title);
    card.insertAdjacentHTML('afterbegin', `<div class="cfg"><span class="grip">Drag to move</span><button type="button" data-move="-1" aria-label="Move ${title} earlier">▲</button><button type="button" data-move="1" aria-label="Move ${title} later">▼</button></div>`);
  }

  // Config mode (the picker open): a chart moves by dragging its strip (any pointer, touch included) or with its arrow buttons.
  let drag = null;
  // The arrows at either end of the shown order have nowhere to go; aria-disabled keeps the focus where it is.
  function markEnds() {
    let shownCount = 0;
    for (const c of grid.children) if (!c.hidden) shownCount += 1;
    let pos = 0;
    for (const c of grid.children) {
      const at = c.hidden ? -1 : pos++;
      for (const b of c.querySelectorAll('[data-move]')) {
        const edge = at < 0 || at + +b.dataset.move < 0 || at + +b.dataset.move >= shownCount;
        if (edge) b.setAttribute('aria-disabled', 'true'); else b.removeAttribute('aria-disabled');
      }
    }
  }
  const saveOrder = () => { keep(ALL.filter(id => !cardOn(id))); markEnds(); if (!$('picker').hidden) buildPicker(); };
  const cardAt = (x, y) => { const c = document.elementFromPoint(x, y)?.closest('.chart'); return c?.parentNode === grid && !c.hidden ? c : null; };
  grid.addEventListener('pointerdown', e => {
    const grip = e.target.closest('.grip');
    if (!grip || !grid.hasAttribute('data-config') || e.button > 0) return;
    drag = { card: grip.closest('.chart'), pointer: e.pointerId, over: null };
    drag.card.classList.add('dragging'); e.preventDefault();
  });
  document.addEventListener('pointermove', e => {
    if (!drag || e.pointerId !== drag.pointer) return;
    const hit = cardAt(e.clientX, e.clientY), over = hit && hit !== drag.card ? hit : null;
    if (over !== drag.over) { drag.over?.classList.remove('over'); over?.classList.add('over'); drag.over = over; }
    // Near the top or bottom edge the page follows the finger.
    if (e.clientY < 110) $('panel').scrollBy(0, -16); else if (e.clientY > innerHeight - 50) $('panel').scrollBy(0, 16);
  });
  const endDrag = e => {
    if (!drag || e.pointerId !== drag.pointer) return;
    const { card, over } = drag; drag = null;
    card.classList.remove('dragging'); over?.classList.remove('over');
    if (over && e.type === 'pointerup') { grid.insertBefore(card, card.compareDocumentPosition(over) & Node.DOCUMENT_POSITION_FOLLOWING ? over.nextSibling : over); saveOrder(); }
  };
  document.addEventListener('pointerup', endDrag);
  document.addEventListener('pointercancel', endDrag);
  grid.addEventListener('click', e => {
    const b = e.target.closest('[data-move]'); if (!b) return;
    const c = b.closest('.chart'), shown = [...grid.children].filter(x => !x.hidden), dir = +b.dataset.move, to = shown[shown.indexOf(c) + dir];
    if (!to) return;
    grid.insertBefore(c, dir < 0 ? to : to.nextSibling); saveOrder(); b.focus();
  });

  function buildPicker() {
    const curOrder = order();
    const groups = CHART_DOMAINS.map(([domId, domTitle]) => {
      const grp = document.createElement('div');
      grp.className = 'pick-group';
      grp.dataset.domain = domId;
      const head = document.createElement('div');
      head.className = 'pick-group-h';
      const pip = document.createElement('span');
      pip.className = 'kpi-pip';
      head.append(pip, domTitle);
      const rowsWrap = document.createElement('div');
      rowsWrap.className = 'pick-rows';
      for (const id of curOrder) {
        const meta = CHART_META.get(id);
        if (!meta || meta[2] !== domId) continue;
        const label = document.createElement('label'), box = document.createElement('input');
        box.type = 'checkbox'; box.checked = cardOn(id); box.dataset.chart = id;
        label.append(box, meta[1]);
        rowsWrap.append(label);
      }
      grp.append(head, rowsWrap);
      return grp;
    });
    $('pick-list').replaceChildren(...groups);
    syncPickerCount();
  }
  $('pick-list').addEventListener('change', e => {
    const id = e.target.dataset.chart; if (!id) return;
    const off = new Set(ALL.filter(x => !cardOn(x))); e.target.checked ? off.delete(id) : off.add(id);
    keep([...off]); applyLayout();
  });
  function setConfig(open) {
    if (!open && drag) { drag.card.classList.remove('dragging'); drag.over?.classList.remove('over'); drag = null; }
    const st = open ? 'open' : 'closed';
    setHidden($('picker'), !open);
    setData($('picker'), 'state', st);
    setAttr($('charts-btn'), 'aria-expanded', String(open));
    setData($('charts-btn'), 'state', st);
    grid.toggleAttribute('data-config', open);
    if (open) { buildPicker(); $('picker').scrollIntoView({ block: 'nearest' }); $('pick-list').querySelector('input')?.focus({ preventScroll: true }); } else $('charts-btn').focus();
  }
  $('charts-btn').onclick = () => setConfig($('picker').hidden);
  $('pick-done').onclick = () => setConfig(false);
  $('pick-reset').onclick = () => { layout = null; hiddenSet = null; store.set('charts', ''); applyLayout(); buildPicker(); };
  $('pick-essentials')?.addEventListener('click', () => { keep(ALL.filter(id => !COMPACT_SET.has(id))); applyLayout(); });
  $('pick-all')?.addEventListener('click', () => { keep([]); applyLayout(); });
  document.addEventListener('keydown', e => { if (dashActive && e.key === 'Escape' && !e.defaultPrevented && !$('picker').hidden) setConfig(false); });
  applyLayout();


  /* Server and model details, refreshed every SERVER_EVERY ms (they rarely change).
   * /v1/models lists every model Sushi knows, loaded or not. /props?model=<id> adds
   * live details (MTP, batching, safe context, KV in use) but only for a loaded
   * model: Sushi will not load one just to answer it, so unloaded rows skip it.
   * Both endpoints work without --metrics. */
  const SERVER_EVERY = 15000;
  const MIN_GAP = 2000; // ms: sushi's gauge sampler period
  var serverInfo = {};
  let propsAt = 0, polling = false, propsGen = 0;
  const modelProps = new Map(); // model id -> props JSON, 'pending' or 'error'
  let modelList = [];

  async function pollServer() {
    if (paused || polling || !dashActive || document.hidden || Date.now() - propsAt < SERVER_EVERY || Date.now() - lastServerAt < MIN_GAP) return;
    propsAt = lastServerAt = Date.now(); polling = true;
    const gen = propsGen;
    try {
      const ready = modelList.filter(m => m.state === 'ready');
      for (const id of modelProps.keys()) if (!ready.some(m => m.id === id)) modelProps.delete(id);
      for (const m of ready) if (!modelProps.has(m.id)) modelProps.set(m.id, 'pending');
      // With nothing loaded, plain /props still reports version and memory for the strip.
      const serverProps = ready.length ? null : api('/props').then(x => x.ok ? x.json() : null).catch(() => null);
      await Promise.all([
        ...ready.map(m => api('/props?model=' + encodeURIComponent(m.id))
          .then(x => x.ok ? x.json() : 'error').catch(() => 'error')
          .then(p => {
            if (gen !== propsGen || !modelList.some(x => x.state === 'ready' && x.id === m.id)) return;
            modelProps.set(m.id, p);
          })),
        serverProps && serverProps.then(p => { if (p && gen === propsGen) renderServer(p); }),
      ]);
      if (gen !== propsGen) return;
      renderCompact();
      if (lastData && !feedOffline) renderCards(lastData.d, lastData.writes, lastData.experts);
      const first = ready.filter(m => modelList.some(x => x.state === 'ready' && x.id === m.id)).map(m => modelProps.get(m.id)).find(p => p && typeof p === 'object');
      if (first) renderServer(first);
    } catch { /* the metrics poll already reports connection problems */ }
    finally {
      polling = false;
      // A generation bump mid-poll retries at once: the poll that just ran must not hold the retry back.
      if (gen !== propsGen) { lastServerAt = 0; pollServer(); }
      else if (typeof syncServerTimer === 'function') syncServerTimer();
    }
  }
  /* keep */ // The strip reads the shared model list; a change in what is loaded refreshes the per-model figures at once, past the
  // minimum gap (the poll that ran before the list arrived must not hold back the first read of a loaded model).
  let readySig = '';
  function syncModels() {
    modelList = modelStore.list; modelsKnown = modelStore.online === true;
    const readyIds = modelList.filter(m => m.state === 'ready').map(m => m.id);
    const sig = readyIds.join('\0');
    if (sig !== readySig) {
      readySig = sig;
      propsGen += 1;
      propsAt = lastServerAt = 0;
      const readySet = new Set(readyIds);
      for (const id of modelProps.keys()) if (!readySet.has(id)) modelProps.delete(id);
    }
    if (dashActive) { renderCompact(); pollServer(); }
  }
  modelStore.subscribe(syncModels);
  syncModels();
  let serverTimer = null; // runs only while the dashboard is shown and the tab is visible
  function syncServerTimer() {
    if (serverTimer) { clearTimeout(serverTimer); serverTimer = null; }
    if (!dashActive || document.hidden || paused || polling) return;
    const now = Date.now();
    const wait = Math.max(0, Math.max(SERVER_EVERY - (now - propsAt), MIN_GAP - (now - lastServerAt)));
    serverTimer = setTimeout(() => { serverTimer = null; pollServer(); if (!polling && !serverTimer) syncServerTimer(); }, wait);
  }

  const shortName = id => String(id).split('/').pop();

  // Server-wide figures from /props, shown in the Memory tile, Memory chart and Cache reuse fly-over.
  function renderServer(p) {
    const st = p.settings || {}, mem = p.memory || {}, pc = st.prefix_cache || {};
    serverInfo = { free: mem.available_bytes, peak: mem.peak_bytes, total: mem.total_bytes, disk: pc.disk_bytes ? pc : null };
    renderCompact();
    if (serverInfo.free != null) put($('t-mem-s'), bytes(serverInfo.free) + ' free');
    drawAll();
  }


  // Fly-overs on tiles that carry extra detail.
  var lastGauges = {};
  const TILE_TIPS = {
    mem: () => {
      const g = lastGauges, rows = [
        ['Used by sushi', bytes((g.memory_mb || 0) * 1048576)],
        ['In use', bytes(g.mlx_active_bytes || 0)],
        ['Reusable cache', bytes(g.mlx_cache_bytes || 0)],
        ...(serverInfo.free != null ? [['Free for the GPU', bytes(serverInfo.free)]] : []),
        ...(serverInfo.peak ? [['Highest since start', bytes(serverInfo.peak)]] : []),
      ];
      return ['Memory', rows, 'Free is the room left for the GPU. If little is left, long requests may be refused.', 'process footprint, MLX active, MLX cache, MLX peak'];
    },
    cache: () => {
      const t = cacheTiers(), d = serverInfo.disk;
      const rows = t.cap ? [['Disk cache used', `${bytes(t.ssd)} of ${bytes(t.cap)}`], ['Conversations saved', fmtInt(t.entries)]]
        : d ? [['Disk cache used', `${bytes(d.disk_used_bytes || 0)} of ${bytes(d.disk_bytes)}`], ['Conversations saved', fmtInt(d.disk_entries)]] : [['Disk cache', 'off or not reported']];
      return ['Prompt cache', rows, 'Saved conversations let follow-up requests skip re-reading their prompt. The oldest are dropped when the assigned space fills.', 'SSD prefix cache (disk tier, evictions)'];
    },
  };
  const tileTip = el => {
    if (!el || !TILE_TIPS[el.dataset.tile]) return;
    const [title, rows, help, term] = TILE_TIPS[el.dataset.tile](), r = el.getBoundingClientRect();
    placeTip(r.left + 20, r.top, {
      title,
      rows: rows.map(([k, v]) => ({ label: k, val: v, near: true, wide: true })),
      help,
      term,
    }, 'tile', r.bottom + 12);
  };
  for (const tiles of $('panel').querySelectorAll('.tiles')) {
    tiles.addEventListener('pointerover', e => tileTip(e.target.closest('[data-tile]')));
    tiles.addEventListener('focusin', e => tileTip(e.target.closest('[data-tile]')));
    tiles.addEventListener('pointerout', e => { const el = e.target.closest('[data-tile]'); if (el && !el.contains(e.relatedTarget) && tipOwner === 'tile') hideTip(); });
    tiles.addEventListener('focusout', () => { if (tipOwner === 'tile') hideTip(); });
  }


  const VIEW_PATH = { chat: '/chat', dashboard: '/dashboard', models: '/models', settings: '/settings', board: '/board', downloads: '/downloads' };
  const NAV_ID = { chat: 'navChat', dashboard: 'navDashboard', models: 'navModels', settings: 'navSettings', board: 'navBoard' };
  // /downloads is the Models tab's Available list: the tab it lights and the switch that leads there.
  const navOf = view => view === 'downloads' ? 'models' : view;
  const SUB_ID = { models: 'modelsTabInstalled', downloads: 'modelsTabAvailable' };
  // The root is the Dashboard: it is where a visit to the server starts; the chat lives at /chat.
  const viewOf = p => Object.keys(VIEW_PATH).find(v => VIEW_PATH[v] === p) ?? 'dashboard';
  const chatTitle = document.title;
  let panelScroll = 0, chatFocus = null, switching = false;
  // The nav link takes focus when clicked, so the chat's last focused element is tracked as it moves.
  // Focus lost to a plain click elsewhere, or to the inert switch itself, is not a choice to restore.
  const chatPanelEl = document.getElementById('chatPanel');
  if (chatPanelEl.contains(document.activeElement)) chatFocus = document.activeElement;
  chatPanelEl.addEventListener('focusin', e => { chatFocus = e.target; });
  chatPanelEl.addEventListener('focusout', e => {
    if (!switching && !(e.relatedTarget && e.relatedTarget.closest('#viewNav'))) chatFocus = null;
  });
  function applyView(view) {
    const dash = view === 'dashboard', chat = view === 'chat';
    const chatPanel = document.getElementById('chatPanel');
    switching = true;
    if (!dash && dashActive) { panelScroll = $('panel').scrollTop; hideTip(); }
    dashActive = dash;
    syncServerTimer();
    $('panel').hidden = !dash;
    // inert (with the CSS visibility rule) keeps the hidden chat out of tab order and the accessibility tree.
    chatPanel.inert = !chat;
    document.getElementById('appMain').dataset.view = view;
    for (const v of Object.keys(NAV_ID)) {
      const link = document.getElementById(NAV_ID[v]);
      if (v === navOf(view)) link.setAttribute('aria-current', 'page'); else link.removeAttribute('aria-current');
    }
    document.title = chat ? chatTitle : 'sushi · ' + navOf(view);
    modelStore.setView(view);
    window.sushiAdmin?.show(view);
    window.sushiBoard?.show(view);
    if (dash) {
      $('panel').scrollTop = panelScroll;
      bgStopped = false; propsAt = 0; topbarBottom = -1; canvasSizes.clear();
      if (lastData) render(lastData);
      drawAll(); pollServer(); pollSoon();
    } else if (chat && chatFocus?.isConnected) chatFocus.focus({ preventScroll: true });
    switching = false;
  }
  function goTo(view, sub) {
    if (viewOf(location.pathname) === view && dashActive === (view === 'dashboard')) return;
    history.pushState(null, '', VIEW_PATH[view]);
    applyView(view);
    // Keyboard and screen-reader users land on the new page's heading; the Models switch keeps its focus.
    if (view !== 'chat' && !sub) document.querySelector('#' + { dashboard: 'dashPanel', models: 'modelsPanel', settings: 'settingsPanel', board: 'boardPanel' }[view] + ' h1')?.focus({ preventScroll: true });
  }
  document.getElementById('serverDot').addEventListener('click', () => goTo('dashboard'));
  for (const h1 of document.querySelectorAll('.page-head h1')) h1.tabIndex = -1;
  for (const [ids, sub] of [[NAV_ID, false], [SUB_ID, true]]) for (const [view, id] of Object.entries(ids)) {
    document.getElementById(id).addEventListener('click', e => {
      if (e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault(); goTo(view, sub);
    });
  }
  // Cmd+1..5 (Ctrl+1..5 off a Mac) click the tabs in their order, so a form with unsaved edits still asks first.
  const NAV_ORDER = ['dashboard', 'chat', 'models', 'settings', 'board'];
  const onMac = /Mac/.test(navigator.platform);
  NAV_ORDER.forEach((v, i) => {
    const link = document.getElementById(NAV_ID[v]);
    link.setAttribute('aria-keyshortcuts', `${onMac ? 'Meta' : 'Control'}+${i + 1}`);
    link.title = `${link.textContent} (${onMac ? '⌘' : 'Ctrl+'}${i + 1})`;
  });
  document.addEventListener('keydown', e => {
    if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey || e.repeat) return;
    const i = ['Digit1', 'Digit2', 'Digit3', 'Digit4', 'Digit5'].indexOf(e.code);
    if (i < 0 || document.getElementById('appShell')?.inert || document.querySelector('dialog[open]')) return;
    e.preventDefault();
    document.getElementById(NAV_ID[NAV_ORDER[i]]).click();
  });
  new MutationObserver(themeChanged).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  window.addEventListener('popstate', () => applyView(viewOf(location.pathname)));
  applyView(viewOf(location.pathname));
  if (!dashActive) tick();
})();
