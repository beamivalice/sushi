(() => {
  const $ = id => document.getElementById('dash' + id.replace(/(^|-)(\w)/g, (_, __, c) => c.toUpperCase()));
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
  const series = { t: [], gen: [], pre: [], run: [], rep: [], wait: [], pref: [], batch: [], gpu: [], mem: [], act: [], cache: [], other: [], mhz: [], clk: [] }; // clk: the clock as a share of its top, filled at draw time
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
    if (paused) { clearTimeout(timer); put($('status'), 'Paused'); $('status').className = ''; $('dot').className = 'dot off'; $('dot').title = 'Paused'; }
    else restart();
  };

  // Writes only what changed, so an unchanged poll touches no DOM.
  const put = (el, text) => { if (el.textContent !== text) el.textContent = text; };
  const putClass = (el, cls) => { if (el.className !== cls) el.className = cls; };
  const fmt = (n, d = 0) => n == null || !isFinite(n) ? '-' : n.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
  const fmtInt = n => fmt(n, 0);
  const compact = n => n >= 999995000 ? fmt(n / 1e9, 2) + 'B' : n >= 999950 ? fmt(n / 1e6, 2) + 'M' : n >= 1e4 ? fmt(n / 1e3, 1) + 'k' : fmtInt(n);
  const gib = b => b / 1073741824;
  const bytes = b => b >= 1023.95 * 1048576 ? fmt(gib(b), 2) + ' GiB' : b >= 1023.5 * 1024 ? fmt(b / 1048576, 1) + ' MiB' : fmt(b / 1024, 0) + ' KiB';
  const span = s => s < 60 ? s + 's' : s < 3600 ? Math.round(s / 60) + 'm' : Math.floor(s / 3600) + 'h' + (s % 3600 ? Math.round(s % 3600 / 60) + 'm' : '');
  // Each unit is picked after rounding, so 59.996 s reads 1m 0s and not 60.00 s.
  const secs = s => !isFinite(s) ? '-' : s < 0.9995 ? fmt(s * 1000, 0) + ' ms' : s < 59.995 ? fmt(s, 2) + ' s' : Math.floor(Math.round(s) / 60) + 'm ' + Math.round(s) % 60 + 's';
  const mean = h => h && h.count ? h.sum / h.count : NaN;

  // tone: false = live, true = an error, 'off' = nothing is wrong, the feed is just not running.
  function setStatus(msg, tone, title) {
    if (paused) return;
    const dot = $('dot'), t = title || msg;
    if (dot.title !== t) dot.title = t;
    put($('status'), msg); putClass($('status'), tone === true ? 'err' : ''); putClass(dot, 'dot ' + (tone === true ? 'err' : tone === 'off' ? 'off' : 'ok'));
  }

  // The server answers 503 on /metrics.json exactly while metrics are off; POST /metrics/enable turns them on.
  function syncEnableButton() {
    if ($('off').hidden === metricsOff) $('off').hidden = !metricsOff;
    const feed = metricsOff ? 'off' : 'on';
    if ($('panel').dataset.feed !== feed) $('panel').dataset.feed = feed;
    if (!metricsOff && !$('off-error').hidden) $('off-error').hidden = true;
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
      setStatus(why, true); $('off-error').textContent = why; $('off-error').hidden = false;
    } finally { button.disabled = false; }
  };

  // A poll in flight keeps its place: the change is polled for the moment it lands. `force` polls once even when paused.
  function restart(force) { clearTimeout(timer); propsAt = 0; if (inflight) repoll = true; else if (!paused || force) tick(force); }

  // Switching views and tab visibility ask for an immediate poll; the 2 s minimum still holds across them.
  function pollSoon() {
    clearTimeout(timer);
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
    let rates = lastRates;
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
      lastHistT = t; histPrev = r; rates = { gen: g, pre: p };
    }
    return rates;
  }
  function trim(now) {
    const cut = now - windowMs();
    while (restarts.length && restarts[0] < now - 3600000) restarts.shift();
    for (let i = finished.length; i--;) if (finished[i].t < cut) finished.splice(i, 1);
    while (reqs.length && reqs[0].t < cut) reqs.shift();
    while (specReqs.length && specReqs[0].t < cut) specReqs.shift();
    for (const [k, t] of seenReq) if (t < cut) seenReq.delete(k);
    while (series.t.length && series.t[0] < cut) for (const k in series) series[k].shift();
  }

  // One entry per finished request from the server's log. A prefill speed needs an "ok" request with prefill time; a
  // request that restored more than it computed is kept (hollow dot, its own label) but never feeds the tile.
  function ingestRequests(list) {
    for (const r of list) {
      const key = r.request_id + '@' + r.t_ms;
      if (seenReq.has(key)) continue;
      seenReq.set(key, r.t_ms); lively = true;
      if (r.spec?.drafted > 0) specReqs.push({ t: r.t_ms, ...r.spec });
      if (r.outcome !== 'rejected' && r.prompt_tokens + (r.cached_tokens || 0) > 0) reqs.push({ t: r.t_ms, computed: r.prompt_tokens, restored: r.cached_tokens || 0 });
      if (r.outcome === 'ok' && r.prefill_seconds > 0 && r.prompt_tokens > 0) {
        const ev = { t: r.t_ms, rate: r.prompt_tokens / r.prefill_seconds, tokens: r.prompt_tokens, restored: r.cached_tokens || 0 };
        finished.push(ev);
        if (ev.restored <= ev.tokens && (!lastReq.pre || ev.t >= lastReq.pre.t)) lastReq.pre = ev;
      }
      if (r.outcome !== 'rejected' && r.generated_tokens > 0 && r.decode_seconds > 0 && (!lastReq.dec || r.t_ms >= lastReq.dec.t)) lastReq.dec = { rate: r.generated_tokens / r.decode_seconds, tokens: r.generated_tokens, t: r.t_ms };
    }
    finished.sort((a, b) => a.t - b.t); reqs.sort((a, b) => a.t - b.t); specReqs.sort((a, b) => a.t - b.t);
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
    syncGpuLegend();
    ingestRequests(d.requests ?? []);
    srvNow = Math.max(lastHistT, ...finished.map(e => e.t), 0) || now;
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

  function render({ d, now, gen, pre, writes, experts }) {
    renderCompact();
    if (!feedOffline) {
      renderCards(d, writes, experts);
      renderServingStats(d.counters || {}, d.gauges || {}, d.histograms || {}, d);
    }
    // The Advanced cards are display:none in Compact; they are filled when the toggle shows them.
    if (document.body.dataset.mode === 'compact') { drawAll(); return; }
    if (feedOffline) {
      speedTiles({ d, now, gen, pre }, 't-gen', 't-pre');
      for (const id of ['t-req', 't-gpu', 't-mem', 't-ttft', 't-cache', 't-served']) setValue($(id), '-', '');
      drawAll(); return;
    }
    const c = d.counters || {}, g = d.gauges || {}, h = d.histograms || {};

    speedTiles({ d, now, gen, pre }, 't-gen', 't-pre');
    put($('t-req'), `${g.requests_running || 0} / ${g.requests_waiting || 0}`);
    put($('t-req-s'), g.batched_group_size > 1 ? `running / waiting, ${g.batched_group_size} together` : 'running / waiting');
    put($('t-gpu'), fmtInt(g.gpu_utilization_pct) + '%');
    put($('t-gpu-s'), clockMax ? `busy, ${fmtInt(g.gpu_clock_mhz)} MHz` : 'busy');
    put($('t-mem'), fmt((g.memory_mb || 0) / 1024, 1) + ' GiB');
    lastGauges = g;
    if (serverInfo.free == null) put($('t-mem-s'), `${fmt(gib(g.mlx_active_bytes || 0), 1)} GiB in use, ${fmt(gib(g.mlx_cache_bytes || 0), 1)} reusable cache`);
    put($('t-ttft'), secs(mean(h.time_to_first_token_seconds)));
    put($('t-ttft-s'), `average wait, ${fmtInt(h.time_to_first_token_seconds?.count || 0)} requests`);
    const pt = c.prompt_tokens_total || 0;
    put($('t-cache'), pt ? fmt(100 * (c.prefix_cache_tokens_total || 0) / pt, 0) + '%' : '-');
    put($('t-cache-s'), 'of prompt tokens came from cache');
    put($('t-served'), compact(g.generation_tokens_live || c.generation_tokens_total || 0));
    put($('t-served-s'), `output tokens, ${compact(pt)} input`);
    sessions(d.sessions || [], now, g);
    drawAll();
  }

  // The chart cards that are not canvases. A card that is hidden is not filled until it is shown.
  function renderCards(d, writes, experts) {
    const c = d.counters || {}, g = d.gauges || {}, h = d.histograms || {}, on = cardOn;
    const tip = (t, rows, help, term) => ({ t, rows, h: help, term });
    const tc = d.prefix_cache_tiers || {};
    if (on('cachereuse')) { stacked(); reuse(c, tc); }
    if (on('cachetiers')) tiers(d.sessions || [], tc);
    if (on('specaccept')) specModes(d.speculative);
    if (on('specrows')) specRows(d.speculative && blockRows(d.speculative));
    if (on('cachewrites')) {
      const share = v => writes.total ? ` (${fmt(100 * v / writes.total, 0)}%)` : '';
      const rows = writes ? [...Object.entries(writes.kinds).map(([k, v]) => [WRITE_KINDS[k] || k, v, bytes(v), '--c4', tip(WRITE_KINDS[k] || k, [['Written', bytes(v) + share(v)]], 'Bytes the prompt cache wrote to the SSD for this kind since the server started.', WRITE_TERMS[k])]),
        ...(writes.failed ? [['Failed or dropped', writes.failed, bytes(writes.failed), '--err', tip('Failed or dropped', [['Bytes', bytes(writes.failed)]], 'Writes that failed or were dropped before they reached the disk.', 'failed_bytes')]] : [])] : [];
      bars('writes', rows, writes ? 'Nothing written yet' : NOT_REPORTED);
      const known = writes ? [writes.rate != null && 'SSD writes ' + bytes(writes.rate) + '/s', writes.amplification != null && fmt(writes.amplification, 1) + 'x written per byte kept'].filter(Boolean) : [];
      put($('writes-foot'), (known.length ? known.join(', ') + '. ' : '') + 'A file written again counts again; this does not measure SSD wear.');
    }
    if (on('experts')) {
      const x = experts, pct = v => v == null ? '-' : fmt(100 * v, 0) + '%';
      const rows = x?.routes ? [['In memory', x.hits, `${pct(x.hits / x.routes)} · ${compact(x.hits)}`, '--ok', tip('In memory', [['Experts', fmtInt(x.hits)], ['Share', pct(x.hits / x.routes)]], 'Routed experts a forward found already in the expert cache in memory.', 'expert cache hits')],
        ['Read from the SSD', x.misses, `${pct(x.misses / x.routes)} · ${compact(x.misses)}`, '--warn', tip('Read from the SSD', [['Experts', fmtInt(x.misses)], ['Share', pct(x.misses / x.routes)]], 'Routed experts a forward had to read from the SSD before it could run them.', 'expert cache misses')]] : [];
      bars('experts', rows, !x ? NOT_REPORTED : x.streaming ? 'No streamed forward yet' : 'No loaded model streams its experts from the SSD', x?.routes);
      const known = x?.routes ? [x.recent != null && `${pct(x.recent)} in memory lately`, x.readRate != null && 'SSD reads ' + bytes(x.readRate) + '/s',
        x.waitShare != null && `${pct(x.waitShare)} of forward time waiting on the SSD`, x.cacheBytes > 0 && `cache ${bytes(x.cacheBytes)}`].filter(Boolean) : [];
      put($('experts-foot'), known.length ? known.join(', ') + '.' : 'Counts each layer\'s distinct experts once per forward.');
    }
    if (on('outcomes')) {
      const row = (l, k, color, help) => [l, c[k] || 0, fmtInt(c[k]), color, tip(l, [['Requests', fmtInt(c[k])]], help, k)];
      bars('outcomes', [row('Succeeded', 'requests_success_total', '--ok', 'Finished and answered.'), row('Cancelled', 'requests_cancelled_total', '--warn', 'Stopped by the client or by Cancel before they finished.'),
        row('Failed', 'requests_failed_total', '--err', 'Ended with an error.'), row('Refused', 'requests_rejected_total', '--text-3', 'Refused before running, for instance a prompt that does not fit.')], 'No requests yet');
    }
    if (on('latency')) latency(c, h);
    if (on('length')) {
      hist('len', [h.prompt_tokens, h.output_tokens]);
      put($('len-foot'), h.prompt_tokens?.count ? `Average: ${fmtInt(mean(h.prompt_tokens))} prompt tokens, ${fmtInt(mean(h.output_tokens))} generated tokens.` : '');
    }
    if (on('serial')) {
      const rows = Object.entries(d.decode_serial || {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]).map(([k, v]) => { const l = SERIAL_REASON[k] ?? k.replace(/_/g, ' '); return [l, v, fmtInt(v), '--warn', tip(l, [['Steps', fmtInt(v)]], 'Steps this reason kept a request out of the shared pass, so it ran on its own.', k)]; });
      bars('serial', rows, 'No request had to run alone');
    }
  }

  // The server's reasons a request decoded alone, in words.
  const SERIAL_REASON = { spec_active: 'Speculative decoding', head_release_pending: 'Draft head still busy', grammar: 'Structured output (JSON)', forced_call: 'Forced tool call',
    penalty: 'Repetition penalty', arch: 'Model cannot share a pass', pad_waste: 'Too uneven to share', row_cap: 'Shared pass full', exclusive: 'Model runs one at a time' };
  // Horizontal bars with the exact value beside each. rows: [label, value, text, colour var, tip]. The rows are one Tab stop.
  function bars(id, rows, none, full) {
    const max = full ?? Math.max(0, ...rows.map(r => r[1]));
    setHtml($(id), rows.length && (full || max > 0) ? rows.map(([l, v, text, color, tp], i) =>
      `<div class="hb" tabindex="${i ? -1 : 0}" data-tip="${esc(tipText(tp))}"${termAttr(tp.term)}><span>${esc(l)}</span><span class="tr"><i style="width:${(100 * Math.min(1, v / max)).toFixed(1)}%;background:var(${color})"></i></span><b>${esc(text)}</b></div>`).join('')
      : `<div class="none">${esc(none)}</div>`);
  }
  const NOT_REPORTED = 'Not reported by this server';

  // One stacked bar per recent request: tokens restored from the cache on top of the tokens computed.
  function stacked() {
    const list = reqs.slice(-60), max = Math.max(0, ...list.map(r => r.computed + r.restored));
    setHtml($('stk'), list.length ? list.map((r, i) => {
      const tot = r.computed + r.restored;
      return `<div style="height:${(100 * tot / max).toFixed(1)}%" tabindex="${i ? -1 : 0}" role="img" aria-label="${fmtInt(r.restored)} reused, ${fmtInt(r.computed)} read now" data-tip="${esc(tipText({ t: new Date(r.t).toLocaleTimeString(), rows: [['Prompt tokens', fmtInt(tot)], ['Reused from cache', `${fmtInt(r.restored)} (${fmt(100 * r.restored / tot, 0)}%)`], ['Read now', fmtInt(r.computed)]] }))}"${termAttr('restored (prefix cache hit) and computed (prefill) prompt tokens')}><i style="flex:${r.restored}"></i><i style="flex:${r.computed}"></i></div>`;
    }).join('') : '<div class="none">No request in this window yet</div>');
    const rest = list.reduce((a, r) => a + r.restored, 0), comp = list.reduce((a, r) => a + r.computed, 0);
    put($('stk-foot'), list.length ? `Last ${list.length} request${list.length === 1 ? '' : 's'}: ${fmtInt(rest)} of ${fmtInt(rest + comp)} prompt tokens reused (${fmt(100 * rest / (rest + comp), 0)}%). Tallest bar: ${fmtInt(max)} tokens.` : '');
  }

  // The share of prompt tokens served from the cache since start, then the share of requests that reused any, by tier.
  function reuse(c, tc) {
    const comp = c.prefill_tokens_total || 0, rest = c.prefix_cache_tokens_total || 0, tot = comp + rest, f = tot ? rest / tot : 0;
    const hits = c.prefix_cache_hits_total || 0, qs = c.prefix_cache_queries_total || 0;
    const hot = tc.hits?.hot || 0, held = tc.hits?.held || 0, ssd = tc.hits?.ssd || 0, byTier = hot + held + ssd, hero = $('reuse-hero');
    setHtml(hero, tot ? `<b>${fmt(100 * f, 0)}%</b><span>of prompt tokens came from the cache since the server started</span>` : '<b>-</b><span>no prompt read since the server started</span>');
    const tip = tot ? `${fmtInt(rest)} of ${fmtInt(tot)} prompt tokens were reused from the prompt cache; the model read ${fmtInt(comp)}.` : 'No prompt read yet.';
    if (hero.dataset.tip !== tip) { hero.dataset.tip = tip; hero.dataset.term = 'prefix_cache_tokens_total / (prefill + prefix cache tokens)'; }
    bars('reuse-bars', [valueRow('Requests that reused', qs ? hits / qs : 0, qs ? `${fmtInt(hits)} of ${fmtInt(qs)}` : '-', '--c3', 'Requests that reused any saved tokens, of all that looked.', 'prefix_cache_hits_total / prefix_cache_queries_total'),
      ...(tc.hits ? [valueRow('Reused from memory', byTier ? hot / byTier : 0, fmtInt(hot), '--c4', 'Requests that reused a conversation kept in memory.', 'hot tier hits'), valueRow('Reused from a held point', byTier ? held / byTier : 0, fmtInt(held), '--c1', 'Requests that reused a restore point of a saved conversation that was still in memory, not yet written to the SSD.', 'held restore point hits'), valueRow('Reused from SSD', byTier ? ssd / byTier : 0, fmtInt(ssd), '--c2', 'Requests that reused a conversation saved on the SSD.', 'SSD tier hits')] : [])], '', 1);
  }
  const valueRow = (l, v, text, color, help, term) => [l, v, text, color, { t: l, rows: [['Value', text]], h: help, term }];

  // Hot (memory) and SSD tiers as meters, then what each evicted. The hot tier's bytes are the server's; its entries are the idle cached conversations.
  function tiers(rows, tc) {
    const t = cacheTiers(), v = t.cap ? t.volume : null, hot = rows.filter(r => r.phase === 'cached'), hotBytes = tc.hot_bytes ?? hot.reduce((a, r) => a + (r.state_bytes || 0), 0);
    const row = valueRow, noun = n => `${fmtInt(n)} ${n === 1 ? 'entry' : 'entries'}`;
    const ev = tc.evictions, evBytes = tc.evicted_bytes || {}, evMax = Math.max(1, ev?.hot || 0, ev?.ssd || 0);
    const evRow = (l, k, color) => row(l, (ev[k] || 0) / evMax, `${fmtInt(ev[k])} (${bytes(evBytes[k] || 0)})`, color, 'Saved conversations dropped to make room (the space ran out, or a new prompt needed the memory) since the server started.', k === 'hot' ? 'evicted (hot tier evictions)' : 'evicted (SSD tier evictions)');
    bars('tiers', [row('In memory', t.ramOn && t.ramBudget ? hotBytes / t.ramBudget : 0, t.ramOn ? `${bytes(hotBytes)}${t.ramBudget ? ' / ' + bytes(t.ramBudget) : ''}, ${noun(hot.length)}` : t.known ? 'off' : '-', '--c4', 'Conversations kept in memory for the fastest reuse. Off unless sushi was started with memory for it (--prefix-cache-mem).', 'hot tier (--prefix-cache-mem)'),
      row('SSD', t.cap ? t.ssd / t.cap : 0, t.cap ? `${bytes(t.ssd)} / ${bytes(t.cap)}, ${noun(t.entries)}` : t.known ? 'off' : '-', '--c2', 'Conversations saved on the SSD, against the space assigned to the cache.', 'SSD tier (prefix_cache_disk_gb)'),
      ...(v?.total_bytes > 0 && v.free_bytes != null ? [row('Disk free', v.free_bytes / v.total_bytes, `${bytes(v.free_bytes)} / ${bytes(v.total_bytes)}`, '--c3', 'Free space on the disk that holds the cache. The cache always leaves 4 GiB free.', 'volume free_bytes')] : []),
      ...(ev ? [evRow('Dropped from memory', 'hot', '--c4'), evRow('Dropped from SSD', 'ssd', '--c2')] : [])], '', 1);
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
  function acceptChart(id, evs, tEnd) {
    const f = frame(id, 100, { tEnd, plain: true, dec: 0, unit: '%' }), { cv, ctx, hgt, padT, padB, X, Y } = f;
    charts[id] = { xs: evs.map(e => X(e.t)), y: (padT + hgt - padB) / 2 };
    if (!evs.length) { emptyNote(f, lastData && !lastData.d.speculative ? NOT_REPORTED : 'No request used speculative decoding in this window yet'); if (tipOwner === cv.id) hideTip(); return; }
    const hv = hover[id], pct = e => 100 * e.accepted / e.drafted;
    let near = -1, best = 24;
    if (hv) evs.forEach((e, i) => { const dx = Math.abs(X(e.t) - hv.x); if (dx < best) { best = dx; near = i; } });
    evs.forEach((e, i) => {
      const x = Math.round(X(e.t)) + .5, y = Y(pct(e));
      ctx.save(); ctx.strokeStyle = css('--c3'); ctx.globalAlpha = .35; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x, Y(0)); ctx.lineTo(x, y); ctx.stroke(); ctx.restore();
      ctx.beginPath(); ctx.arc(x, y, i === near ? 6 : 4.5, 0, 2 * Math.PI);
      ctx.fillStyle = css('--c3'); ctx.fill(); ctx.strokeStyle = css('--surface'); ctx.lineWidth = 1.5; ctx.stroke();
    });
    if (near < 0) { if (tipOwner === cv.id) hideTip(); return; }
    const e = evs[near], r = cv.getBoundingClientRect(), row = (k, v) => `<div class="r near" style="grid-template-columns:1fr auto"><span>${k}</span><b>${v}</b></div>`;
    placeTip(r.left + X(e.t), r.top + hv.y, `<div class="t">${new Date(e.t).toLocaleTimeString()}</div>` + row('Acceptance', `${fmt(pct(e), 1)}%`) + row('Method', esc(SPEC_MODES.find(m => m[0] === e.mode)?.[1] ?? e.mode))
      + row('Accepted / drafted', `${fmtInt(e.accepted)} / ${fmtInt(e.drafted)}`) + row('Per round', `${fmt(e.accepted / e.rounds, 2)} over ${fmtInt(e.rounds)} rounds`)
      + '<div class="h">Drafted tokens the model kept after verifying, of all this request drafted.</div>' + termHtml('draft acceptance (accepted / drafted)'), cv.id);
  }
  window.addEventListener('sushi-mode', () => { applyLayout(); if (dashActive && lastData) render(lastData); });

  // The average request as one bar (waiting, reading the prompt, generating); under it the first-token and end times per bucket.
  function latency(c, h) {
    hist('lat', [h.time_to_first_token_seconds, h.e2e_request_latency_seconds]);
    const ttft = mean(h.time_to_first_token_seconds), pre = mean(h.prefill_time_seconds), dec = mean(h.decode_time_seconds), e2e = mean(h.e2e_request_latency_seconds);
    if (!(e2e > 0)) { setHtml($('lat'), ''); put($('lat-foot'), ''); return; }
    const parts = [['Waiting', Math.max(0, (ttft || 0) - (pre || 0)), '--text-3', 'Time to first token less reading the prompt: waiting in line and the first generated token.', 'TTFT minus prefill'],
      ['Reading prompt', pre || 0, '--c2', 'Time spent reading the prompt.', 'prefill (prefill_time_seconds)'], ['Generating', dec || 0, '--c1', 'Time spent generating, thinking included.', 'decode (decode_time_seconds)']];
    const n = fmtInt(h.e2e_request_latency_seconds?.count || 0);
    setHtml($('lat'), `<div class="k" tabindex="0" data-tip="${esc(tipText({ t: 'Average request', rows: [['Total', secs(e2e)], ['First token', secs(ttft)], ['Requests', n]], h: 'From arrival to the last generated token.' }))}"${termAttr('e2e (e2e_request_latency_seconds)')}><span>Average request</span><b>${secs(e2e)}</b></div>`
      + `<div class="seg">${parts.map(([l, v, color, help, term], i) => `<i style="flex-grow:${v.toFixed(4)};background:var(${color})" tabindex="${i ? -1 : 0}" data-tip="${esc(tipText({ t: l, rows: [['Average', secs(v)]], h: help }))}"${termAttr(term)}></i>`).join('')}</div>`
      + `<div class="parts">${parts.map(([l, v, color]) => `<span><i style="background:var(${color})"></i>${l} ${secs(v)}</span>`).join('')}</div>`);
    const ptime = h.prefill_time_seconds?.sum || 0, dtime = h.decode_time_seconds?.sum || 0;
    put($('lat-foot'), `Average speed: prompt ${ptime ? fmt((c.prefill_tokens_total || 0) / ptime, 0) : '-'} tokens/s, generation ${dtime ? fmt((c.generation_tokens_total || 0) / dtime, 1) : '-'} tokens/s.`);
  }

  const histData = {}, histHover = {};
  const HIST_META = {
    lat: { unit: v => v < 1 ? fmt(v * 1000, 0) + ' ms' : fmt(v, v % 1 ? 1 : 0) + ' s', label: v => v < 1 ? (v * 1000) + 'ms' : v + 's',
      series: [['First token', '--c4', 'got their first token within'], ['Last token', '--c3', 'got their last token within']],
      help: 'Successful requests since the server started, by how long they took to their first and their last token. Waiting in line and reading the prompt count toward both.', term: 'time_to_first_token_seconds, e2e_request_latency_seconds' },
    len: { unit: v => fmtInt(v) + ' tokens', label: fmtInt, series: [['Prompt', '--c2', 'sent at most'], ['Generated', '--c1', 'generated at most']],
      help: 'Prompt length (cached tokens included) and generated length (thinking included) of each successful request since the server started.', term: 'prompt_tokens, output_tokens' },
  };

  // Columns per bucket, one per series side by side; the series share their bounds.
  function hist(id, hgs) {
    const el = $('h-' + id), lb = $('hl-' + id), m = HIST_META[id], known = hgs.filter(hg => hg?.bucket_counts);
    if (!known.some(hg => hg.count)) { setHtml(el, `<span class="none">${known.length ? 'No finished request yet' : NOT_REPORTED}</span>`); setHtml(lb, ''); delete histData[id]; delete histHover[id]; return; }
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
    const rows = m.series.map(([name, color, noun], k) => !per[k] ? '' : `<div class="r near"><i style="background:var(${color})"></i><span>${name}</span><b>${fmtInt(per[k][i])} (${pct(per[k][i], totals[k])})</b></div>`
      + (i < b.length ? `<div class="r"><i></i><span>${pct(cum[k][i], totals[k])} ${noun} ${m.unit(b[i])}</span></div>` : '')).join('');
    placeTip(hv.cx, hv.cy, `<div class="t">${range}</div>${rows}<div class="h">${m.help}</div>${termHtml(m.term)}`, 'h-' + id);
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
    cached: ['Cached', 'Not a running request: a finished conversation kept in memory, so a follow-up can continue without reading the whole prompt again. It leaves this list while a new request uses it.'],
  };
  const sess = $('sessions');
  // The whole Sessions card holds the phase chips: the active table, the cached toggle and the cached table.
  const sessCard = sess.closest('section');
  let phasePtr = null; // last pointer position over the card, to re-check after each re-render
  function phaseTip(el) {
    const k = el.dataset.phase, r = el.getBoundingClientRect();
    let html;
    if (k === 'progress') html = `<div class="t">Reading progress</div><div style="line-height:1.4">${fmtInt(+el.dataset.done)} of ${fmtInt(+el.dataset.exp)} prompt tokens read.</div>${termHtml('prefill progress (prefill_done / prefill_expected)')}`;
    else if (PHASE_HELP[k]) html = `<div class="t">${PHASE_HELP[k][0]}</div><div style="line-height:1.4">${PHASE_HELP[k][1]}</div>${termHtml(`${k} (phase)`)}`;
    else return;
    placeTip(r.left + r.width / 2, r.top, html, 'phase', r.bottom + 12);
  }
  // Called after the tables are rebuilt: the hovered chip may have changed or its row may be gone.
  function refreshPhaseTip() {
    if (!phasePtr) return;
    const el = document.elementFromPoint(phasePtr.x, phasePtr.y)?.closest('[data-phase]');
    if (el && sessCard.contains(el)) phaseTip(el); else if (tipOwner === 'phase') hideTip();
  }
  sessCard.addEventListener('pointermove', e => { phasePtr = { x: e.clientX, y: e.clientY }; });
  sessCard.addEventListener('pointerover', e => { phasePtr = { x: e.clientX, y: e.clientY }; const el = e.target.closest('[data-phase]'); if (el) phaseTip(el); });
  sessCard.addEventListener('pointerout', e => { if (e.target.closest('[data-phase]') && !e.relatedTarget?.closest?.('[data-phase]') && tipOwner === 'phase') hideTip(); });
  sessCard.addEventListener('pointerleave', () => { phasePtr = null; if (tipOwner === 'phase') hideTip(); });


  // Each prefilling request's last report, carried on between polls (`carriedRead`).
  const readAnchors = new Map();
  // The cached conversations bar: closed by default, and its open state survives the poll re-renders.
  let cachedOpen = false, cachedCount = 0;
  function syncCached() {
    const open = cachedOpen && cachedCount > 0, expanded = open ? 'true' : 'false';
    const bar = $('cached-bar'), wrap = $('cached-wrap'), toggle = $('cached-toggle');
    if (bar.hidden !== (cachedCount === 0)) bar.hidden = cachedCount === 0;
    if (wrap.hidden !== !open) wrap.hidden = !open;
    if (toggle.getAttribute('aria-expanded') !== expanded) toggle.setAttribute('aria-expanded', expanded);
  }
  $('cached-toggle').addEventListener('click', () => { cachedOpen = !cachedOpen; syncCached(); refreshPhaseTip(); });
  $('cached-wrap').addEventListener('scroll', () => { if (tipOwner === 'phase') hideTip(); }, { passive: true });

  function sessions(rows, now, g = {}) {
    // Running requests keep the Sessions table; finished conversations kept for a follow-up go under the toggle.
    const active = rows.filter(r => r.phase !== 'cached'), cached = rows.filter(r => r.phase === 'cached');
    const reading = new Set(active.filter(r => r.phase === 'prefill').map(r => r.request_id));
    for (const id of readAnchors.keys()) if (!reading.has(id)) readAnchors.delete(id);
    // The server tracks one in-flight prefill at a time, as two global gauges, so a
    // percentage can only be pinned to a row when exactly one row is prefilling.
    const prefilling = active.filter(r => r.phase === 'prefill').length;
    const exp = g.prefill_tokens_expected || 0, done = Math.min(g.prefill_tokens_live || 0, exp);
    const prefillDone = prefilling === 1 && exp > 0 ? 100 * done / exp : null;
    // A row the server reports its own read for draws that read: its bar and seconds, never the shared percentage.
    const ownRead = (p, id) => {
      const total = Math.max(0, Number(p?.total) || 0);
      if (!total) return null;
      const reported = { total, cache: Math.max(0, Number(p.cache) || 0), processed: Math.min(total, Math.max(0, Number(p.processed) || 0)), time_ms: Math.max(0, Number(p.time_ms) || 0) };
      const anchor = reanchorRead(readAnchors.get(id), reported, now);
      readAnchors.set(id, anchor);
      const c = carriedRead(anchor, now), cache = c.cache, read = c.processed;
      const work = total - cache;
      const pct = work > 0 ? Math.max(0, Math.min(100, 100 * (read - cache) / work)) : 100;
      return ` <span class="pbar" data-phase="progress" data-done="${read}" data-exp="${total}"><span class="pbar-track"><span class="pbar-fill" style="width:${pct.toFixed(1)}%"></span></span><span class="pbar-left">${readMeterText(reported, c)}</span></span>`;
    };
    const seen = new Set();
    const rowHtml = s => {
      const len = s.context_length || 0, ctx = s.context_tokens || 0;
      const usedPct = len ? Math.min(100, 100 * ctx / len) : 0, cachePct = len ? Math.min(100, 100 * (s.cached_tokens || 0) / len) : 0;
      let rate = '';
      if (s.phase === 'decode' && s.request_id) {
        seen.add(s.request_id);
        const p = lastGen.get(s.request_id);
        if (p && now > p.t && s.generated_tokens >= p.gen) rate = fmt((s.generated_tokens - p.gen) / ((now - p.t) / 1000), 1) + ' tok/s';
        lastGen.set(s.request_id, { gen: s.generated_tokens, t: now });
      }
      const genTxt = s.phase === 'cached' ? '' : fmtInt(s.generated_tokens) + (s.max_tokens ? ` / ${fmtInt(s.max_tokens)}` : '');
      const canCancel = (s.phase === 'prefill' || s.phase === 'decode') && s.request_id;
      const cancelBtn = canCancel
        ? `<button class="btn xs danger" data-cancel="${esc(s.request_id)}" title="Cancel this in-flight request">Cancel</button>`
        : '';
      const read = s.phase === 'prefill' ? ownRead(s.prefill, s.request_id) : null;
      return `<tr>
        <td class="rid"${s.request_id ? ` title="Request ${esc(s.request_id)}"` : ''}>${esc(s.request_id || '')}</td>
        <td title="${esc(s.model)}">${esc(String(s.model).split('/').pop())}</td>
        <td><span class="phase ${esc(s.phase)}" data-phase="${esc(s.phase)}">${esc(PHASE_HELP[s.phase]?.[0] ?? s.phase)}</span>${read ?? (s.phase === 'prefill' && prefillDone != null ? ` <span class="d-left" data-phase="progress" data-done="${done}" data-exp="${exp}">${fmt(prefillDone, 0)}%</span>` : '')}</td>
        <td>${fmtInt(ctx)}${len ? ' / ' + compact(len) : ''}</td>
        <td><div class="bar"><span class="cached" style="width:${cachePct.toFixed(1)}%"></span><span class="used" style="left:${cachePct.toFixed(1)}%;width:${Math.max(0, usedPct - cachePct).toFixed(1)}%"></span></div></td>
        <td>${fmtInt(s.cached_tokens)}</td>
        <td>${genTxt}</td>
        <td>${s.phase === 'cached' ? '' : secs(s.elapsed_seconds)}</td>
        <td>${rate}</td>
        <td>${bytes(s.state_bytes || 0)}</td>
        <td class="n">${cancelBtn}</td></tr>`;
    };
    const empty = active.length ? '' : `<tr><td colspan="11" class="empty">${cached.length ? 'No requests running.' : 'No requests running and no saved conversations.'}</td></tr>`;
    setHtml(sess, active.map(rowHtml).join('') + empty);
    setHtml($('cached-sessions'), cached.map(rowHtml).join(''));
    for (const id of lastGen.keys()) if (!seen.has(id)) lastGen.delete(id);
    cachedCount = cached.length;
    if (cachedCount) {
      const mem = cached.reduce((a, r) => a + (r.state_bytes || 0), 0), toks = cached.reduce((a, r) => a + (r.cached_tokens || 0), 0);
      put($('cached-summary'), `${cachedCount === 1 ? '1 cached conversation' : fmtInt(cachedCount) + ' cached conversations'} · ${bytes(mem)} · ${compact(toks)} tokens`);
    }
    syncCached();
    refreshPhaseTip();
  }

  async function cancelSlot(btn) {
    btn.disabled = true;
    btn.textContent = 'Stopping…';
    try {
      const res = await api('/v1/slots/cancel', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: Number(btn.dataset.cancel) }) });
      if (!res.ok) throw new Error((await res.json().catch(() => null))?.error?.message || `HTTP ${res.status}`);
      btn.textContent = 'Cancelled';
      setTimeout(pollSoon, 100);
    } catch (e) {
      btn.textContent = 'Failed';
      btn.title = e.message;
    }
    setTimeout(() => { btn.disabled = false; btn.textContent = 'Cancel'; }, 2000);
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
    const [state, cls] = feedOffline || modelStore.online === false ? ['Offline', 'err'] : !modelsKnown ? ['Connecting', ''] : modelList.some(m => m.state === 'loading') ? ['Loading', 'busy']
      : !ready.length ? ['Not loaded', ''] : metricsOff ? ['Ready', ''] : !busy ? ['Idle', 'idle'] : g.requests_prefilling ? ['Reading prompt', 'busy']
      : g.requests_running ? ['Generating', 'busy'] : ['Waiting', 'busy'];
    put($('cm-state'), state); putClass($('cm-state'), 'badge ' + cls);
    const stateTitle = metricsOff && cls === '' && state === 'Ready' ? 'Live statistics are off, so idle or busy is unknown' : '';
    if ($('cm-state').title !== stateTitle) $('cm-state').title = stateTitle;
    put($('cm-model'), ready.length ? ready[0] + (ready.length > 1 ? ` +${ready.length - 1}` : '') : modelsKnown ? 'No model loaded' : '-');
    if ($('cm-model').title !== ready.join('\n')) $('cm-model').title = ready.join('\n');
    put($('cm-up'), startedMs ? 'up ' + upFor((srvNow || now) - startedMs) : '');
    setOffline(feedOffline);
    if (!lastData) return;

    speedTiles(lastData, 'cm-dec', 'cm-pre');
    if (feedOffline) {
      setValue($('cm-mem'), '-', ''); setWidth($('cm-mem-bar'), 0); put($('cm-mem-s'), UNREACHABLE);
      setValue($('cm-ssd'), '-', ''); setWidth($('cm-ssd-bar'), 0); put($('cm-ssd-s'), UNREACHABLE);
      setValue($('cm-req'), '-', ''); put($('cm-req-s'), UNREACHABLE);
      return;
    }

    const used = (g.memory_mb || 0) / 1024, ceil = memCeiling();
    setValue($('cm-mem'), fmt(used, 1) + (ceil ? ' / ' + fmt(ceil.gib, 0) : ''), 'GiB');
    setWidth($('cm-mem-bar'), ceil && ceil.gib > 0 ? Math.min(100, Math.max(0, 100 * used / ceil.gib)) : 0);
    put($('cm-mem-s'), serverInfo.free != null ? bytes(serverInfo.free) + ' available' : 'in use by sushi');

    const { ssd, cap, entries, known, volume } = cacheTiers();
    // "off" is a claim about a loaded model's settings; without one (or before /props answers) there is nothing to say.
    setValue($('cm-ssd'), cap ? bytes(ssd) : known ? 'off' : '-', cap ? '/ ' + bytes(cap) : '');
    setWidth($('cm-ssd-bar'), cap ? Math.min(100, 100 * ssd / cap) : 0);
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

  let statsScope = 'session';
  let sessionBase = null;
  try { sessionBase = JSON.parse(localStorage.getItem('sushi-session-base') || 'null'); } catch {}

  const el = id => document.getElementById(id);

  el('statsScopeSession')?.addEventListener('click', () => {
    statsScope = 'session';
    el('statsScopeSession')?.classList.add('active');
    el('statsScopeAll')?.classList.remove('active');
    if (lastData) render(lastData);
  });
  el('statsScopeAll')?.addEventListener('click', () => {
    statsScope = 'all';
    el('statsScopeAll')?.classList.add('active');
    el('statsScopeSession')?.classList.remove('active');
    if (lastData) render(lastData);
  });
  el('statsResetSession')?.addEventListener('click', () => {
    const lastCounters = lastData?.d.counters;
    const lastHists = lastData?.d.histograms;
    if (!lastCounters) return;
    sessionBase = {
      prompt: lastCounters.prompt_tokens_total || 0,
      cached: lastCounters.prefix_cache_tokens_total || 0,
      prefill: lastCounters.prefill_tokens_total || 0,
      gen: lastCounters.generation_tokens_total || 0,
      pre_sum: lastHists?.prefill_time_seconds?.sum || 0,
      dec_sum: lastHists?.decode_time_seconds?.sum || 0,
    };
    try { localStorage.setItem('sushi-session-base', JSON.stringify(sessionBase)); } catch {}
    if (lastData) render(lastData);
  });

  el('historyRange')?.addEventListener('change', () => fetchUsageHistory());
  el('historyModel')?.addEventListener('change', () => fetchUsageHistory());

  function renderServingStats(c, g, h, d) {
    const isSession = statsScope === 'session';
    const base = isSession && sessionBase ? sessionBase : { prompt: 0, cached: 0, prefill: 0, gen: 0, pre_sum: 0, dec_sum: 0 };

    const prompt = Math.max(0, (c.prompt_tokens_total || 0) - base.prompt);
    const cached = Math.max(0, (c.prefix_cache_tokens_total || 0) - base.cached);
    const eff = prompt > 0 ? (cached / prompt * 100) : 0;

    put(el('statPrefillTokens'), compact(prompt));
    put(el('statCachedTokens'), compact(cached));
    put(el('statCacheEfficiency'), (prompt > 0 ? fmt(eff, 1) : '-') + '%');

    const prefillToks = Math.max(0, (c.prefill_tokens_total || 0) - base.prefill);
    const prefillSec = Math.max(0, (h.prefill_time_seconds?.sum || 0) - base.pre_sum);
    const prefillRate = prefillSec > 0 ? (prefillToks / prefillSec) : null;

    const genToks = Math.max(0, (c.generation_tokens_total || 0) - base.gen);
    const genSec = Math.max(0, (h.decode_time_seconds?.sum || 0) - base.dec_sum);
    const genRate = genSec > 0 ? (genToks / genSec) : null;

    if (el('statAvgPrefillSpeed')) setValue(el('statAvgPrefillSpeed'), prefillRate ? fmt(prefillRate, 1) : '-', prefillRate ? 'tok/s' : '');
    if (el('statAvgDecodeSpeed')) setValue(el('statAvgDecodeSpeed'), genRate ? fmt(genRate, 1) : '-', genRate ? 'tok/s' : '');

    const running = g.requests_running || 0;
    const ready = modelList.filter(m => m.state === 'ready').map(m => shortName(m.id));
    const active = el('statActiveNow');
    if (running > 0) {
      put(active, `Running ${running} request(s) on ${ready[0] || 'model'}`);
      putClass(active, 'active-now-card busy');
    } else {
      put(active, ready.length ? `Server idle — ${ready.join(', ')} ready` : 'Server idle — no models loaded');
      putClass(active, 'active-now-card');
    }

    if (d.usage && el('historyRange')?.value === 'today' && el('historyModel')?.value === 'all') {
      updateUsageHistoryUi(d.usage);
      if (d.usage.models) syncUsageModelsDropdown(d.usage.models);
    }
  }

  async function fetchUsageHistory() {
    const range = el('historyRange')?.value || 'today';
    const model = el('historyModel')?.value || 'all';
    try {
      const r = await api(`/v1/usage?range=${encodeURIComponent(range)}&model=${encodeURIComponent(model)}`);
      if (r.ok) {
        const data = await r.json();
        updateUsageHistoryUi(data);
        if (data.models) syncUsageModelsDropdown(data.models);
      }
    } catch {}
  }

  function updateUsageHistoryUi(u) {
    put(el('histRequests'), fmtInt(u.requests || 0));
    put(el('histTotalTokens'), compact(u.total_tokens || 0));
    put(el('histPromptTokens'), compact(u.prompt_tokens || 0));
    put(el('histOutputTokens'), compact(u.output_tokens || 0));
    put(el('histCachedTokens'), compact(u.cached_tokens || 0));
  }

  function syncUsageModelsDropdown(models) {
    const sel = el('historyModel');
    if (!sel || !Array.isArray(models)) return;
    const current = sel.value;
    const seenValues = new Set(['all']);
    const seenTexts = new Set(['All Models']);
    const keepOptions = sel.options.length ? [sel.options[0]] : [];
    for (let i = 1; i < sel.options.length; i++) {
      const opt = sel.options[i];
      if (!seenValues.has(opt.value) && !seenTexts.has(opt.textContent)) {
        seenValues.add(opt.value);
        seenTexts.add(opt.textContent);
        keepOptions.push(opt);
      }
    }
    for (const m of models) {
      if (!m) continue;
      const text = m.split('/').pop();
      if (!seenValues.has(m) && !seenTexts.has(text)) {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = text;
        seenValues.add(m);
        seenTexts.add(text);
        keepOptions.push(opt);
      }
    }
    if (keepOptions.length !== sel.options.length || keepOptions.some((opt, i) => opt !== sel.options[i])) {
      sel.replaceChildren(...keepOptions);
      sel.value = seenValues.has(current) ? current : 'all';
    }
  }
  const hover = {}; // canvas id -> mouse x/y in CSS px while the pointer is over it
  const charts = {}; // canvas id -> last draw geometry, for hit-testing

  // Sizes the canvas and draws the grid, axis labels and restart markers; returns what a chart needs to plot on it.
  function frame(id, max, opts) {
    const cv = $(id), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, hgt = cv.clientHeight;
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
    return { cv, ctx, w, hgt, padL, padR, padT, padB, X, Y };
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
  function chart(id, lines, opts = {}) {
    const t = series.t, n = t.length;
    const runs = {}, data = {};
    for (const [k] of lines) {
      const s = series[k]; runs[k] = runsOf(s, opts.gapZero || opts.gapKeys?.includes(k)); data[k] = s;
      if (opts.smooth) {
        data[k] = s.slice();
        for (const [a, b] of runs[k]) for (let i = a; i <= b; i++) { const lo = Math.max(a, i - 1), hi = Math.min(b, i + 1); let sum = 0; for (let j = lo; j <= hi; j++) sum += s[j]; data[k][i] = sum / (hi - lo + 1); }
      }
    }
    // A stacked chart plots each series on top of the ones before it; the tooltip keeps the series' own values.
    const plot = { ...data }, under = {};
    if (opts.stack) { let below = null; for (const [k] of lines) if (!opts.over?.includes(k)) { under[k] = below; plot[k] = below ? data[k].map((v, i) => v + below[i]) : data[k]; below = plot[k]; } }
    let max = opts.exact ? opts.max : opts.max || 0;
    if (!opts.max || opts.exact) for (const [k] of lines) for (const v of plot[k]) if (v > max) max = v;
    if (opts.count) { const step = countStep(max); max = step * Math.max(1, Math.ceil((max > 0 ? max : 0) / step)); opts = { ...opts, step }; } else if (!opts.exact || !(max > 0)) max = niceMax(max || (opts.empty ? 100 : 1));
    const f = frame(id, max, opts), { cv, ctx, w, hgt, padL, padR, padT, padB, X, Y } = f;
    charts[id] = { xs: t.filter((_, i) => !opts.gapZero || lines.some(([k]) => series[k][i] > 0)).map(X), y: (padT + hgt - padB) / 2 };
    if (opts.ceiling) {
      ctx.save(); ctx.strokeStyle = css('--warn'); ctx.fillStyle = css('--warn'); ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]);
      const y = Math.round(Y(opts.ceiling)) + .5;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke(); ctx.restore();
      ctx.fillStyle = css('--warn'); ctx.textAlign = 'right'; ctx.textBaseline = 'top'; ctx.fillText(opts.ceilingLabel || '', w - padR - 4, y + 4);
    }
    if (opts.empty && lines.every(([k]) => !runs[k].length)) emptyNote(f, opts.empty);

    // Nearest drawn sample to the pointer, and the line closest to it vertically.
    const hv = hover[id];
    let hi = -1, near = null;
    if (hv && n && hv.x >= padL - 4) {
      let best = Infinity;
      for (let i = 0; i < n; i++) {
        if (opts.gapZero && !lines.some(([k]) => series[k][i] > 0)) continue;
        const dx = Math.abs(X(t[i]) - hv.x); if (dx < best) { best = dx; hi = i; }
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
      for (const [k, color] of lines) {
        ctx.beginPath(); ctx.arc(x, Y(plot[k][hi]), near === k ? 4.5 : 3, 0, 2 * Math.PI);
        ctx.fillStyle = css(color); ctx.fill(); ctx.strokeStyle = css('--surface'); ctx.lineWidth = 1.5; ctx.stroke();
      }
      showTip(cv, x, hv.y, t[hi], lines, hi, near, { ...opts, data });
    } else if (tipOwner === cv.id) hideTip();
  }

  const mostlyRestored = e => e.restored > e.tokens;
  // One dot (on a stem) per finished request, at the time it finished and the speed it prefilled at.
  function eventChart(id, evs, color, tEnd) {
    const f = frame(id, niceMax(Math.max(evs.length ? 1 : 100, ...evs.map(e => e.rate))), { tEnd }), { cv, ctx, hgt, padT, padB, X, Y } = f;
    charts[id] = { xs: evs.map(e => X(e.t)), y: (padT + hgt - padB) / 2 };
    if (!evs.length) { emptyNote(f, 'No request finished in this window yet'); if (tipOwner === cv.id) hideTip(); return; }
    const hv = hover[id];
    let near = -1, best = 24;
    if (hv) evs.forEach((e, i) => { const dx = Math.abs(X(e.t) - hv.x); if (dx < best) { best = dx; near = i; } });
    evs.forEach((e, i) => {
      const x = Math.round(X(e.t)) + .5, y = Y(e.rate);
      ctx.save(); ctx.strokeStyle = css(color); ctx.globalAlpha = .35; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x, Y(0)); ctx.lineTo(x, y); ctx.stroke(); ctx.restore();
      ctx.beginPath(); ctx.arc(x, y, i === near ? 6 : 4.5, 0, 2 * Math.PI);
      if (mostlyRestored(e)) { ctx.fillStyle = css('--surface'); ctx.fill(); ctx.strokeStyle = css(color); ctx.lineWidth = 2; ctx.stroke(); } // hollow: not a plain prefill speed
      else { ctx.fillStyle = css(color); ctx.fill(); ctx.strokeStyle = css('--surface'); ctx.lineWidth = 1.5; ctx.stroke(); }
    });
    if (near < 0) { if (tipOwner === cv.id) hideTip(); return; }
    const e = evs[near], r = cv.getBoundingClientRect(), row = (k, v) => `<div class="r near" style="grid-template-columns:1fr auto"><span>${k}</span><b>${v}</b></div>`;
    const help = mostlyRestored(e) ? 'Mostly reused from the prompt cache. The time includes loading the saved part, so this is not a reading speed.'
      : e.restored ? 'New prompt tokens divided by the time spent reading. That time includes loading the reused part, so the true speed is at least this.'
      : 'The speed of one request: its prompt tokens divided by the time spent reading them.';
    placeTip(r.left + X(e.t), r.top + hv.y, `<div class="t">${new Date(e.t).toLocaleTimeString()}</div>`
      + (mostlyRestored(e) ? '' : row('Prompt speed', `${fmtInt(e.rate)} tokens/s`))
      + row(e.restored ? 'Prompt tokens' : 'Prompt tokens read', e.restored ? `${fmtInt(e.tokens)} read, ${fmtInt(e.restored)} reused` : fmtInt(e.tokens))
      + `<div class="h">${help}</div>${termHtml('prefill (tok/s)')}`, cv.id);
  }

  const tip = document.createElement('div'); tip.id = 'dashTip'; $('panel').appendChild(tip);
  let tipOwner = null;
  function showTip(cv, x, y, tm, lines, i, near, opts) {
    const ago = Math.round((series.t[series.t.length - 1] - tm) / 1000);
    const rows = [...lines].reverse().map(([k, color]) => {
      const meta = LABELS[k], v = (opts.data?.[k] ?? series[k])[i];
      return `<div class="r${near === k ? ' near' : ''}"><i style="background:var(${color})"></i><span>${meta.name}</span><b>${meta.fmt(v)}</b></div>`;
    }).join('');
    const extra = (opts.extra ? opts.extra(i) : []).map(([k, v]) => `<div class="r"><i></i><span>${k}</span><b>${v}</b></div>`).join('');
    const help = near && LABELS[near].help ? `<div class="h">${LABELS[near].help}</div>${termHtml(LABELS[near].term)}` : '';
    setHtml(tip, `<div class="t">${new Date(tm).toLocaleTimeString()}${ago ? ` <span>(${ago}s ago)</span>` : ' <span>(latest)</span>'}</div>${rows}${extra}${help}`);
    tip.style.display = 'block'; tipOwner = cv.id;
    const r = cv.getBoundingClientRect(), tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = r.left + x + 14; if (left + tw > window.innerWidth - 8) left = r.left + x - tw - 14;
    const top = tipTop(th, r.top + y - th / 2, r.top + y - th / 2);
    tip.style.left = Math.max(8, Math.min(left, window.innerWidth - tw - 8)) + 'px'; tip.style.top = top + 'px';
  }
  // Above the anchor when it fits under the top bar, else below; always inside the viewport.
  function tipTop(th, above, below) {
    const min = document.getElementById('appTopbar').getBoundingClientRect().bottom + 8;
    return Math.max(min, Math.min(above >= min ? above : below, window.innerHeight - th - 8));
  }
  function placeTip(cx, cy, html, owner, below = cy + 24) {
    setHtml(tip, html); tip.style.display = 'block'; tipOwner = owner;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = cx + 14; if (left + tw > window.innerWidth - 8) left = cx - tw - 14;
    tip.style.left = Math.max(8, Math.min(left, window.innerWidth - tw - 8)) + 'px'; tip.style.top = tipTop(th, cy - th - 12, below) + 'px';
  }
  function hideTip() { tip.style.display = 'none'; tipOwner = null; }
  // The bar charts hand the page's one tooltip (any [data-tip], plain text) a title, a line per figure and a note.
  const tipText = ({ t, rows = [], h }) => [t, ...rows.map(([k, v]) => `${k}: ${v}`), h].filter(Boolean).join('\n');
  const termAttr = term => term ? ` data-term="${esc(term)}"` : '';
  // The fly-overs below are HTML built from our own strings; the page's one #tip takes the term as plain text.
  const termHtml = term => term ? `<div class="term">Technical name: <span class="tip-term-v">${esc(term)}</span></div>` : '';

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

  const CHART_IDS = ['c-req', 'c-spec', 'c-mem', 'c-cpre', 'c-cdec', 'c-gpuc'];
  const leave = id => { if (!hover[id]) return; delete hover[id]; if (tipOwner === $(id).id) hideTip(); drawSoon(id); };
  for (const id of CHART_IDS) {
    const cv = $(id);
    cv.tabIndex = 0; // the arrow keys step through its points
    const point = e => { const r = cv.getBoundingClientRect(); hover[id] = { x: e.clientX - r.left, y: e.clientY - r.top }; drawSoon(id); };
    cv.addEventListener('pointermove', point);
    cv.addEventListener('pointerdown', point); // a touch fires no move over a still finger
    cv.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') leave(id); }); // a touch "leaves" the moment it lifts
    cv.addEventListener('blur', () => leave(id));
    cv.addEventListener('keydown', e => {
      if (e.key === 'Escape') { leave(id); return; }
      const dir = e.key === 'ArrowLeft' ? -1 : e.key === 'ArrowRight' ? 1 : 0, xs = charts[id]?.xs;
      if (!dir || !xs?.length) return;
      let i = dir < 0 ? xs.length : -1;
      if (hover[id]) { i = xs.reduce((best, x, j) => Math.abs(x - hover[id].x) < Math.abs(xs[best] - hover[id].x) ? j : best, 0); }
      i = Math.max(0, Math.min(xs.length - 1, i + dir));
      hover[id] = { x: xs[i], y: charts[id].y }; drawSoon(id); e.preventDefault();
    });
  }
  // A tap anywhere else puts the tooltip away.
  document.addEventListener('pointerdown', e => { for (const id of CHART_IDS) if (e.target !== $(id)) leave(id); });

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

  function drawAll(only) {
    if (!dashActive) return;
    const on = id => (!only || only.has(id)) && $(id).offsetWidth > 0;
    const ceil = memCeiling();
    const memOpts = ceil ? { max: ceil.gib, exact: true, dec: ceil.gib % 4 ? 1 : 0, ceiling: ceil.gib, ceilingLabel: `${fmt(ceil.gib, 0)} GiB ${ceil.machine ? 'machine memory' : 'available to sushi'}` } : { dec: 1 };
    // Every time chart ends at the newest server time seen; a busy poll slides it there.
    const tEnd = eased('t', Math.max(series.t[series.t.length - 1] ?? 0, finished[finished.length - 1]?.t ?? 0, specReqs[specReqs.length - 1]?.t ?? 0) || Date.now());
    const decOpts = { tEnd, smooth: true, gapZero: true, empty: 'Nothing generated in this window' };
    if (on('c-cpre')) eventChart('c-cpre', finished, '--c2', tEnd);
    if (on('c-cdec')) chart('c-cdec', [['gen', '--c1', true]], decOpts);
    if (on('c-req')) chart('c-req', [['rep', '--c1'], ['pref', '--c2'], ['wait', '--text-3'], ['batch', '--c4']], { tEnd, count: true, stack: true, over: ['batch'] });
    if (on('c-gpuc')) { series.clk = series.mhz.map(v => clockMax ? 100 * v / clockMax : 0); chart('c-gpuc', gpuLines(), { tEnd, max: 100, exact: true, dec: 0, unit: '%', gapKeys: ['clk'] }); }
    if (on('c-spec')) acceptChart('c-spec', specReqs, tEnd);
    if (on('c-mem')) chart('c-mem', [['act', '--c2'], ['cache', '--c4'], ['other', '--c1']], { ...memOpts, tEnd, stack: true,
      extra: i => [['Used by sushi', gb(series.mem[i])], ...(serverInfo.peak ? [['Highest since start', bytes(serverInfo.peak)]] : [])] });
  }
  window.addEventListener('resize', () => drawAll());
  // A new device pixel ratio (a window dragged to another screen, browser zoom) needs a sharper canvas without a poll or resize.
  let dprQuery = null;
  const onDpr = () => { watchDpr(); drawAll(); };
  function watchDpr() { dprQuery?.removeEventListener('change', onDpr); dprQuery = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`); dprQuery.addEventListener('change', onDpr); }
  watchDpr();
  const themeChanged = () => { palette.clear(); drawAll(); };
  matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', themeChanged);

  // Which charts show and in what order is a preference of this browser. Until one is made, Compact shows four and
  // Advanced all but the block drafters' card.
  const CHARTS = [['prefill', 'Prompt speed'], ['decode', 'Generation speed'], ['requests', 'Requests'], ['latency', 'Response time'], ['gpu', 'GPU speed and load'], ['memory', 'Memory'],
    ['cachereuse', 'Prompt cache reuse'], ['cachetiers', 'Prompt cache storage'], ['specaccept', 'Draft acceptance'], ['length', 'Prompt and generated length'], ['outcomes', 'Request outcomes'],
    ['serial', "Why requests weren't batched"], ['cachewrites', 'Prompt cache writes'], ['specrows', 'Tokens verified per round'], ['experts', 'Expert streaming']];
  const COMPACT_SET = ['prefill', 'decode', 'memory', 'gpu'], ADVANCED_OFF = ['specrows'], ALL = CHARTS.map(c => c[0]);
  // Cards merged into another: a stored choice that names them reads as the card that replaced them.
  const MERGED = { memsplit: 'memory', specmodes: 'specaccept', cachetok: 'cachereuse', ttft: 'latency', e2e: 'latency', ptok: 'length', otok: 'length' };
  const grid = $('charts'), cardOf = id => grid.querySelector(`[data-chart="${id}"]`);
  let layout = null; // {order, hidden} once chosen
  try { const j = JSON.parse(store.get('charts', 'null')); if (Array.isArray(j?.order) && Array.isArray(j?.hidden)) layout = migrateLayout(j); } catch { /* a stale value */ }
  // Old ids map to their merged card, which keeps the first place of any part and hides only when every part was hidden.
  function migrateLayout({ order, hidden }) {
    const was = [...new Set([...order, ...hidden])], to = id => MERGED[id] ?? id;
    if (!was.some(id => id in MERGED || !ALL.includes(id))) return { order, hidden };
    const next = { order: [...new Set(order.map(to).filter(id => ALL.includes(id)))], hidden: ALL.filter(id => { const parts = was.filter(p => to(p) === id); return parts.length && parts.every(p => hidden.includes(p)); }) };
    store.set('charts', JSON.stringify(next));
    return next;
  }
  const order = () => [...new Set([...(layout?.order ?? []).filter(id => ALL.includes(id)), ...ALL])];
  const cardOn = id => layout ? !layout.hidden.includes(id) : document.body.dataset.mode === 'advanced' ? !ADVANCED_OFF.includes(id) : COMPACT_SET.includes(id);
  const domOrder = () => [...grid.children].map(c => c.dataset.chart);
  const keep = hidden => { layout = { order: domOrder(), hidden }; store.set('charts', JSON.stringify(layout)); };

  function applyLayout() {
    order().forEach((id, i) => { const c = cardOf(id); if (grid.children[i] !== c) grid.insertBefore(c, grid.children[i] ?? null); c.hidden = !cardOn(id); });
    for (const box of $('pick-list').querySelectorAll('input')) box.checked = cardOn(box.dataset.chart);
    markEnds();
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
    const shown = [...grid.children].filter(c => !c.hidden);
    for (const c of grid.children) for (const b of c.querySelectorAll('[data-move]')) {
      const at = shown.indexOf(c), edge = at < 0 || at + +b.dataset.move < 0 || at + +b.dataset.move >= shown.length;
      if (edge) b.setAttribute('aria-disabled', 'true'); else b.removeAttribute('aria-disabled');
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
    $('pick-list').replaceChildren(...order().map(id => {
      const label = document.createElement('label'), box = document.createElement('input');
      box.type = 'checkbox'; box.checked = cardOn(id); box.dataset.chart = id;
      label.append(box, CHARTS.find(c => c[0] === id)[1]);
      return label;
    }));
  }
  $('pick-list').addEventListener('change', e => {
    const id = e.target.dataset.chart; if (!id) return;
    const off = new Set(ALL.filter(x => !cardOn(x))); e.target.checked ? off.delete(id) : off.add(id);
    keep([...off]); applyLayout();
  });
  function setConfig(open) {
    if (!open && drag) { drag.card.classList.remove('dragging'); drag.over?.classList.remove('over'); drag = null; }
    $('picker').hidden = !open; $('charts-btn').setAttribute('aria-expanded', String(open)); grid.toggleAttribute('data-config', open);
    if (open) { buildPicker(); $('picker').scrollIntoView({ block: 'nearest' }); $('pick-list').querySelector('input')?.focus({ preventScroll: true }); } else $('charts-btn').focus();
  }
  $('charts-btn').onclick = () => setConfig($('picker').hidden);
  $('pick-done').onclick = () => setConfig(false);
  $('pick-reset').onclick = () => { layout = null; store.set('charts', ''); applyLayout(); buildPicker(); };
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !e.defaultPrevented && !$('picker').hidden) setConfig(false); });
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
      if (gen !== propsGen) pollServer();
    }
  }
  // The strip reads the shared model list; a change in what is loaded refreshes the per-model figures at once, past the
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
    const want = dashActive && !document.hidden;
    if (want && !serverTimer) serverTimer = setInterval(pollServer, 1000);
    else if (!want && serverTimer) { clearInterval(serverTimer); serverTimer = null; }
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
    placeTip(r.left + 20, r.top, `<div class="t">${title}</div>` + rows.map(([k, v]) =>
      `<div class="r near" style="grid-template-columns:1fr auto"><span>${k}</span><b>${v}</b></div>`).join('') + `<div class="h">${help}</div>${termHtml(term)}`, 'tile', r.bottom + 12);
  };
  for (const tiles of $('panel').querySelectorAll('.tiles')) {
    tiles.addEventListener('pointerover', e => tileTip(e.target.closest('[data-tile]')));
    tiles.addEventListener('focusin', e => tileTip(e.target.closest('[data-tile]')));
    tiles.addEventListener('pointerout', e => { const el = e.target.closest('[data-tile]'); if (el && !el.contains(e.relatedTarget) && tipOwner === 'tile') hideTip(); });
    tiles.addEventListener('focusout', () => { if (tipOwner === 'tile') hideTip(); });
  }


  const VIEW_PATH = { chat: '/chat', dashboard: '/dashboard', models: '/models', settings: '/settings', downloads: '/downloads' };
  const NAV_ID = { chat: 'navChat', dashboard: 'navDashboard', models: 'navModels', settings: 'navSettings' };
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
    if (dash) {
      $('panel').scrollTop = panelScroll;
      bgStopped = false; propsAt = 0;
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
    if (view !== 'chat' && !sub) document.querySelector('#' + { dashboard: 'dashPanel', models: 'modelsPanel', settings: 'settingsPanel' }[view] + ' h1')?.focus({ preventScroll: true });
  }
  document.getElementById('serverDot').addEventListener('click', () => goTo('dashboard'));
  for (const h1 of document.querySelectorAll('.page-head h1')) h1.tabIndex = -1;
  for (const [ids, sub] of [[NAV_ID, false], [SUB_ID, true]]) for (const [view, id] of Object.entries(ids)) {
    document.getElementById(id).addEventListener('click', e => {
      if (e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      e.preventDefault(); goTo(view, sub);
    });
  }
  // Cmd+1..4 (Ctrl+1..4 off a Mac) click the tabs in their order, so a form with unsaved edits still asks first.
  const NAV_ORDER = ['dashboard', 'chat', 'models', 'settings'];
  const onMac = /Mac/.test(navigator.platform);
  NAV_ORDER.forEach((v, i) => {
    const link = document.getElementById(NAV_ID[v]);
    link.setAttribute('aria-keyshortcuts', `${onMac ? 'Meta' : 'Control'}+${i + 1}`);
    link.title = `${link.textContent} (${onMac ? '⌘' : 'Ctrl+'}${i + 1})`;
  });
  document.addEventListener('keydown', e => {
    if (!(e.metaKey || e.ctrlKey) || e.shiftKey || e.altKey || e.repeat) return;
    const i = ['Digit1', 'Digit2', 'Digit3', 'Digit4'].indexOf(e.code);
    if (i < 0 || document.getElementById('appShell')?.inert || document.querySelector('dialog[open]')) return;
    e.preventDefault();
    document.getElementById(NAV_ID[NAV_ORDER[i]]).click();
  });
  new MutationObserver(themeChanged).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  window.addEventListener('popstate', () => applyView(viewOf(location.pathname)));
  applyView(viewOf(location.pathname));
  if (!dashActive) tick();
})();
