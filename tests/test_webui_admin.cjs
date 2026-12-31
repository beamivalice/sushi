// sushi-test: tier=hermetic needs=node
// The Models and Settings views' pure functions (sizes, ages, control values and the changes a Save sends),
// driven through the page's own script under node:vm, with no browser and no model.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const source = assembleWebuiHtml();
const script = source.match(/<script id="adminScript">([\s\S]*?)<\/script>/)[1];
const slice = script.slice(0, script.indexOf('(() => {'));
const page = vm.createContext({});
vm.runInContext(slice, page);
const main = source.match(/<script>([\s\S]*?)<\/script>/)[1];
vm.runInContext(main.slice(main.indexOf('function fmtInt('), main.indexOf('function relativeTime(')), page);
vm.runInContext(main.slice(main.indexOf('function forgetAnsweredLoads('), main.indexOf('const modelStore = {')), page);

const GiB = 1024 ** 3;
assert.equal(page.adminBytes(5 * GiB), '5.00 GiB');
assert.equal(page.adminBytes(25 * GiB), '25.0 GiB');
assert.equal(page.adminBytes(300 * 1024 ** 2), '300 MiB');
assert.equal(page.adminBytes(0), '0 KiB');

// A pack's size line: what memory takes, then the whole pack when it is more (tables read from the SSD); one number when
// the two agree within 5%; no memory claim for a pack that streams from the SSD, only its total.
assert.equal(page.adminSizeLine(76.1 * GiB, 194 * GiB, false), '76.1 GiB in memory · 194 GiB total');
assert.equal(page.adminSizeLine(64.8 * GiB, 66 * GiB, false), '64.8 GiB in memory');
assert.equal(page.adminSizeLine(64.8 * GiB, null, false), '64.8 GiB in memory');
assert.equal(page.adminSizeLine(475 * GiB, 475 * GiB, true), '475 GiB total');
assert.equal(page.adminSizeLine(null, null, false), '');
assert.equal(page.adminSizeLine(76.1 * GiB, null, true), '');

// Issue #1365: deduplicated content-addressed caches display a muted logical sub-line only when logical exceeds
// physical and formats differently.
assert.equal(page.adminCacheLogicalNote(184 * GiB, 437 * GiB), '437 GiB logical');
assert.equal(page.adminCacheLogicalNote(184 * GiB, 184 * GiB), '');
assert.equal(page.adminCacheLogicalNote(184 * GiB, 184 * GiB + 1024), '');
assert.equal(page.adminCacheLogicalNote(184 * GiB, 120 * GiB), '');
assert.equal(page.adminCacheLogicalNote(184 * GiB, null), '');
assert.equal(page.adminCacheLogicalNote(184 * GiB, undefined), '');

const now = 1_700_000_000_000;
assert.equal(page.adminAgo(0, now), '-');
assert.equal(page.adminAgo(now / 1000 - 30, now), 'just now');
assert.equal(page.adminAgo(now / 1000 - 600, now), '10 min ago');
assert.equal(page.adminAgo(now / 1000 - 7200, now), '2 h ago');
assert.equal(page.adminAgo(now / 1000 - 3 * 86400, now), '3 days ago');

const bool = { name: 'mtp', type: 'bool' };
const int = { name: 'ssd_budget_gb', type: 'int', min: 0, max: 100 };
const prefetch = { name: 'ssd_prefetch', type: 'choice', choices: ['auto'], min: 0, max: 100, allow_int: true };
const num = { name: 'expert_cache_bias', type: 'choice', choices: ['off', 'verylow', 'low', 'medium', 'high', 'max', 'auto'], min: 0, max: 2 };
const memBudget = { name: 'memory_budget_gb', type: 'number', min: 0.1, max: 512, max_decimals: 1 };
const choice = { name: 'kv_quant', type: 'choice', choices: ['off', '4', '6', '8'] };
const path = { name: 'models_dir', type: 'choice' };
const value = (spec, text) => JSON.parse(JSON.stringify(page.adminControlValue(spec, text)));
assert.deepEqual(value(bool, 'true'), { ok: true, value: true });
assert.deepEqual(value(bool, ''), { ok: true, value: null });
assert.equal(value(bool, 'yes').ok, false);
assert.deepEqual(value(int, '0'), { ok: true, value: 0 });
assert.equal(value(int, '101').ok, false);
assert.equal(value(int, '1.5').ok, false);
assert.equal(value(int, '1e2').ok, false, 'exponent notation is not a whole number');
assert.equal(value(int, '0x10').ok, false);
assert.deepEqual(value(prefetch, 'auto'), { ok: true, value: 'auto' });
assert.deepEqual(value(prefetch, ' auto '), { ok: true, value: 'auto' });
assert.deepEqual(value(prefetch, '0'), { ok: true, value: 0 });
assert.deepEqual(value(prefetch, '00'), { ok: true, value: 0 });
assert.deepEqual(value(prefetch, '+0'), { ok: true, value: 0 });
assert.deepEqual(value(prefetch, '-0'), { ok: true, value: 0 });
assert.deepEqual(value(prefetch, '+40'), { ok: true, value: 40 });
assert.deepEqual(value(prefetch, '65'), { ok: true, value: 65 });
assert.deepEqual(value(prefetch, '100'), { ok: true, value: 100 });
assert.deepEqual(value(prefetch, ''), { ok: true, value: null });
assert.equal(value(prefetch, '-1').ok, false);
assert.equal(value(prefetch, '101').ok, false);
assert.equal(value(prefetch, '6.5').ok, false, 'ssd_prefetch rejects floats');
assert.equal(value(prefetch, '1e2').ok, false);
assert.equal(value(prefetch, 'auto65').ok, false);
assert.equal(value(prefetch, 'AUTO').ok, false, 'ssd_prefetch choice is case-sensitive');
assert.equal(page.adminProblem(prefetch, '6.5'), 'Enter auto or a whole number from 0 to 100');
assert.equal(page.adminProblem(prefetch, 'auto'), null);
assert.equal(value(num, '1e1').ok, false);
assert.deepEqual(value(num, 'off'), { ok: true, value: 'off' });
assert.deepEqual(value(num, 'medium'), { ok: true, value: 'medium' });
assert.equal(value(num, 'med').ok, false);
assert.equal(value(num, '.5').ok, true);
assert.deepEqual(value(num, '1.5'), { ok: true, value: 1.5 });
assert.equal(value(num, '2.5').ok, false);
assert.deepEqual(value(memBudget, '46'), { ok: true, value: 46 });
assert.deepEqual(value(memBudget, '45.5'), { ok: true, value: 45.5 });
assert.deepEqual(value(memBudget, '46.0'), { ok: true, value: 46 });
assert.deepEqual(value(memBudget, '0.5'), { ok: true, value: 0.5 });
assert.deepEqual(value(memBudget, '512.0'), { ok: true, value: 512 });
assert.equal(value(memBudget, '0').ok, false);
assert.equal(value(memBudget, '0.0').ok, false);
assert.equal(value(memBudget, '45.25').ok, false);
assert.equal(value(memBudget, '45.').ok, false);
assert.equal(value(memBudget, '.5').ok, false);
assert.equal(value(memBudget, '-1').ok, false);
assert.equal(value(memBudget, '512.1').ok, false);
assert.match(page.adminProblem(memBudget, '45.25'), /1 decimal digit/);
assert.deepEqual(value(choice, '8'), { ok: true, value: '8' });
assert.equal(value(choice, '5').ok, false);
const loopDepth = { name: 'loop_depth', type: 'int', min: 1, max: 8 };
const loopOmega = { name: 'loop_cd_omega', type: 'number', min: 0, max: 4 };
const loopRef = { name: 'loop_cd_ref', type: 'choice', choices: ['prev', 'first'] };
const loopExitCos = { name: 'loop_exit_cos', type: 'number', min: 0.95, max: 1, max_decimals: 3 };
assert.deepEqual(value(loopDepth, '4'), { ok: true, value: 4 });
assert.equal(value(loopDepth, '0').ok, false);
assert.equal(value(loopDepth, '9').ok, false);
assert.deepEqual(value(loopOmega, '0.25'), { ok: true, value: 0.25 });
assert.equal(value(loopOmega, '-0.1').ok, false);
assert.equal(value(loopOmega, '4.1').ok, false);
assert.deepEqual(value(loopRef, 'first'), { ok: true, value: 'first' });
assert.equal(value(loopRef, 'last').ok, false);
assert.deepEqual(value(loopExitCos, '95'), { ok: true, value: 0.95 });
assert.deepEqual(value(loopExitCos, '95.0'), { ok: true, value: 0.95 });
assert.deepEqual(value(loopExitCos, '98'), { ok: true, value: 0.98 });
assert.deepEqual(value(loopExitCos, '98.5'), { ok: true, value: 0.985 });
assert.deepEqual(value(loopExitCos, '99.9'), { ok: true, value: 0.999 });
assert.equal(JSON.stringify(value(loopExitCos, '99.9').value), '0.999', 'zero IEEE-754 drift on 99.9% -> 0.999');
assert.deepEqual(value(loopExitCos, '100'), { ok: true, value: 1 });
assert.deepEqual(value(loopExitCos, '100.0'), { ok: true, value: 1 });
assert.deepEqual(value(loopExitCos, ''), { ok: true, value: null });
assert.equal(value(loopExitCos, '94.9').ok, false);
assert.equal(value(loopExitCos, '100.1').ok, false);
assert.equal(value(loopExitCos, '99.95').ok, false);
assert.equal(value(loopExitCos, '0.98').ok, false);
assert.equal(value(loopExitCos, '0').ok, false);
assert.match(page.adminProblem(loopExitCos, '94.9'), /95 to 100/);
assert.match(page.adminProblem(loopExitCos, '99.95'), /1 decimal digit/);
assert.equal(page.adminFileText(0.999, 'loop_exit_cos'), '99.9');
assert.equal(page.adminFileText(0.98, 'loop_exit_cos'), '98');
assert.equal(page.adminFileText(0.95, 'loop_exit_cos'), '95');
assert.equal(page.adminFileText(1, 'loop_exit_cos'), '100');
assert.equal(page.adminFileText(null, 'loop_exit_cos'), '');
assert.equal(page.adminFileText('', 'loop_exit_cos'), '');
assert.equal(page.adminFileText('   ', 'loop_exit_cos'), '');
assert.deepEqual(
  JSON.parse(JSON.stringify(page.adminChanges([loopExitCos], { loop_exit_cos: { file: 0.999, locked: false } }, { loop_exit_cos: '99.9' }))),
  { set: {}, bad: null },
  '99.9 matches saved 0.999 with zero dirty drift',
);
assert.deepEqual(
  JSON.parse(JSON.stringify(page.adminChanges([loopExitCos], { loop_exit_cos: { file: 1, locked: false } }, { loop_exit_cos: '100.0' }))),
  { set: {}, bad: null },
  '100.0 matches saved 1 with zero dirty drift',
);
assert.equal(value(path, '/models').ok, true);

// A Save sends only the keys whose control differs from the file, skips a flag-locked key, and removes a cleared one.
const specs = [bool, prefetch, num, choice];
const settings = {
  mtp: { file: false, locked: false },
  ssd_prefetch: { file: 40, locked: false },
  expert_cache_bias: { file: null, locked: true, flag: 'medium' },
  kv_quant: { file: '4', locked: false },
};
const changes = (texts) => JSON.parse(JSON.stringify(page.adminChanges(specs, settings, texts)));
assert.deepEqual(changes({ mtp: 'false', ssd_prefetch: '40', expert_cache_bias: 'high', kv_quant: '4' }), { set: {}, bad: null });
assert.deepEqual(changes({ mtp: 'false', ssd_prefetch: 'auto', expert_cache_bias: 'high', kv_quant: '4' }), { set: { ssd_prefetch: 'auto' }, bad: null });
assert.deepEqual(changes({ mtp: 'true', ssd_prefetch: '', expert_cache_bias: 'high', kv_quant: '8' }), { set: { mtp: true, ssd_prefetch: null, kv_quant: '8' }, bad: null });
assert.deepEqual(changes({ ssd_prefetch: '900' }), { set: {}, bad: 'ssd_prefetch' });
assert.deepEqual(changes({ ssd_prefetch: '6.5' }), { set: {}, bad: 'ssd_prefetch' });
assert.deepEqual(
  JSON.parse(JSON.stringify(page.adminChanges([prefetch], { ssd_prefetch: { file: 'auto', locked: false } }, { ssd_prefetch: 'auto' }))),
  { set: {}, bad: null },
  'saved ssd_prefetch auto matches control text auto',
);

const engramSpecs = [
  { name: 'engram_cache_rows', type: 'choice', choices: ['off', '256K', '512K', '1M', '2M', '4M', '8M', '16M'] },
  { name: 'engram_resident_scales', type: 'bool' },
];
const engramSettings = { engram_cache_rows: { file: '8M' }, engram_resident_scales: { file: true } };
const engramChanges = (rows, scales) => JSON.parse(JSON.stringify(page.adminChanges(engramSpecs, engramSettings,
  { engram_cache_rows: rows, engram_resident_scales: scales })));
assert.deepEqual(engramChanges('16M', 'false'), { set: { engram_cache_rows: '16M', engram_resident_scales: false }, bad: null });
assert.deepEqual(engramChanges('', ''), { set: { engram_cache_rows: null, engram_resident_scales: null }, bad: null });
for (const off of ['0', 'off']) assert.deepEqual(engramChanges(off, 'true'), { set: { engram_cache_rows: 'off' }, bad: null });
for (const [name, bytes, label] of [['Auto', 545 * 2 ** 20, 'Auto (0.57 GB)'], ['Auto', 802 * 2 ** 20, 'Auto (0.84 GB)'], ['Off', 0, 'Off (0 GB)'], ['On', 1539795806, 'On (1.5 GB)'], ['2M', 1604 * 2 ** 20, '2M (1.7 GB)'], ['256K', 86114304, '256K (0.1 GB)']]) {
  assert.equal(page.adminRamLabel(name, bytes), label);
}
assert.equal(engramChanges('32M', 'true').bad, 'engram_cache_rows');
assert.equal(page.adminBytes(1023.8 * 1024 ** 2), '1.00 GiB', 'no "1024 MiB"');
assert.equal(page.adminBytes(1023.5 * 1024 ** 2), '1.00 GiB', 'W4: 1023.5 MiB promotes to 1.00 GiB');
assert.equal(page.adminBytes(1023.4 * 1024 ** 2), '1023 MiB');
assert.equal(page.adminBytes(1048575), '1.00 MiB', 'W4: no "1024 KiB"');
assert.equal(page.adminBytes(1048064), '1.00 MiB', 'W4: 1023.5 KiB promotes to 1.00 MiB');
assert.equal(page.adminBytes(1048063), '1023 KiB');
assert.equal(page.adminBytes(110 * GiB), '110 GiB');
assert.equal(page.adminBytes(1.72 * 1024 ** 2), '1.72 MiB', 'MiB keeps its decimals');
assert.equal(page.adminBytes(12.5 * 1024 ** 2), '12.5 MiB');
assert.equal(page.adminTokens(131072), '131.1k', 'thousands, as the chat badge reads it');
assert.equal(page.adminTokens(974800), '974.8k');
assert.equal(page.adminTokens(999949), '999.9k');
assert.equal(page.adminTokens(999950), '1M', 'W4: 999,950 promotes to 1M instead of 1000k');
assert.equal(page.adminTokens(999999), '1M', 'W4: 999,999 promotes to 1M instead of 1000k');
assert.equal(page.adminTokens(1048576), '1M');
assert.equal(page.adminTokens(8192), '8,192');
assert.equal(page.adminTokens(1000), '1,000');
// W4: fmtInt and fmtTokens agree at all boundaries and never emit 1000k / 1000.0k.
for (const [val, expected] of [[0, '0'], [8192, '8,192'], [10000, '10k'], [10001, '10k'], [999949, '999.9k'], [999950, '1M'], [999999, '1M'], [1000000, '1M'], [1000001, '1M'], [1048576, '1M'], [1500000, '1.5M'], [-999999, '-1M'], [-1000001, '-1M']]) {
  assert.equal(page.fmtInt(val), expected, `W4: fmtInt(${val})`);
  assert.equal(page.fmtTokens(val), expected, `W4: fmtTokens(${val})`);
}
assert.equal(page.adminProblem(int, '1e'), 'Enter a whole number from 0 to 100');
assert.equal(page.adminProblem(int, '5'), null);
assert.equal(page.adminProblem({ name: 'ctx_size', type: 'int', min: 1, max: 4294967295 }, 'x'), 'Enter a whole number of 1 or more', 'a u32 bound is "or more"');
assert.equal(page.adminProblem({ name: 'expert_cache_bias', type: 'number', min: 0, max: 2 }, 'x'), 'Enter a number from 0 to 2');
// Per-model sampling defaults: temperature 0 (greedy) and top_k 0 (off) are real
// values, while top_p strictly enforces (0, 1] via min_exclusive.
const temperature = { name: 'temperature', type: 'number', min: 0, max: 2 };
const topP = { name: 'top_p', type: 'number', min: 0, max: 1, min_exclusive: true };
const topK = { name: 'top_k', type: 'int', min: 0, max: 1000 };
assert.deepEqual(value(temperature, '0'), { ok: true, value: 0 }, 'temperature 0 is greedy, not omitted');
assert.deepEqual(value(temperature, '0.6'), { ok: true, value: 0.6 });
assert.deepEqual(value(temperature, '2'), { ok: true, value: 2 });
assert.equal(value(temperature, '2.01').ok, false);
assert.equal(value(temperature, '-0.1').ok, false);
assert.equal(value(topP, '0').ok, false, 'top_p 0 rejected: (0, 1]');
assert.equal(value(topP, '0.0').ok, false, 'top_p 0.0 rejected: (0, 1]');
assert.deepEqual(value(topP, '0.95'), { ok: true, value: 0.95 });
assert.deepEqual(value(topP, '1'), { ok: true, value: 1 });
assert.equal(value(topP, '1.01').ok, false);
assert.equal(page.adminProblem(topP, '0'), 'Enter a number above 0 and at most 1');
assert.deepEqual(value(topK, '0'), { ok: true, value: 0 }, 'top_k 0 is off, not omitted');
assert.deepEqual(value(topK, '40'), { ok: true, value: 40 });
assert.deepEqual(value(topK, '1000'), { ok: true, value: 1000 });
assert.equal(value(topK, '1001').ok, false);
assert.equal(value(topK, '1.5').ok, false);
assert.deepEqual(value(topK, ''), { ok: true, value: null }, 'empty clears the key back to the default');
assert.equal(page.adminFileText('8'), '8');
assert.equal(page.adminFileText('off'), 'off');
assert.equal(page.adminFileText(null), '');
assert.equal(page.adminFileText(false), 'false');
assert.equal(page.adminFileText(40), '40');
// A stored "off" equals the control's "off", so an unrelated Save never rewrites or deletes it.
const offKv = { ...settings, kv_quant: { file: 'off', locked: false } };
const changesKv = (texts, bad) => JSON.parse(JSON.stringify(page.adminChanges(specs, offKv, texts, bad)));
assert.deepEqual(changesKv({ kv_quant: 'off' }), { set: {}, bad: null });
assert.deepEqual(changesKv({ mtp: 'true', kv_quant: 'off' }), { set: { mtp: true }, bad: null }, 'changing another key leaves kv_quant alone');
// A number box holding half a number ("1e", "-") reads as empty; that is a bad value, not "remove the key".
assert.equal(page.adminControlValue(int, '', true).ok, false);
assert.deepEqual(changesKv({ ssd_prefetch: '' }, { ssd_prefetch: true }), { set: {}, bad: 'ssd_prefetch' });
assert.deepEqual(changesKv({ ssd_prefetch: '' }), { set: { ssd_prefetch: null }, bad: null }, 'a truly empty box still removes the key');
// "065536" is the saved 65536, not a change.
const ctxSpec = { name: 'ctx_size', type: 'int', min: 1, max: 4294967295 };
assert.deepEqual(JSON.parse(JSON.stringify(page.adminChanges([ctxSpec], { ctx_size: { file: 65536 } }, { ctx_size: '065536' }))), { set: {}, bad: null });

// Error text: the server's message, or a short line; never a page of HTML.
assert.equal(page.adminErrorText(new Error('400 {"error":{"message":"models_dir is not a folder"}}')), 'models_dir is not a folder');
assert.equal(page.adminErrorText(new Error('502 <html><body>Bad gateway</body></html>')), 'The server answered with error 502. Try again; if it repeats, check the server log.');
assert.equal(page.adminErrorText(new TypeError('Failed to fetch')), 'Cannot reach the server. Check that sushi is running.');
assert.equal(page.adminErrorText(new Error('500 ')), 'The server answered with error 500. Try again; if it repeats, check the server log.');
// The dashboard's rates come from the server's samples: exact between neighbours, zero across a gap or on the first.
const rates = (a, b, idx) => JSON.parse(JSON.stringify(page.historyRates(a, b, 7000, idx)));
assert.deepEqual(rates(null, [1000, 10, 5]), { gen: 0, pre: 0 });
assert.deepEqual(rates([1000, 10, 100], [3000, 50, 300]), { gen: 20, pre: 100 });
assert.deepEqual(rates([1000, 50, 300], [3000, 50, 300]), { gen: 0, pre: 0 });
assert.deepEqual(rates([1000, 10, 900], [3000, 10, 40]), { gen: 0, pre: 20 }, 'a prefill counter that fell is a new prefill');
assert.deepEqual(rates([1000, 10, 100], [9000, 500, 900]), { gen: 0, pre: 0 }, 'a gap is not averaged into a rate');
assert.deepEqual(rates([3000, 10, 100], [3000, 20, 200]), { gen: 0, pre: 0 });
// R3W-08b: reordered and missing history.fields indices.
assert.deepEqual(
  rates([1, 0, 0, 1, 1000, 100, 500], [1, 0, 0, 1, 3000, 300, 700], { t: 4, gen: 5, pre: 6 }),
  { gen: 100, pre: 100 },
  'historyRates respects reordered HIST column indices',
);
assert.deepEqual(
  rates([1000, 100], [3000, 300], { t: 0, gen: -1, pre: -1 }),
  { gen: 0, pre: 0 },
  'historyRates handles omitted gen/pre indices cleanly',
);

// Live prefill speed: chunked inflight_prefill_tokens jumps (e.g. 2048 tokens every ~5.5 s)
// must not spike to 2048/2s = 1024 tok/s on 2s sample boundaries or drop to 0 between chunks.
{
  const sessionRate = page.liveSessionPrefillRate([
    { phase: 'decode', prefill: { total: 1000, cache: 0, processed: 1000, time_ms: 1000 } },
    { phase: 'prefill', prefill: { total: 51619, cache: 0, processed: 26624, time_ms: 71500 } },
  ]);
  assert.ok(Math.abs(sessionRate - 26624 / 71.5) < 1e-6, `expected ~372.36 tok/s from s.prefill, got ${sessionRate}`);
  assert.equal(page.liveSessionPrefillRate([{ phase: 'prefill', prefill: { total: 5000, cache: 4096, processed: 4096, time_ms: 50 } }]), 0);
  assert.equal(page.liveSessionPrefillRate([]), 0);

  // History fallback when s.prefill is absent: integrate across the active prefill run, not one 2s step.
  let run = null;
  let prev = null;
  const idx = { t: 0, gen: 1, pre: 2, pref: 3 };
  const samples = [
    [0, 0, 0, 1],
    [2000, 0, 0, 1],
    [4000, 0, 0, 1],
    [6000, 0, 2048, 1],  // chunk 1 finished at ~5.5s: 2048 / 6.0s = 341.3, NOT 2048 / 2.0s = 1024
    [8000, 0, 2048, 1],  // between chunks: holds steady instead of dropping to 0
    [12000, 0, 4096, 1], // chunk 2 finished: 4096 / 12.0s = 341.3
  ];
  const outRates = [];
  for (const row of samples) {
    const step = page.historyRates(prev, row, 7000, idx);
    const tracked = page.nextPrefillRun(run, prev, row, step.pre, 7000, idx);
    run = tracked.run;
    outRates.push(tracked.rate);
    prev = row;
  }
  assert.ok(Math.abs(outRates[3] - 2048 / 6) < 1e-6, `chunk boundary must not spike to 1024; got ${outRates[3]}`);
  assert.ok(Math.abs(outRates[4] - 2048 / 6) < 1e-6, `between chunks must hold rate; got ${outRates[4]}`);
  assert.ok(Math.abs(outRates[5] - 4096 / 12) < 1e-6, `subsequent chunk averages whole prefill run; got ${outRates[5]}`);
  const ended = page.nextPrefillRun(run, prev, [14000, 10, 0, 0], 0, 7000, idx);
  assert.equal(ended.run, null);
  assert.equal(ended.rate, 0);

  // Adversarial edge cases: non-array sessions, subnormal time_ms overflowing one session to Infinity
  // must not poison valid sibling sessions, NaN/negative elapsed, and negative processed < cache.
  assert.equal(page.liveSessionPrefillRate(null), 0);
  assert.equal(page.liveSessionPrefillRate({}), 0, 'non-array sessions object must not throw');
  assert.equal(
    page.liveSessionPrefillRate([
      { phase: 'prefill', prefill: { processed: 1000, cache: 0, time_ms: 1e-320 } },
      { phase: 'prefill', prefill: { processed: 2000, cache: 0, time_ms: 2000 } },
    ]),
    1000,
    'one overflowing session must not poison valid sibling session rate',
  );
  assert.equal(
    page.liveSessionPrefillRate([
      { phase: 'prefill', prefill: { processed: NaN, cache: 0, time_ms: 1000 } },
      { phase: 'prefill', prefill: { processed: 500, cache: 0, time_ms: -10 } },
      { phase: 'prefill', prefill: { processed: 100, cache: 200, time_ms: 1000 } },
    ]),
    0,
  );
  const negElapsed = page.nextPrefillRun(run, [6000, 0, 2048, 1], [5000, 0, 4096, 1], 0, 7000, idx);
  assert.equal(negElapsed.rate, 0, 'negative elapsed time resets run safely without NaN/negative rate');
  const nanRow = page.nextPrefillRun(run, [6000, 0, 2048, 1], [NaN, 0, 4096, 1], 0, 7000, idx);
  assert.equal(nanRow.rate, 0, 'NaN timestamp resets run safely');

  // Decreasing summed gauge (concurrent prefill finishes/cancels while another continues, curPre > 0):
  // must re-anchor without dividing surviving curPre by one sample tick or biasing subsequent deltas.
  let cRun = null;
  let cPrev = null;
  const cSamples = [
    [0, 0, 20480, 1],
    [6000, 0, 22528, 2],
    [12000, 0, 24576, 2],
    [14000, 0, 20480, 1], // concurrent request finishes: gauge drops 24576 -> 20480, 0 new tokens
    [16000, 0, 20480, 1], // between chunks of surviving request
    [20000, 0, 22528, 1], // surviving request completes +2048 tokens across [14000..20000] = 6s
  ];
  const cRates = [];
  for (const row of cSamples) {
    const step = page.historyRates(cPrev, row, 7000, idx);
    const tracked = page.nextPrefillRun(cRun, cPrev, row, step.pre, 7000, idx);
    cRun = tracked.run;
    cRates.push(tracked.rate);
    cPrev = row;
  }
  const want = 2048 / 6;
  assert.ok(Math.abs(cRates[1] - want) < 1e-6, `expected ${want}, got ${cRates[1]}`);
  assert.ok(Math.abs(cRates[2] - want) < 1e-6, `expected ${want}, got ${cRates[2]}`);
  assert.ok(Math.abs(cRates[3] - want) < 1e-6, `decreasing gauge must not spike; got ${cRates[3]}`);
  assert.ok(Math.abs(cRates[4] - want) < 1e-6, `between chunks must preserve rate; got ${cRates[4]}`);
  assert.ok(Math.abs(cRates[5] - want) < 1e-6, `subsequent chunk must not be biased; got ${cRates[5]}`);
}

// R3W-02 & R3W-08a: SSE EOF flush and empty folderSentence guard.
vm.runInContext(main.slice(main.indexOf('function readSsePayloads('), main.indexOf('function prefixCacheMeter(')), page);
vm.runInContext(main.slice(main.indexOf('const folderSentence ='), main.indexOf('function folderError(')) + '\nthis.folderSentence = folderSentence;', page);
{
  const got = [];
  let buf = page.readSsePayloads('data: {"a":1}\n\ndata: {"b":2}\n', (p) => got.push(p), false);
  assert.deepEqual(got, ['{"a":1}'], 'incomplete trailing event stays buffered before EOF');
  buf = page.readSsePayloads(buf, (p) => got.push(p), true);
  assert.deepEqual(got, ['{"a":1}', '{"b":2}'], 'flush=true dispatches final SSE event lacking trailing blank line');
  assert.equal(buf, '');
  assert.equal(page.folderSentence(''), '');
  assert.equal(page.folderSentence(null), '');
  assert.equal(page.folderSentence('   '), '');
  assert.equal(page.folderSentence('permission denied'), 'Permission denied.');
  assert.equal(page.folderSentence('Already ended!'), 'Already ended!');
}

// A failure shown for an action goes when that action is tried again: one key of a Map or an object, or all of them.
const failedMap = new Map([['a', 'x'], ['b', 'y']]);
page.adminAttempt(failedMap, 'a');
assert.deepEqual([...failedMap], [['b', 'y']]);
page.adminAttempt(failedMap);
assert.equal(failedMap.size, 0);
const failedObj = { port: 'needs root', models_dir: 'not a folder' };
page.adminAttempt(failedObj, 'port');
assert.deepEqual(JSON.parse(JSON.stringify(failedObj)), { models_dir: 'not a folder' });
page.adminAttempt(failedObj);
assert.deepEqual(JSON.parse(JSON.stringify(failedObj)), {});
// A refusal note this session recorded goes once the server answers for the model: loaded, loading or failed (its own
// `error` is then the reason), wherever it was loaded. A model still listed unloaded keeps the note.
const loadFailures = new Map([['a', 'out of memory'], ['b', 'bad config'], ['c', 'x'], ['d', 'no room']].map(([id, message]) => [id, { message, seq: 1 }]));
assert.equal(page.forgetAnsweredLoads(loadFailures, [{ id: 'a', state: 'ready' }, { id: 'b', state: 'error' }, { id: 'c', state: 'loading' }, { id: 'd', state: 'unloaded' }], 2), true);
assert.deepEqual([...loadFailures].map(([id, note]) => [id, note.message]), [['d', 'no room']], 'a model the server lists unloaded keeps its refusal');
assert.equal(page.forgetAnsweredLoads(loadFailures, [{ id: 'd', state: 'unloaded' }], 2), false);
// An answer to a read sent before the note was written (seq 5 note, read 3 or 5) says nothing about it.
const noted = new Map([['a', { message: 'out of memory', seq: 5 }]]);
assert.equal(page.forgetAnsweredLoads(noted, [{ id: 'a', state: 'loading' }], 3), false);
assert.equal(page.forgetAnsweredLoads(noted, [{ id: 'a', state: 'loading' }], 5), false);
assert.equal(page.forgetAnsweredLoads(noted, [{ id: 'a', state: 'loading' }], 6), true);
// A Store is the newest answer: staleness is decided before ok or error, a failed read keeps the last good value, and
// text and value arrive together.
const storeChecks = (async () => {
  const store = new (vm.runInContext('Store', page))();
  const gate = () => { let go; const wait = new Promise((r) => { go = r; }); return { wait, go }; };
  const slow = gate();
  const older = store.read(async () => { await slow.wait; throw new Error('502 proxy reset'); });
  const newer = await store.read(async () => '{"v":1}');
  assert.deepEqual([newer.stale, newer.changed, store.value.v, store.text], [false, true, 1, '{"v":1}']);
  slow.go();
  const late = await older;
  assert.equal(late.stale, true, 'an older failed read is dropped');
  assert.equal(store.error, null, 'and sets no error');
  const failed = await store.read(async () => { throw new Error('500 boom'); });
  assert.deepEqual([failed.stale, failed.changed, store.value.v, store.error.message], [false, false, 1, '500 boom'], 'a failed read keeps the good value');
  const same = await store.read(async () => '{"v":1}');
  assert.deepEqual([same.changed, store.error], [false, null], 'the same text is no change and ends the error');
  const bad = await store.read(async () => 'not json');
  assert.deepEqual([bad.changed, store.value.v, store.text, bad.error.name === 'SyntaxError'], [false, 1, '{"v":1}', true], 'text that does not parse is kept nowhere');
  const none = await store.read(async () => null);
  assert.deepEqual([none.changed, store.value.v, store.error], [false, 1, null], 'a read with nothing to keep ends the error');
  const next = await store.read(async () => '{"v":2}');
  assert.deepEqual([next.previous.v, next.value.v], [1, 2]);
})();
// A refused Save names a setting or the form; the next Save and an edit of that value answer it, and it blocks nothing.
const form = () => ({ texts: {}, errors: {}, refused: {}, saveError: '' });
const shown = (P) => JSON.parse(JSON.stringify({ refused: P.refused, saveError: P.saveError, errors: P.errors }));
let P = form();
page.adminSaveRefused(P, 'ctx_size', 'too large');
page.adminSaveRefused(P, null, 'disk full');
assert.deepEqual(shown(P), { refused: { ctx_size: 'too large' }, saveError: 'disk full', errors: {} }, 'a refusal is no input error');
page.adminEdited(P, 'kv_quant');
assert.deepEqual(shown(P), { refused: { ctx_size: 'too large' }, saveError: '', errors: {} }, 'editing another value clears the form message only');
page.adminSaveRefused(P, null, 'disk full');
page.adminSaveStarted(P);
assert.deepEqual(shown(P), { refused: {}, saveError: '', errors: {} }, 'a new Save starts with no earlier refusal');
page.adminSaveRefused(P, 'ctx_size', 'too large');
page.adminEdited(P, 'ctx_size');
assert.deepEqual(shown(P), { refused: {}, saveError: '', errors: {} }, 'editing the refused value answers it');

// Compact is the default and the only other stored value that counts is "advanced".
assert.equal(page.uiModeOf(null), 'compact');
assert.equal(page.uiModeOf('garbage'), 'compact');
assert.equal(page.uiModeOf('advanced'), 'advanced');
assert.match(page.loadFailureText('Failed to load model: ExpertCacheTooSmall'), /Memory budget.*Weight budget.*--memory-budget-gb.*--weight-budget-gb/);
assert.match(page.loadFailureText('Failed to load model: SsdBudgetBelowResident'), /Weight budget.*Memory budget/);
assert.match(page.loadFailureText('Failed to load model: ConflictingBudgetSettings'), /weight_budget_gb.*ssd_budget_gb/);
assert.match(page.loadFailureText('Failed to load model: WeightBudgetExceedsMemoryBudget'), /Weight budget.*Memory budget/);
assert.match(page.loadFailureText('Failed to load model: OutOfMemory'), /Not enough memory/);
assert.equal(page.loadFailureText('out of memory: needs 61 GiB'), 'out of memory: needs 61 GiB', 'a message with words stays as the server wrote it');
assert.match(page.loadFailureText('Failed to load model: SomethingNew'), /SomethingNew.*server log/, 'an unknown tag keeps its name and points to the log');
// A refused load's message reaches the Models page, the toast and the chat whole, its lines shown as lines.
const refused = 'Not enough memory to load this model.\nIt needs 20.0 GB, and only 12.0 GB of RAM is free right now. Free about 8.0 GB more.\nTo load it:\n- Quit other apps or unload another model, then retry.\n- Last resort: --skip-mem-preflight skips this check; the load can then fail later or stall the Mac.';
const body = JSON.stringify({ error: { message: refused, type: 'out_of_memory', param: null, code: 503 } });
assert.equal(page.loadFailureText(page.adminErrorText(new Error(`503 ${body}`))), refused);
vm.runInContext(main.slice(main.indexOf('function refusalText('), main.indexOf('// A reply that breaks off')), page);
assert.equal(page.refusalText(503, refused), refused, 'a message with its own actions gets no generic one, and no cut');
// A refusal carries the actions for its own bound: a one-line 400 or 503 reaches the chat as the server wrote it.
for (const [status, msg] of [[503, 'The server is shutting down: start it again, then retry.'], [503, 'This request ran out of GPU memory while it ran and was stopped.'], [400, 'This image needs 5.0 GB of GPU memory to encode, and 2.9 GB is available.']]) {
  assert.equal(page.refusalText(status, msg), msg, `${status}: no generic action is added to a refusal`);
}
assert.equal(page.refusalText(503, 'no period'), 'no period.');
assert.match(page.refusalText(500, 'boom'), /^boom\. Retry; if it happens again, check the server log\.$/);
assert.match(page.refusalText(429, 'busy'), /^busy\. Wait a moment, then Retry\.$/);
for (const rule of ['.alert span', '.toast', '.chat-error span']) {
  assert.match(source, new RegExp(`\\${rule.replace(' ', ' ')}[^{]*\\{[^}]*white-space: pre-line`), `${rule} shows a message's lines`);
}
storeChecks.then(() => console.log('Web UI admin views: passed'), (e) => { console.error(e); process.exitCode = 1; });

// A save that would leave the context above the token budget lowers the context to the budget and says why.
{
  const within = (set, settings) => { const s = { ...set }; return { note: page.adminContextWithinBudget(s, settings), set: s }; };
  const both = within({ ctx_size: 8192, max_kv_tokens: 4096 }, {});
  assert.equal(both.set.ctx_size, 4096);
  assert.match(both.note, /lowered to 4,096 tokens/);
  const budgetCut = within({ max_kv_tokens: 4096 }, { ctx_size: { file: 8192 } });
  assert.equal(budgetCut.set.ctx_size, 4096, 'lowering the budget under a saved context lowers the context too');
  assert.equal(within({ ctx_size: 4096, max_kv_tokens: 4096 }, {}).note, null);
  assert.equal(within({ ctx_size: 8192 }, {}).note, null, 'no budget, no cap');
  assert.equal(within({ max_kv_tokens: null }, { ctx_size: { file: 8192 } }).note, null, 'clearing the budget clears the cap');
  assert.equal(within({ ctx_size: null, max_kv_tokens: 4096 }, {}).note, null, 'an auto context is held by the server');
  // A launch flag pins the context: the save never writes it, and says which flag holds it above the budget.
  const pinned = { ctx_size: { file: 131072, flag: '65536', locked: true, source: 'flag' }, max_kv_tokens: { file: null } };
  const locked = within({ max_kv_tokens: 4096 }, pinned);
  assert.equal('ctx_size' in locked.set, false, 'a save never writes a flag-locked ctx_size');
  assert.match(locked.note, /--ctx-size 65536 is above this model's max_kv_tokens 4096,/);
  const flagOnly = within({ max_kv_tokens: 4096 }, { ctx_size: { file: null, flag: '65536', locked: true, source: 'flag' } });
  assert.match(flagOnly.note, /--ctx-size 65536/, 'the flag is the context even when the file holds none');
  assert.equal('ctx_size' in flagOnly.set, false);
  assert.equal(within({ max_kv_tokens: 65536 }, pinned).note, null, 'a budget the flag fits is no note');
  assert.equal(within({ max_kv_tokens: null }, pinned).note, null, 'clearing the budget clears the cap');
  assert.match(both.note, /Total KV cache \(tokens\)/);
}

// Context, KV precision, total KV cache, and max concurrent requests sit grouped together outside More settings,
// with clear labels for max_kv_tokens, max_concurrent, and expert_cache_bias; global max_concurrent lives in
// Settings → Inference → Concurrency and unloaded models inherit it via defaultLabel.
{
  assert.match(source, /const CONTEXT_KEYS = \["ctx_size", "kv_quant", "max_kv_tokens", "max_concurrent"\];/);
  assert.match(source, /text: "Context & KV cache"/);
  assert.match(source, /max_kv_tokens:\s*\["Total KV cache \(tokens\)"/);
  assert.match(source, /max_concurrent:\s*\["Max concurrent requests"/);
  assert.match(source, /expert_cache_bias:\s*\["Expert cache bias"/);
  assert.match(source, /id="secInference"[\s\S]*id="effortCard"[\s\S]*id="concurrencyCard"[\s\S]*id="concurrentSet"[\s\S]*id="secServer"/);
  assert.doesNotMatch(source, /id="requestCard"[\s\S]*?id="concurrentSet"[\s\S]*?<\/section>/);
  assert.match(source, /if \(spec\.name === "max_concurrent"\)[\s\S]*A\.settings\?\.server\?\.max_concurrent/);
  // MCP server Global Settings control (auto-OFF default 0, non-colliding suggested port, --mcp-port flag lock,
  // plus Default workspace directory (`server.board.workspace_root`) with --mcp-root lock & ~/.sushi/workspace copy).
  assert.match(source, /id="portCard"[\s\S]*id="mcpCard"[\s\S]*id="mcpPortSet"[\s\S]*id="mcpWorkspaceRootSet"/);
  assert.match(source, /mcp_port:\s*"--mcp-port"/);
  assert.match(source, /workspace_root:\s*"--mcp-root"/);
  assert.match(source, /renderMcpPort\(s\.server\.mcp_port\)/);
  assert.match(source, /renderMcpWorkspaceRoot\(ws,\s*s\.server\.board\?\.mcp_root\)/);
  assert.match(source, /id:\s*"mcpPortToggle"/);
  assert.match(source, /id:\s*"mcpWorkspaceRoot"/);
  assert.match(source, /id:\s*"mcpWorkspaceSave"/);
  assert.match(source, /id:\s*"mcpWorkspaceReset"/);
  assert.match(source, /~\/\.sushi\/workspace/);
  assert.match(source, /const mcpSuggestedPort = \(p\) =>/);
  assert.match(source, /base === srvPort \? \(base === 65535 \? 12345 : base \+ 1\) : base/);
  // Output script suppression lives under Settings -> Advanced (`ban_script` / `--ban-script`).
  assert.match(source, /id="secAdvanced"[\s\S]*id="banScriptCard"[\s\S]*id="banScriptSet"/);
  assert.match(source, /ban_script:\s*"--ban-script"/);
  assert.match(source, /renderBanScript\(s\.server\.ban_script\)/);
  // SSD KV offload (`kv_offload` / `--kv-offload on|off`, default off) sits in the same Advanced section; the pool
  // size is never a setting (D97 sizes it).
  assert.match(source, /id="secAdvanced"[\s\S]*<section class="card adv" id="kvOffloadCard" hidden>\s*<div class="card-h">SSD KV offload <span [^>]+>Experimental<\/span><\/div>[\s\S]*id="kvOffloadSet"/);
  assert.match(source, /kv_offload:\s*"--kv-offload"/);
  assert.match(source, /renderKvOffload\(s\.server\.kv_offload\)/);
  assert.match(source, /KV_OFFLOAD_HELP = "\(Experimental\) /);
  assert.match(source, /KV_OFFLOAD_CHOICES = \[\[null, "Default \(Off\)"\], \["off", "Off"\], \["on", "On"\]\]/);
  assert.doesNotMatch(source, /kv_offload_ram_gb/);
}

// Pre-load eviction & donor-cede preview formatting (`adminLoadPreviewNote`).
{
  const note = (p, others) => page.adminLoadPreviewNote(p, others);
  // Fallback when server has no preview row.
  assert.equal(note(null, ['Model-A']), 'May unload Model-A to make room');
  assert.equal(note(null, []), '');
  // Already loaded / pure co-residence.
  assert.equal(note({ already_loaded: true, fits: true }, ['Model-A']), '');
  assert.equal(note({ already_loaded: false, fits: true, unload: [], cede: [] }, ['Model-A']), 'Co-resides alongside Model-A (no unload needed)');
  assert.equal(note({ already_loaded: false, fits: true, unload: [], cede: [] }, []), '');
  // Donor cede (idle only vs flushing parked prompt cache).
  assert.equal(
    note({ fits: true, unload: [], cede: [{ id: 'Model-A', bytes: 60 * GiB, idle_bytes: 60 * GiB, parked_bytes: 0, flushes_parked: false }] }, ['Model-A']),
    'Model-A will cede 60.0 GiB',
  );
  assert.equal(
    note({ fits: true, unload: [], cede: [{ id: 'Model-A', bytes: 60 * GiB, idle_bytes: 50 * GiB, parked_bytes: 10 * GiB, flushes_parked: true }] }, ['Model-A']),
    'Model-A will cede 60.0 GiB (flushing cached prompts)',
  );
  // Unload + surviving donor cede combined.
  assert.equal(
    note({ fits: true, unload: [{ id: 'Old-A' }], cede: [{ id: 'Keep-B', bytes: 20 * GiB, parked_bytes: 0 }] }, ['Old-A', 'Keep-B']),
    'Will unload Old-A · Keep-B will cede 20.0 GiB',
  );
  // Pinned blockers on count cap vs memory cap.
  assert.equal(
    note({ fits: false, reason: 'count_cap', pinned: ['Model-A'] }, ['Model-A']),
    'Cannot load now: active model limit reached (in use: Model-A)',
  );
  assert.equal(
    note({ fits: false, reason: 'memory_cap', pinned: ['Model-A', 'Model-B'] }, ['Model-A', 'Model-B']),
    'Cannot load now: not enough resident memory (in use: Model-A, Model-B)',
  );
  // SSD KV-offload disk refusal & spill preview notes.
  assert.match(note({ fits: true, kv_offload_ssd: { auto_capped: true, context_tokens: 16384, live_spill_bytes: 0 } }), /auto.cap/i);
  assert.match(
    note({
      fits: false,
      reason: 'insufficient_disk_space',
      kv_offload_ssd: {
        live_spill_bytes: 60 * GiB,
        avail_bytes: 26 * GiB,
        context_tokens: 1_000_000,
        max_concurrent: 4,
        max_fitting_context: 430_000,
        fits: false,
      },
    }, []),
    /Cannot load now: SSD KV offload needs 60\.0 GiB for 4×.*only 26\.0 GiB available.*max fitting ctx/,
  );
  assert.match(
    note({
      fits: true,
      unload: [],
      cede: [],
      kv_offload_ssd: {
        live_spill_bytes: 15 * GiB,
        avail_bytes: 96 * GiB,
        context_tokens: 1_000_000,
        max_concurrent: 1,
        max_fitting_context: 1_000_000,
        fits: true,
      },
    }, []),
    /SSD KV offload: up to 15\.0 GiB \(1×.*96\.0 GiB free\)/,
  );
}

// Live SSD KV-offload estimator in SushiModels (`estimateKvOffloadSsd` + Context domain summary).
{
  const SM = require('../src/webui/js/models.js');
  const m = {
    id: 'qwen4',
    context_length: 1_000_000,
    defaults: { kv_quant: '8', max_concurrent: 1, mtp: true },
    settings: {},
    kv_offload: {
      supported: true,
      bytes_per_token: { '16': 20480, '8': 13654, '6': 10240, '4': 5852 },
      mtp_bytes_per_token: 2048,
      slab_bytes: 1 * GiB,
    },
  };
  const srvOff = { kv_offload: { file: 'off', default: 'off', locked: false, avail_bytes: 26 * GiB } };
  const srvOn = { kv_offload: { file: 'on', default: 'off', locked: false, avail_bytes: 26 * GiB } };
  assert.equal(SM.estimateKvOffloadSsd(m, {}, srvOff), null);
  const locked = SM.estimateKvOffloadSsd(m, { ctx_size: '1000000', max_concurrent: '1' },
    { ...srvOn, max_concurrent: { locked: true, flag: 4 } });
  assert.equal(locked.maxConcurrent, 4);
  assert.equal(locked.fits, false);
  // Small context stays inside 1 GiB RAM slab pool -> 0 live spill.
  const ramFit = SM.estimateKvOffloadSsd(m, { ctx_size: '16384', max_concurrent: '1' }, srvOn);
  assert.equal(ramFit.liveSpillBytes, 0);
  assert.equal(ramFit.fits, true);
  // 4 x 1M @ kv8 + MTP -> ~58.5 GiB > 26 GiB available -> refuses & computes maxCtx.
  const overflow = SM.estimateKvOffloadSsd(m, { ctx_size: '1000000', max_concurrent: '4' }, srvOn);
  assert.equal(overflow.fits, false);
  assert.ok(overflow.liveSpillBytes > 55 * GiB);
  assert.ok(overflow.maxCtx > 350_000 && overflow.maxCtx < 500_000);
  const auto = SM.estimateKvOffloadSsd(m, { max_concurrent: '4' }, srvOn);
  assert.equal(auto.fits, true);
  assert.equal(auto.autoCapped, true);
  assert.equal(auto.contextTokens, overflow.maxCtx);
  assert.ok(auto.liveSpillBytes <= auto.availBytes);
  assert.match(SM.partitionDomains(m, [{ name: 'ctx_size' }], { draftTexts: { max_concurrent: '4' }, serverSettings: srvOn })[0].summary, /auto.cap/i);
  const tiny = SM.estimateKvOffloadSsd({ ...m, kv_offload: { ...m.kv_offload, slab_bytes: 0 } }, {},
    { kv_offload: { ...srvOn.kv_offload, avail_bytes: 4096 + 255 * auto.bytesPerToken } });
  assert.equal(tiny.fits, false);
  // Narrowing to kv4 + disabling MTP drops bytes/tok sharply.
  const kv4NoMtp = SM.estimateKvOffloadSsd(m, { ctx_size: '1000000', kv_quant: '4', mtp: 'false', max_concurrent: '4' }, srvOn);
  assert.ok(kv4NoMtp.liveSpillBytes < 25 * GiB);
  assert.equal(kv4NoMtp.fits, true);
}

// Download parallel connections helper: exact integers in 1..16, default fallback 2.
{
  assert.equal(page.downloadConnectionsValue(2), 2);
  assert.equal(page.downloadConnectionsValue(1), 1);
  assert.equal(page.downloadConnectionsValue(16), 16);
  assert.equal(page.downloadConnectionsValue('4'), 4);
  assert.equal(page.downloadConnectionsValue(' 8 '), 8);
  assert.equal(page.downloadConnectionsValue(0), 2);
  assert.equal(page.downloadConnectionsValue(17), 2);
  assert.equal(page.downloadConnectionsValue(-1), 2);
  assert.equal(page.downloadConnectionsValue(2.5), 2);
  assert.equal(page.downloadConnectionsValue('abc'), 2);
  assert.equal(page.downloadConnectionsValue(null), 2);
  assert.equal(page.downloadConnectionsValue(undefined), 2);
  assert.ok(Number.isNaN(page.downloadConnectionsValue('0', 1, 16, NaN)));
}

// Mistral 5 thinking-effort family wiring (`mistral5` and `mistral_large5` alias).
{
  const m5 = {
    reasoning_efforts: ['low', 'high', 'max'],
    reasoning_effort_budgets: { low: 1024 },
    default_reasoning_effort: 'high',
    meta: { architecture: 'mistral5' },
  };
  assert.deepEqual(JSON.parse(JSON.stringify(page.effortSummary(m5))), {
    text: 'Thinking: high by default · low 1024 tokens',
    family: 'mistral5',
  });
  const m5Large = { ...m5, meta: { architecture: 'mistral_large5' }, reasoning_effort_budgets: {} };
  assert.deepEqual(JSON.parse(JSON.stringify(page.effortSummary(m5Large))), {
    text: 'Thinking: high by default · no token caps',
    family: 'mistral5',
  });
  assert.equal(
    page.effortTemplateText('mistral5', 'high'),
    '[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]',
  );
  const fam = {
    family: 'mistral5',
    sends: { kind: 'word', choices: ['low', 'high', 'max'] },
    off_offerable: false,
    default: { locked: false, value: 'high' },
    rows: [
      { word: 'off', builtin: { offered: false, sends: null, cap: null, fold_to: null } },
      { word: 'low', builtin: { offered: true, sends: 'low', cap: null, fold_to: null } },
      { word: 'high', builtin: { offered: true, sends: 'high', cap: null, fold_to: null } },
      { word: 'max', builtin: { offered: true, sends: 'max', cap: null, fold_to: null } },
    ],
  };
  assert.match(page.effortRowProblem(fam, 'low', { offered: true, own: true, sends: 'medium', cap: '' }, 'high'), /Mistral 5 takes low, high, max/);
  assert.match(page.effortRowProblem(fam, 'off', { offered: true, own: true, sends: '', cap: '' }, 'high'), /no thinking-off switch/);
  const m5WithNullRows = {
    ...fam,
    rows: [
      ...fam.rows,
      { word: 'medium', builtin: { offered: false, sends: null, cap: null, fold_to: null }, value: { offered: false, sends_kind: 'word' } },
      { word: 'xhigh', builtin: { offered: false, sends: null, cap: null, fold_to: null }, value: { offered: false, sends_kind: 'word' } },
    ],
  };
  assert.equal(page.effortRowProblem(m5WithNullRows, 'medium', { offered: false, own: false, sends: '', cap: '' }, 'high'), null);
  assert.match(page.effortRowProblem(m5WithNullRows, 'medium', { offered: true, own: true, sends: '', cap: '' }, 'high'), /Sends: choose a value \(low, high, max\)/);
  assert.equal(page.effortRowProblem(m5WithNullRows, 'medium', { offered: true, own: true, sends: 'high', cap: '' }, 'high'), null);
  assert.equal(page.effortRowProblem(m5WithNullRows, 'xhigh', { offered: true, own: true, sends: '', cap: '' }, 'high'), 'Sends: choose a value (low, high, max).');
  const nullDrafts = Object.fromEntries(['off', 'low', 'medium', 'high', 'xhigh', 'max'].map((w) => [w, { offered: w === 'medium' || w === 'high', own: w === 'medium' || w === 'high', sends: '', cap: '' }]));
  assert.deepEqual(JSON.parse(JSON.stringify(page.effortPreview(m5WithNullRows, 'medium', nullDrafts))), {
    head: 'medium needs a Sends value before it can be offered.',
    text: '',
  });
}

// Hy4.1-Flash thinking-effort family wiring (`hy_v4_flash`).
{
  const hy4 = {
    reasoning_efforts: ['off', 'low', 'medium', 'high', 'xhigh', 'max'],
    reasoning_effort_budgets: { low: 2048, medium: 16384 },
    default_reasoning_effort: 'high',
    meta: { architecture: 'hy_v4_flash' },
  };
  assert.deepEqual(JSON.parse(JSON.stringify(page.effortSummary(hy4))), {
    text: 'Thinking: high by default · low 2048 / medium 16384 tokens',
    family: 'hy_v4_flash',
  });
  assert.equal(
    page.effortTemplateText('hy_v4_flash', 'high'),
    '<｜reasoning_mode:opensource｜>reasoning_effort:high',
  );
  const fam = {
    family: 'hy_v4_flash',
    sends: { kind: 'word', choices: ['high'] },
    off_offerable: true,
    default: { locked: false, value: 'high' },
    rows: [
      { word: 'off', builtin: { offered: true, sends: null, cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'low', builtin: { offered: true, sends: 'high', cap: 2048, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'medium', builtin: { offered: true, sends: 'high', cap: 16384, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'high', builtin: { offered: true, sends: 'high', cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'xhigh', builtin: { offered: true, sends: 'high', cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'max', builtin: { offered: true, sends: 'high', cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
    ],
  };
  assert.match(page.effortRowProblem(fam, 'low', { offered: true, own: true, sends: 'max', cap: '' }, 'high'), /Hy4\.1 Flash takes high/);
  assert.doesNotMatch(page.effortRowProblem(fam, 'low', { offered: true, own: true, sends: 'max', cap: '' }, 'high'), /undefined/);
  assert.equal(page.effortRowProblem(fam, 'low', { offered: true, own: true, sends: 'high', cap: '' }, 'high'), null);
  assert.equal(page.effortRowProblem(fam, 'off', { offered: true, own: true, sends: '', cap: '' }, 'high'), null);
  const drafts = Object.fromEntries(fam.rows.map((r) => [r.word, { offered: true, own: false, sends: '', cap: '' }]));
  assert.deepEqual(JSON.parse(JSON.stringify(page.effortPreview(fam, 'low', drafts))), {
    head: 'low sends "high"; cap 2048, then the thought is closed.',
    text: '<｜reasoning_mode:opensource｜>reasoning_effort:high',
  });
  assert.deepEqual(JSON.parse(JSON.stringify(page.effortPreview(fam, 'off', drafts))), {
    head: 'off: thinking is off; the template closes the thought before the reply.',
    text: '',
  });
}

// Qwen3.8FN (`qwen4_exp`) vs Qwen4 (`qwen4_moe`) thinking-effort family labels.
{
  const q38 = {
    family: 'qwen4_exp',
    sends: { kind: 'word', choices: ['low', 'medium', 'xhigh'] },
    off_offerable: true,
    default: { locked: false, value: 'medium' },
    rows: [
      { word: 'off', builtin: { offered: true, sends: null, cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'low', builtin: { offered: true, sends: 'low', cap: 2048, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'medium', builtin: { offered: true, sends: 'medium', cap: 8192, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'high', builtin: { offered: false, sends: 'xhigh', cap: null, fold_to: 'xhigh' }, value: { offered: false, sends_kind: 'word' } },
      { word: 'xhigh', builtin: { offered: true, sends: 'xhigh', cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'max', builtin: { offered: false, sends: 'xhigh', cap: null, fold_to: 'xhigh' }, value: { offered: false, sends_kind: 'word' } },
    ],
  };
  const q4 = {
    family: 'qwen4_moe',
    sends: { kind: 'word', choices: ['low', 'high', 'xhigh'] },
    off_offerable: true,
    default: { locked: false, value: 'high' },
    rows: [
      { word: 'off', builtin: { offered: true, sends: null, cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'low', builtin: { offered: true, sends: 'low', cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'medium', builtin: { offered: false, sends: 'high', cap: null, fold_to: 'high' }, value: { offered: false, sends_kind: 'word' } },
      { word: 'high', builtin: { offered: true, sends: 'high', cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'xhigh', builtin: { offered: true, sends: 'xhigh', cap: null, fold_to: null }, value: { offered: true, sends_kind: 'word' } },
      { word: 'max', builtin: { offered: false, sends: 'xhigh', cap: null, fold_to: 'xhigh' }, value: { offered: false, sends_kind: 'word' } },
    ],
  };
  assert.match(page.effortRowProblem(q38, 'high', { offered: true, own: true, sends: 'high', cap: '' }, 'medium'), /Qwen3\.8FN takes low, medium, xhigh/);
  assert.match(page.effortRowProblem(q4, 'medium', { offered: true, own: true, sends: 'medium', cap: '' }, 'high'), /Qwen4 takes low, high, xhigh/);
  const q38Drafts = Object.fromEntries(q38.rows.map((r) => [r.word, { offered: true, own: false, sends: '', cap: '' }]));
  const q4Drafts = Object.fromEntries(q4.rows.map((r) => [r.word, { offered: true, own: false, sends: '', cap: '' }]));
  assert.match(page.effortPreview(q38, 'high', q38Drafts).head, /^Qwen3\.8FN has no high level, so high uses xhigh/);
  assert.match(page.effortPreview(q4, 'medium', q4Drafts).head, /^Qwen4 has no medium level, so medium uses high/);
  assert.equal(page.effortTemplateText('qwen4_moe', 'high'), 'Reasoning effort is set to high.');
}

// Dynamic vision tower (`vision_dynamic`) boolean control value and change diffing.
{
  const visionDynamic = { name: 'vision_dynamic', type: 'bool' };
  assert.deepEqual(value(visionDynamic, 'true'), { ok: true, value: true });
  assert.deepEqual(value(visionDynamic, 'false'), { ok: true, value: false });
  assert.deepEqual(value(visionDynamic, ''), { ok: true, value: null });
  assert.equal(value(visionDynamic, 'dynamic').ok, false);
  assert.deepEqual(
    JSON.parse(JSON.stringify(page.adminChanges([visionDynamic], { vision_dynamic: { file: null, locked: false } }, { vision_dynamic: 'true' }))),
    { set: { vision_dynamic: true }, bad: null },
  );
  assert.deepEqual(
    JSON.parse(JSON.stringify(page.adminChanges([visionDynamic], { vision_dynamic: { file: true, locked: false } }, { vision_dynamic: '' }))),
    { set: { vision_dynamic: null }, bad: null },
  );
  assert.deepEqual(
    JSON.parse(JSON.stringify(page.adminChanges([visionDynamic], { vision_dynamic: { file: null, locked: true, flag: '--vision-dynamic' } }, { vision_dynamic: 'false' }))),
    { set: {}, bad: null },
    'launch-locked --vision-dynamic is skipped on save',
  );
}
