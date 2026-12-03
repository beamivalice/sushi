// sushi-test: tier=hermetic needs=node,playwright
// The chat page's SSD prefix-cache meter and the dashboard's write-counter card, driven through the page's own
// functions without a browser or model.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const source = assembleWebuiHtml();
const script = source.match(/<script>([\s\S]*?)<\/script>/)[1];
const start = script.indexOf('function prefixCacheMeter(');
const slice = script.slice(start, script.indexOf('function loadVersion(', start));

const nodes = {};
const node = (id) => (nodes[id] ??= { id, hidden: false, textContent: '', style: {}, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; } });
const GiB = 1024 ** 3;
let reads = 0, lastPath = '';
let props = {};
const timers = [];
const page = vm.createContext({
  $: node,
  apiJson: async (path) => { reads += 1; lastPath = path; return props; },
  setTimeout: (fn, ms) => timers.push([fn, ms]),
});
vm.runInContext(slice, page);

// Tier off: no budget, nothing to show.
assert.equal(page.prefixCacheMeter({ disk_bytes: 0, disk_used_bytes: 0 }), null);
assert.equal(page.prefixCacheMeter(undefined), null);
page.renderPrefixCache({ disk_bytes: 0 });
assert.equal(node('prefixCacheSection').hidden, true, 'hidden while the SSD tier is off');

// Tier on: the bar is used / budget and the text names both in GB.
page.renderPrefixCache({ disk_bytes: 20 * GiB, disk_used_bytes: 5 * GiB, disk_entries: 3 });
assert.equal(node('prefixCacheSection').hidden, false);
assert.equal(node('prefixCacheBar').style.width, '25%');
assert.equal(node('prefixCacheUsage').textContent, '5.00 / 20.0 GiB');
assert.equal(node('prefixCacheEntries').textContent, '3 entries');
assert.equal(node('prefixCacheMeter').attrs['aria-valuenow'], '25');
assert.equal(page.cacheVolumeText({ name: 'ExternalSSD', free_bytes: 7 * GiB, total_bytes: 10 * GiB }), 'ExternalSSD · 7.00 GiB free (70%)');
assert.match(page.cacheVolumeText({ name: 'ExternalSSD', free_bytes: 9 * GiB, total_bytes: 100 * GiB }), /less than 10% free/);
assert.match(page.cacheVolumeText({ name: 'ExternalSSD', free_bytes: 4 * GiB, total_bytes: 100 * GiB }), /almost full: free some disk space/);
assert.equal(page.cacheVolumeText({ path: '/Volumes/ExternalSSD/cache' }), 'Cache disk not found');
page.renderPrefixCache({ disk_bytes: 20 * GiB, disk_used_bytes: 1, disk_entries: 1 });
assert.equal(node('prefixCacheEntries').textContent, '1 entry');

// An over-full read never draws past the track; a tier that turns off hides the meter again.
assert.equal(page.prefixCacheMeter({ disk_bytes: 2 * GiB, disk_used_bytes: 3 * GiB }).percent, 100);
page.renderPrefixCache({ disk_bytes: 0 });
assert.equal(node('prefixCacheSection').hidden, true);

// The meter is the chat model's: its read names the model, and with none chosen nothing is read.
node('modelSelect').value = '';
page.readPrefixCache();
assert.equal(reads, 0, 'no chat model, no read');
assert.equal(node('prefixCacheSection').hidden, true);
node('modelSelect').value = 'Chat A/1';
// Each turn reads /props at once and again after the server's flush.
props = { settings: { prefix_cache: { disk_bytes: 10 * GiB, disk_used_bytes: 2 * GiB, disk_entries: 2 } } };
page.refreshPrefixCache();
assert.equal(reads, 1);
assert.equal(lastPath, '/props?model=Chat%20A%2F1', 'the chat model\'s own /props');
assert.equal(timers.length, 1);
assert.ok(timers[0][1] >= 1000);
timers[0][0]();
assert.equal(reads, 2);
// apiJson resolves on a microtask; the render lands after it.
Promise.resolve().then(() => Promise.resolve()).then(async () => {
  assert.equal(node('prefixCacheUsage').textContent, '2.00 / 10.0 GiB');
  // An older read that answers after a newer one is dropped: the meter shows the latest answer.
  const held = [];
  page.apiJson = () => new Promise((resolve) => held.push(resolve));
  const older = page.readPrefixCache(), newer = page.readPrefixCache();
  held[1]({ settings: {} });
  await newer;
  held[0]({ settings: { prefix_cache: { disk_bytes: 10 * GiB, disk_used_bytes: 9 * GiB, disk_entries: 9 } } });
  await older;
  assert.equal(node('prefixCacheSection').hidden, true, 'a late older answer does not bring the meter back');
  console.log('Web UI prefix-cache meter: passed');
});

// The dashboard card: the rate since the previous poll and the bytes written per byte on disk.
const dash = source.match(/<script id="dashboardScript">([\s\S]*?)<\/script>/)[1];
const writesStart = dash.indexOf('function prefixWrites(');
const writes = vm.createContext({});
vm.runInContext(dash.slice(writesStart, dash.indexOf('function push(', writesStart)) + '\nthis.prefixWrites = prefixWrites;', writes);
const counters = (kv, extra = {}) => ({ written_bytes: { kv, ssm: 0, qsa: 0, spec: 0, ring: 0, meta: 0, ...extra }, failed_bytes: 7 });

assert.equal(writes.prefixWrites(undefined, null, 0, 0), null, 'a server without the counters reports none');
const first = writes.prefixWrites(counters(8 * GiB, { qsa: 2 * GiB }), null, 10_000, 5 * GiB);
assert.equal(first.total, 10 * GiB);
assert.equal(first.rate, null, 'no rate on the first poll');
assert.equal(first.amplification, 2, 'written over what is on disk');
assert.equal(first.failed, 7);
assert.equal(writes.prefixWrites(counters(1), null, 0, 0).amplification, null, 'nothing on disk, no ratio');

const second = writes.prefixWrites(counters(8 * GiB + 100, { qsa: 2 * GiB + 300 }), first, 12_000, 5 * GiB);
assert.equal(second.rate, 200, 'bytes per second between the two polls');
assert.equal(writes.prefixWrites(counters(5), second, 14_000, 0).rate, null, 'a restarted server counts from zero: no negative rate');
assert.equal(writes.prefixWrites(counters(8 * GiB + 100, { qsa: 2 * GiB + 300 }), second, 14_000, 0).rate, 0, 'idle writes nothing');
console.log('Web UI prefix-cache writes: passed');
