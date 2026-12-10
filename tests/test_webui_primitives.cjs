// sushi-test: tier=hermetic needs=node
// Pure-Node headless contract tests for `src/webui/js/primitives.js` (`window.SushiUI`).
// Verifies every primitive's DOM structure, `data-*` state attributes, ARIA roles/attributes,
// keyboard navigation, group mutual exclusion, async busy guard, keyed DataTable preservation,
// deterministic PixelAvatar SVG output, and ToastBanner behavior with ZERO browser required.
'use strict';

const vm = require('node:vm');
const assert = require('node:assert/strict');
const { assembleWebuiHtml } = require('./lib/webui_html.cjs');
const { createMiniDocument } = require('./lib/mini_dom.cjs');

const html = assembleWebuiHtml();
const match = html.match(/<script id="primitivesScript">([\s\S]*?)<\/script>/);
assert.ok(match, 'assembled HTML must contain <script id="primitivesScript">');

function loadPrimitives() {
  const document = createMiniDocument('<div id="toastHost"></div>');
  const timers = [];
  const win = {
    document,
    setTimeout(fn, ms) {
      const id = timers.length + 1;
      timers.push({ id, fn, ms, cleared: false });
      return id;
    },
    clearTimeout(id) {
      const t = timers.find((x) => x.id === id);
      if (t) t.cleared = true;
    },
  };
  win.window = win;
  const ctx = vm.createContext(win);
  vm.runInContext(match[1], ctx);
  assert.ok(ctx.SushiUI, 'primitivesScript must export window.SushiUI');
  return { UI: ctx.SushiUI, document, timers };
}

async function main() {
  const { UI, document } = loadPrimitives();

  // 1. Base DOM helpers & idempotent patchers
  {
    const node = UI.el('div', { id: 'box', class: 'a', dataset: { state: 'idle' }, text: 'hello' });
    assert.equal(node.id, 'box');
    assert.equal(node.className, 'a');
    assert.equal(node.dataset.state, 'idle');
    assert.equal(node.textContent, 'hello');
    UI.patchText(node, 'world');
    assert.equal(node.textContent, 'world');
    UI.patchHidden(node, true);
    assert.equal(node.hidden, true);
    UI.patchAttr(node, 'aria-live', 'polite');
    assert.equal(node.getAttribute('aria-live'), 'polite');
    UI.patchAttr(node, 'aria-live', null);
    assert.equal(node.hasAttribute('aria-live'), false);
    UI.patchData(node, 'state', null);
    assert.equal(node.dataset.state, undefined);
  }

  // 2. CollapsiblePane: mutual exclusion group + ARIA + Escape + focus return
  {
    const paneA = UI.el('section', { id: 'paneA', hidden: true });
    const trigA = UI.el('button', { id: 'trigA', type: 'button', text: 'A' });
    const closeA = UI.el('button', { id: 'closeA', type: 'button', text: 'Close' });
    const paneB = UI.el('section', { id: 'paneB', hidden: true });
    const trigB = UI.el('button', { id: 'trigB', type: 'button', text: 'B' });
    document.body.append(trigA, paneA, closeA, trigB, paneB);

    const toggles = [];
    const ctrlA = UI.CollapsiblePane.bind(paneA, trigA, {
      id: 'paneA',
      group: 'top',
      closeTriggers: [closeA],
      onToggle: (open, meta) => toggles.push(['A', open, meta.reason]),
    });
    const ctrlB = UI.CollapsiblePane.bind(paneB, trigB, {
      id: 'paneB',
      group: 'top',
      onToggle: (open, meta) => toggles.push(['B', open, meta.reason]),
    });

    assert.equal(paneA.dataset.ui, 'collapsible-pane');
    assert.equal(paneA.dataset.state, 'closed');
    assert.equal(paneA.hidden, true);
    assert.equal(trigA.getAttribute('aria-expanded'), 'false');
    assert.equal(trigA.getAttribute('aria-controls'), 'paneA');

    // Opening A sets open state & aria-expanded
    trigA.click();
    assert.equal(ctrlA.isOpen(), true);
    assert.equal(paneA.hidden, false);
    assert.equal(paneA.dataset.state, 'open');
    assert.equal(trigA.getAttribute('aria-expanded'), 'true');
    assert.equal(trigA.dataset.state, 'open');

    // Opening B in the same group closes A synchronously
    trigB.click();
    assert.equal(ctrlA.isOpen(), false);
    assert.equal(paneA.hidden, true);
    assert.equal(paneA.dataset.state, 'closed');
    assert.equal(trigA.getAttribute('aria-expanded'), 'false');
    assert.equal(ctrlB.isOpen(), true);
    assert.equal(paneB.hidden, false);
    assert.equal(trigB.getAttribute('aria-expanded'), 'true');

    // Escape closes B and returns focus to trigB
    paneB.dispatchEvent({ type: 'keydown', key: 'Escape' });
    assert.equal(ctrlB.isOpen(), false);
    assert.equal(paneB.hidden, true);
    assert.equal(document.activeElement, trigB);

    // Close button closes A and focuses trigA
    ctrlA.open();
    closeA.click();
    assert.equal(ctrlA.isOpen(), false);
    assert.equal(document.activeElement, trigA);

    // closeGroup closes all open peers
    ctrlB.open();
    UI.CollapsiblePane.closeGroup('top');
    assert.equal(ctrlB.isOpen(), false);
    assert.ok(toggles.some(([id, open, r]) => id === 'A' && open === false && r === 'group'));
    ctrlA.destroy();
    ctrlB.destroy();
  }

  // 3. SegmentedControl: radiogroup + keyboard navigation + locked guard
  {
    const changes = [];
    const seg = UI.SegmentedControl.create({
      id: 'accessSeg',
      label: 'Access mode',
      mode: 'radiogroup',
      value: 'read_only',
      options: [
        { value: 'read_only', label: 'Read-only' },
        { value: 'full_access', label: 'Full-access' },
      ],
      onChange: (next, prev) => changes.push([prev, next]),
    });
    document.body.appendChild(seg.el);

    assert.equal(seg.el.dataset.ui, 'segmented-control');
    assert.equal(seg.el.getAttribute('role'), 'radiogroup');
    assert.equal(seg.el.dataset.value, 'read_only');
    const btns = seg.el.querySelectorAll('button');
    assert.equal(btns.length, 2);
    assert.equal(btns[0].getAttribute('role'), 'radio');
    assert.equal(btns[0].getAttribute('aria-checked'), 'true');
    assert.equal(btns[0].getAttribute('aria-pressed'), null, 'role="radio" must not set aria-pressed');
    assert.equal(btns[1].getAttribute('aria-checked'), 'false');
    assert.equal(btns[1].getAttribute('aria-pressed'), null, 'role="radio" must not set aria-pressed');

    // Click second option
    btns[1].click();
    assert.equal(seg.getValue(), 'full_access');
    assert.equal(seg.el.dataset.value, 'full_access');
    assert.equal(btns[0].getAttribute('aria-checked'), 'false');
    assert.equal(btns[1].getAttribute('aria-checked'), 'true');
    assert.deepEqual(changes, [['read_only', 'full_access']]);

    // ArrowLeft wraps back to first option & focuses it
    seg.el.dispatchEvent({ type: 'keydown', key: 'ArrowLeft' });
    assert.equal(seg.getValue(), 'read_only');
    assert.equal(document.activeElement, btns[0]);

    // Locked prevents changes
    seg.setLocked(true);
    assert.equal(seg.el.dataset.locked, 'true');
    btns[1].click();
    assert.equal(seg.getValue(), 'read_only');
    seg.destroy();
  }

  // 4. StatusPill: semantic tones, dots, dynamic update
  {
    const pill = UI.StatusPill.create({ label: 'working', tone: 'ok', dot: 'ok', mono: true });
    assert.equal(pill.el.dataset.ui, 'status-pill');
    assert.equal(pill.el.dataset.tone, 'ok');
    assert.equal(pill.el.dataset.dot, 'ok');
    assert.equal(pill.el.querySelector('.ui-pill-label').textContent, 'working');

    pill.update({ label: 'paused', tone: 'warn', dot: 'warn' });
    assert.equal(pill.el.dataset.tone, 'warn');
    assert.equal(pill.el.dataset.dot, 'warn');
    assert.equal(pill.el.querySelector('.ui-pill-label').textContent, 'paused');
    assert.equal(pill.el.classList.contains('tone-warn'), true);
    assert.equal(pill.el.classList.contains('tone-ok'), false);
  }

  // 5. MeterBar: threshold escalation ok -> warn -> err + ARIA sync
  {
    const meter = UI.MeterBar.create({
      label: 'Context usage',
      value: 42000,
      max: 128000,
      thresholds: { warn: 75, err: 90 },
      captionLeft: '42k / 128k',
    });
    assert.equal(meter.el.dataset.ui, 'meter-bar');
    assert.equal(meter.el.dataset.pct, '33');
    assert.equal(meter.el.dataset.tone, 'ok');
    const track = meter.el.querySelector('.ui-meter-track');
    const fill = meter.el.querySelector('.ui-meter-fill');
    assert.equal(track.getAttribute('aria-valuenow'), '33');
    assert.equal(fill.style.width, '33%');

    meter.update({ value: 100000 });
    assert.equal(meter.el.dataset.pct, '78');
    assert.equal(meter.el.dataset.tone, 'warn');
    assert.equal(track.getAttribute('aria-valuenow'), '78');

    meter.update({ value: 118000 });
    assert.equal(meter.el.dataset.pct, '92');
    assert.equal(meter.el.dataset.tone, 'err');
    assert.equal(fill.style.width, '92%');
  }

  // 6. ActionButton: async busy guard, double-click prevention, rejection recovery
  {
    let calls = 0;
    let release;
    const btn = UI.ActionButton.create({
      label: 'Compact',
      variant: 'primary',
      action: 'compact',
      onClick: () => { calls += 1; },
    });
    assert.equal(btn.el.dataset.ui, 'action-button');
    assert.equal(btn.el.dataset.busy, 'false');

    const p = btn.run('Compacting…', () => new Promise((r) => { release = r; }));
    assert.equal(btn.el.disabled, true);
    assert.equal(btn.el.getAttribute('aria-busy'), 'true');
    assert.equal(btn.el.dataset.busy, 'true');
    assert.equal(btn.el.querySelector('.ui-btn-label').textContent, 'Compacting…');

    // Second click & re-entrant run are blocked while busy
    btn.el.click();
    const skipped = await btn.run('Again', () => { calls += 99; });
    assert.equal(skipped, undefined);
    assert.equal(calls, 0);

    release('ok');
    assert.equal(await p, 'ok');
    assert.equal(btn.el.disabled, false);
    assert.equal(btn.el.getAttribute('aria-busy'), null);
    assert.equal(btn.el.dataset.busy, 'false');
    assert.equal(btn.el.querySelector('.ui-btn-label').textContent, 'Compact');

    // Rejection still deterministically clears busy state
    await assert.rejects(() => btn.run('Failing…', async () => { throw new Error('boom'); }), /boom/);
    assert.equal(btn.el.disabled, false);
    assert.equal(btn.el.dataset.busy, 'false');
    assert.equal(btn.el.querySelector('.ui-btn-label').textContent, 'Compact');
  }

  // 7. FieldRow: stack/row layout, live error -> aria-invalid, dirty/locked flags
  {
    const inp = UI.el('input', { id: 'compactIn', type: 'number', value: '90' });
    const row = UI.FieldRow.create({ name: 'compact_at', label: 'Compact %', forId: 'compactIn', control: inp });
    assert.equal(row.el.dataset.ui, 'field-row');
    assert.equal(row.el.dataset.invalid, 'false');
    assert.equal(inp.getAttribute('aria-invalid'), null);

    row.setError('Enter 0 or 50–98');
    assert.equal(row.el.dataset.invalid, 'true');
    assert.equal(inp.getAttribute('aria-invalid'), 'true');
    assert.equal(row.el.querySelector('.ui-field-err').textContent, 'Enter 0 or 50–98');
    assert.equal(row.el.querySelector('.ui-field-err').hidden, false);

    row.setError('');
    assert.equal(row.el.dataset.invalid, 'false');
    assert.equal(inp.getAttribute('aria-invalid'), null);
    assert.equal(row.el.querySelector('.ui-field-err').hidden, true);

    row.setDirty(true);
    row.setLocked(true);
    assert.equal(row.el.dataset.dirty, 'true');
    assert.equal(row.el.dataset.locked, 'true');
  }

  // 8. DataTable: empty state, keyed reconciliation, and preserveKey DOM identity
  {
    const tbl = UI.DataTable.create({
      ariaLabel: 'Workers',
      emptyText: 'No workers yet.',
      columns: [
        { key: 'name', label: 'Name' },
        { key: 'turns', label: 'Turns' },
      ],
      rowKey: (w) => w.id,
      renderRow: (w, tr, { isPreserved }) => {
        tr.querySelector('td[data-col="name"]').textContent = w.name;
        if (!isPreserved) tr.querySelector('td[data-col="turns"]').textContent = String(w.turns);
      },
    });
    assert.equal(tbl.el.dataset.ui, 'data-table');
    assert.equal(tbl.table.hidden, true);
    assert.equal(tbl.el.querySelector('.ui-table-empty').hidden, false);

    tbl.setRows([{ id: 'w1', name: 'alice', turns: 5 }, { id: 'w2', name: 'bob', turns: 9 }], { selectedKey: 'w1' });
    assert.equal(tbl.el.dataset.rowCount, '2');
    assert.equal(tbl.table.hidden, false);
    assert.equal(tbl.el.querySelector('.ui-table-empty').hidden, true);

    const rowW1 = tbl.getRow('w1');
    assert.equal(rowW1.dataset.selected, 'true');
    const editorInput = UI.el('input', { value: '120' });
    rowW1.querySelector('td[data-col="turns"]').replaceChildren(editorInput);

    // Reorder + update with preserveKey='w1' MUST keep exact tr & editorInput instance untouched!
    tbl.setRows([{ id: 'w2', name: 'bob-2', turns: 11 }, { id: 'w1', name: 'alice-2', turns: 6 }], {
      selectedKey: 'w1',
      preserveKey: 'w1',
    });
    assert.strictEqual(tbl.getRow('w1'), rowW1, 'preserved row must keep exact DOM reference');
    assert.strictEqual(rowW1.querySelector('input'), editorInput, 'inline editor inside preserved row must not be clobbered');
    assert.equal(rowW1.querySelector('td[data-col="name"]').textContent, 'alice-2');
    assert.equal(tbl.tbody.children[0].dataset.rowKey, 'w2');
    assert.equal(tbl.tbody.children[1].dataset.rowKey, 'w1');
  }

  // 9. PixelAvatar: determinism, mascot vs generated, transparent alpha (no bg rect)
  {
    const a1 = UI.PixelAvatar.create({ name: 'amber-falcon-1', size: 32 });
    const a9 = UI.PixelAvatar.create({ name: 'amber-falcon-9', size: 32 });
    assert.equal(a1.el.dataset.ui, 'pixel-avatar');
    assert.equal(a1.el.dataset.seed, 'amber-falcon');
    assert.equal(a9.el.dataset.seed, 'amber-falcon');
    assert.equal(a1.el.dataset.kind, 'generated');

    const rectsOf = (node) => node.querySelectorAll('rect').map((r) => `${r.getAttribute('x')},${r.getAttribute('y')},${r.getAttribute('fill')}`);
    assert.ok(rectsOf(a1.el).length > 10, 'generated pixel avatar renders creature rects');
    assert.deepEqual(rectsOf(a1.el), rectsOf(a9.el), 'same base name yields identical deterministic SVG');
    const bgRect = a1.el.querySelectorAll('rect').find((r) => r.getAttribute('width') === '16' && r.getAttribute('height') === '16');
    assert.equal(bgRect, undefined, 'transparent-alpha pixel avatar must have zero opaque full-frame background rect');

    const bee = UI.PixelAvatar.create({ name: 'honey-bee-2', size: 32 });
    assert.equal(bee.el.dataset.kind, 'mascot');
    bee.update({ dead: true });
    assert.equal(bee.el.dataset.dead, 'true');

    // Object.prototype property names must never crash or match mascot lookup
    for (const protoName of ['constructor', '__proto__', 'toString', 'hasOwnProperty']) {
      const av = UI.PixelAvatar.create({ name: protoName, size: 32 });
      assert.equal(av.el.dataset.kind, 'generated', `prototype key ${protoName} must generate avatar safely`);
      assert.ok(av.el.querySelectorAll('rect').length > 10);
    }
  }

  // 10. ToastBanner: Banner show/clear + toast deduplication
  {
    const node = UI.el('div', { hidden: true });
    const banner = UI.Banner.bind(node);
    banner.show('Spawn failed', { tone: 'err' });
    assert.equal(node.hidden, false);
    assert.equal(node.dataset.ui, 'banner');
    assert.equal(node.dataset.tone, 'err');
    assert.equal(node.dataset.visible, 'true');
    assert.equal(node.getAttribute('role'), 'alert');
    banner.clear();
    assert.equal(node.hidden, true);
    assert.equal(node.dataset.visible, 'false');

    const host = document.getElementById('toastHost');
    const t1 = UI.toast('Saved settings', 'ok');
    const tDup = UI.toast('Saved settings', 'ok');
    assert.ok(t1);
    assert.equal(tDup, null, 'duplicate toast message is suppressed');
    assert.equal(host.children.length, 1);
    assert.equal(t1.dataset.ui, 'toast');
  }

  console.log('Web UI primitives: passed (9 primitives verified headlessly in Node)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
