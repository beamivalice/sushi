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
    assert.ok(node.querySelector('.ui-banner-msg'), 'Banner manages dedicated .ui-banner-msg span');
    assert.equal(node.querySelector('.ui-banner-msg').textContent, 'Spawn failed');
    banner.clear();
    assert.equal(node.hidden, true);
    assert.equal(node.dataset.visible, 'false');

    // Banner preserves child action buttons on bind/show/clear
    const actBtn = UI.el('button', { type: 'button', text: 'Retry' });
    const slotBannerEl = UI.el('div', { hidden: true }, actBtn);
    const slotBanner = UI.Banner.bind(slotBannerEl);
    assert.equal(slotBannerEl.dataset.tone, 'info');
    assert.equal(slotBannerEl.getAttribute('role'), 'status');
    slotBanner.show('Connection lost', { tone: 'err' });
    assert.strictEqual(slotBannerEl.querySelector('button'), actBtn, 'Banner must preserve child action button');
    assert.equal(slotBannerEl.querySelector('.ui-banner-msg').textContent, 'Connection lost');
    slotBanner.clear();
    assert.strictEqual(slotBannerEl.querySelector('button'), actBtn);

    const host = document.getElementById('toastHost');
    const t1 = UI.toast('Saved settings', 'ok');
    const tDup = UI.toast('Saved settings', 'ok');
    assert.ok(t1);
    assert.equal(tDup, null, 'duplicate toast message with same tone is suppressed');
    assert.equal(host.children.length, 1);
    assert.equal(t1.dataset.ui, 'toast');
    // Escalating tone for same message is NOT suppressed
    const tEsc = UI.toast('Saved settings', 'err');
    assert.ok(tEsc, 'toast with escalated tone is not suppressed by different-tone toast');
    assert.equal(host.children.length, 2);
  }

  // 11. Regression tests: mini_dom + el() select value + capture/bubbling + details open
  {
    const { UI: UI2, document: doc2, timers: timers2 } = loadPrimitives();

    // el() applies value AFTER appending <option> children (real-browser <select> semantics)
    const sel = UI2.el('select', { value: 'b' },
      UI2.el('option', { value: 'a', text: 'A' }),
      UI2.el('option', { value: 'b', text: 'B' }),
    );
    assert.equal(sel.value, 'b', 'el(select, { value }) must select matching option after children are appended');

    // Verify mini_dom rejects setting select.value before options exist (matching real browsers)
    const rawSel = doc2.createElement('select');
    rawSel.value = 'b';
    rawSel.appendChild(UI2.el('option', { value: 'a', text: 'A' }));
    rawSel.appendChild(UI2.el('option', { value: 'b', text: 'B' }));
    assert.equal(rawSel.value, 'a', 'setting select.value before options exist must not stick');
    rawSel.value = 'missing';
    assert.equal(rawSel.value, '', 'unknown select.value yields empty string');

    // <details open> sync + toggle event + isConnected
    const det = doc2.createElement('details');
    assert.equal(det.isConnected, false);
    doc2.body.appendChild(det);
    assert.equal(det.isConnected, true);
    let toggleCount = 0;
    det.addEventListener('toggle', () => { toggleCount += 1; });
    assert.equal(det.open, false);
    det.open = true;
    assert.equal(det.open, true);
    assert.equal(det.hasAttribute('open'), true);
    assert.equal(toggleCount, 1);
    det.open = false;
    assert.equal(det.hasAttribute('open'), false);
    assert.equal(toggleCount, 2);

    // Event capture + stopImmediatePropagation + bubbling to document
    const order = [];
    const box = UI2.el('div', null);
    const child = UI2.el('button', { type: 'button' });
    box.appendChild(child);
    doc2.body.appendChild(box);
    const onDocCap = () => order.push('doc-cap');
    const onDocBub = () => order.push('doc-bub');
    doc2.addEventListener('keydown', onDocCap, true);
    doc2.addEventListener('keydown', onDocBub);
    child.addEventListener('keydown', (e) => { order.push('child-1'); e.stopImmediatePropagation(); });
    child.addEventListener('keydown', () => order.push('child-2'));
    child.dispatchEvent({ type: 'keydown', key: 'x' });
    assert.deepEqual(order, ['doc-cap', 'child-1']);
    doc2.removeEventListener('keydown', onDocCap, true);
    doc2.removeEventListener('keydown', onDocBub);

    // 12. CollapsiblePane regressions: capture defaultPrevented, IME, nested Escape, canClose, disabled trigger, re-bind, destroy
    const outerPane = UI2.el('section', { hidden: true }); // intentionally no id
    const outerTrig = UI2.el('button', { type: 'button', text: 'Outer' });
    const innerPane = UI2.el('section', { id: 'innerPane', hidden: true });
    const innerTrig = UI2.el('button', { type: 'button', text: 'Inner' });
    outerPane.append(innerTrig, innerPane);
    doc2.body.append(outerTrig, outerPane);

    let allowClose = true;
    const outerCtrl = UI2.CollapsiblePane.bind(outerPane, outerTrig, { id: 'outerPane', canClose: () => allowClose });
    assert.equal(outerPane.id, 'outerPane', 'bind assigns missing paneEl.id from opts.id');
    assert.equal(outerTrig.getAttribute('aria-controls'), 'outerPane');
    const innerCtrl = UI2.CollapsiblePane.bind(innerPane, innerTrig, { id: 'innerPane' });

    outerCtrl.open();
    innerCtrl.open();

    // Capture-phase Escape preventDefault (e.g., core.js tooltip dismiss) must NOT close pane
    const tipIntercept = (e) => { if (e.key === 'Escape') e.preventDefault(); };
    doc2.addEventListener('keydown', tipIntercept, true);
    innerPane.dispatchEvent({ type: 'keydown', key: 'Escape' });
    assert.equal(innerCtrl.isOpen(), true, 'defaultPrevented Escape must not close pane');
    assert.equal(outerCtrl.isOpen(), true);
    doc2.removeEventListener('keydown', tipIntercept, true);

    // IME composing Escape must NOT close pane
    innerPane.dispatchEvent({ type: 'keydown', key: 'Escape', isComposing: true });
    assert.equal(innerCtrl.isOpen(), true, 'IME composing Escape must not close pane');

    // Nested Escape closes ONLY inner pane (stopPropagation)
    innerPane.dispatchEvent({ type: 'keydown', key: 'Escape' });
    assert.equal(innerCtrl.isOpen(), false);
    assert.equal(outerCtrl.isOpen(), true, 'nested Escape must not bubble to close outer pane');

    // canClose returning false blocks Escape close
    allowClose = false;
    outerPane.dispatchEvent({ type: 'keydown', key: 'Escape' });
    assert.equal(outerCtrl.isOpen(), true, 'canClose() === false must prevent Escape close');
    allowClose = true;

    // Disabled trigger blocks Escape close
    outerTrig.disabled = true;
    outerPane.dispatchEvent({ type: 'keydown', key: 'Escape' });
    assert.equal(outerCtrl.isOpen(), true, 'disabled trigger must prevent Escape close');
    outerTrig.disabled = false;

    // Duplicate bind destroys prior controller (single trigger click toggles cleanly once)
    let toggleCalls = 0;
    const rebound = UI2.CollapsiblePane.bind(outerPane, outerTrig, {
      id: 'outerPane',
      open: false,
      onToggle: () => { toggleCalls += 1; },
    });
    outerTrig.click();
    assert.equal(rebound.isOpen(), true, 'duplicate bind must not double-toggle');
    assert.equal(toggleCalls, 1);

    // Post-destroy calls are no-ops
    rebound.destroy();
    rebound.close();
    assert.equal(rebound.isOpen(), true, 'methods after destroy() must be no-ops');
    assert.equal(toggleCalls, 1);
    innerCtrl.destroy();

    // 13. SegmentedControl regressions: roving tabindex fallback, ArrowUp/Down, destroy, bind parity
    const seg2 = UI2.SegmentedControl.create({
      label: 'Modes',
      mode: 'radiogroup',
      value: 'missing',
      options: [
        { value: 'a', label: 'A', disabled: true },
        { value: 'b', label: 'B' },
        { value: 'c', label: 'C' },
      ],
    });
    doc2.body.appendChild(seg2.el);
    const sBtns = seg2.el.querySelectorAll('button');
    assert.equal(sBtns[0].getAttribute('tabindex'), '-1', 'disabled option must not get tabindex=0');
    assert.equal(sBtns[1].getAttribute('tabindex'), '0', 'first enabled option gets roving tabindex=0 fallback');
    assert.equal(sBtns[2].getAttribute('tabindex'), '-1');

    // ArrowRight from unmatched value (-1) lands on first enabled ('b'), NOT second ('c')
    seg2.el.dispatchEvent({ type: 'keydown', key: 'ArrowRight' });
    assert.equal(seg2.getValue(), 'b');
    // ArrowDown works in radiogroup
    seg2.el.dispatchEvent({ type: 'keydown', key: 'ArrowDown' });
    assert.equal(seg2.getValue(), 'c');
    // updateOption patches tip & term, and disables selected option -> tabindex falls back to 'b'
    seg2.updateOption('c', { tip: 'Tip C', term: 'term_c', disabled: true });
    assert.equal(sBtns[2].dataset.tip, 'Tip C');
    assert.equal(sBtns[2].dataset.term, 'term_c');
    assert.equal(sBtns[1].getAttribute('tabindex'), '0', 'disabling selected option moves tabindex=0 to remaining enabled');
    // destroy stops delegated clicks and API mutations
    seg2.destroy();
    sBtns[1].click();
    assert.equal(seg2.getValue(), 'c', 'clicks after destroy() must be ignored');
    seg2.setValue('b');
    assert.equal(seg2.getValue(), 'c', 'setValue after destroy() must be no-op');

    // SegmentedControl.bind() parity: radiogroup + roving tabindex + pre-lock disabled preservation
    const bindHost = UI2.el('div', { role: 'radiogroup' },
      UI2.el('button', { type: 'button', dataset: { value: 'x' }, text: 'X' }),
      UI2.el('button', { type: 'button', dataset: { value: 'y' }, disabled: true, text: 'Y' }),
      UI2.el('button', { type: 'button', dataset: { value: 'z' }, text: 'Z' }),
    );
    doc2.body.appendChild(bindHost);
    const bCtrl = UI2.SegmentedControl.bind(bindHost, { mode: 'radiogroup', value: 'x' });
    const bBtns = bindHost.querySelectorAll('button');
    assert.equal(bBtns[0].getAttribute('aria-checked'), 'true');
    assert.equal(bBtns[0].getAttribute('tabindex'), '0');
    assert.equal(bBtns[1].disabled, true);
    bCtrl.setLocked(true);
    assert.equal(bBtns[0].disabled, true);
    assert.equal(bBtns[1].disabled, true);
    assert.equal(bBtns[2].disabled, true);
    bCtrl.setLocked(false);
    assert.equal(bBtns[0].disabled, false);
    assert.equal(bBtns[1].disabled, true, 'bind().setLocked(false) must preserve pre-lock disabled button');
    assert.equal(bBtns[2].disabled, false);
    // Re-enabling a previously-disabled button while unlocked must survive no-op setLocked(false) polls
    bBtns[1].disabled = false;
    bCtrl.setLocked(false);
    assert.equal(bBtns[1].disabled, false, 'no-op setLocked(false) must not re-disable consumer-enabled button');
    bBtns[1].disabled = true;
    bindHost.dispatchEvent({ type: 'keydown', key: 'ArrowDown' });
    assert.equal(bCtrl.getValue(), 'z', 'bind() skips disabled button and handles ArrowDown in radiogroup');
    bCtrl.destroy();
    bBtns[0].click();
    assert.equal(bCtrl.getValue(), 'z', 'bind().destroy() stops click handling');

    // SegmentedControl.bind() preserves empty-string active data-value="" (does not fall back to buttons[0])
    const emptyValHost = UI2.el('div', { role: 'group' },
      UI2.el('button', { type: 'button', dataset: { value: 'first' }, 'aria-pressed': 'false', text: 'First' }),
      UI2.el('button', { type: 'button', dataset: { value: '' }, 'aria-pressed': 'true', text: 'Auto' }),
    );
    const emptyValCtrl = UI2.SegmentedControl.bind(emptyValHost, { mode: 'group' });
    assert.equal(emptyValCtrl.getValue(), '', 'bind() preserves active empty-string data-value');
    emptyValCtrl.destroy();

    // 14. StatusPill regressions: disabled, iconName, span onClick keyboard role
    let pillClicks = 0;
    const btnPill = UI2.StatusPill.create({ tag: 'button', label: 'Locked', iconName: 'lock', disabled: true, onClick: () => { pillClicks += 1; } });
    assert.equal(btnPill.el.disabled, true);
    assert.equal(btnPill.el.querySelector('.ui-pill-icon').hidden, false);
    btnPill.el.click();
    assert.equal(pillClicks, 0);
    btnPill.update({ disabled: false, iconName: null });
    assert.equal(btnPill.el.disabled, false);
    assert.equal(btnPill.el.querySelector('.ui-pill-icon').hidden, true);
    btnPill.el.click();
    assert.equal(pillClicks, 1);

    let spanClicks = 0;
    const spanPill = UI2.StatusPill.create({ tag: 'span', label: 'Chip', onClick: () => { spanClicks += 1; } });
    assert.equal(spanPill.el.getAttribute('role'), 'button');
    assert.equal(spanPill.el.getAttribute('tabindex'), '0');
    spanPill.el.dispatchEvent({ type: 'keydown', key: 'Enter' });
    assert.equal(spanClicks, 1);
    spanPill.destroy();

    // 15. MeterBar regressions: null/"" thresholds, negative value, max=0, sync wrapper vs track, captionRight+actions, setSlot
    const mNull = UI2.MeterBar.compute(0, 100, { warn: 75, err: null }, 'info');
    assert.equal(mNull.tone, 'ok', 'null err threshold must not trigger err at 0%');
    const mEmpty = UI2.MeterBar.compute(0, 100, { warn: '', err: '' }, 'info');
    assert.equal(mEmpty.tone, 'ok', 'empty string thresholds must not trigger err/warn at 0%');
    const mNeg = UI2.MeterBar.compute(-10, 100, { warn: 75, err: 90 }, 'info');
    assert.equal(mNeg.value, 0, 'negative value must clamp to 0');
    assert.equal(mNeg.pct, 0);
    const mZeroMax = UI2.MeterBar.compute(50, 0, null, 'info');
    assert.equal(mZeroMax.pct, 0);

    // sync on wrapper-around-track
    const mFill = UI2.el('span', { class: 'ui-meter-fill' });
    const mTrack = UI2.el('div', { role: 'meter', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '0' }, mFill);
    const mWrap = UI2.el('div', { class: 'ui-meter' }, mTrack);
    UI2.MeterBar.sync(mWrap, mFill, { value: 60, max: 100, thresholds: { warn: 75, err: 90 }, ariaValueText: '60 GiB / 100 GiB' });
    assert.equal(mWrap.dataset.ui, 'meter-bar');
    assert.equal(mWrap.dataset.pct, '60');
    assert.equal(mWrap.dataset.tone, 'ok');
    assert.equal(mTrack.getAttribute('aria-valuenow'), '60');
    assert.equal(mTrack.getAttribute('aria-valuetext'), '60 GiB / 100 GiB');
    assert.equal(mWrap.getAttribute('aria-valuenow'), null, 'aria-valuenow belongs on inner [role=meter] track, not wrapper');
    assert.equal(mFill.style.width, '60%');

    // create() simultaneous captionRight + actions + setSlot node-to-string replacement
    const actNode = UI2.el('button', { type: 'button', text: 'Act' });
    const capSpan = UI2.el('span', { text: 'Same' });
    const mBoth = UI2.MeterBar.create({ label: 'Test', value: 25, max: 100, captionRight: capSpan, actions: actNode, ariaValueText: '25%' });
    assert.equal(mBoth.el.querySelector('.ui-meter-track').getAttribute('aria-valuetext'), '25%');
    assert.strictEqual(mBoth.el.querySelector('.ui-meter-actions button'), actNode, 'actions must render alongside captionRight');
    mBoth.update({ captionRight: 'Same' });
    assert.equal(mBoth.el.querySelector('.ui-meter-right-cap').firstChild.nodeType, 3, 'setSlot replaces DOM node with plain text node even when textContent matches');

    // 16. ActionButton regressions: focus restore, setBusy, setVariant preserving classes, empty label, destroy
    let relBtn;
    const ab = UI2.ActionButton.create({ label: 'Save', variant: 'primary' });
    doc2.body.appendChild(ab.el);
    ab.el.classList.add('ext-class');
    ab.setVariant('danger');
    assert.equal(ab.el.classList.contains('ext-class'), true, 'setVariant must preserve external classes');
    assert.equal(ab.el.classList.contains('danger'), true);
    assert.equal(ab.el.classList.contains('primary'), false);

    ab.el.focus();
    assert.equal(doc2.activeElement, ab.el);
    const runP = ab.run('Saving…', () => new Promise((r) => { relBtn = r; }));
    assert.equal(doc2.activeElement, doc2.body, 'disabling focused button drops focus to body');
    relBtn('done');
    await runP;
    assert.equal(doc2.activeElement, ab.el, 'run() restores focus to button in finally when focus dropped to body');

    // setBusy toggles aria-busy + data-busy + restores focus
    ab.el.focus();
    ab.setBusy(true, 'Working…');
    assert.equal(ab.el.getAttribute('aria-busy'), 'true');
    assert.equal(ab.el.dataset.busy, 'true');
    assert.equal(ab.el.querySelector('.ui-btn-label').textContent, 'Working…');
    ab.setBusy(false);
    assert.equal(ab.el.getAttribute('aria-busy'), null);
    assert.equal(ab.el.dataset.busy, 'false');
    assert.equal(doc2.activeElement, ab.el);

    // Empty label hides .ui-btn-label
    const iconOnly = UI2.ActionButton.create({ label: '', iconName: 'plus', ariaLabel: 'Add' });
    assert.equal(iconOnly.el.querySelector('.ui-btn-label').hidden, true);
    iconOnly.destroy();
    assert.equal(await iconOnly.run('X', () => 42), undefined, 'run() after destroy() is no-op');

    // 17. FieldRow regressions: aria-describedby, radiogroup target, tip-u tabindex, setLocked disables input
    const inp2 = UI2.el('input', { id: 'fInp2', type: 'text', 'aria-describedby': 'extDesc' });
    const fr2 = UI2.FieldRow.create({ name: 'k', label: 'Key', forId: 'fInp2', hint: 'Helpful', tip: 'Info', control: inp2 });
    const hintId = fr2.el.querySelector('.ui-field-hint').id;
    const errId = fr2.el.querySelector('.ui-field-err').id;
    assert.ok(hintId && errId);
    assert.equal(inp2.getAttribute('aria-describedby'), `extDesc ${hintId}`);
    fr2.setError('Bad value');
    assert.equal(inp2.getAttribute('aria-describedby'), `extDesc ${hintId} ${errId}`);
    fr2.setError('');
    assert.equal(inp2.getAttribute('aria-describedby'), `extDesc ${hintId}`);
    fr2.setLocked(true);
    assert.equal(inp2.disabled, true, 'setLocked(true) disables inputEl');
    fr2.setLocked(false);
    assert.equal(inp2.disabled, false);

    // FieldRow with radiogroup & tip without forId
    const rg = UI2.el('div', { role: 'radiogroup' });
    const frRg = UI2.FieldRow.create({ name: 'acc', label: 'Access', tip: 'Pick mode', control: rg });
    assert.equal(frRg.el.querySelector('.ui-field-lab').getAttribute('tabindex'), '0', 'tip-u label without forId gets tabindex=0');
    frRg.setError('Required');
    assert.equal(rg.getAttribute('aria-invalid'), 'true', 'FieldRow sets aria-invalid on composite radiogroup');
    assert.ok(rg.getAttribute('aria-describedby').includes(frRg.el.querySelector('.ui-field-err').id));

    // 18. DataTable regressions: setSelectedKey, duplicate keys, _cols cache, scope=col, click-skip, destroy
    const picked = [];
    const dt2 = UI2.DataTable.create({
      ariaLabel: 'Items',
      columns: [{ key: 'name', label: 'Name' }],
      rowKey: (x) => x.id,
      onSelect: (k) => picked.push(k),
      renderRow: (x, tr) => { tr._cols.name.textContent = x.name; },
    });
    doc2.body.appendChild(dt2.el);
    assert.equal(dt2.table.querySelector('th').getAttribute('scope'), 'col');
    dt2.setRows([
      { id: 'dup', name: 'first' },
      { id: 'dup', name: 'second' },
      { id: 'other', name: 'third' },
    ], { selectedKey: 'dup' });
    assert.equal(dt2.state().rowCount, 2, 'duplicate rowKeys deduplicate in rowCount');
    assert.equal(dt2.el.dataset.rowCount, '2');
    assert.equal(dt2.tbody.children.length, 2);
    assert.equal(dt2.getRow('dup')._cols.name.textContent, 'second');

    dt2.setSelectedKey('other');
    assert.equal(dt2.state().selectedKey, 'other');
    assert.equal(dt2.el.dataset.selectedKey, 'other');
    assert.equal(dt2.getRow('dup').dataset.selected, 'false');
    assert.equal(dt2.getRow('other').dataset.selected, 'true');
    assert.equal(dt2.getRow('other').getAttribute('aria-selected'), 'true');

    // Click on interactive label / role=button inside cell does NOT trigger onSelect
    const roleBtn = UI2.el('span', { role: 'button', text: 'Act' });
    dt2.getRow('other')._cols.name.appendChild(roleBtn);
    roleBtn.click();
    assert.deepEqual(picked, [], '[role=button] inside row must be skipped by onSelect');
    dt2.getRow('other')._cols.name.click();
    assert.deepEqual(picked, ['other']);

    dt2.destroy();
    assert.equal(dt2.tbody.children.length, 0, 'destroy() clears tbody');
    dt2.setRows([{ id: 'z', name: 'Z' }]);
    assert.equal(dt2.tbody.children.length, 0, 'setRows() after destroy() is no-op');

    // 19. PixelAvatar regressions: invalid size normalization, size-only reuse, SVG cache
    const av2 = UI2.PixelAvatar.create({ name: 'cobalt-otter-1', size: null });
    assert.equal(av2.state().size, 32, 'null size normalizes to 32');
    const svgRef = av2.el.firstElementChild;
    av2.update({ size: 24 });
    assert.strictEqual(av2.el.firstElementChild, svgRef, 'size-only update reuses existing SVG element');
    assert.equal(svgRef.getAttribute('width'), '24');
    av2.update({ size: 'bad' });
    assert.equal(av2.state().size, 32, 'NaN size normalizes to 32');
    const avClone = UI2.PixelAvatar.create({ name: 'cobalt-otter-9', size: 32 });
    assert.notStrictEqual(avClone.el.firstElementChild, av2.el.firstElementChild, 'cached SVG clone produces distinct DOM node');

    // 20. uiToast regressions: Dismiss cancels autoTimer, double-click safe, dropping toast doesn't block fresh toast
    const host2 = doc2.getElementById('toastHost');
    const errToast = UI2.toast('Disk full', 'err');
    const autoT = timers2.find((t) => t.ms === 8000);
    assert.ok(autoT && !autoT.cleared, 'err toast schedules 8000ms autoTimer');
    const dismissBtn = errToast.querySelector('[aria-label="Dismiss"]');
    dismissBtn.click();
    assert.equal(autoT.cleared, true, 'Dismiss cancels pending 8000ms autoTimer');
    const fadeTimersBefore = timers2.filter((t) => t.ms === 260).length;
    dismissBtn.click();
    assert.equal(timers2.filter((t) => t.ms === 260).length, fadeTimersBefore, 'double-clicking Dismiss does not schedule duplicate fade timer');
    assert.equal(errToast.dataset.dropping, 'true');
    // Dropping toast must NOT suppress a fresh toast with the same message
    const freshToast = UI2.toast('Disk full', 'err');
    assert.ok(freshToast, 'dropping toast must not suppress a new identical toast');
    assert.equal(host2.children.length, 2);

    // 21. uiToast: non-err stay:true toast is dismissable and never poisons dedup
    const stayOk = UI2.toast('Pinned notice', 'ok', { stay: true });
    assert.ok(stayOk, 'stay:true ok toast renders');
    const stayDismiss = stayOk.querySelector('[aria-label="Dismiss"]');
    assert.ok(stayDismiss, 'non-err stay:true toast must render a Dismiss button');
    assert.equal(UI2.toast('Pinned notice', 'ok', { stay: true }), null, 'active stay toast deduplicates');
    stayDismiss.click();
    assert.equal(stayOk.dataset.dropping, 'true');
    assert.ok(UI2.toast('Pinned notice', 'ok', { stay: true }), 'dismissed stay toast no longer poisons dedup');

    // 22. FieldRow.setLocked fallback to ariaTarget + radiogroup buttons + destroyed guard
    const rgBtn1 = UI2.el('button', { type: 'button', text: 'RO' });
    const rgBtn2 = UI2.el('button', { type: 'button', text: 'RW' });
    const rgBtnDis = UI2.el('button', { type: 'button', text: 'Off', disabled: true });
    const rgLock = UI2.el('div', { role: 'radiogroup' }, rgBtn1, rgBtn2, rgBtnDis);
    const frLock = UI2.FieldRow.create({ name: 'mode', label: 'Mode', control: rgLock });
    frLock.setLocked(true);
    assert.equal(rgLock.getAttribute('aria-disabled'), 'true');
    assert.equal(rgBtn1.disabled, true);
    assert.equal(rgBtn2.disabled, true);
    assert.equal(rgBtnDis.disabled, true);
    frLock.setLocked(false);
    assert.equal(rgLock.getAttribute('aria-disabled'), 'false');
    assert.equal(rgBtn1.disabled, false);
    assert.equal(rgBtn2.disabled, false);
    assert.equal(rgBtnDis.disabled, true, 'pre-lock disabled radiogroup button stays disabled after unlock');
    frLock.destroy();
    frLock.setError('ignored');
    frLock.setLocked(true);
    frLock.setDirty(true);
    assert.equal(frLock.state().invalid, false, 'FieldRow mutations after destroy() are no-ops');
    assert.equal(frLock.state().locked, false);
    assert.equal(frLock.state().dirty, false);

    // 23. PixelAvatar: salmon-sushi zero rects at y >= 13, LRU cache, and destroyed guard
    const sushiAv = UI2.PixelAvatar.create({ name: 'salmon-sushi', size: 32 });
    assert.equal(sushiAv.el.dataset.kind, 'mascot');
    const sushiRects = sushiAv.el.querySelectorAll('rect');
    assert.ok(sushiRects.length > 0, 'salmon-sushi mascot renders rects');
    const smearRects = sushiRects.filter((r) => Number(r.getAttribute('y')) >= 13);
    assert.equal(smearRects.length, 0, 'salmon-sushi must have zero <rect> elements at y >= 13');
    // Touch LRU cache with > 128 entries: re-requesting salmon-sushi keeps it hot without breaking cache
    for (let i = 0; i < 135; i++) UI2.PixelAvatar.create({ name: `lru-worker-${i}`, size: 32 });
    sushiAv.destroy();
    sushiAv.update({ name: 'honey-bee', dead: true });
    assert.equal(sushiAv.state().seed, 'salmon-sushi', 'PixelAvatar.update after destroy() is no-op');
    assert.equal(sushiAv.state().dead, false);
    // Shared cache still works cleanly after an instance is destroyed
    const sushiAv2 = UI2.PixelAvatar.create({ name: 'salmon-sushi', size: 32 });
    assert.equal(sushiAv2.el.querySelectorAll('rect').filter((r) => Number(r.getAttribute('y')) >= 13).length, 0);

    // 24. SegmentedControl: mode="group" ignores Arrow/Home/End in create() and bind()
    const grpSeg = UI2.SegmentedControl.create({
      label: 'Filters',
      mode: 'group',
      value: 'a',
      options: [{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }],
    });
    doc2.body.appendChild(grpSeg.el);
    grpSeg.el.dispatchEvent({ type: 'keydown', key: 'ArrowRight' });
    grpSeg.el.dispatchEvent({ type: 'keydown', key: 'End' });
    assert.equal(grpSeg.getValue(), 'a', 'create(mode:"group") ignores Arrow/Home/End keys');
    grpSeg.destroy();

    const grpBindHost = UI2.el('div', { role: 'group' },
      UI2.el('button', { type: 'button', dataset: { value: 'a' }, text: 'A' }),
      UI2.el('button', { type: 'button', dataset: { value: 'b' }, text: 'B' }),
    );
    doc2.body.appendChild(grpBindHost);
    const grpBind = UI2.SegmentedControl.bind(grpBindHost, { mode: 'group', value: 'a' });
    grpBindHost.dispatchEvent({ type: 'keydown', key: 'ArrowRight' });
    grpBindHost.dispatchEvent({ type: 'keydown', key: 'End' });
    assert.equal(grpBind.getValue(), 'a', 'bind(mode:"group") ignores Arrow/Home/End keys');
    grpBind.destroy();

    // 25. CollapsiblePane: re-bind clears prior trigger attrs & disabled trigger blocks open(!api) and close('trigger'), while allowing api/offline/close-button/escape/group close
    const rbPane = UI2.el('section', { id: 'rbPane', hidden: true });
    const rbTrig1 = UI2.el('button', { type: 'button', text: 'Old' });
    const rbTrig2 = UI2.el('button', { type: 'button', text: 'New' });
    const rbPeerPane = UI2.el('section', { id: 'rbPeerPane', hidden: true });
    const rbPeerTrig = UI2.el('button', { type: 'button', text: 'Peer' });
    doc2.body.append(rbTrig1, rbTrig2, rbPane, rbPeerTrig, rbPeerPane);
    UI2.CollapsiblePane.bind(rbPane, rbTrig1, { id: 'rbPane', group: 'rb-grp' });
    assert.equal(rbTrig1.getAttribute('aria-controls'), 'rbPane');
    assert.equal(rbTrig1.getAttribute('aria-expanded'), 'false');
    assert.equal(rbTrig1.dataset.uiTrigger, 'rbPane');
    assert.equal(rbTrig1.dataset.state, 'closed');
    const rbCtrl2 = UI2.CollapsiblePane.bind(rbPane, rbTrig2, { id: 'rbPane', group: 'rb-grp' });
    const rbPeerCtrl = UI2.CollapsiblePane.bind(rbPeerPane, rbPeerTrig, { id: 'rbPeerPane', group: 'rb-grp' });
    assert.equal(rbTrig1.getAttribute('aria-controls'), null, 're-bind clears prior trigger aria-controls');
    assert.equal(rbTrig1.getAttribute('aria-expanded'), null, 're-bind clears prior trigger aria-expanded');
    assert.equal(rbTrig1.dataset.uiTrigger, undefined, 're-bind clears prior trigger data-ui-trigger');
    assert.equal(rbTrig1.dataset.state, undefined, 're-bind clears prior trigger data-state');
    assert.equal(rbTrig2.getAttribute('aria-controls'), 'rbPane');
    rbTrig2.disabled = true;
    rbCtrl2.open({ reason: 'trigger' });
    assert.equal(rbCtrl2.isOpen(), false, 'disabled trigger blocks non-api open()');
    rbCtrl2.open({ reason: 'api' });
    assert.equal(rbCtrl2.isOpen(), true, 'api open() works even when trigger is disabled');
    rbCtrl2.close({ reason: 'trigger' });
    assert.equal(rbCtrl2.isOpen(), true, 'disabled trigger blocks trigger close()');
    for (const reason of ['api', 'offline', 'close-button', 'escape']) {
      rbCtrl2.open({ reason: 'api' });
      rbCtrl2.close({ reason });
      assert.equal(rbCtrl2.isOpen(), false, `close({ reason: '${reason}' }) closes open pane even when trigger is disabled`);
    }
    // Group mutual exclusion and closeGroup() close open pane even when its trigger is disabled
    rbCtrl2.open({ reason: 'api' });
    rbPeerTrig.click();
    assert.equal(rbCtrl2.isOpen(), false, 'opening peer in same group closes pane with disabled trigger');
    assert.equal(rbPeerCtrl.isOpen(), true);
    rbPeerCtrl.close({ reason: 'api' });
    rbCtrl2.open({ reason: 'api' });
    UI2.CollapsiblePane.closeGroup('rb-grp');
    assert.equal(rbCtrl2.isOpen(), false, 'closeGroup() closes pane with disabled trigger');
    rbCtrl2.destroy();
    rbPeerCtrl.destroy();

    // 26. DataTable.setRows preserves selectedKey when omitted, clears on explicit null/""
    const dtSel = UI2.DataTable.create({
      ariaLabel: 'Sel',
      columns: [{ key: 'n', label: 'N' }],
      rowKey: (x) => x.id,
      renderRow: (x, tr) => { tr._cols.n.textContent = x.id; },
    });
    dtSel.setRows([{ id: 'r1' }, { id: 'r2' }], { selectedKey: 'r1' });
    assert.equal(dtSel.state().selectedKey, 'r1');
    dtSel.setRows([{ id: 'r1' }, { id: 'r2' }]);
    assert.equal(dtSel.state().selectedKey, 'r1', 'setRows without selectedKey preserves existing selection');
    assert.equal(dtSel.getRow('r1').dataset.selected, 'true');
    dtSel.setRows([{ id: 'r1' }, { id: 'r2' }], { selectedKey: null });
    assert.equal(dtSel.state().selectedKey, '', 'explicit selectedKey: null clears selection');
    dtSel.setRows([{ id: 'r1' }], { selectedKey: 'r1' });
    dtSel.setRows([{ id: 'r1' }], { selectedKey: '' });
    assert.equal(dtSel.state().selectedKey, '', 'explicit selectedKey: "" clears selection');
    dtSel.destroy();

    // 27. MeterBar & Banner destroyed guards
    const mGuard = UI2.MeterBar.create({ label: 'M', value: 20, max: 100 });
    mGuard.destroy();
    mGuard.update({ value: 90 });
    assert.equal(mGuard.state().value, 20, 'MeterBar.update after destroy() is no-op');

    const bNode = UI2.el('div', { hidden: true });
    const bGuard = UI2.Banner.bind(bNode);
    bGuard.show('Visible', { tone: 'warn' });
    bGuard.destroy();
    bGuard.clear();
    bGuard.show('Changed', { tone: 'err' });
    assert.equal(bGuard.state().message, 'Visible', 'Banner mutations after destroy() are no-ops');
    assert.equal(bGuard.state().visible, true);

    // 28. MiniDOM click() hidden-ancestor guard & focus() connected/disabled guard
    let hiddenClicks = 0;
    const hideWrap = UI2.el('div', { hidden: true });
    const hideBtn = UI2.el('button', { type: 'button', text: 'Hidden' });
    hideBtn.addEventListener('click', () => { hiddenClicks += 1; });
    hideWrap.appendChild(hideBtn);
    doc2.body.appendChild(hideWrap);
    hideBtn.click();
    assert.equal(hiddenClicks, 0, 'click() no-ops when ancestor has hidden=true');
    hideWrap.hidden = false;
    hideBtn.hidden = true;
    hideBtn.click();
    assert.equal(hiddenClicks, 0, 'click() no-ops when element has hidden=true');
    hideBtn.hidden = false;
    hideBtn.click();
    assert.equal(hiddenClicks, 1, 'click() fires when visible and enabled');

    const detachedBtn = UI2.el('button', { type: 'button', text: 'Detached' });
    doc2.activeElement = doc2.body;
    detachedBtn.focus();
    assert.equal(doc2.activeElement, doc2.body, 'focus() no-ops when element is disconnected');
    hideBtn.disabled = true;
    hideBtn.focus();
    assert.equal(doc2.activeElement, doc2.body, 'focus() no-ops when element is disabled');
  }

  console.log('Web UI primitives: passed (9 primitives + regression contracts verified headlessly in Node)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
