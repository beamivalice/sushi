/* ============================================================================
   SushiUI — Lean, Buildless, Self-Describing WebUI Primitives (`window.SushiUI`)
   ============================================================================
   Zero external dependencies, zero VDOM, zero `innerHTML` for user content.
   Every primitive reflects 100% of its observable state onto semantic DOM
   attributes (`data-ui`, `data-state`, `data-value`, `data-tone`, `data-pct`,
   `data-busy`, `aria-*`, `hidden`) so coding agents and pure-Node tests
   (`tests/test_webui_primitives.cjs`) can inspect and verify every transition
   without launching a real browser.
   ============================================================================ */
(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  /* --------------------------------------------------------------------------
     Base DOM Helpers & Idempotent Patchers
     @contract Build DOM nodes safely without `innerHTML` and patch attributes
               only when values actually change (zero redundant mutations).
     -------------------------------------------------------------------------- */
  function patchText(node, text) {
    const s = text == null ? "" : String(text);
    if (node && node.textContent !== s) node.textContent = s;
  }

  function patchHidden(node, hidden) {
    const h = Boolean(hidden);
    if (node && node.hidden !== h) node.hidden = h;
  }

  function patchAttr(node, name, value) {
    if (!node) return;
    if (value === null || value === undefined || value === false) {
      if (node.hasAttribute(name)) node.removeAttribute(name);
    } else {
      const s = value === true ? "" : String(value);
      if (node.getAttribute(name) !== s) node.setAttribute(name, s);
    }
  }

  function patchData(node, key, value) {
    if (!node) return;
    if (value === null || value === undefined) {
      if (key in node.dataset) delete node.dataset[key];
    } else {
      const s = String(value);
      if (node.dataset[key] !== s) node.dataset[key] = s;
    }
  }

  function applyAttrs(node, attrs) {
    if (!attrs) return;
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = String(v);
      else if (k === "dataset" && typeof v === "object") {
        for (const [dk, dv] of Object.entries(v)) patchData(node, dk, dv);
      } else if (k === "style" && typeof v === "object") {
        Object.assign(node.style, v);
      } else if (k === "hidden" || k === "disabled" || k === "checked" || k === "required" || k === "selected") {
        node[k] = Boolean(v);
      } else if (k === "value") {
        node.value = String(v);
      } else if (k.startsWith("on") && typeof v === "function") {
        node.addEventListener(k.slice(2).toLowerCase(), v);
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }

  function el(tag, attrs = null, ...children) {
    const node = document.createElement(tag);
    applyAttrs(node, attrs);
    for (const child of children) {
      if (child == null || child === false) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    }
    return node;
  }

  function svg(tag, attrs = null, ...children) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null && v !== false) {
          node.setAttribute(k, v === true ? "" : String(v));
        }
      }
    }
    for (const child of children) {
      if (child) node.appendChild(child);
    }
    return node;
  }

  function icon(name, size = 14) {
    return svg("svg", { width: size, height: size, "aria-hidden": "true" }, svg("use", { href: `#i-${name}` }));
  }

  /* --------------------------------------------------------------------------
     1. CollapsiblePane
     @contract Inline collapsible disclosure pane with optional mutual-exclusion
               groups (zero modal pop-ups).
     @props    bind(paneEl, triggerEl, { id?, group?, open=false,
                 closeOnEscape=true, closeTriggers=[], onToggle? })
     @dom      paneEl:    data-ui="collapsible-pane" data-pane-id="<id>"
                          [data-group="<g>"] data-state="open|closed"
                          role="region" hidden=(!open)
               triggerEl: .ui-pane-trigger aria-expanded="true|false"
                          aria-controls="<paneEl.id>" data-ui-trigger="<id>"
                          data-state="open|closed"
     @api      { id, el, trigger, isOpen(), open(opts?), close(opts?),
                 toggle(reason?), sync(), destroy() }
               CollapsiblePane.closeGroup(group, exceptId?)
     @events   onToggle(isOpen, { reason })
     -------------------------------------------------------------------------- */
  const paneGroups = new Map();
  let paneSeq = 0;

  const CollapsiblePane = {
    closeGroup(group, exceptId = null) {
      const members = paneGroups.get(group);
      if (!members) return;
      for (const ctrl of members) {
        if (ctrl.id !== exceptId && ctrl.isOpen()) {
          ctrl.close({ reason: "group", focusTrigger: false });
        }
      }
    },

    bind(paneEl, triggerEl = null, opts = {}) {
      if (!paneEl) return null;
      const id = opts.id || paneEl.id || `pane-${++paneSeq}`;
      const group = opts.group || null;
      const closeOnEscape = opts.closeOnEscape !== false;
      let openState = opts.open !== undefined ? Boolean(opts.open) : !paneEl.hidden;
      const cleanups = [];

      patchData(paneEl, "ui", "collapsible-pane");
      patchData(paneEl, "paneId", id);
      if (group) patchData(paneEl, "group", group);
      if (!paneEl.getAttribute("role")) paneEl.setAttribute("role", "region");
      if (triggerEl) {
        triggerEl.classList.add("ui-pane-trigger");
        if (paneEl.id) patchAttr(triggerEl, "aria-controls", paneEl.id);
        patchData(triggerEl, "uiTrigger", id);
      }

      const sync = () => {
        patchHidden(paneEl, !openState);
        patchData(paneEl, "state", openState ? "open" : "closed");
        if (triggerEl) {
          patchAttr(triggerEl, "aria-expanded", String(openState));
          patchData(triggerEl, "state", openState ? "open" : "closed");
        }
      };

      const ctrl = {
        id,
        el: paneEl,
        trigger: triggerEl,
        isOpen: () => openState,
        state: () => ({ id, group, open: openState }),
        sync,
        open({ reason = "api" } = {}) {
          if (group) CollapsiblePane.closeGroup(group, id);
          if (openState) return;
          openState = true;
          sync();
          opts.onToggle?.(true, { reason });
        },
        close({ reason = "api", focusTrigger = false } = {}) {
          if (!openState) return;
          openState = false;
          sync();
          if (focusTrigger && triggerEl && !triggerEl.disabled && typeof triggerEl.focus === "function") {
            triggerEl.focus();
          }
          opts.onToggle?.(false, { reason });
        },
        toggle(reason = "trigger") {
          if (triggerEl && triggerEl.disabled) return;
          if (openState) ctrl.close({ reason });
          else ctrl.open({ reason });
        },
        destroy() {
          if (group) {
            const set = paneGroups.get(group);
            if (set) {
              set.delete(ctrl);
              if (set.size === 0) paneGroups.delete(group);
            }
          }
          for (const fn of cleanups) fn();
          cleanups.length = 0;
        },
      };

      if (group) {
        if (!paneGroups.has(group)) paneGroups.set(group, new Set());
        paneGroups.get(group).add(ctrl);
      }
      if (triggerEl) {
        const onTrig = () => ctrl.toggle("trigger");
        triggerEl.addEventListener("click", onTrig);
        cleanups.push(() => triggerEl.removeEventListener("click", onTrig));
      }
      for (const closer of opts.closeTriggers || []) {
        if (!closer) continue;
        const onClose = () => ctrl.close({ reason: "close-button", focusTrigger: true });
        closer.addEventListener("click", onClose);
        cleanups.push(() => closer.removeEventListener("click", onClose));
      }
      if (closeOnEscape) {
        const onKey = (e) => {
          if (e.key === "Escape" && openState) {
            e.preventDefault();
            ctrl.close({ reason: "escape", focusTrigger: true });
          }
        };
        paneEl.addEventListener("keydown", onKey);
        cleanups.push(() => paneEl.removeEventListener("keydown", onKey));
      }
      sync();
      return ctrl;
    },
  };

  /* --------------------------------------------------------------------------
     2. SegmentedControl
     @contract Single-select segmented button bar with keyboard arrow/Home/End
               navigation and optional lock state.
     @props    create({ id?, label, mode="group"|"tablist"|"radiogroup",
                 size="sm"|"xs", full=false, options:[{value,label,title?,
                 tip?,term?,disabled?}], value?, locked=false, className?,
                 onChange? })
               bind(groupEl, { mode="group", attr="data-value", value?, onChange? })
     @dom      root:   .seg.ui-seg data-ui="segmented-control"
                       data-value="<v>" data-locked="true|false"
                       role="group|tablist|radiogroup" aria-label="<label>"
               button: data-value="<v>" data-selected="true|false"
                       aria-pressed / aria-selected / aria-checked="true|false"
     @api      { el, getValue(), setValue(v, {silent?,focus?}), setLocked(on),
                 setOptions(opts), updateOption(v, patch), state(), destroy() }
     @events   onChange(nextValue, prevValue)
     -------------------------------------------------------------------------- */
  const SegmentedControl = {
    create(opts) {
      const mode = opts.mode || "group";
      const isTabs = mode === "tablist";
      const isRadio = mode === "radiogroup";
      let options = Array.isArray(opts.options) ? opts.options.map((o) => ({ ...o })) : [];
      let value = opts.value !== undefined ? String(opts.value) : String(options[0]?.value ?? "");
      let locked = Boolean(opts.locked);
      const buttons = new Map();

      const root = el("div", {
        id: opts.id || null,
        class: `seg ui-seg${opts.full ? " full" : ""}${opts.className ? " " + opts.className : ""}`,
        role: isTabs ? "tablist" : isRadio ? "radiogroup" : "group",
        "aria-label": opts.label || null,
        dataset: {
          ui: "segmented-control",
          value,
          locked: String(locked),
          size: opts.size || "sm",
        },
      });

      const paint = () => {
        patchData(root, "value", value);
        patchData(root, "locked", String(locked));
        for (const opt of options) {
          const val = String(opt.value);
          const btn = buttons.get(val);
          if (!btn) continue;
          const sel = val === value;
          patchData(btn, "selected", String(sel));
          if (isTabs) {
            patchAttr(btn, "aria-selected", String(sel));
            patchAttr(btn, "tabindex", sel ? "0" : "-1");
          } else if (isRadio) {
            patchAttr(btn, "aria-checked", String(sel));
            patchAttr(btn, "tabindex", sel ? "0" : "-1");
          } else {
            patchAttr(btn, "aria-pressed", String(sel));
          }
          btn.disabled = locked || Boolean(opt.disabled);
        }
      };

      const select = (next, { silent = false, focus = false } = {}) => {
        const nextStr = String(next);
        const opt = options.find((o) => String(o.value) === nextStr);
        if (!opt) return;
        if (nextStr !== value) {
          const prev = value;
          value = nextStr;
          paint();
          if (!silent) opts.onChange?.(value, prev);
        } else {
          paint();
        }
        if (focus) buttons.get(value)?.focus();
      };

      const rebuild = () => {
        buttons.clear();
        root.replaceChildren();
        for (const opt of options) {
          const val = String(opt.value);
          const btn = el("button", {
            type: "button",
            role: isTabs ? "tab" : isRadio ? "radio" : null,
            text: opt.label,
            title: opt.title || null,
            dataset: {
              value: val,
              tip: opt.tip || null,
              term: opt.term || null,
            },
            onclick: () => {
              if (locked || opt.disabled || val === value) return;
              select(val, { silent: false });
            },
          });
          buttons.set(val, btn);
          root.appendChild(btn);
        }
        paint();
      };

      const onKeyDown = (e) => {
        if (locked || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
        const enabled = options.filter((o) => !o.disabled);
        if (!enabled.length) return;
        const curIdx = Math.max(0, enabled.findIndex((o) => String(o.value) === value));
        const nextIdx = e.key === "Home"
          ? 0
          : e.key === "End"
            ? enabled.length - 1
            : (curIdx + (e.key === "ArrowRight" ? 1 : -1) + enabled.length) % enabled.length;
        const next = enabled[nextIdx];
        if (!next) return;
        e.preventDefault();
        select(next.value, { silent: false, focus: true });
      };
      root.addEventListener("keydown", onKeyDown);

      rebuild();
      return {
        el: root,
        getValue: () => value,
        setValue: (next, setOpts = {}) => select(next, setOpts),
        setLocked(on) {
          locked = Boolean(on);
          paint();
        },
        setOptions(nextOpts, nextValue) {
          options = Array.isArray(nextOpts) ? nextOpts.map((o) => ({ ...o })) : [];
          if (nextValue !== undefined) value = String(nextValue);
          else if (!options.some((o) => String(o.value) === value)) value = String(options[0]?.value ?? "");
          rebuild();
        },
        updateOption(val, patch) {
          const opt = options.find((o) => String(o.value) === String(val));
          if (!opt) return;
          Object.assign(opt, patch);
          const btn = buttons.get(String(val));
          if (btn) {
            if (patch.label !== undefined) patchText(btn, patch.label);
            if (patch.title !== undefined) patchAttr(btn, "title", patch.title);
          }
          paint();
        },
        state: () => ({ value, locked, options: options.map((o) => ({ value: String(o.value), label: o.label, disabled: Boolean(o.disabled) })) }),
        destroy() {
          root.removeEventListener("keydown", onKeyDown);
        },
      };
    },

    bind(groupEl, opts = {}) {
      if (!groupEl) return null;
      const mode = opts.mode || "group";
      const isTabs = mode === "tablist";
      const attr = opts.attr || "data-value";
      const getButtons = () => [...groupEl.querySelectorAll(`button[${attr}]`)];
      let locked = Boolean(opts.locked);
      let value = opts.value !== undefined
        ? String(opts.value)
        : (getButtons().find((b) => b.getAttribute(isTabs ? "aria-selected" : "aria-pressed") === "true")?.getAttribute(attr)
          || getButtons()[0]?.getAttribute(attr)
          || "");

      patchData(groupEl, "ui", "segmented-control");
      const paint = () => {
        patchData(groupEl, "value", value);
        patchData(groupEl, "locked", String(locked));
        for (const btn of getButtons()) {
          const sel = btn.getAttribute(attr) === value;
          patchData(btn, "selected", String(sel));
          if (isTabs) patchAttr(btn, "aria-selected", String(sel));
          else patchAttr(btn, "aria-pressed", String(sel));
          if (locked) btn.disabled = true;
        }
      };

      const select = (next, { silent = false, focus = false } = {}) => {
        const nextStr = String(next);
        const btn = getButtons().find((b) => b.getAttribute(attr) === nextStr);
        if (!btn) return;
        if (nextStr !== value) {
          const prev = value;
          value = nextStr;
          paint();
          if (!silent) opts.onChange?.(value, prev);
        } else {
          paint();
        }
        if (focus && typeof btn.focus === "function") btn.focus();
      };

      const onClick = (e) => {
        if (locked) return;
        const btn = e.target?.closest?.(`button[${attr}]`);
        if (!btn || !groupEl.contains(btn) || btn.disabled) return;
        const next = btn.getAttribute(attr);
        if (next !== null && next !== value) select(next, { silent: false });
      };
      const onKeyDown = (e) => {
        if (locked || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
        const btns = getButtons().filter((b) => !b.disabled);
        if (!btns.length) return;
        const curIdx = Math.max(0, btns.findIndex((b) => b.getAttribute(attr) === value));
        const nextIdx = e.key === "Home"
          ? 0
          : e.key === "End"
            ? btns.length - 1
            : (curIdx + (e.key === "ArrowRight" ? 1 : -1) + btns.length) % btns.length;
        const target = btns[nextIdx];
        if (!target) return;
        e.preventDefault();
        select(target.getAttribute(attr), { silent: false, focus: true });
      };
      groupEl.addEventListener("click", onClick);
      groupEl.addEventListener("keydown", onKeyDown);
      paint();

      return {
        el: groupEl,
        getValue: () => value,
        setValue: (next, setOpts = {}) => select(next, setOpts),
        setLocked(on) {
          locked = Boolean(on);
          for (const btn of getButtons()) btn.disabled = locked;
          paint();
        },
        state: () => ({ value, locked }),
        destroy() {
          groupEl.removeEventListener("click", onClick);
          groupEl.removeEventListener("keydown", onKeyDown);
        },
      };
    },
  };

  /* --------------------------------------------------------------------------
     3. StatusPill
     @contract Compact semantic badge/pill with optional leading dot and click
               handler (for interactive chips like Fast Model or @coordinator).
     @props    create({ id?, tag="span"|"button", label="", tone="neutral",
                 dot=null, mono=false, tip?, term?, title?, className?,
                 hidden=false, onClick? })
     @dom      <span|button class="badge ui-pill tone-<tone>"
                 data-ui="status-pill" data-tone="<tone>" data-dot="<dot|none>">
                 <span class="dot <dot>" aria-hidden="true" hidden?></span>
                 <span class="ui-pill-label [mono]">label</span>
               </span|button>
     @api      { el, update({ label?, tone?, dot?, tip?, term?, title?, hidden? }),
                 state(), destroy() }
     -------------------------------------------------------------------------- */
  const StatusPill = {
    create(opts = {}) {
      const tag = opts.tag === "button" ? "button" : "span";
      const cur = {
        label: opts.label || "",
        tone: opts.tone || "neutral",
        dot: opts.dot || null,
        hidden: Boolean(opts.hidden),
      };
      const dotEl = el("span", { class: "dot", "aria-hidden": "true", hidden: !cur.dot });
      const labelEl = el("span", { class: "ui-pill-label" + (opts.mono ? " mono" : ""), text: cur.label });
      const root = el(tag, {
        id: opts.id || null,
        type: tag === "button" ? "button" : null,
        class: `badge ui-pill tone-${cur.tone}${opts.className ? " " + opts.className : ""}`,
        title: opts.title || null,
        hidden: cur.hidden,
        dataset: {
          ui: "status-pill",
          tone: cur.tone,
          dot: cur.dot || "none",
          tip: opts.tip || null,
          term: opts.term || null,
        },
      }, dotEl, labelEl);

      const onClick = opts.onClick || null;
      if (onClick) root.addEventListener("click", onClick);

      const update = (p = {}) => {
        if (p.label !== undefined) {
          cur.label = String(p.label);
          patchText(labelEl, cur.label);
        }
        if (p.tone !== undefined) {
          const prev = cur.tone;
          cur.tone = p.tone || "neutral";
          if (prev !== cur.tone) {
            root.classList.remove(`tone-${prev}`);
            root.classList.add(`tone-${cur.tone}`);
          }
          patchData(root, "tone", cur.tone);
        }
        if (p.dot !== undefined) {
          cur.dot = p.dot || null;
          patchData(root, "dot", cur.dot || "none");
          patchHidden(dotEl, !cur.dot);
          dotEl.className = cur.dot ? `dot ${cur.dot}` : "dot";
        }
        if (p.title !== undefined) patchAttr(root, "title", p.title || null);
        if (p.tip !== undefined) patchData(root, "tip", p.tip || null);
        if (p.term !== undefined) patchData(root, "term", p.term || null);
        if (p.hidden !== undefined) {
          cur.hidden = Boolean(p.hidden);
          patchHidden(root, cur.hidden);
        }
      };

      update({ dot: cur.dot });
      return {
        el: root,
        update,
        state: () => ({ ...cur }),
        destroy() {
          if (onClick) root.removeEventListener("click", onClick);
        },
      };
    },
  };

  /* --------------------------------------------------------------------------
     4. MeterBar
     @contract Accessible utilization/progress meter with threshold-driven tone
               escalation (`ok` / `warn` / `err`) and optional caption slots.
     @props    create({ id?, role="meter"|"progressbar", label, value=0, max=100,
                 thresholds=null|{warn,err}, tone="info", height=6,
                 captionLeft?, captionRight?, actions?, className?, hidden? })
               sync(meterEl, fillEl, { value, max, thresholds?, tone? })
     @dom      <div class="ui-meter" data-ui="meter-bar" data-value=".."
                 data-max=".." data-pct="0..100" data-tone="ok|info|warn|err|accent">
                 <div class="ui-meter-head">...</div>
                 <div class="ui-meter-track" role="meter" aria-valuemin="0"
                   aria-valuemax="100" aria-valuenow="<pct>" aria-label="..">
                   <span class="ui-meter-fill" style="width:<pct>%"></span>
                 </div>
               </div>
     @api      { el, update({ value?, max?, thresholds?, tone?, captionLeft?,
                 captionRight?, actions?, hidden? }), state(), destroy() }
     -------------------------------------------------------------------------- */
  function computeMeter(value, max, thresholds, fallbackTone) {
    const v = Number.isFinite(Number(value)) ? Number(value) : 0;
    const m = Number.isFinite(Number(max)) && Number(max) > 0 ? Number(max) : 0;
    const pct = m > 0 ? Math.min(100, Math.max(0, Math.round((v / m) * 100))) : 0;
    let tone = fallbackTone || "info";
    if (thresholds && typeof thresholds === "object") {
      if (thresholds.err !== undefined && pct >= thresholds.err) tone = "err";
      else if (thresholds.warn !== undefined && pct >= thresholds.warn) tone = "warn";
      else tone = "ok";
    }
    return { value: v, max: m, pct, tone };
  }

  const MeterBar = {
    compute: computeMeter,

    sync(meterEl, fillEl, { value = 0, max = 100, thresholds = null, tone = "info" } = {}) {
      const m = computeMeter(value, max, thresholds, tone);
      if (meterEl) {
        patchData(meterEl, "value", m.value);
        patchData(meterEl, "max", m.max);
        patchData(meterEl, "pct", m.pct);
        patchData(meterEl, "tone", m.tone);
        patchAttr(meterEl, "aria-valuenow", String(m.pct));
      }
      if (fillEl) fillEl.style.width = `${m.pct}%`;
      return m;
    },

    create(opts = {}) {
      let curThresholds = opts.thresholds || null;
      let curTone = opts.tone || "info";
      let curState = { value: 0, max: 100, pct: 0, tone: curTone };

      const leftEl = el("span", { class: "ui-meter-left" });
      const rightEl = el("span", { class: "ui-meter-right" });
      const headEl = el("div", { class: "ui-meter-head", hidden: true }, leftEl, rightEl);
      const fillEl = el("span", { class: "ui-meter-fill" });
      const trackEl = el("div", {
        class: "ui-meter-track",
        role: opts.role || "meter",
        "aria-label": opts.label || "Progress",
        "aria-valuemin": "0",
        "aria-valuemax": "100",
        "aria-valuenow": "0",
      }, fillEl);
      if (opts.height) trackEl.style.setProperty("--meter-h", `${opts.height}px`);

      const root = el("div", {
        id: opts.id || null,
        class: `ui-meter${opts.className ? " " + opts.className : ""}`,
        hidden: Boolean(opts.hidden),
        dataset: { ui: "meter-bar", value: "0", max: "100", pct: "0", tone: curTone },
      }, headEl, trackEl);

      const setSlot = (slot, content) => {
        if (content === null || content === undefined || content === "") {
          slot.replaceChildren();
        } else if (typeof content === "string" || typeof content === "number") {
          patchText(slot, String(content));
        } else {
          slot.replaceChildren(content);
        }
      };

      const update = (p = {}) => {
        if (p.thresholds !== undefined) curThresholds = p.thresholds;
        if (p.tone !== undefined) curTone = p.tone;
        const val = p.value !== undefined ? p.value : curState.value;
        const max = p.max !== undefined ? p.max : curState.max;
        curState = computeMeter(val, max, curThresholds, curTone);

        patchData(root, "value", curState.value);
        patchData(root, "max", curState.max);
        patchData(root, "pct", curState.pct);
        patchData(root, "tone", curState.tone);
        patchAttr(trackEl, "aria-valuenow", String(curState.pct));
        if (p.label !== undefined) patchAttr(trackEl, "aria-label", p.label);
        fillEl.style.width = `${curState.pct}%`;

        if (p.captionLeft !== undefined) setSlot(leftEl, p.captionLeft);
        if (p.captionRight !== undefined) setSlot(rightEl, p.captionRight);
        else if (p.actions !== undefined) setSlot(rightEl, p.actions);

        const hasHead = Boolean(
          leftEl.textContent || leftEl.childNodes.length || rightEl.textContent || rightEl.childNodes.length
        );
        patchHidden(headEl, !hasHead);
        if (p.hidden !== undefined) patchHidden(root, p.hidden);
      };

      update(opts);
      return {
        el: root,
        update,
        state: () => ({ ...curState }),
        destroy() {},
      };
    },
  };

  /* --------------------------------------------------------------------------
     5. ActionButton
     @contract Stateful button with async busy guard (`run()`), semantic variant,
               and optional toggle (`aria-pressed`).
     @props    create({ id?, type="button", label, iconName?, variant="default",
                 size="sm"|"md"|"xs", action="", busyLabel="", disabled=false,
                 pressed=null, title?, ariaLabel?, tip?, className?, hidden?,
                 onClick? })
     @dom      <button class="btn <size> [variant] ui-btn" data-ui="action-button"
                 data-variant=".." data-action=".." data-busy="true|false"
                 aria-busy="true"? aria-pressed="true|false"?>
     @api      { el, setLabel(t), setVariant(v), setDisabled(d), setPressed(p),
                 setHidden(h), run(busyText, asyncFn), state(), destroy() }
     -------------------------------------------------------------------------- */
  const ActionButton = {
    create(opts = {}) {
      let baseLabel = opts.label ?? "";
      let busy = false;
      let variant = opts.variant || "default";
      let disabled = Boolean(opts.disabled);
      let pressed = opts.pressed !== undefined && opts.pressed !== null ? Boolean(opts.pressed) : null;
      const size = opts.size || "sm";
      const extraCls = opts.className ? ` ${opts.className}` : "";

      const cls = () => {
        const sizeCls = size === "md" ? "" : ` ${size}`;
        const varCls = variant && variant !== "default" ? ` ${variant}` : "";
        return `btn${sizeCls}${varCls} ui-btn${extraCls}`;
      };

      const labelNode = el("span", { class: "ui-btn-label", text: baseLabel });
      const iconNode = opts.iconName ? icon(opts.iconName, size === "xs" ? 12 : 14) : null;
      const btn = el("button", {
        id: opts.id || null,
        type: opts.type || "button",
        class: cls(),
        title: opts.title || null,
        "aria-label": opts.ariaLabel || null,
        disabled,
        hidden: Boolean(opts.hidden),
        dataset: {
          ui: "action-button",
          variant,
          action: opts.action || "",
          busy: "false",
          tip: opts.tip || null,
        },
      }, iconNode, labelNode);

      if (pressed !== null) patchAttr(btn, "aria-pressed", String(pressed));

      const ctrl = {
        el: btn,
        setLabel(t) {
          baseLabel = String(t ?? "");
          if (!busy) patchText(labelNode, baseLabel);
        },
        setVariant(v) {
          variant = v || "default";
          btn.className = cls();
          patchData(btn, "variant", variant);
        },
        setDisabled(d) {
          disabled = Boolean(d);
          btn.disabled = busy || disabled;
        },
        setPressed(p) {
          pressed = p === null || p === undefined ? null : Boolean(p);
          patchAttr(btn, "aria-pressed", pressed === null ? null : String(pressed));
        },
        setHidden(h) {
          patchHidden(btn, h);
        },
        setTitle(t) {
          patchAttr(btn, "title", t || null);
        },
        state: () => ({ label: baseLabel, variant, busy, disabled, pressed }),
        async run(busyText, fn) {
          if (busy || disabled) return undefined;
          busy = true;
          btn.disabled = true;
          patchAttr(btn, "aria-busy", "true");
          patchData(btn, "busy", "true");
          const shown = busyText || opts.busyLabel;
          if (shown) patchText(labelNode, shown);
          try {
            return await fn();
          } finally {
            busy = false;
            btn.disabled = disabled;
            patchAttr(btn, "aria-busy", null);
            patchData(btn, "busy", "false");
            patchText(labelNode, baseLabel);
          }
        },
        destroy() {
          if (clickHandler) btn.removeEventListener("click", clickHandler);
        },
      };

      const clickHandler = opts.onClick
        ? (e) => {
            if (busy || disabled) return;
            opts.onClick(e, ctrl);
          }
        : null;
      if (clickHandler) btn.addEventListener("click", clickHandler);
      return ctrl;
    },
  };

  /* --------------------------------------------------------------------------
     6. FieldRow
     @contract Unified labeled form field wrapper (`layout: "stack"` or `"row"`)
               with inline action, hint, warning, and live validation error.
     @props    create({ name, label, control, layout="stack"|"row", forId?,
                 help?, hint?, tip?, term?, badges?, inlineAction?, className? })
     @dom      <div class="ui-field" data-ui="field-row" data-name=".."
                 data-layout="stack|row" data-dirty="true|false"
                 data-invalid="true|false" data-locked="true|false">
                 <label|div class="ui-field-lab">...</label|div>
                 <div class="ui-field-ctl">...<div class="ui-field-err" role="alert"></div></div>
               </div>
     @api      { el, setError(msg), setWarn(msg), setHint(msg), setHelp(msg),
                 setDirty(on), setLocked(on), state(), destroy() }
     -------------------------------------------------------------------------- */
  const FieldRow = {
    create(opts = {}) {
      const layout = opts.layout === "row" ? "row" : "stack";
      const st = { dirty: false, invalid: false, locked: false, error: "", warn: "" };

      const labAttrs = {
        class: "ui-field-lab" + (opts.tip ? " tip-u" : ""),
        text: opts.label || "",
        dataset: { tip: opts.tip || null, term: opts.term || null },
      };
      if (opts.forId) labAttrs.for = opts.forId;
      const labelEl = el(opts.forId ? "label" : "div", labAttrs);
      if (opts.badges) labelEl.appendChild(opts.badges);

      const helpEl = el("div", { class: "ui-field-help", text: opts.help || "", hidden: !opts.help });
      const hintEl = el("div", { class: "ui-field-hint", text: opts.hint || "", hidden: !opts.hint });
      const warnEl = el("div", { class: "ui-field-warn", role: "status", hidden: true });
      const errEl = el("div", { class: "ui-field-err", role: "alert", hidden: true });
      const ctlLine = el("div", { class: "ui-field-ctl-line" }, opts.control || null, opts.inlineAction || null);
      const ctlWrap = el("div", { class: "ui-field-ctl" }, ctlLine, hintEl, warnEl, errEl);

      const root = el("div", {
        class: `ui-field${opts.className ? " " + opts.className : ""}`,
        dataset: {
          ui: "field-row",
          name: opts.name || "",
          layout,
          dirty: "false",
          invalid: "false",
          locked: "false",
        },
      }, labelEl, layout === "row" ? helpEl : null, ctlWrap, layout === "stack" ? helpEl : null);

      const inputEl = opts.control && typeof opts.control.matches === "function" && opts.control.matches("input,select,textarea")
        ? opts.control
        : opts.control?.querySelector?.("input,select,textarea") || null;

      return {
        el: root,
        setError(msg) {
          const s = msg ? String(msg) : "";
          st.error = s;
          st.invalid = Boolean(s);
          patchText(errEl, s);
          patchHidden(errEl, !s);
          patchData(root, "invalid", String(st.invalid));
          if (inputEl) patchAttr(inputEl, "aria-invalid", st.invalid ? "true" : null);
        },
        setWarn(msg) {
          const s = msg ? String(msg) : "";
          st.warn = s;
          patchText(warnEl, s);
          patchHidden(warnEl, !s);
        },
        setHint(msg) {
          const s = msg ? String(msg) : "";
          patchText(hintEl, s);
          patchHidden(hintEl, !s);
        },
        setHelp(msg) {
          const s = msg ? String(msg) : "";
          patchText(helpEl, s);
          patchHidden(helpEl, !s);
        },
        setDirty(on) {
          st.dirty = Boolean(on);
          patchData(root, "dirty", String(st.dirty));
        },
        setLocked(on) {
          st.locked = Boolean(on);
          patchData(root, "locked", String(st.locked));
        },
        state: () => ({ ...st }),
        destroy() {},
      };
    },
  };

  /* --------------------------------------------------------------------------
     7. DataTable
     @contract Keyed data table with sticky header, `data-col` cells, empty
               state, row selection, and in-place row preservation (`preserveKey`)
               so periodic polls never clobber a focused inline editor.
     @props    create({ id?, ariaLabel, columns:[{key,label,align?,className?}],
                 rowKey:(item)=>string, renderRow:(item,tr,{isSelected,isPreserved})=>void,
                 emptyText="No items.", onSelect?, className?, tbodyClass? })
     @dom      <div class="tablewrap ui-table-wrap" data-ui="data-table"
                 data-row-count="N" data-selected-key="..">
                 <table class="tbl ui-table"><thead>..</thead><tbody>
                   <tr data-row-key=".." data-selected="true|false"><td data-col="..">..</td></tr>
                 </tbody></table>
                 <div class="ui-table-empty" hidden?>..</div>
               </div>
     @api      { el, table, tbody, setRows(items, { selectedKey?, preserveKey? }),
                 getRow(key), state(), destroy() }
     -------------------------------------------------------------------------- */
  const DataTable = {
    create(opts) {
      const cols = Array.isArray(opts.columns) ? opts.columns : [];
      const theadRow = el("tr", null, ...cols.map((c) => el("th", {
        class: (c.align === "right" ? "num-col" : "") + (c.className ? " " + c.className : ""),
        dataset: { col: c.key },
        text: c.label,
      })));
      const tbody = el("tbody", { class: opts.tbodyClass || null });
      const table = el("table", {
        class: `tbl ui-table${opts.className ? " " + opts.className : ""}`,
        "aria-label": opts.ariaLabel || null,
        hidden: true,
      }, el("thead", null, theadRow), tbody);
      const emptyEl = el("div", { class: "ui-table-empty", text: opts.emptyText || "No items." });
      const wrap = el("div", {
        id: opts.id || null,
        class: "tablewrap ui-table-wrap",
        dataset: { ui: "data-table", rowCount: "0", selectedKey: "" },
      }, table, emptyEl);

      const rowsMap = new Map();
      const itemMap = new Map();
      let rowCount = 0;
      let selectedKey = "";

      const onTbodyClick = opts.onSelect
        ? (e) => {
            if (e.target?.closest?.("button,input,select,textarea,a")) return;
            const tr = e.target?.closest?.("tr[data-row-key]");
            if (!tr || !tbody.contains(tr)) return;
            const key = tr.dataset.rowKey;
            if (key !== undefined) opts.onSelect(key, itemMap.get(key));
          }
        : null;
      if (onTbodyClick) tbody.addEventListener("click", onTbodyClick);

      return {
        el: wrap,
        table,
        tbody,
        getRow: (k) => rowsMap.get(String(k)) || null,
        state: () => ({ rowCount, selectedKey }),
        setRows(items, { selectedKey: nextSel = null, preserveKey = null } = {}) {
          const list = Array.isArray(items) ? items : [];
          rowCount = list.length;
          selectedKey = nextSel !== null && nextSel !== undefined ? String(nextSel) : "";
          patchData(wrap, "rowCount", rowCount);
          patchData(wrap, "selectedKey", selectedKey);
          patchHidden(table, rowCount === 0);
          patchHidden(emptyEl, rowCount > 0);

          const liveKeys = new Set();
          for (const item of list) liveKeys.add(String(opts.rowKey(item)));
          for (const [k, tr] of rowsMap) {
            if (!liveKeys.has(k)) {
              tr.remove();
              rowsMap.delete(k);
              itemMap.delete(k);
            }
          }

          const preserveStr = preserveKey !== null && preserveKey !== undefined ? String(preserveKey) : null;
          list.forEach((item, idx) => {
            const key = String(opts.rowKey(item));
            itemMap.set(key, item);
            let tr = rowsMap.get(key);
            if (!tr) {
              tr = el("tr", { dataset: { rowKey: key } });
              if (opts.onSelect) tr.style.cursor = "pointer";
              for (const c of cols) {
                tr.appendChild(el("td", {
                  class: (c.align === "right" ? "num-col" : "") + (c.className ? " " + c.className : ""),
                  dataset: { col: c.key },
                }));
              }
              rowsMap.set(key, tr);
            }
            const isSelected = selectedKey !== "" && key === selectedKey;
            const isPreserved = preserveStr !== null && key === preserveStr;
            patchData(tr, "selected", String(isSelected));
            opts.renderRow(item, tr, { isSelected, isPreserved });

            // Reorder cleanly without detaching the preserved row (keeps focused input intact).
            const currentAtIdx = tbody.children[idx];
            if (currentAtIdx !== tr) {
              if (isPreserved && tr.parentNode === tbody) {
                // Move sibling rows before/after the preserved row instead of moving the preserved row itself.
                let guard = tbody.children.length;
                while (guard-- > 0 && tbody.children[idx] && tbody.children[idx] !== tr) {
                  tbody.insertBefore(tbody.children[idx], tr.nextSibling);
                }
              } else {
                tbody.insertBefore(tr, currentAtIdx || null);
              }
            }
          });
        },
        destroy() {
          if (onTbodyClick) tbody.removeEventListener("click", onTbodyClick);
          rowsMap.clear();
          itemMap.clear();
        },
      };
    },
  };

  /* --------------------------------------------------------------------------
     8. PixelAvatar
     @contract Deterministic 64x64@2x (32px CSS default, 16x16 crispEdges grid)
               transparent-alpha SVG pixel-creature generator keyed by worker
               name/noun with zero network calls and zero opaque background fill.
     @props    create({ name, size=32, dead=false, title? })
               hash(seed) -> uint32 (FNV-1a)
     @dom      <span class="ui-avatar" data-ui="pixel-avatar" data-seed="<base>"
                 data-kind="mascot|generated" data-dead="true|false"
                 aria-hidden="true" style="width:..;height:..">
                 <svg viewBox="0 0 16 16" width=".." height=".."
                   shape-rendering="crispEdges"><rect .../>...</svg>
               </span>
     @api      { el, update({ name?, size?, dead?, title? }), state(), destroy() }
     -------------------------------------------------------------------------- */
  const MASCOTS = Object.assign(Object.create(null), {
    "salmon-sushi": {
      pal: { O: "#fb7185", S: "#f97316", P: "#fed7aa", W: "#f8fafc", G: "#cbd5e1", N: "#1e293b" },
      grid: [
        "................", "................", "....SSSSSSSS....", "..SSOPSOOPSOSS..",
        ".SSOPSSOPSSOPSS.", ".SOPSNNPPNNSPOS.", ".SOSNNNWWNNNSOS.", "..WWNNWWWWNNWW..",
        "..WWNNWWWWNNWW..", "..GGNNWWWWNNWW..", "..GGNNWWGGNNGG..", "...GNNGGGGNNG...",
        "....NNNNNNNN....", "................", "................", "................",
      ],
    },
    "honey-bee": {
      pal: { A: "#fbbf24", O: "#f59e0b", K: "#18181b", C: "#67e8f9", W: "#e0f2fe" },
      grid: [
        "................", "...CCC....CCC...", "..CWWWC..CWWWC..", "..CWWWC..CWWWC..",
        "...CCCAAAAACC...", "....AAAAAAAA....", "...AAKKKKKKAA...", "..AAKWWKKWWKAA..",
        "..AAKKKKKKKKAA..", "..AAAAAAAAAAAA..", "..AAKKKKKKKKAA..", "...AAOOOOOOAA...",
        "....AAKKKKAA....", ".....AAOOAA.....", ".......KK.......", "................",
      ],
    },
    "cobalt-otter": {
      pal: { B: "#2563eb", L: "#60a5fa", S: "#cbd5e1", W: "#f8fafc", K: "#0f172a", C: "#22d3ee" },
      grid: [
        "................", "...BB......BB...", "..BLLB....BLLB..", "..BBBBBBBBBBBB..",
        "..BLLLLLLLLLLB..", "..BLWKWLLWKWLB..", "..BLLLLKKLLLLB..", "..BLSSSSSSSSLB..",
        "...BSSSSSSSSB...", "..BBBBBBBBBBBB..", "..BLLLCCCCLLLB..", "..BLLCWCCWCLLB..",
        "..BLLLCCCCLLLB..", "...BBBBBBBBBB...", "....BB....BB....", "................",
      ],
    },
    "lightning-maggot": {
      pal: { Y: "#fde047", C: "#22d3ee", D: "#1e293b", W: "#f8fafc", K: "#0f172a", G: "#84cc16", L: "#bef264" },
      grid: [
        ".......YY.......", "......YY........", ".....YYYY.......", ".......Y........",
        "....CCCCCC......", "...CDDDDDDC.....", "..CCDYKYKYCC....", "..CCDYWYKYCC....",
        "...CDYYYYDC.....", "....CCGGCC......", "...CGLLLLGC.....", "..CGLGLLGLGC....",
        "...CGLLLLGC.....", "....CCCCCC......", "................", "................",
      ],
    },
  });

  const PIXEL_PALETTES = [
    ["#38bdf8", "#0284c7", "#fde047", "#f8fafc"],
    ["#34d399", "#059669", "#a7f3d0", "#f8fafc"],
    ["#fb923c", "#ea580c", "#fef08a", "#f8fafc"],
    ["#c084fc", "#7e22ce", "#f0abfc", "#f8fafc"],
    ["#f472b6", "#db2777", "#fde68a", "#f8fafc"],
    ["#facc15", "#ca8a04", "#22d3ee", "#f8fafc"],
  ];

  function hashSeed(str) {
    const s = String(str ?? "");
    let h = 2166136261 >>> 0;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h >>> 0;
  }

  function normalizeAvatarSeed(name) {
    const clean = String(name || "worker").trim().toLowerCase().replace(/^@/, "");
    return clean.replace(/-\d+$/, "") || "worker";
  }

  const PixelAvatar = {
    hash: hashSeed,
    seedOf: normalizeAvatarSeed,

    create(opts = {}) {
      const root = el("span", {
        class: `ui-avatar${opts.className ? " " + opts.className : ""}`,
        "aria-hidden": "true",
        dataset: { ui: "pixel-avatar" },
      });
      let lastSeed = null;
      let lastSize = null;
      let cur = { seed: "", kind: "generated", size: opts.size ?? 32, dead: Boolean(opts.dead) };

      const update = (p = {}) => {
        const seed = p.name !== undefined
          ? normalizeAvatarSeed(p.name)
          : (lastSeed ?? normalizeAvatarSeed(opts.name));
        const size = p.size !== undefined ? Number(p.size) : (lastSize ?? Number(opts.size ?? 32));
        const dead = p.dead !== undefined ? Boolean(p.dead) : cur.dead;
        cur.seed = seed;
        cur.size = size;
        cur.dead = dead;

        patchData(root, "seed", seed);
        patchData(root, "dead", String(dead));
        if (p.title !== undefined) patchAttr(root, "title", p.title || null);
        root.style.width = `${size}px`;
        root.style.height = `${size}px`;

        if (seed === lastSeed && size === lastSize) return;
        lastSeed = seed;
        lastSize = size;

        const svgEl = svg("svg", {
          xmlns: SVG_NS,
          viewBox: "0 0 16 16",
          width: size,
          height: size,
          "shape-rendering": "crispEdges",
        });
        const mascot = Object.prototype.hasOwnProperty.call(MASCOTS, seed) ? MASCOTS[seed] : null;
        cur.kind = mascot ? "mascot" : "generated";
        patchData(root, "kind", cur.kind);

        if (mascot) {
          for (let y = 0; y < 16; y++) {
            const row = mascot.grid[y];
            for (let x = 0; x < 16; x++) {
              const col = mascot.pal[row[x]];
              if (col) svgEl.appendChild(svg("rect", { x, y, width: 1, height: 1, fill: col }));
            }
          }
        } else {
          const h = hashSeed(seed);
          const pal = PIXEL_PALETTES[h % PIXEL_PALETTES.length];
          let s = (h ^ 0x9e3779b9) >>> 0;
          const next = () => {
            s ^= s << 13;
            s ^= s >>> 17;
            s ^= s << 5;
            return s >>> 0;
          };
          for (let y = 2; y <= 13; y++) {
            for (let x = 2; x <= 7; x++) {
              const dist = Math.hypot((x - 7.5) / 5.5, (y - 7.8) / 5.8);
              const r = next() % 100;
              let col = null;
              if (y === 6 && x === 5) col = pal[3];
              else if (y === 6 && x === 6) col = "#0f172a";
              else if (dist < 0.72 && r < 78) col = r < 22 ? pal[2] : pal[0];
              else if (dist < 0.96 && r < 46) col = pal[1];
              if (col) {
                svgEl.appendChild(svg("rect", { x, y, width: 1, height: 1, fill: col }));
                svgEl.appendChild(svg("rect", { x: 15 - x, y, width: 1, height: 1, fill: col }));
              }
            }
          }
        }
        root.replaceChildren(svgEl);
      };

      update(opts);
      return {
        el: root,
        update,
        state: () => ({ ...cur }),
        destroy() {},
      };
    },
  };

  /* --------------------------------------------------------------------------
     9. ToastBanner (`UI.Banner` + `UI.toast`)
     @contract Contextual inline status/error banner and floating deduplicated
               toasts with accessible roles (`alert` for errors, `status` else).
     @props    Banner.bind(nodeEl) -> { el, show(message, {tone="err"}), clear(), state() }
               toast(message, tone="ok", { stay=false, host? }) -> HTMLElement|null
     @dom      banner: data-ui="banner" data-tone="info|ok|warn|err"
                       data-visible="true|false" role="alert|status" hidden
               toast:  data-ui="toast" data-tone="ok|info|warn|err"
                       data-msg="<message>" role="alert|status"
     -------------------------------------------------------------------------- */
  const Banner = {
    bind(nodeEl) {
      if (!nodeEl) return null;
      nodeEl.classList.add("ui-banner");
      const cur = { visible: !nodeEl.hidden, tone: nodeEl.dataset.tone || "info", message: nodeEl.textContent || "" };
      patchData(nodeEl, "ui", "banner");
      patchData(nodeEl, "visible", String(cur.visible));

      return {
        el: nodeEl,
        show(message, { tone = "err" } = {}) {
          cur.message = String(message ?? "");
          cur.tone = tone || "info";
          cur.visible = Boolean(cur.message);
          patchText(nodeEl, cur.message);
          patchData(nodeEl, "tone", cur.tone);
          patchData(nodeEl, "visible", String(cur.visible));
          patchAttr(nodeEl, "role", cur.tone === "err" ? "alert" : "status");
          patchHidden(nodeEl, !cur.visible);
        },
        clear() {
          cur.message = "";
          cur.visible = false;
          patchText(nodeEl, "");
          patchData(nodeEl, "visible", "false");
          patchHidden(nodeEl, true);
        },
        state: () => ({ ...cur }),
        destroy() {},
      };
    },
  };

  function uiToast(message, tone = "ok", { stay = false, host = null } = {}) {
    const target = host || (typeof document !== "undefined" ? document.getElementById("toastHost") : null);
    if (!target) return null;
    const msg = String(message ?? "");
    if ([...target.children].some((n) => n.dataset?.msg === msg || n.textContent === msg)) return null;
    const node = el("div", {
      class: `toast ${tone} ui-toast`,
      role: tone === "err" ? "alert" : "status",
      dataset: { ui: "toast", tone, msg },
    }, icon(tone === "err" ? "x" : "check", 15), document.createTextNode(msg));
    target.appendChild(node);
    const drop = () => {
      if (node.style) {
        node.style.transition = "opacity .25s ease";
        node.style.opacity = "0";
      }
      setTimeout(() => node.remove(), 260);
    };
    if (tone !== "err") {
      if (!stay) setTimeout(drop, 2400);
      return node;
    }
    if (!stay) setTimeout(drop, 8000);
    const close = el("button", {
      type: "button",
      class: "icon-btn",
      "aria-label": "Dismiss",
      onclick: drop,
    }, icon("x", 14));
    node.appendChild(close);
    return node;
  }

  // Canonical registry of every allowed static `data-ui` token (primitives + documented
  // structural regions in `body.html` / `admin.js`). Enforced at build time by `build/webui_gen.zig`.
  const UI_KINDS = Object.freeze([
    "action-button",
    "banner",
    "chat-stage-head",
    "collapsible-pane",
    "data-table",
    "domain-pane",
    "field-row",
    "meter-bar",
    "pixel-avatar",
    "runtime-strip",
    "segmented-control",
    "status-pill",
    "toast",
  ]);

  const SushiUI = {
    UI_KINDS,
    el,
    svg,
    icon,
    patchText,
    patchHidden,
    patchAttr,
    patchData,
    CollapsiblePane,
    SegmentedControl,
    StatusPill,
    MeterBar,
    ActionButton,
    FieldRow,
    DataTable,
    PixelAvatar,
    Banner,
    toast: uiToast,
  };

  if (typeof window !== "undefined") window.SushiUI = SushiUI;
  if (typeof globalThis !== "undefined") globalThis.SushiUI = SushiUI;
  if (typeof module !== "undefined" && module.exports) module.exports = SushiUI;
})();
