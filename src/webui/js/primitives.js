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
        continue;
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
    if (attrs && attrs.value !== undefined && attrs.value !== null && attrs.value !== false) {
      node.value = String(attrs.value);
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
  const activePanes = new WeakMap();
  let paneSeq = 0;

  const CollapsiblePane = {
    closeGroup(group, exceptId = null) {
      const members = paneGroups.get(group);
      if (!members) return;
      for (const ctrl of [...members]) {
        if (ctrl.id !== exceptId && ctrl.isOpen()) {
          ctrl.close({ reason: "group", focusTrigger: false });
        }
      }
    },

    bind(paneEl, triggerEl = null, opts = {}) {
      if (!paneEl) return null;
      const prior = activePanes.get(paneEl);
      if (prior) {
        if (prior.trigger && prior.trigger !== triggerEl) {
          patchAttr(prior.trigger, "aria-controls", null);
          patchAttr(prior.trigger, "aria-expanded", null);
          patchData(prior.trigger, "uiTrigger", null);
          patchData(prior.trigger, "state", null);
        }
        prior.destroy();
      }

      const id = opts.id || paneEl.id || `pane-${++paneSeq}`;
      if (!paneEl.id) paneEl.id = id;
      const group = opts.group || null;
      const closeOnEscape = opts.closeOnEscape !== false;
      const canClose = typeof opts.canClose === "function" ? opts.canClose : null;
      let openState = opts.open !== undefined ? Boolean(opts.open) : !paneEl.hidden;
      let destroyed = false;
      const cleanups = [];

      patchData(paneEl, "ui", "collapsible-pane");
      patchData(paneEl, "paneId", id);
      if (group) patchData(paneEl, "group", group);
      if (!paneEl.getAttribute("role")) paneEl.setAttribute("role", "region");
      if (triggerEl) {
        triggerEl.classList.add("ui-pane-trigger");
        patchAttr(triggerEl, "aria-controls", paneEl.id);
        patchData(triggerEl, "uiTrigger", id);
      }

      const sync = () => {
        if (destroyed) return;
        patchHidden(paneEl, !openState);
        patchData(paneEl, "state", openState ? "open" : "closed");
        if (triggerEl) {
          patchAttr(triggerEl, "aria-expanded", String(openState));
          patchData(triggerEl, "state", openState ? "open" : "closed");
        }
      };

      const doClose = ({ reason = "api", focusTrigger = false, skipCanClose = false } = {}) => {
        if (destroyed || !openState) return false;
        if (reason === "trigger" && triggerEl?.disabled) return false;
        if (!skipCanClose && canClose && !canClose({ reason })) return false;
        openState = false;
        sync();
        if (
          focusTrigger &&
          triggerEl &&
          triggerEl.isConnected &&
          !triggerEl.hidden &&
          !triggerEl.disabled &&
          typeof triggerEl.focus === "function"
        ) {
          triggerEl.focus({ preventScroll: true });
        }
        opts.onToggle?.(false, { reason });
        return true;
      };

      const ctrl = {
        id,
        el: paneEl,
        trigger: triggerEl,
        isOpen: () => openState,
        state: () => ({ id, group, open: openState }),
        sync,
        open({ reason = "api" } = {}) {
          if (destroyed) return;
          if (reason !== "api" && triggerEl?.disabled) return;
          if (group) CollapsiblePane.closeGroup(group, id);
          if (openState) return;
          openState = true;
          sync();
          opts.onToggle?.(true, { reason });
        },
        close({ reason = "api", focusTrigger = false } = {}) {
          doClose({ reason, focusTrigger });
        },
        toggle(reason = "trigger") {
          if (destroyed) return;
          if (triggerEl && triggerEl.disabled) return;
          if (openState) ctrl.close({ reason });
          else ctrl.open({ reason });
        },
        destroy() {
          if (destroyed) return;
          destroyed = true;
          if (activePanes.get(paneEl) === ctrl) activePanes.delete(paneEl);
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

      activePanes.set(paneEl, ctrl);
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
          if (destroyed || e.key !== "Escape" || !openState || e.defaultPrevented || e.isComposing) return;
          if (triggerEl?.disabled) return;
          if (canClose && !canClose({ reason: "escape" })) return;
          e.preventDefault();
          e.stopPropagation();
          doClose({ reason: "escape", focusTrigger: true, skipCanClose: true });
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
      let destroyed = false;
      const buttons = new Map();
      const optionMap = new Map();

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
        let tabTarget = null;
        if (isTabs || isRadio) {
          let firstEnabled = null;
          for (const opt of options) {
            if (locked || opt.disabled) continue;
            const v = String(opt.value);
            if (firstEnabled === null) firstEnabled = v;
            if (v === value) { tabTarget = v; break; }
          }
          if (tabTarget === null) tabTarget = firstEnabled;
        }
        for (const opt of options) {
          const val = String(opt.value);
          const btn = buttons.get(val);
          if (!btn) continue;
          const sel = val === value;
          patchData(btn, "selected", String(sel));
          if (isTabs) {
            patchAttr(btn, "aria-selected", String(sel));
            patchAttr(btn, "tabindex", val === tabTarget ? "0" : "-1");
          } else if (isRadio) {
            patchAttr(btn, "aria-checked", String(sel));
            patchAttr(btn, "tabindex", val === tabTarget ? "0" : "-1");
          } else {
            patchAttr(btn, "aria-pressed", String(sel));
          }
          btn.disabled = locked || Boolean(opt.disabled);
        }
      };

      const select = (next, { silent = false, focus = false } = {}) => {
        if (destroyed) return;
        const nextStr = String(next);
        const opt = optionMap.get(nextStr);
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
        optionMap.clear();
        root.replaceChildren();
        for (const opt of options) {
          const val = String(opt.value);
          optionMap.set(val, opt);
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
          });
          buttons.set(val, btn);
          root.appendChild(btn);
        }
        paint();
      };

      const onClick = (e) => {
        if (destroyed || locked) return;
        const btn = e.target?.closest?.("button[data-value]");
        if (!btn || !root.contains(btn) || btn.disabled) return;
        const val = btn.dataset.value;
        const opt = optionMap.get(val);
        if (!opt || opt.disabled || val === value) return;
        select(val, { silent: false });
      };

      const onKeyDown = (e) => {
        if (destroyed || locked || !(isTabs || isRadio)) return;
        const isFwd = e.key === "ArrowRight" || (isRadio && e.key === "ArrowDown");
        const isBack = e.key === "ArrowLeft" || (isRadio && e.key === "ArrowUp");
        if (!isFwd && !isBack && e.key !== "Home" && e.key !== "End") return;
        const enabled = options.filter((o) => !o.disabled);
        if (!enabled.length) return;
        const activeBtn = typeof document !== "undefined" ? document.activeElement?.closest?.("button[data-value]") : null;
        const curVal = activeBtn && root.contains(activeBtn) ? activeBtn.dataset.value : value;
        const curIdx = enabled.findIndex((o) => String(o.value) === curVal);
        let nextIdx;
        if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = enabled.length - 1;
        else if (isFwd) nextIdx = curIdx < 0 ? 0 : (curIdx + 1) % enabled.length;
        else nextIdx = curIdx < 0 ? enabled.length - 1 : (curIdx - 1 + enabled.length) % enabled.length;
        const next = enabled[nextIdx];
        if (!next) return;
        e.preventDefault();
        select(next.value, { silent: false, focus: true });
      };
      root.addEventListener("click", onClick);
      if (isTabs || isRadio) root.addEventListener("keydown", onKeyDown);

      rebuild();
      return {
        el: root,
        getValue: () => value,
        setValue: (next, setOpts = {}) => select(next, setOpts),
        setLocked(on) {
          if (destroyed) return;
          locked = Boolean(on);
          paint();
        },
        setOptions(nextOpts, nextValue) {
          if (destroyed) return;
          options = Array.isArray(nextOpts) ? nextOpts.map((o) => ({ ...o })) : [];
          if (nextValue !== undefined) value = String(nextValue);
          else if (!options.some((o) => String(o.value) === value)) value = String(options[0]?.value ?? "");
          rebuild();
        },
        updateOption(val, patch) {
          if (destroyed || !patch) return;
          const key = String(val);
          const opt = optionMap.get(key);
          if (!opt) return;
          Object.assign(opt, patch);
          const btn = buttons.get(key);
          if (btn) {
            if (patch.label !== undefined) patchText(btn, patch.label);
            if (patch.title !== undefined) patchAttr(btn, "title", patch.title);
            if (patch.tip !== undefined) patchData(btn, "tip", patch.tip || null);
            if (patch.term !== undefined) patchData(btn, "term", patch.term || null);
          }
          if (patch.disabled !== undefined) paint();
        },
        state: () => ({ value, locked, options: options.map((o) => ({ value: String(o.value), label: o.label, disabled: Boolean(o.disabled) })) }),
        destroy() {
          if (destroyed) return;
          destroyed = true;
          root.removeEventListener("click", onClick);
          root.removeEventListener("keydown", onKeyDown);
        },
      };
    },

    bind(groupEl, opts = {}) {
      if (!groupEl) return null;
      const mode = opts.mode || "group";
      const isTabs = mode === "tablist";
      const isRadio = mode === "radiogroup";
      const attr = opts.attr || "data-value";
      const buttons = [...groupEl.querySelectorAll(`button[${attr}]`)];
      const buttonMap = new Map();
      const preLockDisabled = new WeakSet();
      for (const btn of buttons) {
        const v = btn.getAttribute(attr);
        if (v !== null) buttonMap.set(v, btn);
        if (btn.disabled) preLockDisabled.add(btn);
      }
      const ariaStateAttr = isTabs ? "aria-selected" : isRadio ? "aria-checked" : "aria-pressed";
      let locked = Boolean(opts.locked);
      let destroyed = false;
      let value = opts.value !== undefined
        ? String(opts.value)
        : (buttons.find((b) => b.getAttribute(ariaStateAttr) === "true")?.getAttribute(attr)
          ?? buttons[0]?.getAttribute(attr)
          ?? "");

      patchData(groupEl, "ui", "segmented-control");
      const paint = () => {
        patchData(groupEl, "value", value);
        patchData(groupEl, "locked", String(locked));
        let tabTarget = null;
        if (isTabs || isRadio) {
          let firstEnabled = null;
          for (const btn of buttons) {
            if (locked || btn.disabled) continue;
            if (!firstEnabled) firstEnabled = btn;
            if (btn.getAttribute(attr) === value) { tabTarget = btn; break; }
          }
          if (!tabTarget) tabTarget = firstEnabled;
        }
        for (const btn of buttons) {
          const sel = btn.getAttribute(attr) === value;
          patchData(btn, "selected", String(sel));
          if (isTabs) {
            patchAttr(btn, "aria-selected", String(sel));
            patchAttr(btn, "tabindex", btn === tabTarget ? "0" : "-1");
          } else if (isRadio) {
            patchAttr(btn, "aria-checked", String(sel));
            patchAttr(btn, "tabindex", btn === tabTarget ? "0" : "-1");
          } else {
            patchAttr(btn, "aria-pressed", String(sel));
          }
          if (locked) btn.disabled = true;
        }
      };

      const select = (next, { silent = false, focus = false } = {}) => {
        if (destroyed) return;
        const nextStr = String(next);
        const btn = buttonMap.get(nextStr);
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
        if (destroyed || locked) return;
        const btn = e.target?.closest?.(`button[${attr}]`);
        if (!btn || !groupEl.contains(btn) || btn.disabled) return;
        const next = btn.getAttribute(attr);
        if (next !== null && next !== value) select(next, { silent: false });
      };
      const onKeyDown = (e) => {
        if (destroyed || locked || !(isTabs || isRadio)) return;
        const isFwd = e.key === "ArrowRight" || (isRadio && e.key === "ArrowDown");
        const isBack = e.key === "ArrowLeft" || (isRadio && e.key === "ArrowUp");
        if (!isFwd && !isBack && e.key !== "Home" && e.key !== "End") return;
        const btns = buttons.filter((b) => !b.disabled);
        if (!btns.length) return;
        const activeBtn = typeof document !== "undefined" ? document.activeElement?.closest?.(`button[${attr}]`) : null;
        const curVal = activeBtn && groupEl.contains(activeBtn) ? activeBtn.getAttribute(attr) : value;
        const curIdx = btns.findIndex((b) => b.getAttribute(attr) === curVal);
        let nextIdx;
        if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = btns.length - 1;
        else if (isFwd) nextIdx = curIdx < 0 ? 0 : (curIdx + 1) % btns.length;
        else nextIdx = curIdx < 0 ? btns.length - 1 : (curIdx - 1 + btns.length) % btns.length;
        const target = btns[nextIdx];
        if (!target) return;
        e.preventDefault();
        select(target.getAttribute(attr), { silent: false, focus: true });
      };
      groupEl.addEventListener("click", onClick);
      if (isTabs || isRadio) groupEl.addEventListener("keydown", onKeyDown);
      paint();

      return {
        el: groupEl,
        getValue: () => value,
        setValue: (next, setOpts = {}) => select(next, setOpts),
        setLocked(on) {
          if (destroyed) return;
          const nextLocked = Boolean(on);
          if (nextLocked === locked) return;
          if (nextLocked) {
            for (const btn of buttons) {
              if (btn.disabled) preLockDisabled.add(btn);
              else preLockDisabled.delete(btn);
            }
          }
          locked = nextLocked;
          for (const btn of buttons) btn.disabled = locked || preLockDisabled.has(btn);
          paint();
        },
        state: () => ({ value, locked }),
        destroy() {
          if (destroyed) return;
          destroyed = true;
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
      const onClick = typeof opts.onClick === "function" ? opts.onClick : null;
      const cur = {
        label: opts.label || "",
        tone: opts.tone || "neutral",
        dot: opts.dot || null,
        iconName: opts.iconName || null,
        disabled: Boolean(opts.disabled),
        hidden: Boolean(opts.hidden),
      };
      const dotEl = el("span", { class: "dot", "aria-hidden": "true", hidden: !cur.dot });
      const iconEl = el("span", { class: "ui-pill-icon", "aria-hidden": "true", hidden: !cur.iconName });
      if (cur.iconName) iconEl.appendChild(icon(cur.iconName, 12));
      const labelEl = el("span", { class: "ui-pill-label" + (opts.mono ? " mono" : ""), text: cur.label });
      const root = el(tag, {
        id: opts.id || null,
        type: tag === "button" ? "button" : null,
        role: onClick && tag !== "button" ? "button" : null,
        tabindex: onClick && tag !== "button" ? (cur.disabled ? "-1" : "0") : null,
        disabled: tag === "button" ? cur.disabled : null,
        "aria-disabled": tag !== "button" && cur.disabled ? "true" : null,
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
      }, dotEl, iconEl, labelEl);

      const clickHandler = onClick
        ? (e) => {
            if (cur.disabled) return;
            onClick(e);
          }
        : null;
      const keyHandler = onClick && tag !== "button"
        ? (e) => {
            if (cur.disabled || (e.key !== "Enter" && e.key !== " ")) return;
            e.preventDefault();
            onClick(e);
          }
        : null;
      if (clickHandler) root.addEventListener("click", clickHandler);
      if (keyHandler) root.addEventListener("keydown", keyHandler);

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
          const nextCls = cur.dot ? `dot ${cur.dot}` : "dot";
          if (dotEl.className !== nextCls) dotEl.className = nextCls;
        }
        if (p.iconName !== undefined) {
          const nextIcon = p.iconName || null;
          if (nextIcon !== cur.iconName) {
            cur.iconName = nextIcon;
            if (cur.iconName) iconEl.replaceChildren(icon(cur.iconName, 12));
            else iconEl.replaceChildren();
            patchHidden(iconEl, !cur.iconName);
          }
        }
        if (p.disabled !== undefined) {
          cur.disabled = Boolean(p.disabled);
          if (tag === "button") {
            root.disabled = cur.disabled;
          } else {
            patchAttr(root, "aria-disabled", cur.disabled ? "true" : null);
            if (onClick) patchAttr(root, "tabindex", cur.disabled ? "-1" : "0");
          }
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
          if (clickHandler) root.removeEventListener("click", clickHandler);
          if (keyHandler) root.removeEventListener("keydown", keyHandler);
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
    const rawV = Number(value);
    const v = Number.isFinite(rawV) ? Math.max(0, rawV) : 0;
    const rawM = Number(max);
    const m = Number.isFinite(rawM) && rawM > 0 ? rawM : 0;
    const pct = m > 0 ? Math.min(100, Math.max(0, Math.round((v / m) * 100))) : 0;
    let tone = fallbackTone || "info";
    if (thresholds && typeof thresholds === "object") {
      const hasErr = thresholds.err != null && thresholds.err !== "" && Number.isFinite(Number(thresholds.err));
      const hasWarn = thresholds.warn != null && thresholds.warn !== "" && Number.isFinite(Number(thresholds.warn));
      if (hasErr && pct >= Number(thresholds.err)) tone = "err";
      else if (hasWarn && pct >= Number(thresholds.warn)) tone = "warn";
      else tone = "ok";
    }
    return { value: v, max: m, pct, tone };
  }

  const MeterBar = {
    compute: computeMeter,

    sync(wrapOrTrack, fillEl, { value = 0, max = 100, thresholds = null, tone = "info", ariaValueText = undefined } = {}) {
      const m = computeMeter(value, max, thresholds, tone);
      if (wrapOrTrack) {
        patchData(wrapOrTrack, "ui", "meter-bar");
        patchData(wrapOrTrack, "value", m.value);
        patchData(wrapOrTrack, "max", m.max);
        patchData(wrapOrTrack, "pct", m.pct);
        patchData(wrapOrTrack, "tone", m.tone);
        const role = wrapOrTrack.getAttribute("role");
        const track = (role === "meter" || role === "progressbar")
          ? wrapOrTrack
          : (wrapOrTrack.querySelector?.('[role="meter"],[role="progressbar"]') || wrapOrTrack);
        patchAttr(track, "aria-valuenow", String(m.pct));
        if (ariaValueText !== undefined) patchAttr(track, "aria-valuetext", ariaValueText || null);
      }
      const nextWidth = `${m.pct}%`;
      if (fillEl && fillEl.style.width !== nextWidth) fillEl.style.width = nextWidth;
      return m;
    },

    create(opts = {}) {
      let curThresholds = opts.thresholds || null;
      let curTone = opts.tone || "info";
      let curState = { value: 0, max: 100, pct: 0, tone: curTone };
      let destroyed = false;

      const leftEl = el("span", { class: "ui-meter-left" });
      const rightCapEl = el("span", { class: "ui-meter-right-cap", hidden: true });
      const actionsEl = el("span", { class: "ui-meter-actions", hidden: true });
      const rightEl = el("span", { class: "ui-meter-right" }, rightCapEl, actionsEl);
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
          if (slot.childNodes.length) slot.replaceChildren();
        } else if (typeof content === "string" || typeof content === "number") {
          const s = String(content);
          if (slot.childNodes.length === 1 && slot.firstChild.nodeType === 3) {
            if (slot.firstChild.nodeValue !== s) slot.firstChild.nodeValue = s;
          } else {
            slot.replaceChildren(document.createTextNode(s));
          }
        } else {
          slot.replaceChildren(content);
        }
      };

      const update = (p = {}) => {
        if (destroyed) return;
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
        if (p.ariaValueText !== undefined) patchAttr(trackEl, "aria-valuetext", p.ariaValueText || null);
        const nextWidth = `${curState.pct}%`;
        if (fillEl.style.width !== nextWidth) fillEl.style.width = nextWidth;

        if (p.captionLeft !== undefined) setSlot(leftEl, p.captionLeft);
        if (p.captionRight !== undefined) {
          setSlot(rightCapEl, p.captionRight);
          patchHidden(rightCapEl, !rightCapEl.childNodes.length && !rightCapEl.textContent);
        }
        if (p.actions !== undefined) {
          setSlot(actionsEl, p.actions);
          patchHidden(actionsEl, !actionsEl.childNodes.length && !actionsEl.textContent);
        }

        const hasHead = Boolean(
          leftEl.textContent || leftEl.childNodes.length ||
          rightCapEl.textContent || rightCapEl.childNodes.length ||
          actionsEl.textContent || actionsEl.childNodes.length
        );
        patchHidden(headEl, !hasHead);
        if (p.hidden !== undefined) patchHidden(root, p.hidden);
      };

      update(opts);
      return {
        el: root,
        update,
        state: () => ({ ...curState }),
        destroy() { destroyed = true; },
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
      let baseLabel = String(opts.label ?? "");
      let busy = false;
      let busyHadFocus = false;
      let destroyed = false;
      let variant = opts.variant || "default";
      let disabled = Boolean(opts.disabled);
      let pressed = opts.pressed !== undefined && opts.pressed !== null ? Boolean(opts.pressed) : null;
      const size = opts.size || "sm";
      const extraCls = opts.className ? ` ${opts.className}` : "";

      const initCls = () => {
        const sizeCls = size === "md" ? "" : ` ${size}`;
        const varCls = variant && variant !== "default" ? ` ${variant}` : "";
        return `btn${sizeCls}${varCls} ui-btn${extraCls}`;
      };

      const labelNode = el("span", { class: "ui-btn-label", text: baseLabel, hidden: !baseLabel });
      const iconNode = opts.iconName ? icon(opts.iconName, size === "xs" ? 12 : 14) : null;
      const btn = el("button", {
        id: opts.id || null,
        type: opts.type || "button",
        class: initCls(),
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

      const restoreFocus = () => {
        if (typeof document === "undefined") return;
        const active = document.activeElement;
        if (
          (!active || active === document.body) &&
          btn.isConnected &&
          !btn.disabled &&
          !btn.hidden &&
          typeof btn.focus === "function"
        ) {
          btn.focus({ preventScroll: true });
        }
      };

      const ctrl = {
        el: btn,
        setLabel(t) {
          if (destroyed) return;
          baseLabel = String(t ?? "");
          if (!busy) {
            patchText(labelNode, baseLabel);
            patchHidden(labelNode, !baseLabel);
          }
        },
        setVariant(v) {
          if (destroyed) return;
          const prev = variant;
          variant = v || "default";
          if (prev && prev !== "default") btn.classList.remove(prev);
          if (variant && variant !== "default") btn.classList.add(variant);
          patchData(btn, "variant", variant);
        },
        setDisabled(d) {
          if (destroyed) return;
          disabled = Boolean(d);
          btn.disabled = busy || disabled;
        },
        setPressed(p) {
          if (destroyed) return;
          pressed = p === null || p === undefined ? null : Boolean(p);
          patchAttr(btn, "aria-pressed", pressed === null ? null : String(pressed));
        },
        setHidden(h) {
          if (destroyed) return;
          patchHidden(btn, h);
        },
        setTitle(t) {
          if (destroyed) return;
          patchAttr(btn, "title", t || null);
        },
        setBusy(on, busyText) {
          if (destroyed) return;
          const next = Boolean(on);
          if (next === busy && (!next || busyText === undefined)) return;
          if (next && !busy) {
            busyHadFocus = typeof document !== "undefined" && document.activeElement === btn;
          }
          busy = next;
          btn.disabled = busy || disabled;
          patchAttr(btn, "aria-busy", busy ? "true" : null);
          patchData(btn, "busy", String(busy));
          const shown = busy ? (busyText || opts.busyLabel || baseLabel) : baseLabel;
          patchText(labelNode, shown);
          patchHidden(labelNode, !shown);
          if (!busy && busyHadFocus) {
            busyHadFocus = false;
            restoreFocus();
          }
        },
        state: () => ({ label: baseLabel, variant, busy, disabled, pressed }),
        async run(busyText, fn) {
          if (destroyed || busy || disabled) return undefined;
          const hadFocus = typeof document !== "undefined" && document.activeElement === btn;
          busy = true;
          btn.disabled = true;
          patchAttr(btn, "aria-busy", "true");
          patchData(btn, "busy", "true");
          const shown = busyText || opts.busyLabel;
          if (shown) {
            patchText(labelNode, shown);
            patchHidden(labelNode, false);
          }
          try {
            return await fn();
          } finally {
            busy = false;
            if (!destroyed) {
              btn.disabled = disabled;
              patchAttr(btn, "aria-busy", null);
              patchData(btn, "busy", "false");
              patchText(labelNode, baseLabel);
              patchHidden(labelNode, !baseLabel);
              if (hadFocus) restoreFocus();
            }
          }
        },
        destroy() {
          if (destroyed) return;
          destroyed = true;
          if (clickHandler) btn.removeEventListener("click", clickHandler);
        },
      };

      const clickHandler = opts.onClick
        ? (e) => {
            if (destroyed || busy || disabled) return;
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
  let fieldSeq = 0;
  const FieldRow = {
    create(opts = {}) {
      const layout = opts.layout === "row" ? "row" : "stack";
      const st = { dirty: false, invalid: false, locked: false, error: "", warn: "" };
      let destroyed = false;
      const preLockDisabled = new WeakSet();
      const fid = ++fieldSeq;

      const labAttrs = {
        class: "ui-field-lab" + (opts.tip ? " tip-u" : ""),
        text: opts.label || "",
        tabindex: opts.tip && !opts.forId ? "0" : null,
        dataset: { tip: opts.tip || null, term: opts.term || null },
      };
      if (opts.forId) labAttrs.for = opts.forId;
      const labelEl = el(opts.forId ? "label" : "div", labAttrs);
      if (opts.badges) labelEl.appendChild(opts.badges);

      const helpEl = el("div", { class: "ui-field-help", text: opts.help || "", hidden: !opts.help });
      const hintEl = el("div", { id: `ui-field-hint-${fid}`, class: "ui-field-hint", text: opts.hint || "", hidden: !opts.hint });
      const warnEl = el("div", { id: `ui-field-warn-${fid}`, class: "ui-field-warn", role: "status", hidden: true });
      const errEl = el("div", { id: `ui-field-err-${fid}`, class: "ui-field-err", role: "alert", hidden: true });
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
      const ariaTarget = inputEl || (
        opts.control && typeof opts.control.matches === "function" && opts.control.matches('[role="radiogroup"],[role="group"]')
          ? opts.control
          : opts.control?.querySelector?.('[role="radiogroup"],[role="group"]') || null
      );
      const baseDescribedBy = (ariaTarget?.getAttribute?.("aria-describedby") || "")
        .split(/\s+/)
        .filter(Boolean);

      const syncDescribedBy = () => {
        if (!ariaTarget) return;
        const ids = [...baseDescribedBy];
        if (!hintEl.hidden && hintEl.id) ids.push(hintEl.id);
        if (!warnEl.hidden && warnEl.id) ids.push(warnEl.id);
        if (!errEl.hidden && errEl.id) ids.push(errEl.id);
        patchAttr(ariaTarget, "aria-describedby", ids.length ? ids.join(" ") : null);
      };
      syncDescribedBy();

      return {
        el: root,
        setError(msg) {
          if (destroyed) return;
          const s = msg ? String(msg) : "";
          st.error = s;
          st.invalid = Boolean(s);
          patchText(errEl, s);
          patchHidden(errEl, !s);
          patchData(root, "invalid", String(st.invalid));
          if (ariaTarget) patchAttr(ariaTarget, "aria-invalid", st.invalid ? "true" : null);
          syncDescribedBy();
        },
        setWarn(msg) {
          if (destroyed) return;
          const s = msg ? String(msg) : "";
          st.warn = s;
          patchText(warnEl, s);
          patchHidden(warnEl, !s);
          syncDescribedBy();
        },
        setHint(msg) {
          if (destroyed) return;
          const s = msg ? String(msg) : "";
          patchText(hintEl, s);
          patchHidden(hintEl, !s);
          syncDescribedBy();
        },
        setHelp(msg) {
          if (destroyed) return;
          const s = msg ? String(msg) : "";
          patchText(helpEl, s);
          patchHidden(helpEl, !s);
        },
        setDirty(on) {
          if (destroyed) return;
          st.dirty = Boolean(on);
          patchData(root, "dirty", String(st.dirty));
        },
        setLocked(on) {
          if (destroyed) return;
          const prevLocked = st.locked;
          st.locked = Boolean(on);
          patchData(root, "locked", String(st.locked));
          if (opts.lockInput !== false) {
            if (inputEl) {
              inputEl.disabled = st.locked;
            } else if (ariaTarget) {
              patchAttr(ariaTarget, "aria-disabled", String(st.locked));
              if (ariaTarget.getAttribute("role") === "radiogroup") {
                const btns = ariaTarget.querySelectorAll("button");
                if (st.locked && !prevLocked) {
                  for (const btn of btns) {
                    if (btn.disabled) preLockDisabled.add(btn);
                    else preLockDisabled.delete(btn);
                  }
                }
                for (const btn of btns) {
                  btn.disabled = st.locked || preLockDisabled.has(btn);
                }
              }
            }
          }
        },
        state: () => ({ ...st }),
        destroy() { destroyed = true; },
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
        scope: "col",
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
      let destroyed = false;

      const CLICK_SKIP = 'button,input,select,textarea,a,label,summary,[role="button"],[contenteditable]';
      const onTbodyClick = opts.onSelect
        ? (e) => {
            if (destroyed) return;
            if (e.target?.closest?.(CLICK_SKIP)) return;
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
        setSelectedKey(nextSel) {
          if (destroyed) return;
          const next = nextSel !== null && nextSel !== undefined ? String(nextSel) : "";
          if (next === selectedKey) return;
          const prevTr = selectedKey ? rowsMap.get(selectedKey) : null;
          if (prevTr) {
            patchData(prevTr, "selected", "false");
            if (opts.onSelect) patchAttr(prevTr, "aria-selected", "false");
          }
          selectedKey = next;
          patchData(wrap, "selectedKey", selectedKey);
          const nextTr = selectedKey ? rowsMap.get(selectedKey) : null;
          if (nextTr) {
            patchData(nextTr, "selected", "true");
            if (opts.onSelect) patchAttr(nextTr, "aria-selected", "true");
          }
        },
        setRows(items, { selectedKey: nextSel, preserveKey = null } = {}) {
          if (destroyed) return;
          const list = Array.isArray(items) ? items : [];
          const keyed = [];
          const keyIndex = new Map();
          for (const item of list) {
            const key = String(opts.rowKey(item));
            if (keyIndex.has(key)) {
              keyed[keyIndex.get(key)].item = item;
            } else {
              keyIndex.set(key, keyed.length);
              keyed.push({ key, item });
            }
          }

          rowCount = keyed.length;
          if (nextSel !== undefined) {
            selectedKey = nextSel !== null ? String(nextSel) : "";
          }
          patchData(wrap, "rowCount", rowCount);
          patchData(wrap, "selectedKey", selectedKey);
          patchHidden(table, rowCount === 0);
          patchHidden(emptyEl, rowCount > 0);

          for (const [k, tr] of rowsMap) {
            if (!keyIndex.has(k)) {
              tr.remove();
              rowsMap.delete(k);
              itemMap.delete(k);
            }
          }

          const preserveStr = preserveKey !== null && preserveKey !== undefined ? String(preserveKey) : null;
          for (let idx = 0; idx < keyed.length; idx++) {
            const { key, item } = keyed[idx];
            itemMap.set(key, item);
            let tr = rowsMap.get(key);
            if (!tr) {
              tr = el("tr", { dataset: { rowKey: key } });
              tr._cols = Object.create(null);
              if (opts.onSelect) tr.style.cursor = "pointer";
              for (const c of cols) {
                const td = el("td", {
                  class: (c.align === "right" ? "num-col" : "") + (c.className ? " " + c.className : ""),
                  dataset: { col: c.key },
                });
                tr._cols[c.key] = td;
                tr.appendChild(td);
              }
              rowsMap.set(key, tr);
            }
            const isSelected = selectedKey !== "" && key === selectedKey;
            const isPreserved = preserveStr !== null && key === preserveStr;
            patchData(tr, "selected", String(isSelected));
            if (opts.onSelect) patchAttr(tr, "aria-selected", String(isSelected));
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
          }
        },
        destroy() {
          if (destroyed) return;
          destroyed = true;
          if (onTbodyClick) tbody.removeEventListener("click", onTbodyClick);
          rowsMap.clear();
          itemMap.clear();
          tbody.replaceChildren();
          rowCount = 0;
          selectedKey = "";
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

  function normalizeAvatarSize(raw, fallback = 32) {
    if (raw === null || raw === undefined || raw === "") return fallback;
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 ? n : fallback;
  }

  const AVATAR_CACHE_MAX = 128;
  const avatarSvgCache = new Map();

  function appendCoalescedRow(svgEl, y, rowCols) {
    let x = 0;
    while (x < 16) {
      const col = rowCols[x];
      if (!col) { x += 1; continue; }
      let run = 1;
      while (x + run < 16 && rowCols[x + run] === col) run += 1;
      svgEl.appendChild(svg("rect", { x, y, width: run, height: 1, fill: col }));
      x += run;
    }
  }

  function buildAvatarSvg(seed, size) {
    const cacheKey = `${seed}|${size}`;
    const cached = avatarSvgCache.get(cacheKey);
    if (cached && typeof cached.cloneNode === "function") {
      avatarSvgCache.delete(cacheKey);
      avatarSvgCache.set(cacheKey, cached);
      return cached.cloneNode(true);
    }

    const svgEl = svg("svg", {
      xmlns: SVG_NS,
      viewBox: "0 0 16 16",
      width: size,
      height: size,
      "shape-rendering": "crispEdges",
    });
    const mascot = Object.prototype.hasOwnProperty.call(MASCOTS, seed) ? MASCOTS[seed] : null;
    if (mascot) {
      const rowCols = new Array(16);
      for (let y = 0; y < 16; y++) {
        rowCols.fill(null);
        const row = mascot.grid[y] || "";
        for (let x = 0; x < 16 && x < row.length; x++) rowCols[x] = mascot.pal[row[x]] || null;
        appendCoalescedRow(svgEl, y, rowCols);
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
      const rowCols = new Array(16);
      for (let y = 2; y <= 13; y++) {
        rowCols.fill(null);
        for (let x = 2; x <= 7; x++) {
          const dist = Math.hypot((x - 7.5) / 5.5, (y - 7.8) / 5.8);
          const r = next() % 100;
          let col = null;
          if (y === 6 && x === 5) col = pal[3];
          else if (y === 6 && x === 6) col = "#0f172a";
          else if (dist < 0.72 && r < 78) col = r < 22 ? pal[2] : pal[0];
          else if (dist < 0.96 && r < 46) col = pal[1];
          if (col) {
            rowCols[x] = col;
            rowCols[15 - x] = col;
          }
        }
        appendCoalescedRow(svgEl, y, rowCols);
      }
    }

    if (typeof svgEl.cloneNode === "function") {
      if (avatarSvgCache.size >= AVATAR_CACHE_MAX) {
        avatarSvgCache.delete(avatarSvgCache.keys().next().value);
      }
      avatarSvgCache.set(cacheKey, svgEl);
      return svgEl.cloneNode(true);
    }
    return svgEl;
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
      let destroyed = false;
      let cur = { seed: "", kind: "generated", size: normalizeAvatarSize(opts.size, 32), dead: Boolean(opts.dead) };

      const update = (p = {}) => {
        if (destroyed) return;
        const seed = p.name !== undefined
          ? normalizeAvatarSeed(p.name)
          : (lastSeed ?? normalizeAvatarSeed(opts.name));
        const size = p.size !== undefined
          ? normalizeAvatarSize(p.size, 32)
          : (lastSize ?? normalizeAvatarSize(opts.size, 32));
        const dead = p.dead !== undefined ? Boolean(p.dead) : cur.dead;
        cur.seed = seed;
        cur.size = size;
        cur.dead = dead;

        patchData(root, "seed", seed);
        patchData(root, "dead", String(dead));
        if (p.title !== undefined) patchAttr(root, "title", p.title || null);
        const px = `${size}px`;
        if (root.style.width !== px) root.style.width = px;
        if (root.style.height !== px) root.style.height = px;

        if (seed === lastSeed && size === lastSize) return;
        if (seed === lastSeed && root.firstElementChild) {
          lastSize = size;
          patchAttr(root.firstElementChild, "width", String(size));
          patchAttr(root.firstElementChild, "height", String(size));
          return;
        }
        lastSeed = seed;
        lastSize = size;

        cur.kind = Object.prototype.hasOwnProperty.call(MASCOTS, seed) ? "mascot" : "generated";
        patchData(root, "kind", cur.kind);
        root.replaceChildren(buildAvatarSvg(seed, size));
      };

      update(opts);
      return {
        el: root,
        update,
        state: () => ({ ...cur }),
        destroy() { destroyed = true; },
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
      let msgEl = nodeEl.querySelector?.(".ui-banner-msg") || null;
      if (!msgEl) {
        const initMsg = nodeEl.children.length === 0 ? (nodeEl.textContent || "") : "";
        msgEl = el("span", { class: "ui-banner-msg", text: initMsg });
        if (nodeEl.children.length === 0) nodeEl.replaceChildren(msgEl);
        else nodeEl.prepend(msgEl);
      }
      const cur = {
        visible: !nodeEl.hidden,
        tone: nodeEl.dataset.tone || "info",
        message: msgEl.textContent || "",
      };
      let destroyed = false;
      patchData(nodeEl, "ui", "banner");
      patchData(nodeEl, "tone", cur.tone);
      patchData(nodeEl, "visible", String(cur.visible));
      if (!nodeEl.getAttribute("role")) {
        patchAttr(nodeEl, "role", cur.tone === "err" ? "alert" : "status");
      }

      return {
        el: nodeEl,
        msgEl,
        show(message, { tone = "err" } = {}) {
          if (destroyed) return;
          const nextMsg = String(message ?? "");
          const nextTone = tone || "info";
          const nextVis = Boolean(nextMsg);
          if (cur.message === nextMsg && cur.tone === nextTone && cur.visible === nextVis) return;
          cur.message = nextMsg;
          cur.tone = nextTone;
          cur.visible = nextVis;
          patchData(nodeEl, "tone", cur.tone);
          patchData(nodeEl, "visible", String(cur.visible));
          patchAttr(nodeEl, "role", cur.tone === "err" ? "alert" : "status");
          patchHidden(nodeEl, !cur.visible);
          patchText(msgEl, cur.message);
        },
        clear() {
          if (destroyed) return;
          if (!cur.visible && cur.message === "") return;
          cur.message = "";
          cur.visible = false;
          patchText(msgEl, "");
          patchData(nodeEl, "visible", "false");
          patchHidden(nodeEl, true);
        },
        state: () => ({ ...cur }),
        destroy() { destroyed = true; },
      };
    },
  };

  function uiToast(message, tone = "ok", { stay = false, host = null } = {}) {
    const target = host || (typeof document !== "undefined" ? document.getElementById("toastHost") : null);
    if (!target) return null;
    const msg = String(message ?? "");
    const duplicate = [...target.children].some((n) => {
      if (n.dataset?.dropping === "true") return false;
      if (n.dataset?.tone && n.dataset.tone !== tone) return false;
      return n.dataset?.msg === msg || n.textContent === msg;
    });
    if (duplicate) return null;

    const node = el("div", {
      class: `toast ${tone} ui-toast`,
      role: tone === "err" ? "alert" : "status",
      dataset: { ui: "toast", tone, msg },
    }, icon(tone === "err" ? "x" : "check", 15), document.createTextNode(msg));
    target.appendChild(node);

    let autoTimer = null;
    let dropping = false;
    const drop = () => {
      if (dropping) return;
      dropping = true;
      if (autoTimer !== null) {
        clearTimeout(autoTimer);
        autoTimer = null;
      }
      patchData(node, "dropping", "true");
      const reduced = typeof window !== "undefined" && typeof window.matchMedia === "function"
        && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (reduced) {
        node.remove();
        return;
      }
      if (node.style) {
        node.style.transition = "opacity .25s ease";
        node.style.opacity = "0";
      }
      setTimeout(() => node.remove(), 260);
    };
    if (stay || tone === "err") {
      const close = el("button", {
        type: "button",
        class: "icon-btn",
        "aria-label": "Dismiss",
        onclick: drop,
      }, icon("x", 14));
      node.appendChild(close);
    }
    if (!stay) autoTimer = setTimeout(drop, tone === "err" ? 8000 : 2400);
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
