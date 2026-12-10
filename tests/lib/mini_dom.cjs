// sushi-test: tier=lib
'use strict';
// Lean zero-dependency DOM implementation for pure-Node headless WebUI tests.
// Supports element creation, attributes, classList, dataset, style, tree ops,
// querySelector/querySelectorAll (tag, #id, .class, [attr], [attr="val"],
// descendant & comma selectors), events (bubbling), focus/activeElement, and
// a minimal HTML subtree parser for hydrating static markup from body.html.

function camelToKebab(k) {
  return String(k).replace(/[A-Z]/g, (m) => '-' + m.toLowerCase());
}
function kebabToCamel(k) {
  return String(k).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
}

class MiniClassList {
  constructor(el) { this._el = el; this._set = new Set(); }
  _syncFrom(str) {
    this._set.clear();
    for (const part of String(str || '').trim().split(/\s+/)) if (part) this._set.add(part);
  }
  _syncTo() { this._el._className = [...this._set].join(' '); }
  add(...cls) { for (const c of cls) if (c) this._set.add(c); this._syncTo(); }
  remove(...cls) { for (const c of cls) this._set.delete(c); this._syncTo(); }
  contains(c) { return this._set.has(c); }
  toggle(c, force) {
    const on = force === undefined ? !this._set.has(c) : Boolean(force);
    if (on) this._set.add(c); else this._set.delete(c);
    this._syncTo();
    return on;
  }
  toString() { return [...this._set].join(' '); }
}

function makeStyle() {
  const map = new Map();
  const obj = {
    _map: map,
    setProperty(k, v) { map.set(k, String(v)); },
    getPropertyValue(k) { return map.get(k) || ''; },
    removeProperty(k) { map.delete(k); },
  };
  return new Proxy(obj, {
    get(target, prop) {
      if (prop in target) return target[prop];
      if (typeof prop === 'string') return map.get(prop) ?? map.get(camelToKebab(prop)) ?? '';
      return undefined;
    },
    set(target, prop, val) {
      if (typeof prop === 'string') map.set(prop, String(val));
      return true;
    },
  });
}

function normalizeListenerOpts(opts) {
  if (typeof opts === 'boolean') return { capture: opts, once: false };
  return { capture: Boolean(opts?.capture), once: Boolean(opts?.once) };
}

function parseSimpleSelector(part) {
  const token = part.trim();
  const sel = { tag: null, id: null, classes: [], attrs: [], notAttrs: [] };
  let rest = token;
  rest = rest.replace(/:not\(\[([^\]]+)\]\)/g, (_, inner) => { sel.notAttrs.push(inner.trim()); return ''; });
  const tagM = rest.match(/^[a-zA-Z0-9_-]+/);
  if (tagM) { sel.tag = tagM[0].toUpperCase(); rest = rest.slice(tagM[0].length); }
  const idM = rest.match(/#([a-zA-Z0-9_-]+)/);
  if (idM) { sel.id = idM[1]; rest = rest.replace(idM[0], ''); }
  for (const m of rest.matchAll(/\[([^\]=]+)(?:="([^"]*)")?\]/g)) {
    sel.attrs.push({ name: m[1].trim(), val: m[2] });
  }
  rest = rest.replace(/\[[^\]]+\]/g, '');
  for (const m of rest.matchAll(/\.([a-zA-Z0-9_-]+)/g)) sel.classes.push(m[1]);
  return sel;
}

function matchesSimple(el, sel) {
  if (!el || el.nodeType !== 1) return false;
  if (sel.tag && el.tagName !== sel.tag) return false;
  if (sel.id && el.id !== sel.id) return false;
  for (const c of sel.classes) if (!el.classList.contains(c)) return false;
  for (const a of sel.attrs) {
    if (!el.hasAttribute(a.name)) return false;
    if (a.val !== undefined && el.getAttribute(a.name) !== a.val) return false;
  }
  for (const na of sel.notAttrs) if (el.hasAttribute(na)) return false;
  return true;
}

function matchesSelector(el, selector) {
  for (const branch of String(selector).split(',')) {
    const parts = branch.trim().split(/\s+/).filter(Boolean);
    if (!parts.length) continue;
    let idx = parts.length - 1;
    if (!matchesSimple(el, parseSimpleSelector(parts[idx]))) continue;
    let cur = el.parentNode;
    idx -= 1;
    while (idx >= 0 && cur) {
      if (cur.nodeType === 1 && matchesSimple(cur, parseSimpleSelector(parts[idx]))) idx -= 1;
      cur = cur.parentNode;
    }
    if (idx < 0) return true;
  }
  return false;
}

class MiniNode {
  constructor(nodeType, doc) {
    this.nodeType = nodeType;
    this.ownerDocument = doc;
    this.parentNode = null;
    this.childNodes = [];
  }
  get firstChild() { return this.childNodes[0] || null; }
  get lastChild() { return this.childNodes[this.childNodes.length - 1] || null; }
  get nextSibling() {
    if (!this.parentNode) return null;
    const i = this.parentNode.childNodes.indexOf(this);
    return i >= 0 ? this.parentNode.childNodes[i + 1] || null : null;
  }
  get nextElementSibling() {
    let cur = this.nextSibling;
    while (cur && cur.nodeType !== 1) cur = cur.nextSibling;
    return cur || null;
  }
  get children() { return this.childNodes.filter((c) => c.nodeType === 1); }
  get firstElementChild() { return this.children[0] || null; }
  get isConnected() {
    let cur = this;
    while (cur) {
      if (cur === this.ownerDocument) return true;
      cur = cur.parentNode;
    }
    return false;
  }
  appendChild(child) {
    if (!child) return child;
    if (child.nodeType === 11) {
      for (const c of [...child.childNodes]) this.appendChild(c);
      return child;
    }
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }
  insertBefore(child, ref) {
    if (!ref) return this.appendChild(child);
    if (child.nodeType === 11) {
      for (const c of [...child.childNodes]) this.insertBefore(c, ref);
      return child;
    }
    if (child.parentNode) child.parentNode.removeChild(child);
    const idx = this.childNodes.indexOf(ref);
    if (idx < 0) return this.appendChild(child);
    child.parentNode = this;
    this.childNodes.splice(idx, 0, child);
    return child;
  }
  prepend(...nodes) {
    const first = this.firstChild;
    for (const n of nodes) {
      const node = typeof n === 'string' ? this.ownerDocument.createTextNode(n) : n;
      if (node) this.insertBefore(node, first);
    }
  }
  append(...nodes) {
    for (const n of nodes) {
      const node = typeof n === 'string' ? this.ownerDocument.createTextNode(n) : n;
      if (node) this.appendChild(node);
    }
  }
  removeChild(child) {
    const idx = this.childNodes.indexOf(child);
    if (idx >= 0) { this.childNodes.splice(idx, 1); child.parentNode = null; }
    return child;
  }
  replaceChild(newChild, oldChild) {
    const idx = this.childNodes.indexOf(oldChild);
    if (idx < 0) return oldChild;
    this.insertBefore(newChild, oldChild);
    this.removeChild(oldChild);
    return oldChild;
  }
  replaceChildren(...nodes) {
    for (const c of [...this.childNodes]) c.parentNode = null;
    this.childNodes.length = 0;
    this.append(...nodes);
  }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  contains(other) {
    let cur = other;
    while (cur) { if (cur === this) return true; cur = cur.parentNode; }
    return false;
  }
}

class MiniText extends MiniNode {
  constructor(value, doc) { super(3, doc); this.nodeValue = String(value ?? ''); }
  get textContent() { return this.nodeValue; }
  set textContent(v) { this.nodeValue = String(v ?? ''); }
  cloneNode() { return new MiniText(this.nodeValue, this.ownerDocument); }
}

class MiniFragment extends MiniNode {
  constructor(doc) { super(11, doc); }
  cloneNode(deep = false) {
    const frag = new MiniFragment(this.ownerDocument);
    if (deep) for (const c of this.childNodes) frag.appendChild(c.cloneNode(true));
    return frag;
  }
}

class MiniElement extends MiniNode {
  constructor(tag, doc, ns = null) {
    super(1, doc);
    this.tagName = String(tag).toUpperCase();
    this.localName = String(tag).toLowerCase();
    this.namespaceURI = ns;
    this._attrs = new Map();
    this._listeners = new Map();
    this._className = '';
    this.classList = new MiniClassList(this);
    this.style = makeStyle();
    this._value = '';
    this._selectCleared = false;
    this.checked = false;
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.clientHeight = 100;
    this.tabIndex = 0;
    this.dataset = new Proxy({}, {
      get: (_, prop) => {
        if (typeof prop !== 'string') return undefined;
        const k = 'data-' + camelToKebab(prop);
        return this._attrs.has(k) ? this._attrs.get(k) : undefined;
      },
      set: (_, prop, val) => {
        if (typeof prop === 'string') this._attrs.set('data-' + camelToKebab(prop), String(val));
        return true;
      },
      deleteProperty: (_, prop) => {
        if (typeof prop === 'string') this._attrs.delete('data-' + camelToKebab(prop));
        return true;
      },
      has: (_, prop) => typeof prop === 'string' && this._attrs.has('data-' + camelToKebab(prop)),
      ownKeys: () => [...this._attrs.keys()].filter((k) => k.startsWith('data-')).map((k) => kebabToCamel(k.slice(5))),
      getOwnPropertyDescriptor: (_, prop) => ({ enumerable: true, configurable: true, value: this._attrs.get('data-' + camelToKebab(prop)) }),
    });
  }
  get id() { return this._attrs.get('id') || ''; }
  set id(v) { if (v) this._attrs.set('id', String(v)); else this._attrs.delete('id'); }
  get className() { return this._className; }
  set className(v) { this._className = String(v || ''); this.classList._syncFrom(this._className); }
  get hidden() { return this._attrs.has('hidden'); }
  set hidden(v) { if (v) this._attrs.set('hidden', ''); else this._attrs.delete('hidden'); }
  get disabled() { return this._attrs.has('disabled'); }
  set disabled(v) {
    if (v) {
      this._attrs.set('disabled', '');
      if (this.ownerDocument && this.ownerDocument.activeElement === this) {
        this.ownerDocument.activeElement = this.ownerDocument.body;
      }
    } else {
      this._attrs.delete('disabled');
    }
  }
  get open() { return this._attrs.has('open'); }
  set open(v) {
    const next = Boolean(v);
    const prev = this._attrs.has('open');
    if (next) this._attrs.set('open', '');
    else this._attrs.delete('open');
    if (this.tagName === 'DETAILS' && next !== prev) {
      this.dispatchEvent({ type: 'toggle', bubbles: false });
    }
  }
  get title() { return this._attrs.get('title') || ''; }
  set title(v) { if (v) this._attrs.set('title', String(v)); else this._attrs.delete('title'); }
  get type() { return this._attrs.get('type') || ''; }
  set type(v) { this._attrs.set('type', String(v)); }
  get value() {
    if (this.tagName === 'SELECT') {
      const opts = this.options;
      if (this._selectCleared) return '';
      const sel = opts.find((o) => o.selected);
      if (sel) return sel.value;
      return opts[0]?.value ?? '';
    }
    return this._value;
  }
  set value(v) {
    const s = String(v ?? '');
    if (this.tagName === 'SELECT') {
      const opts = this.options;
      if (opts.length === 0) {
        this._selectCleared = false;
        this._value = '';
        return;
      }
      let matched = false;
      for (const o of opts) {
        const hit = !matched && o.value === s;
        o.selected = hit;
        if (hit) matched = true;
      }
      this._selectCleared = !matched;
      this._value = matched ? s : '';
      return;
    }
    this._value = s;
  }
  get options() { return this.querySelectorAll('option'); }
  get selectedIndex() {
    if (this._selectCleared) return -1;
    const opts = this.options;
    const sel = opts.findIndex((o) => o.selected);
    if (sel >= 0) return sel;
    return opts.length > 0 ? 0 : -1;
  }
  get textContent() {
    let out = '';
    for (const c of this.childNodes) out += c.textContent;
    return out;
  }
  set textContent(v) {
    this.replaceChildren(v === '' || v === null || v === undefined ? null : this.ownerDocument.createTextNode(String(v)));
  }
  setAttribute(name, val) {
    const k = String(name);
    const s = String(val);
    if (k === 'class') { this.className = s; return; }
    if (k === 'value' && this.tagName !== 'SELECT') { this._value = s; }
    this._attrs.set(k, s);
  }
  getAttribute(name) {
    const k = String(name);
    if (k === 'class') return this._className || null;
    return this._attrs.has(k) ? this._attrs.get(k) : null;
  }
  hasAttribute(name) {
    const k = String(name);
    if (k === 'class') return this._className.length > 0;
    return this._attrs.has(k);
  }
  removeAttribute(name) {
    const k = String(name);
    if (k === 'class') { this.className = ''; return; }
    this._attrs.delete(k);
  }
  matches(selector) { return matchesSelector(this, selector); }
  closest(selector) {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (matchesSelector(cur, selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (matchesSelector(c, selector)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  cloneNode(deep = false) {
    const copy = new MiniElement(this.localName, this.ownerDocument, this.namespaceURI);
    for (const [k, v] of this._attrs) copy._attrs.set(k, v);
    copy.className = this._className;
    copy._value = this._value;
    copy._selectCleared = this._selectCleared;
    copy.checked = this.checked;
    if (this.selected !== undefined) copy.selected = this.selected;
    for (const [k, v] of this.style._map) copy.style._map.set(k, v);
    if (deep) {
      for (const c of this.childNodes) copy.appendChild(c.cloneNode(true));
    }
    return copy;
  }
  addEventListener(type, fn, opts) {
    if (typeof fn !== 'function') return;
    const { capture, once } = normalizeListenerOpts(opts);
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push({ fn, capture, once });
  }
  removeEventListener(type, fn, opts) {
    const list = this._listeners.get(type);
    if (!list) return;
    const { capture } = normalizeListenerOpts(opts);
    this._listeners.set(type, list.filter((x) => !(x.fn === fn && x.capture === capture)));
  }
  dispatchEvent(ev) {
    const event = {
      type: ev?.type || '',
      key: ev?.key,
      code: ev?.code,
      button: ev?.button ?? 0,
      shiftKey: Boolean(ev?.shiftKey),
      ctrlKey: Boolean(ev?.ctrlKey),
      metaKey: Boolean(ev?.metaKey),
      altKey: Boolean(ev?.altKey),
      isComposing: Boolean(ev?.isComposing),
      bubbles: ev?.bubbles !== false,
      defaultPrevented: false,
      _stopped: false,
      _stoppedImmediate: false,
      target: this,
      currentTarget: this,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this._stopped = true; },
      stopImmediatePropagation() { this._stoppedImmediate = true; this._stopped = true; },
      ...(ev || {}),
    };
    event.target = this;
    const path = [];
    let cur = this;
    while (cur) {
      path.push(cur);
      cur = cur.parentNode;
    }
    const invoke = (node, phaseFilter) => {
      event.currentTarget = node;
      const list = [...(node._listeners?.get(event.type) || [])];
      for (const entry of list) {
        if (phaseFilter !== null && entry.capture !== phaseFilter) continue;
        if (entry.once) node.removeEventListener(event.type, entry.fn, entry.capture);
        entry.fn.call(node, event);
        if (event._stoppedImmediate) break;
      }
    };
    // 1. Capture phase (ancestors top-down)
    for (let i = path.length - 1; i >= 1 && !event._stopped; i -= 1) {
      invoke(path[i], true);
    }
    // 2. Target phase (all listeners on target in registration order)
    if (!event._stopped) {
      invoke(path[0], null);
    }
    // 3. Bubble phase (ancestors bottom-up)
    if (event.bubbles) {
      for (let i = 1; i < path.length && !event._stopped; i += 1) {
        invoke(path[i], false);
      }
    }
    return !event.defaultPrevented;
  }
  click() {
    if (this.disabled) return;
    for (let cur = this; cur && cur.nodeType === 1; cur = cur.parentNode) {
      if (cur.hidden) return;
    }
    this.dispatchEvent({ type: 'click', bubbles: true });
    if (this.tagName === 'BUTTON' && (this.type === 'submit' || !this.type)) {
      const form = this.closest('form');
      if (form) form.dispatchEvent({ type: 'submit', bubbles: true });
    }
  }
  focus() {
    if (!this.isConnected || this.disabled) return;
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }
  select() {}
  setSelectionRange() {}
  getBoundingClientRect() { return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 }; }
}

const VOID_TAGS = new Set(['input', 'br', 'hr', 'img', 'meta', 'link', 'use']);

function parseHtmlInto(parent, html, doc) {
  const stack = [parent];
  const tokenRe = /<!--[\s\S]*?-->|<\/([a-zA-Z0-9_-]+)\s*>|<([a-zA-Z0-9_-]+)([^>]*?)(\/?)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[0].startsWith('<!--')) continue;
    if (m[1]) {
      const closeTag = m[1].toUpperCase();
      for (let i = stack.length - 1; i > 0; i -= 1) {
        if (stack[i].tagName === closeTag) { stack.length = i; break; }
      }
    } else if (m[2]) {
      const tag = m[2].toLowerCase();
      const attrStr = m[3] || '';
      const selfClose = Boolean(m[4]) || VOID_TAGS.has(tag);
      const node = doc.createElement(tag);
      const attrRe = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
      let am;
      while ((am = attrRe.exec(attrStr)) !== null) {
        const k = am[1];
        const v = am[2] ?? am[3] ?? am[4] ?? '';
        if (k === 'checked') node.checked = true;
        else if (k === 'selected') node.selected = true;
        else if (k === 'hidden') node.hidden = true;
        else if (k === 'disabled') node.disabled = true;
        else if (k === 'open') node._attrs.set('open', '');
        else node.setAttribute(k, v);
      }
      stack[stack.length - 1].appendChild(node);
      if (!selfClose) stack.push(node);
    } else if (m[5]) {
      const txt = m[5]
        .replace(/&amp;/g, '&')
        .replace(/&lt;/g, '<')
        .replace(/&gt;/g, '>')
        .replace(/&quot;/g, '"');
      stack[stack.length - 1].appendChild(doc.createTextNode(txt));
    }
  }
}

function createMiniDocument(initialHtml = '') {
  const doc = {
    nodeType: 9,
    parentNode: null,
    visibilityState: 'visible',
    activeElement: null,
    _listeners: new Map(),
    createElement(tag) { return new MiniElement(tag, doc); },
    createElementNS(ns, tag) { return new MiniElement(tag, doc, ns); },
    createTextNode(text) { return new MiniText(text, doc); },
    createDocumentFragment() { return new MiniFragment(doc); },
    addEventListener(type, fn, opts) {
      if (typeof fn !== 'function') return;
      const { capture, once } = normalizeListenerOpts(opts);
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push({ fn, capture, once });
    },
    removeEventListener(type, fn, opts) {
      const list = this._listeners.get(type);
      if (!list) return;
      const { capture } = normalizeListenerOpts(opts);
      this._listeners.set(type, list.filter((x) => !(x.fn === fn && x.capture === capture)));
    },
    dispatchEvent(ev) {
      const event = {
        type: ev?.type || '',
        defaultPrevented: false,
        _stopped: false,
        _stoppedImmediate: false,
        target: doc,
        currentTarget: doc,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() { this._stopped = true; },
        stopImmediatePropagation() { this._stoppedImmediate = true; this._stopped = true; },
        ...(ev || {}),
      };
      const list = [...(this._listeners.get(event.type) || [])];
      for (const entry of list) {
        if (entry.once) this.removeEventListener(event.type, entry.fn, entry.capture);
        entry.fn.call(doc, event);
        if (event._stoppedImmediate) break;
      }
      return !event.defaultPrevented;
    },
    getElementById(id) { return doc.body.querySelector(`#${id}`); },
    querySelector(sel) { return doc.body.querySelector(sel); },
    querySelectorAll(sel) { return doc.body.querySelectorAll(sel); },
  };
  doc.body = new MiniElement('body', doc);
  doc.documentElement = new MiniElement('html', doc);
  doc.documentElement.parentNode = doc;
  doc.documentElement.appendChild(doc.body);
  if (initialHtml) parseHtmlInto(doc.body, initialHtml, doc);
  return doc;
}

module.exports = { createMiniDocument, parseHtmlInto, MiniElement };
