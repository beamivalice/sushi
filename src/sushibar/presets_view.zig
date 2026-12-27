//! Native macOS Launch Presets utility window (#1366): 5 nameable accordion slots for custom
//! `sushi --serve` arguments, live effective-command preview & quote validation, optional CLI `--`
//! override banner, auto-save to `~/.sushi/sushibar.json`, and offline 2× Retina PNG rendering.
//! Single instance, main thread only.
const std = @import("std");
const logic = @import("sushibar_logic.zig");
const objc = @import("objc.zig");

const msg = objc.msg;
const id = objc.id;
const NSRect = objc.NSRect;
const NSPoint = objc.NSPoint;
const NSSize = objc.NSSize;

extern var NSFontAttributeName: id;
extern var NSForegroundColorAttributeName: id;
extern var NSParagraphStyleAttributeName: id;
extern var NSRunLoopCommonModes: id;

const NSRange = extern struct { location: usize, length: usize };

pub const win_w: f64 = 480;
const pad_x: f64 = 18;
const card_w: f64 = win_w - 2 * pad_x; // 444
const pad_top: f64 = 16;
const header_h: f64 = 48;
const header_gap: f64 = 12;
const cli_h: f64 = 36;
const cli_gap: f64 = 10;
const card_collapsed_h: f64 = 48;
const card_expanded_h: f64 = 232;
const card_gap: f64 = 8;
const card_radius: f64 = 8;
const footer_gap: f64 = 14;
const footer_h: f64 = 46;

const brand_orange = [3]f64{ 0xEE, 0x5A, 0x2F };
const tracking_enter_exit_always_visible: usize = 0x1 | 0x80 | 0x200;
const truncate_tail: isize = 4;
const align_left: isize = 0;

const ghost_lines =
    "Add flags or paste a full command, e.g.:\n" ++
    "sushi serve --model /path/to/model --idle-evict-secs 1800\n" ++
    "--model-dir /path/to/models --no-vision --kv-quant 8";

pub const Callbacks = struct {
    on_change: *const fn (store: logic.PresetStore, source: logic.ActiveSource) void,
    on_close: ?*const fn () void = null,
};

pub const RenderOpts = struct {
    store: logic.PresetStore = .{},
    source: logic.ActiveSource = .default,
    cli_tail: []const []const u8 = &.{},
    expanded: ?usize = null,
    port: u16 = logic.default_port,
    lan: bool = false,
    server_running: bool = false,
    home: []const u8 = "",
};

// ── Module state (single reused window, main thread only) ──

var window: id = null;
var root_view: id = null;
var controller: id = null;
var default_pill: id = null;
var cli_banner: id = null;
var footer_view: id = null;
var footer_status: id = null;
var done_button: id = null;
var title_label: id = null;
var subtitle_label: id = null;

const Card = struct {
    view: id = null,
    name_label: id = null,
    name_field: id = null,
    args_box: id = null,
    args_scroll: id = null,
    args_text: id = null,
    args_ghost: id = null,
    preview_label: id = null,
    clear_btn: id = null,
    use_btn: id = null,
    hover: bool = false,
    pressed: bool = false,
};

var cards: [logic.max_presets]Card = @splat(.{});
var g_store: logic.PresetStore = .{};
var g_source: logic.ActiveSource = .default;
var g_cli_tail_text: logic.FixedStr(512) = .{};
var g_has_cli_tail: bool = false;
var g_expanded: ?usize = null;
var g_port: u16 = logic.default_port;
var g_lan: bool = false;
var g_server_running: bool = false;
var g_home_str: logic.FixedStr(std.fs.max_path_bytes) = .{};
var g_callbacks: ?Callbacks = null;
var g_suppress_notify: bool = false;
var save_timer: id = null;
var save_pending: bool = false;

var g_pill_hover: bool = false;
var g_pill_pressed: bool = false;
var g_cli_hover: bool = false;
var g_cli_pressed: bool = false;
var g_action_hover: [logic.max_presets * 2]bool = @splat(false);
var g_action_pressed: [logic.max_presets * 2]bool = @splat(false);

var classes_registered: bool = false;
var win_cls: id = null;
var root_cls: id = null;
var pill_cls: id = null;
var cli_cls: id = null;
var card_cls: id = null;
var ghost_cls: id = null;
var action_cls: id = null;
var footer_cls: id = null;

// ── Colors, fonts, drawing helpers ──

const color = objc.color;
const alpha = objc.withAlpha;

fn orange() id {
    return msg(id, objc.class("NSColor"), "colorWithSRGBRed:green:blue:alpha:", .{ brand_orange[0] / 255, brand_orange[1] / 255, brand_orange[2] / 255, @as(f64, 1) });
}

fn sysFont(size: f64, weight: f64) id {
    return msg(id, objc.class("NSFont"), "systemFontOfSize:weight:", .{ size, weight });
}

fn monoFont(size: f64, weight: f64) id {
    return msg(id, objc.class("NSFont"), "monospacedSystemFontOfSize:weight:", .{ size, weight });
}

fn attrs(f: id, c: id, line_break: isize, alignment: isize) id {
    const style = objc.new(objc.class("NSMutableParagraphStyle"));
    defer objc.release(style);
    msg(void, style, "setLineBreakMode:", .{line_break});
    msg(void, style, "setAlignment:", .{alignment});
    var keys = [_]id{ NSFontAttributeName, NSForegroundColorAttributeName, NSParagraphStyleAttributeName };
    var vals = [_]id{ f, c, style };
    return msg(id, objc.class("NSDictionary"), "dictionaryWithObjects:forKeys:count:", .{ @as([*]id, &vals), @as([*]id, &keys), @as(usize, 3) });
}

fn drawTextInRect(s: []const u8, r: NSRect, f: id, c: id, line_break: isize, alignment: isize) void {
    const ns = objc.nsText(s);
    const a = attrs(f, c, line_break, alignment);
    msg(void, ns, "drawInRect:withAttributes:", .{ r, a });
}

fn drawCenteredText(s: []const u8, r: NSRect, f: id, c: id) void {
    const sz = measureText(s, f);
    const tx = r.x + @max(@as(f64, 0), (r.w - sz.width) / 2.0);
    const ty = r.y + @max(@as(f64, 0), (r.h - sz.height) / 2.0);
    drawTextInRect(s, .{ .x = tx, .y = ty, .w = @min(sz.width + 2.0, r.w), .h = sz.height + 1.0 }, f, c, truncate_tail, align_left);
}

fn measureText(s: []const u8, f: id) NSSize {
    const ns = objc.nsText(s);
    var keys = [_]id{NSFontAttributeName};
    var vals = [_]id{f};
    const a = msg(id, objc.class("NSDictionary"), "dictionaryWithObjects:forKeys:count:", .{ @as([*]id, &vals), @as([*]id, &keys), @as(usize, 1) });
    return msg(NSSize, ns, "sizeWithAttributes:", .{a});
}

fn drawRadio(cx: f64, cy: f64, active: bool, hovered: bool, enabled: bool) void {
    const d: f64 = 15.0;
    const outer = NSRect{ .x = cx - d / 2, .y = cy - d / 2, .w = d, .h = d };
    const path = msg(id, objc.class("NSBezierPath"), "bezierPathWithOvalInRect:", .{outer});
    if (active) {
        msg(void, if (enabled) orange() else color("systemRedColor"), "setFill", .{});
        msg(void, path, "fill", .{});
        const id_d: f64 = 5.5;
        const inner = NSRect{ .x = cx - id_d / 2, .y = cy - id_d / 2, .w = id_d, .h = id_d };
        msg(void, color("whiteColor"), "setFill", .{});
        msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithOvalInRect:", .{inner}), "fill", .{});
    } else {
        const stroke_c = if (!enabled)
            alpha(color("labelColor"), 0.14)
        else if (hovered)
            color("secondaryLabelColor")
        else
            alpha(color("labelColor"), 0.28);
        msg(void, stroke_c, "setStroke", .{});
        msg(void, path, "setLineWidth:", .{@as(f64, 1.4)});
        msg(void, path, "stroke", .{});
    }
}

fn drawRoundedRect(r: NSRect, rad: f64, fill_c: ?id, stroke_c: ?id, line_w: f64) void {
    const inset = line_w / 2.0;
    const draw_r = if (stroke_c != null) NSRect{ .x = r.x + inset, .y = r.y + inset, .w = r.w - line_w, .h = r.h - line_w } else r;
    const path = msg(id, objc.class("NSBezierPath"), "bezierPathWithRoundedRect:xRadius:yRadius:", .{ draw_r, rad, rad });
    if (fill_c) |fc| {
        msg(void, fc, "setFill", .{});
        msg(void, path, "fill", .{});
    }
    if (stroke_c) |sc| {
        msg(void, sc, "setStroke", .{});
        msg(void, path, "setLineWidth:", .{line_w});
        msg(void, path, "stroke", .{});
    }
}

fn drawSymbolFit(name: []const u8, c: id, center_x: f64, center_y: f64, max_w: f64, max_h: f64) void {
    const img = objc.symbolImage(objc.nsText(name), c);
    if (img == null) return;
    const sz = msg(NSSize, img, "size", .{});
    if (sz.width <= 0 or sz.height <= 0) return;
    const sc = @min(max_w / sz.width, max_h / sz.height);
    const dw = sz.width * sc;
    const dh = sz.height * sc;
    msg(void, img, "drawInRect:", .{NSRect{ .x = center_x - dw / 2, .y = center_y - dh / 2, .w = dw, .h = dh }});
}

fn addTracking(view: id) void {
    const area = msg(id, msg(id, objc.class("NSTrackingArea"), "alloc", .{}), "initWithRect:options:owner:userInfo:", .{
        NSRect{ .x = 0, .y = 0, .w = 0, .h = 0 },
        tracking_enter_exit_always_visible,
        view,
        @as(id, null),
    });
    msg(void, view, "addTrackingArea:", .{area});
    objc.release(area);
}

// ── State helpers & layout ──

fn slotIsActive(idx: usize) bool {
    return g_source == .preset and g_store.active != null and g_store.active.? == @as(u8, @intCast(idx));
}

fn homeOpt() ?[]const u8 {
    return if (g_home_str.len > 0) g_home_str.get() else null;
}

fn slotValid(idx: usize) bool {
    if (idx >= logic.max_presets) return false;
    return logic.validateCustomArgsWithHome(g_store.slots[idx].args.get(), homeOpt()) == null;
}

fn totalContentHeight() f64 {
    var h: f64 = pad_top + header_h + header_gap;
    if (g_has_cli_tail) h += cli_h + cli_gap;
    for (0..logic.max_presets) |i| {
        h += if (g_expanded == i) card_expanded_h else card_collapsed_h;
        if (i + 1 < logic.max_presets) h += card_gap;
    }
    h += footer_gap + footer_h;
    return h;
}

fn emitChange() void {
    if (g_suppress_notify) return;
    if (g_callbacks) |cb| cb.on_change(g_store, g_source);
}

fn cancelSaveTimer() void {
    if (save_timer != null) {
        msg(void, save_timer, "invalidate", .{});
        save_timer = null;
    }
}

fn emitChangeNow() void {
    cancelSaveTimer();
    save_pending = false;
    emitChange();
}

fn scheduleDebouncedSave() void {
    if (g_suppress_notify) return;
    save_pending = true;
    cancelSaveTimer();
    if (controller == null) return;
    const timer = msg(id, objc.class("NSTimer"), "timerWithTimeInterval:target:selector:userInfo:repeats:", .{
        @as(f64, 0.25),
        controller,
        objc.sel("saveDebounceTick:"),
        @as(id, null),
        false,
    });
    msg(void, timer, "setTolerance:", .{@as(f64, 0.05)});
    msg(void, msg(id, objc.class("NSRunLoop"), "mainRunLoop", .{}), "addTimer:forMode:", .{ timer, NSRunLoopCommonModes });
    save_timer = timer;
}

/// Immediately flushes any debounced keystroke edits so `Start` / `Quit` / `close` never lose the last 250 ms of typing.
pub fn flushPendingSave() void {
    cancelSaveTimer();
    if (!save_pending) return;
    save_pending = false;
    emitChange();
}

fn resetHoverState() void {
    g_pill_hover = false;
    g_pill_pressed = false;
    g_cli_hover = false;
    g_cli_pressed = false;
    g_action_hover = @splat(false);
    g_action_pressed = @splat(false);
    for (&cards) |*c| {
        c.hover = false;
        c.pressed = false;
    }
}

fn presetStoresEqual(a: logic.PresetStore, b: logic.PresetStore) bool {
    if (a.active != b.active) return false;
    for (0..logic.max_presets) |i| {
        if (!std.mem.eql(u8, a.slots[i].name.get(), b.slots[i].name.get())) return false;
        if (!std.mem.eql(u8, a.slots[i].args.get(), b.slots[i].args.get())) return false;
    }
    return true;
}

fn nsStringSlice(ns: id) []const u8 {
    if (ns == null) return "";
    const ptr = msg(?[*:0]const u8, ns, "UTF8String", .{});
    return if (ptr) |p| std.mem.span(p) else "";
}

fn updateCardPreview(i: usize) void {
    const card = &cards[i];
    if (card.preview_label == null) return;
    var pbuf: [640]u8 = undefined;
    const prev = logic.effectiveCommandPreviewWithHome(&pbuf, g_port, g_lan, g_store.slots[i].args.get(), homeOpt());
    msg(void, card.preview_label, "setStringValue:", .{objc.nsText(prev.text)});
    msg(void, card.preview_label, "setToolTip:", .{objc.nsText(prev.text)});
    msg(void, card.preview_label, "setTextColor:", .{if (prev.is_error) color("systemRedColor") else color("secondaryLabelColor")});
    if (card.args_ghost != null) {
        const has_text = g_store.slots[i].args.len > 0;
        msg(void, card.args_ghost, "setHidden:", .{has_text});
        msg(void, card.args_ghost, "setNeedsDisplay:", .{true});
    }
    if (card.clear_btn != null) msg(void, card.clear_btn, "setNeedsDisplay:", .{true});
    if (card.use_btn != null) {
        msg(void, card.use_btn, "setToolTip:", .{if (prev.is_error) objc.nsText(prev.text) else objc.nsString("")});
        msg(void, card.use_btn, "setNeedsDisplay:", .{true});
    }
    if (card.view != null) msg(void, card.view, "setNeedsDisplay:", .{true});
}

fn updateFooterStatus() void {
    if (footer_status == null) return;
    const text: [*:0]const u8 = if (g_server_running)
        "Running server keeps current args until restarted"
    else
        "Changes save automatically · Applies on next Start";
    msg(void, footer_status, "setStringValue:", .{objc.nsString(text)});
}

fn syncEditorContents() void {
    g_suppress_notify = true;
    defer g_suppress_notify = false;
    for (0..logic.max_presets) |i| {
        const card = &cards[i];
        if (card.name_field != null) {
            msg(void, card.name_field, "setStringValue:", .{objc.nsText(g_store.slots[i].name.get())});
        }
        if (card.args_text != null) {
            msg(void, card.args_text, "setString:", .{objc.nsText(g_store.slots[i].args.get())});
        }
        updateCardPreview(i);
    }
}

fn relayout(animate: bool) void {
    if (window == null or root_view == null) return;
    resetHoverState();
    const content_h = totalContentHeight();

    // Anchor window top edge when resizing vertically for accordion expand/collapse.
    const old_frame = msg(NSRect, window, "frame", .{});
    const new_frame = msg(NSRect, window, "frameRectForContentRect:", .{NSRect{ .x = 0, .y = 0, .w = win_w, .h = content_h }});
    const anchored = NSRect{
        .x = old_frame.x,
        .y = old_frame.y + old_frame.h - new_frame.h,
        .w = new_frame.w,
        .h = new_frame.h,
    };
    const do_anim = animate and !objc.reduceMotion() and msg(bool, window, "isVisible", .{});
    msg(void, window, "setFrame:display:animate:", .{ anchored, true, do_anim });
    msg(void, root_view, "setFrame:", .{NSRect{ .x = 0, .y = 0, .w = win_w, .h = content_h }});

    // Top header area: title + Default pill on row 1, full-width untruncated subtitle on row 2.
    const hdr_y = content_h - pad_top - header_h;
    msg(void, title_label, "setFrame:", .{NSRect{ .x = pad_x, .y = hdr_y + 24, .w = 260, .h = 20 }});
    const pill_w: f64 = 162;
    msg(void, default_pill, "setFrame:", .{NSRect{ .x = win_w - pad_x - pill_w, .y = hdr_y + 22, .w = pill_w, .h = 24 }});
    msg(void, subtitle_label, "setFrame:", .{NSRect{ .x = pad_x, .y = hdr_y, .w = card_w, .h = 16 }});
    msg(void, default_pill, "setNeedsDisplay:", .{true});

    var y = hdr_y - header_gap;
    if (g_has_cli_tail) {
        y -= cli_h;
        msg(void, cli_banner, "setHidden:", .{false});
        msg(void, cli_banner, "setFrame:", .{NSRect{ .x = pad_x, .y = y, .w = card_w, .h = cli_h }});
        msg(void, cli_banner, "setNeedsDisplay:", .{true});
        y -= cli_gap;
    } else {
        msg(void, cli_banner, "setHidden:", .{true});
    }

    // 5 Accordion slot cards.
    for (0..logic.max_presets) |i| {
        const exp = g_expanded == i;
        const ch: f64 = if (exp) card_expanded_h else card_collapsed_h;
        y -= ch;
        const card = &cards[i];
        msg(void, card.view, "setFrame:", .{NSRect{ .x = pad_x, .y = y, .w = card_w, .h = ch }});

        const hidden = !exp;
        msg(void, card.name_label, "setHidden:", .{hidden});
        msg(void, card.name_field, "setHidden:", .{hidden});
        msg(void, card.args_box, "setHidden:", .{hidden});
        msg(void, card.preview_label, "setHidden:", .{hidden});
        msg(void, card.clear_btn, "setHidden:", .{hidden});
        msg(void, card.use_btn, "setHidden:", .{hidden});

        if (exp) {
            // Drawer subviews positioned cleanly below the 48 pt card header.
            const inner_x: f64 = 14;
            const inner_w: f64 = card_w - 28; // 416
            const name_y = ch - 48 - 10 - 24; // 150
            msg(void, card.name_label, "setFrame:", .{NSRect{ .x = inner_x, .y = name_y + 4, .w = 40, .h = 16 }});
            msg(void, card.name_field, "setFrame:", .{NSRect{ .x = inner_x + 44, .y = name_y, .w = inner_w - 44, .h = 24 }});

            const box_h: f64 = 80;
            const box_y = name_y - 10 - box_h; // 60
            msg(void, card.args_box, "setFrame:", .{NSRect{ .x = inner_x, .y = box_y, .w = inner_w, .h = box_h }});
            const box_content = msg(id, card.args_box, "contentView", .{});
            const cb = if (box_content != null) msg(NSRect, box_content, "bounds", .{}) else NSRect{ .x = 0, .y = 0, .w = inner_w, .h = box_h };
            const inset: f64 = if (cb.w >= inner_w - 0.5) 1.0 else 0.0;
            const scroll_w = @max(cb.w - inset * 2.0, 1.0);
            const scroll_h = @max(cb.h - inset * 2.0, 1.0);
            msg(void, card.args_scroll, "setFrame:", .{NSRect{ .x = inset, .y = inset, .w = scroll_w, .h = scroll_h }});
            const cur_frame = msg(NSRect, card.args_text, "frame", .{});
            msg(void, card.args_text, "setMinSize:", .{NSSize{ .width = 0, .height = scroll_h }});
            msg(void, card.args_text, "setFrameSize:", .{NSSize{ .width = scroll_w, .height = @max(cur_frame.h, scroll_h) }});
            const tc = msg(id, card.args_text, "textContainer", .{});
            if (tc != null) {
                msg(void, tc, "setContainerSize:", .{NSSize{ .width = scroll_w, .height = 1e7 }});
                const lm = msg(id, card.args_text, "layoutManager", .{});
                if (lm != null) msg(void, lm, "ensureLayoutForTextContainer:", .{tc});
            }
            msg(void, card.args_ghost, "setFrame:", .{NSRect{ .x = inset + 7.0, .y = inset + 3.0, .w = @max(scroll_w - 12.0, 1.0), .h = @max(scroll_h - 8.0, 1.0) }});

            const prev_y = box_y - 20; // 40
            msg(void, card.preview_label, "setFrame:", .{NSRect{ .x = inner_x + 2, .y = prev_y, .w = inner_w - 4, .h = 16 }});

            const act_y: f64 = 10;
            msg(void, card.clear_btn, "setFrame:", .{NSRect{ .x = inner_x, .y = act_y, .w = 56, .h = 24 }});
            const use_w: f64 = 148;
            msg(void, card.use_btn, "setFrame:", .{NSRect{ .x = card_w - inner_x - use_w, .y = act_y, .w = use_w, .h = 24 }});
            updateCardPreview(i);
        }
        msg(void, card.view, "setNeedsDisplay:", .{true});
        if (i + 1 < logic.max_presets) y -= card_gap;
    }

    // Bottom footer bar.
    msg(void, footer_view, "setFrame:", .{NSRect{ .x = 0, .y = 0, .w = win_w, .h = footer_h }});
    msg(void, footer_status, "setFrame:", .{NSRect{ .x = pad_x, .y = 14, .w = win_w - pad_x * 2 - 76, .h = 16 }});
    msg(void, done_button, "setFrame:", .{NSRect{ .x = win_w - pad_x - 66, .y = 10, .w = 66, .h = 26 }});
    updateFooterStatus();
    msg(void, footer_view, "setNeedsDisplay:", .{true});
    msg(void, root_view, "setNeedsDisplay:", .{true});
}

fn redrawAllCards() void {
    if (default_pill != null) msg(void, default_pill, "setNeedsDisplay:", .{true});
    if (cli_banner != null) msg(void, cli_banner, "setNeedsDisplay:", .{true});
    for (0..logic.max_presets) |i| {
        if (cards[i].view != null) msg(void, cards[i].view, "setNeedsDisplay:", .{true});
        if (cards[i].clear_btn != null) msg(void, cards[i].clear_btn, "setNeedsDisplay:", .{true});
        if (cards[i].use_btn != null) msg(void, cards[i].use_btn, "setNeedsDisplay:", .{true});
    }
}

fn selectDefault() void {
    g_source = .default;
    g_store.active = null;
    redrawAllCards();
    emitChangeNow();
}

fn selectCli() void {
    if (!g_has_cli_tail) return;
    g_source = .cli;
    redrawAllCards();
    emitChangeNow();
}

fn activateSlot(idx: usize) void {
    if (idx >= logic.max_presets) return;
    if (!slotValid(idx)) return;
    g_store.active = @intCast(idx);
    g_source = .preset;
    redrawAllCards();
    emitChangeNow();
}

fn toggleExpand(idx: usize) void {
    if (idx >= logic.max_presets) return;
    g_expanded = if (g_expanded == idx) null else idx;
    relayout(true);
    if (g_expanded) |ei| {
        if (window != null and cards[ei].args_text != null) {
            _ = msg(bool, window, "makeFirstResponder:", .{cards[ei].args_text});
        }
    }
}

fn clearSlot(idx: usize) void {
    if (idx >= logic.max_presets) return;
    if (g_store.slots[idx].isEmpty()) return;
    g_store.slots[idx] = .{};
    if (g_source == .preset and g_store.active != null and g_store.active.? == @as(u8, @intCast(idx))) {
        g_store.active = null;
        g_source = .default;
    }
    g_suppress_notify = true;
    if (cards[idx].name_field != null) msg(void, cards[idx].name_field, "setStringValue:", .{objc.nsString("")});
    if (cards[idx].args_text != null) msg(void, cards[idx].args_text, "setString:", .{objc.nsString("")});
    g_suppress_notify = false;
    updateCardPreview(idx);
    redrawAllCards();
    emitChangeNow();
}

// ── ObjC custom view & controller callbacks ──

fn rootDrawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const b = msg(NSRect, self, "bounds", .{});
    msg(void, color("windowBackgroundColor"), "setFill", .{});
    msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithRect:", .{b}), "fill", .{});
}

fn footerDrawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const b = msg(NSRect, self, "bounds", .{});
    msg(void, alpha(color("labelColor"), 0.025), "setFill", .{});
    msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithRect:", .{b}), "fill", .{});
    msg(void, alpha(color("labelColor"), 0.10), "setFill", .{});
    msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithRect:", .{NSRect{ .x = 0, .y = b.h - 1, .w = b.w, .h = 1 }}), "fill", .{});
}

fn acceptsFirstMouse(_: id, _: objc.SEL, _: id) callconv(.c) bool {
    return true;
}

fn pillDrawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const b = msg(NSRect, self, "bounds", .{});
    const active = g_source == .default;
    const fill_c = if (active)
        alpha(orange(), if (g_pill_pressed) 0.28 else if (g_pill_hover) 0.20 else 0.14)
    else
        alpha(color("labelColor"), if (g_pill_pressed) 0.16 else if (g_pill_hover) 0.11 else 0.06);
    const stroke_c = if (active) orange() else alpha(color("labelColor"), 0.14);
    drawRoundedRect(b, b.h / 2.0, fill_c, stroke_c, 1.0);
    const fg = if (active) orange() else color("secondaryLabelColor");
    const f = sysFont(11.0, if (active) 0.30 else 0.20);
    const label = "Default (No Extra Args)";
    if (active) {
        const sz = measureText(label, f);
        const icon_w: f64 = 10.0;
        const icon_gap: f64 = 4.0;
        const total = icon_w + icon_gap + sz.width;
        const x0 = (b.w - total) / 2.0;
        drawSymbolFit("checkmark", fg, x0 + icon_w / 2.0, b.h / 2.0, 10, 10);
        drawTextInRect(label, .{ .x = x0 + icon_w + icon_gap, .y = (b.h - sz.height) / 2.0, .w = sz.width + 2.0, .h = sz.height + 1.0 }, f, fg, truncate_tail, align_left);
    } else {
        drawCenteredText(label, b, f, fg);
    }
}

fn pillMouseEntered(self: id, _: objc.SEL, _: id) callconv(.c) void {
    g_pill_hover = true;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn pillMouseExited(self: id, _: objc.SEL, _: id) callconv(.c) void {
    g_pill_hover = false;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn pillTrackMoved(self: id, inside: bool) void {
    if (g_pill_pressed == inside) return;
    g_pill_pressed = inside;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn pillMouseDown(self: id, _: objc.SEL, _: id) callconv(.c) void {
    if (objc.trackClick(self, &pillTrackMoved)) selectDefault();
}

fn cliDrawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const b = msg(NSRect, self, "bounds", .{});
    const active = g_source == .cli;
    const fill_c = if (active)
        alpha(orange(), if (g_cli_pressed) 0.20 else if (g_cli_hover) 0.14 else 0.10)
    else
        alpha(color("labelColor"), if (g_cli_pressed) 0.10 else if (g_cli_hover) 0.065 else 0.035);
    const stroke_c = if (active) orange() else alpha(color("labelColor"), 0.12);
    drawRoundedRect(b, card_radius, fill_c, stroke_c, 1.0);

    drawRadio(20, b.h / 2, active, g_cli_hover, true);
    drawTextInRect("CLI override:", .{ .x = 36, .y = (b.h - 15) / 2, .w = 82, .h = 15 }, sysFont(11.5, 0.30), color("labelColor"), truncate_tail, align_left);

    var tb: [540]u8 = undefined;
    const args_str = std.fmt.bufPrint(&tb, "-- {s}", .{g_cli_tail_text.get()}) catch "-- ...";
    const right_w: f64 = if (active) 62 else 68;
    drawTextInRect(args_str, .{ .x = 118, .y = (b.h - 14) / 2, .w = b.w - 118 - right_w - 14, .h = 14 }, monoFont(11.0, 0.0), color("secondaryLabelColor"), truncate_tail, align_left);

    if (active) {
        const badge_r = NSRect{ .x = b.w - 58, .y = (b.h - 18) / 2, .w = 46, .h = 18 };
        drawRoundedRect(badge_r, 9, alpha(orange(), 0.18), null, 0);
        drawCenteredText("Active", badge_r, sysFont(10.5, 0.30), orange());
    } else {
        const pill_r = NSRect{ .x = b.w - 68, .y = (b.h - 20) / 2, .w = 56, .h = 20 };
        drawRoundedRect(pill_r, 10, alpha(color("labelColor"), 0.08), alpha(color("labelColor"), 0.14), 1.0);
        drawCenteredText("Use CLI", pill_r, sysFont(10.5, 0.23), color("labelColor"));
    }
}

fn cliMouseEntered(self: id, _: objc.SEL, _: id) callconv(.c) void {
    g_cli_hover = true;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn cliMouseExited(self: id, _: objc.SEL, _: id) callconv(.c) void {
    g_cli_hover = false;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn cliTrackMoved(self: id, inside: bool) void {
    if (g_cli_pressed == inside) return;
    g_cli_pressed = inside;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn cliMouseDown(self: id, _: objc.SEL, _: id) callconv(.c) void {
    if (objc.trackClick(self, &cliTrackMoved)) selectCli();
}

fn cardIndexOf(view: id) ?usize {
    for (0..logic.max_presets) |i| if (cards[i].view == view) return i;
    return null;
}

fn cardDrawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const idx = cardIndexOf(self) orelse return;
    const b = msg(NSRect, self, "bounds", .{});
    const active = slotIsActive(idx);
    const valid = slotValid(idx);
    const expanded = g_expanded == idx;
    const slot = &g_store.slots[idx];

    const accent = if (valid) orange() else color("systemRedColor");
    const bg = if (active)
        alpha(accent, 0.045)
    else
        alpha(color("labelColor"), 0.032);
    const border = if (active) accent else alpha(color("labelColor"), 0.12);
    drawRoundedRect(b, card_radius, bg, border, if (active) 1.25 else 1.0);

    // Subtle hover/pressed highlight on collapsed header strip.
    if ((cards[idx].hover or cards[idx].pressed) and !expanded) {
        drawRoundedRect(b, card_radius, alpha(color("labelColor"), if (cards[idx].pressed) 0.075 else 0.035), null, 0);
    }

    const hdr_bottom = b.h - card_collapsed_h;
    const hdr_mid = hdr_bottom + card_collapsed_h / 2.0;

    // Radio indicator (dimmed when the slot has an argument error and cannot be activated).
    drawRadio(20, hdr_mid, active, cards[idx].hover, valid);

    // Display name + optional Active/Error pill badge.
    var nb: [64]u8 = undefined;
    const has_custom_name = std.mem.trim(u8, slot.name.get(), " \t\r\n").len > 0;
    const disp_name = slot.displayName(idx, &nb);
    const name_font = sysFont(13.0, if (has_custom_name or active) 0.25 else 0.15);
    const name_color = if (has_custom_name or active) color("labelColor") else color("secondaryLabelColor");
    const name_max_w: f64 = if (active) card_w - 140 else card_w - 86;
    const name_w = @min(measureText(disp_name, name_font).width + 2, name_max_w);
    drawTextInRect(disp_name, .{ .x = 38, .y = b.h - 23, .w = name_w, .h = 17 }, name_font, name_color, truncate_tail, align_left);

    if (active) {
        const badge_x = 38 + name_w + 8;
        const badge_r = NSRect{ .x = badge_x, .y = b.h - 23, .w = 44, .h = 16 };
        drawRoundedRect(badge_r, 8, alpha(accent, 0.16), null, 0);
        drawCenteredText(if (valid) "Active" else "Error", badge_r, sysFont(10.0, 0.30), accent);
    }

    // Line 2: compact single-line monospace preview or muted empty hint.
    var ab: [256]u8 = undefined;
    const preview = logic.compactArgsPreview(&ab, slot.args.get());
    if (preview.len > 0) {
        drawTextInRect(preview, .{ .x = 38, .y = hdr_bottom + 7, .w = card_w - 74, .h = 15 }, monoFont(11.0, 0.0), color("secondaryLabelColor"), truncate_tail, align_left);
    } else {
        const empty_hint = if (expanded) "No arguments yet — type flags below" else "Empty — click to customize";
        drawTextInRect(empty_hint, .{ .x = 38, .y = hdr_bottom + 7, .w = card_w - 74, .h = 15 }, sysFont(11.0, 0.0), color("tertiaryLabelColor"), truncate_tail, align_left);
    }

    // Right chevron.
    drawSymbolFit(if (expanded) "chevron.down" else "chevron.right", color("secondaryLabelColor"), card_w - 20, hdr_mid, 11, 11);

    // Hairline divider separating header from expanded drawer.
    if (expanded) {
        msg(void, alpha(color("labelColor"), 0.08), "setFill", .{});
        msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithRect:", .{NSRect{ .x = 14, .y = hdr_bottom, .w = card_w - 28, .h = 1 }}), "fill", .{});
    }
}

fn cardMouseEntered(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const idx = cardIndexOf(self) orelse return;
    cards[idx].hover = true;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn cardMouseExited(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const idx = cardIndexOf(self) orelse return;
    cards[idx].hover = false;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn cardTrackMoved(self: id, inside: bool) void {
    const idx = cardIndexOf(self) orelse return;
    if (cards[idx].pressed == inside) return;
    cards[idx].pressed = inside;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn cardMouseDown(self: id, _: objc.SEL, ev: id) callconv(.c) void {
    const idx = cardIndexOf(self) orelse return;
    const b = msg(NSRect, self, "bounds", .{});
    const pt = msg(NSPoint, self, "convertPoint:fromView:", .{ msg(NSPoint, ev, "locationInWindow", .{}), @as(id, null) });
    // Only clicks in the 48 pt top header strip interact with radio / accordion toggle.
    if (pt.y < b.h - card_collapsed_h) return;
    const on_radio = pt.x <= 36.0;
    if (on_radio and !slotValid(idx)) return;
    if (!objc.trackClick(self, &cardTrackMoved)) return;
    if (on_radio) {
        activateSlot(idx);
    } else {
        toggleExpand(idx);
    }
}

fn ghostDrawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const b = msg(NSRect, self, "bounds", .{});
    const style = objc.new(objc.class("NSMutableParagraphStyle"));
    defer objc.release(style);
    msg(void, style, "setLineSpacing:", .{@as(f64, 3.5)});
    var keys = [_]id{ NSFontAttributeName, NSForegroundColorAttributeName, NSParagraphStyleAttributeName };
    var vals = [_]id{ monoFont(10.5, 0.0), color("placeholderTextColor"), style };
    const a = msg(id, objc.class("NSDictionary"), "dictionaryWithObjects:forKeys:count:", .{ @as([*]id, &vals), @as([*]id, &keys), @as(usize, 3) });
    msg(void, objc.nsString(ghost_lines), "drawInRect:withAttributes:", .{ NSRect{ .x = 0, .y = 0, .w = b.w, .h = b.h }, a });
}

fn ghostHitTest(_: id, _: objc.SEL, _: NSPoint) callconv(.c) id {
    return null;
}

const ActionKind = struct { idx: usize, is_use: bool };

fn actionOf(view: id) ?ActionKind {
    for (0..logic.max_presets) |i| {
        if (cards[i].clear_btn == view) return .{ .idx = i, .is_use = false };
        if (cards[i].use_btn == view) return .{ .idx = i, .is_use = true };
    }
    return null;
}

fn actionSlot(a: ActionKind) usize {
    return a.idx * 2 + @as(usize, if (a.is_use) 1 else 0);
}

fn actionDrawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const a = actionOf(self) orelse return;
    const b = msg(NSRect, self, "bounds", .{});
    const slot_i = actionSlot(a);
    const hovered = g_action_hover[slot_i];
    const pressed = g_action_pressed[slot_i];
    if (!a.is_use) {
        // Subtle "Clear" button on the left of the drawer action row.
        const enabled = !g_store.slots[a.idx].isEmpty();
        const fill_a: f64 = if (!enabled) 0.03 else if (pressed) 0.20 else if (hovered) 0.14 else 0.07;
        drawRoundedRect(b, 6, alpha(color("labelColor"), fill_a), null, 0);
        const fg = if (enabled) color("labelColor") else color("tertiaryLabelColor");
        drawCenteredText("Clear", b, sysFont(11.5, 0.20), fg);
        return;
    }

    const arg_err = logic.validateCustomArgsWithHome(g_store.slots[a.idx].args.get(), homeOpt());
    const valid = arg_err == null;

    if (slotIsActive(a.idx)) {
        const fg = if (valid) orange() else color("systemRedColor");
        const d: f64 = 14.0;
        const cx: f64 = 13.0;
        const cy: f64 = b.h / 2.0;
        msg(void, fg, "setFill", .{});
        msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithOvalInRect:", .{NSRect{ .x = cx - d / 2, .y = cy - d / 2, .w = d, .h = d }}), "fill", .{});
        drawSymbolFit(if (valid) "checkmark" else "exclamationmark", color("whiteColor"), cx, cy, 8.5, 8.5);
        const lbl = if (valid)
            "Active for Next Start"
        else switch (arg_err.?) {
            error.UnclosedQuote => "Fix Quote Error",
            error.ConflictingPortFlag => "Remove --port",
            error.EqualsJoinedFlag => "Use Space",
            error.ConflictingFlag, error.TooManyArgs, error.BufferTooSmall => "Fix Args Error",
        };
        const f = sysFont(11.5, 0.25);
        const sz = measureText(lbl, f);
        drawTextInRect(lbl, .{ .x = 24, .y = (b.h - sz.height) / 2.0, .w = b.w - 24, .h = sz.height + 1.0 }, f, fg, truncate_tail, align_left);
    } else {
        // Right-aligned compact "Use This Slot" button (disabled/muted while the slot has a syntax error).
        const btn_w: f64 = 104;
        const btn_r = NSRect{ .x = b.w - btn_w, .y = 0, .w = btn_w, .h = b.h };
        if (valid) {
            const base_c = orange();
            const fill_c = if (pressed)
                msg(id, base_c, "blendedColorWithFraction:ofColor:", .{ @as(f64, 0.24), color("blackColor") })
            else if (hovered)
                msg(id, base_c, "blendedColorWithFraction:ofColor:", .{ @as(f64, 0.14), color("blackColor") })
            else
                base_c;
            drawRoundedRect(btn_r, 6, fill_c, null, 0);
            drawCenteredText("Use This Slot", btn_r, sysFont(11.5, 0.30), color("whiteColor"));
        } else {
            drawRoundedRect(btn_r, 6, alpha(color("labelColor"), 0.06), alpha(color("labelColor"), 0.10), 1.0);
            drawCenteredText("Use This Slot", btn_r, sysFont(11.5, 0.25), color("tertiaryLabelColor"));
        }
    }
}

fn actionMouseEntered(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const a = actionOf(self) orelse return;
    g_action_hover[actionSlot(a)] = true;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn actionMouseExited(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const a = actionOf(self) orelse return;
    g_action_hover[actionSlot(a)] = false;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn actionTrackMoved(self: id, inside: bool) void {
    const a = actionOf(self) orelse return;
    const slot_i = actionSlot(a);
    if (g_action_pressed[slot_i] == inside) return;
    g_action_pressed[slot_i] = inside;
    msg(void, self, "setNeedsDisplay:", .{true});
}

fn actionMouseDown(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const a = actionOf(self) orelse return;
    if (a.is_use) {
        if (slotIsActive(a.idx) or !slotValid(a.idx)) return;
        if (objc.trackClick(self, &actionTrackMoved)) activateSlot(a.idx);
    } else {
        if (g_store.slots[a.idx].isEmpty()) return;
        if (objc.trackClick(self, &actionTrackMoved)) clearSlot(a.idx);
    }
}

fn windowCancelOperation(self: id, _: objc.SEL, _: id) callconv(.c) void {
    msg(void, self, "performClose:", .{@as(id, null)});
}

fn handleEditorCommand(command_sel: objc.SEL) bool {
    if (command_sel == objc.sel("cancelOperation:")) {
        if (window != null) msg(void, window, "performClose:", .{@as(id, null)});
        return true;
    }
    return false;
}

fn controlDoCommand(_: id, _: objc.SEL, _: id, _: id, command_sel: objc.SEL) callconv(.c) bool {
    return handleEditorCommand(command_sel);
}

fn textViewDoCommand(_: id, _: objc.SEL, _: id, command_sel: objc.SEL) callconv(.c) bool {
    return handleEditorCommand(command_sel);
}

fn saveDebounceTick(_: id, _: objc.SEL, _: id) callconv(.c) void {
    save_timer = null;
    flushPendingSave();
}

fn doneAction(_: id, _: objc.SEL, _: id) callconv(.c) void {
    if (window != null) msg(void, window, "performClose:", .{@as(id, null)});
}

fn windowWillClose(_: id, _: objc.SEL, _: id) callconv(.c) void {
    flushPendingSave();
    resetHoverState();
    if (g_callbacks) |cb| if (cb.on_close) |on_close| on_close();
}

fn applyNameEdit(i: usize, obj: id) void {
    const val = nsStringSlice(msg(id, obj, "stringValue", .{}));
    g_store.slots[i].name.set(val);
    if (val.len != g_store.slots[i].name.len) {
        g_suppress_notify = true;
        const clamped_ns = objc.nsText(g_store.slots[i].name.get());
        msg(void, obj, "setStringValue:", .{clamped_ns});
        const ed = msg(id, obj, "currentEditor", .{});
        if (ed != null) {
            const u16_len = msg(usize, clamped_ns, "length", .{});
            msg(void, ed, "setSelectedRange:", .{NSRange{ .location = u16_len, .length = 0 }});
        }
        g_suppress_notify = false;
    }
    if (cards[i].view != null) msg(void, cards[i].view, "setNeedsDisplay:", .{true});
    if (cards[i].clear_btn != null) msg(void, cards[i].clear_btn, "setNeedsDisplay:", .{true});
    scheduleDebouncedSave();
}

fn applyArgsEdit(i: usize, obj: id) void {
    const val = nsStringSlice(msg(id, obj, "string", .{}));
    g_store.slots[i].args.set(val);
    if (val.len != g_store.slots[i].args.len) {
        g_suppress_notify = true;
        const clamped_ns = objc.nsText(g_store.slots[i].args.get());
        msg(void, obj, "setString:", .{clamped_ns});
        const u16_len = msg(usize, clamped_ns, "length", .{});
        msg(void, obj, "setSelectedRange:", .{NSRange{ .location = u16_len, .length = 0 }});
        g_suppress_notify = false;
    }
    updateCardPreview(i);
    scheduleDebouncedSave();
}

fn controlTextDidChange(_: id, _: objc.SEL, note: id) callconv(.c) void {
    if (g_suppress_notify) return;
    const obj = msg(id, note, "object", .{});
    for (0..logic.max_presets) |i| {
        if (cards[i].name_field == obj) {
            applyNameEdit(i, obj);
            return;
        }
    }
}

fn textDidChange(_: id, _: objc.SEL, note: id) callconv(.c) void {
    if (g_suppress_notify) return;
    const obj = msg(id, note, "object", .{});
    for (0..logic.max_presets) |i| {
        if (cards[i].args_text == obj) {
            applyArgsEdit(i, obj);
            return;
        }
    }
}

// ── Construction ──

fn registerClasses() void {
    if (classes_registered) return;
    classes_registered = true;

    controller = objc.new(objc.defineClass("SushiBarPresetsController", &.{
        .{ .selector = "donePressed:", .imp = @ptrCast(&doneAction), .types = "v@:@" },
        .{ .selector = "saveDebounceTick:", .imp = @ptrCast(&saveDebounceTick), .types = "v@:@" },
        .{ .selector = "windowWillClose:", .imp = @ptrCast(&windowWillClose), .types = "v@:@" },
        .{ .selector = "controlTextDidChange:", .imp = @ptrCast(&controlTextDidChange), .types = "v@:@" },
        .{ .selector = "textDidChange:", .imp = @ptrCast(&textDidChange), .types = "v@:@" },
        .{ .selector = "control:textView:doCommandBySelector:", .imp = @ptrCast(&controlDoCommand), .types = "c@:@@:" },
        .{ .selector = "textView:doCommandBySelector:", .imp = @ptrCast(&textViewDoCommand), .types = "c@:@:" },
    }));
    win_cls = objc.defineSubclass("NSWindow", "SushiBarPresetsWindow", &.{
        .{ .selector = "cancelOperation:", .imp = @ptrCast(&windowCancelOperation), .types = "v@:@" },
    });
    root_cls = objc.defineSubclass("NSView", "SushiBarPresetsRoot", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&rootDrawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
    });
    pill_cls = objc.defineSubclass("NSView", "SushiBarPresetsDefaultPill", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&pillDrawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
        .{ .selector = "mouseEntered:", .imp = @ptrCast(&pillMouseEntered), .types = "v@:@" },
        .{ .selector = "mouseExited:", .imp = @ptrCast(&pillMouseExited), .types = "v@:@" },
        .{ .selector = "mouseDown:", .imp = @ptrCast(&pillMouseDown), .types = "v@:@" },
        .{ .selector = "acceptsFirstMouse:", .imp = @ptrCast(&acceptsFirstMouse), .types = "c@:@" },
    });
    cli_cls = objc.defineSubclass("NSView", "SushiBarPresetsCliBanner", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&cliDrawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
        .{ .selector = "mouseEntered:", .imp = @ptrCast(&cliMouseEntered), .types = "v@:@" },
        .{ .selector = "mouseExited:", .imp = @ptrCast(&cliMouseExited), .types = "v@:@" },
        .{ .selector = "mouseDown:", .imp = @ptrCast(&cliMouseDown), .types = "v@:@" },
        .{ .selector = "acceptsFirstMouse:", .imp = @ptrCast(&acceptsFirstMouse), .types = "c@:@" },
    });
    card_cls = objc.defineSubclass("NSView", "SushiBarPresetCard", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&cardDrawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
        .{ .selector = "mouseEntered:", .imp = @ptrCast(&cardMouseEntered), .types = "v@:@" },
        .{ .selector = "mouseExited:", .imp = @ptrCast(&cardMouseExited), .types = "v@:@" },
        .{ .selector = "mouseDown:", .imp = @ptrCast(&cardMouseDown), .types = "v@:@" },
        .{ .selector = "acceptsFirstMouse:", .imp = @ptrCast(&acceptsFirstMouse), .types = "c@:@" },
    });
    ghost_cls = objc.defineSubclass("NSView", "SushiBarPresetGhost", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&ghostDrawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
        .{ .selector = "hitTest:", .imp = @ptrCast(&ghostHitTest), .types = "@@:{CGPoint=dd}" },
    });
    action_cls = objc.defineSubclass("NSView", "SushiBarPresetAction", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&actionDrawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
        .{ .selector = "mouseEntered:", .imp = @ptrCast(&actionMouseEntered), .types = "v@:@" },
        .{ .selector = "mouseExited:", .imp = @ptrCast(&actionMouseExited), .types = "v@:@" },
        .{ .selector = "mouseDown:", .imp = @ptrCast(&actionMouseDown), .types = "v@:@" },
        .{ .selector = "acceptsFirstMouse:", .imp = @ptrCast(&acceptsFirstMouse), .types = "c@:@" },
    });
    footer_cls = objc.defineSubclass("NSView", "SushiBarPresetsFooter", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&footerDrawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
    });
}

fn makeLabel(s: [*:0]const u8, f: id, c: id) id {
    const l = msg(id, objc.class("NSTextField"), "labelWithString:", .{objc.nsString(s)});
    msg(void, l, "setFont:", .{f});
    msg(void, l, "setTextColor:", .{c});
    msg(void, l, "setLineBreakMode:", .{truncate_tail});
    return l;
}

fn build() void {
    if (window != null) return;
    registerClasses();

    const init_h = totalContentHeight();
    const style: usize = 1 | 2; // titled + closable
    window = msg(id, msg(id, win_cls, "alloc", .{}), "initWithContentRect:styleMask:backing:defer:", .{
        NSRect{ .x = 0, .y = 0, .w = win_w, .h = init_h },
        style,
        @as(usize, 2),
        false,
    });
    msg(void, window, "setTitle:", .{objc.nsString("Launch Presets")});
    msg(void, window, "setDelegate:", .{controller});
    msg(void, window, "setReleasedWhenClosed:", .{false});
    msg(void, window, "center", .{});

    root_view = msg(id, msg(id, root_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = win_w, .h = init_h }});
    msg(void, window, "setContentView:", .{root_view});

    // Header labels + Default pill.
    title_label = makeLabel("Launch Presets", sysFont(15.0, 0.30), color("labelColor"));
    subtitle_label = makeLabel("Custom arguments appended when sushibar starts sushi --serve", sysFont(11.5, 0.0), color("secondaryLabelColor"));
    msg(void, root_view, "addSubview:", .{title_label});
    msg(void, root_view, "addSubview:", .{subtitle_label});

    default_pill = msg(id, msg(id, pill_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = 158, .h = 26 }});
    addTracking(default_pill);
    msg(void, default_pill, "setToolTip:", .{objc.nsString("Start sushi with no extra custom arguments")});
    msg(void, root_view, "addSubview:", .{default_pill});

    // Optional CLI override banner.
    cli_banner = msg(id, msg(id, cli_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = card_w, .h = cli_h }});
    addTracking(cli_banner);
    msg(void, cli_banner, "setHidden:", .{true});
    msg(void, root_view, "addSubview:", .{cli_banner});

    // 5 Accordion slot cards.
    for (0..logic.max_presets) |i| {
        var c = &cards[i];
        c.view = msg(id, msg(id, card_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = card_w, .h = card_collapsed_h }});
        addTracking(c.view);
        msg(void, root_view, "addSubview:", .{c.view});

        c.name_label = makeLabel("Name", sysFont(11.5, 0.20), color("secondaryLabelColor"));
        msg(void, c.view, "addSubview:", .{c.name_label});

        c.name_field = msg(id, msg(id, objc.class("NSTextField"), "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = 360, .h = 24 }});
        msg(void, c.name_field, "setPlaceholderString:", .{objc.nsString("Slot name (e.g. Coding 512k, Idle Evict, No Vision)")});
        msg(void, c.name_field, "setFont:", .{sysFont(12.5, 0.0)});
        msg(void, c.name_field, "setBezelStyle:", .{@as(isize, 1)});
        msg(void, c.name_field, "setDelegate:", .{controller});
        msg(void, c.view, "addSubview:", .{c.name_field});

        c.args_box = msg(id, msg(id, objc.class("NSBox"), "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = 416, .h = 80 }});
        msg(void, c.args_box, "setBoxType:", .{@as(isize, 4)});
        msg(void, c.args_box, "setCornerRadius:", .{@as(f64, 6.0)});
        msg(void, c.args_box, "setBorderWidth:", .{@as(f64, 1.0)});
        msg(void, c.args_box, "setBorderColor:", .{color("separatorColor")});
        msg(void, c.args_box, "setFillColor:", .{color("textBackgroundColor")});
        msg(void, c.args_box, "setContentViewMargins:", .{NSSize{ .width = 0, .height = 0 }});
        msg(void, c.view, "addSubview:", .{c.args_box});

        c.args_scroll = msg(id, objc.class("NSTextView"), "scrollableTextView", .{});
        msg(void, c.args_scroll, "setBorderType:", .{@as(isize, 0)});
        msg(void, c.args_scroll, "setHasVerticalScroller:", .{true});
        msg(void, c.args_scroll, "setAutohidesScrollers:", .{true});
        msg(void, c.args_scroll, "setDrawsBackground:", .{false});

        c.args_text = msg(id, c.args_scroll, "documentView", .{});
        msg(void, c.args_text, "setEditable:", .{true});
        msg(void, c.args_text, "setSelectable:", .{true});
        msg(void, c.args_text, "setRichText:", .{false});
        msg(void, c.args_text, "setImportsGraphics:", .{false});
        msg(void, c.args_text, "setAllowsUndo:", .{true});
        msg(void, c.args_text, "setDrawsBackground:", .{false});
        msg(void, c.args_text, "setFont:", .{monoFont(11.5, 0.0)});
        msg(void, c.args_text, "setTextColor:", .{color("labelColor")});
        msg(void, c.args_text, "setInsertionPointColor:", .{color("labelColor")});
        msg(void, c.args_text, "setTextContainerInset:", .{NSSize{ .width = 4, .height = 6 }});
        // Disable every smart substitution so `--flags` never turn into em-dashes or curly quotes.
        msg(void, c.args_text, "setAutomaticQuoteSubstitutionEnabled:", .{false});
        msg(void, c.args_text, "setAutomaticDashSubstitutionEnabled:", .{false});
        msg(void, c.args_text, "setAutomaticTextReplacementEnabled:", .{false});
        msg(void, c.args_text, "setAutomaticSpellingCorrectionEnabled:", .{false});
        msg(void, c.args_text, "setContinuousSpellCheckingEnabled:", .{false});
        msg(void, c.args_text, "setGrammarCheckingEnabled:", .{false});
        msg(void, c.args_text, "setSmartInsertDeleteEnabled:", .{false});
        // Configure vertical auto-resizing so multi-line flags past 4 lines scroll smoothly inside the NSScrollView.
        msg(void, c.args_text, "setMinSize:", .{NSSize{ .width = 0, .height = 78 }});
        msg(void, c.args_text, "setMaxSize:", .{NSSize{ .width = 1e7, .height = 1e7 }});
        msg(void, c.args_text, "setVerticallyResizable:", .{true});
        msg(void, c.args_text, "setHorizontallyResizable:", .{false});
        msg(void, c.args_text, "setAutoresizingMask:", .{@as(usize, 2)});
        const tc = msg(id, c.args_text, "textContainer", .{});
        if (tc != null) {
            msg(void, tc, "setContainerSize:", .{NSSize{ .width = 414, .height = 1e7 }});
            msg(void, tc, "setWidthTracksTextView:", .{true});
        }
        msg(void, c.args_text, "setDelegate:", .{controller});
        const box_content = msg(id, c.args_box, "contentView", .{});
        msg(void, box_content, "addSubview:", .{c.args_scroll});

        c.args_ghost = msg(id, msg(id, ghost_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 8, .y = 4, .w = 398, .h = 70 }});
        msg(void, box_content, "addSubview:", .{c.args_ghost});

        c.preview_label = makeLabel("", monoFont(10.5, 0.0), color("secondaryLabelColor"));
        msg(void, c.view, "addSubview:", .{c.preview_label});

        c.clear_btn = msg(id, msg(id, action_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = 56, .h = 24 }});
        addTracking(c.clear_btn);
        msg(void, c.view, "addSubview:", .{c.clear_btn});

        c.use_btn = msg(id, msg(id, action_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = 148, .h = 24 }});
        addTracking(c.use_btn);
        msg(void, c.view, "addSubview:", .{c.use_btn});
    }

    // Bottom footer bar.
    footer_view = msg(id, msg(id, footer_cls, "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = win_w, .h = footer_h }});
    msg(void, root_view, "addSubview:", .{footer_view});

    footer_status = makeLabel("Changes save automatically · Applies on next Start", sysFont(11.5, 0.0), color("secondaryLabelColor"));
    msg(void, footer_view, "addSubview:", .{footer_status});

    done_button = msg(id, msg(id, objc.class("NSButton"), "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = 66, .h = 26 }});
    msg(void, done_button, "setTitle:", .{objc.nsString("Done")});
    msg(void, done_button, "setBezelStyle:", .{@as(isize, 1)});
    msg(void, done_button, "setFont:", .{sysFont(12.5, 0.0)});
    msg(void, done_button, "setTarget:", .{controller});
    msg(void, done_button, "setAction:", .{objc.sel("donePressed:")});
    msg(void, footer_view, "addSubview:", .{done_button});
}

// ── Public API ──

pub fn open(
    store: logic.PresetStore,
    source: logic.ActiveSource,
    cli_tail: []const []const u8,
    port: u16,
    lan: bool,
    server_running: bool,
    home: []const u8,
    cb: Callbacks,
) void {
    const was_visible = isVisible();
    var tb: [512]u8 = undefined;
    const new_cli = logic.formatCliTail(&tb, cli_tail);
    const unchanged = was_visible and
        g_source == source and
        g_has_cli_tail == (cli_tail.len > 0) and
        std.mem.eql(u8, g_cli_tail_text.get(), new_cli) and
        g_port == port and
        g_lan == lan and
        g_server_running == server_running and
        std.mem.eql(u8, g_home_str.get(), home) and
        presetStoresEqual(g_store, store);
    g_callbacks = cb;
    if (unchanged) {
        const app = msg(id, objc.class("NSApplication"), "sharedApplication", .{});
        msg(void, app, "activateIgnoringOtherApps:", .{true});
        msg(void, window, "makeKeyAndOrderFront:", .{@as(id, null)});
        return;
    }

    g_store = store;
    g_source = source;
    g_has_cli_tail = cli_tail.len > 0;
    g_cli_tail_text.set(new_cli);
    g_port = port;
    g_lan = lan;
    g_server_running = server_running;
    g_home_str.set(home);
    if (g_expanded == null and source == .preset and store.active != null and store.active.? < logic.max_presets) {
        g_expanded = store.active.?;
    }
    build();
    syncEditorContents();
    relayout(false);

    const app = msg(id, objc.class("NSApplication"), "sharedApplication", .{});
    msg(void, app, "activateIgnoringOtherApps:", .{true});
    msg(void, window, "makeKeyAndOrderFront:", .{@as(id, null)});
    if (!was_visible) {
        if (g_expanded) |ei| {
            if (cards[ei].args_text != null) {
                _ = msg(bool, window, "makeFirstResponder:", .{cards[ei].args_text});
            }
        }
    }
}

pub fn syncRuntime(port: u16, lan: bool, server_running: bool) void {
    if (g_port == port and g_lan == lan and g_server_running == server_running) return;
    g_port = port;
    g_lan = lan;
    g_server_running = server_running;
    if (window == null) return;
    updateFooterStatus();
    if (g_expanded) |ei| updateCardPreview(ei);
}

pub fn isVisible() bool {
    return window != null and msg(bool, window, "isVisible", .{});
}

pub fn close() void {
    flushPendingSave();
    if (window != null) msg(void, window, "orderOut:", .{@as(id, null)});
}

/// Offline 2× Retina PNG renderer for `render_gallery.zig`.
pub fn renderPng(path: [*:0]const u8, dark: bool, opts: RenderOpts) bool {
    const saved_store = g_store;
    const saved_source = g_source;
    const saved_cli = g_cli_tail_text;
    const saved_has_cli = g_has_cli_tail;
    const saved_exp = g_expanded;
    const saved_port = g_port;
    const saved_lan = g_lan;
    const saved_running = g_server_running;
    const saved_home = g_home_str;
    const saved_cb = g_callbacks;
    defer {
        g_store = saved_store;
        g_source = saved_source;
        g_cli_tail_text = saved_cli;
        g_has_cli_tail = saved_has_cli;
        g_expanded = saved_exp;
        g_port = saved_port;
        g_lan = saved_lan;
        g_server_running = saved_running;
        g_home_str = saved_home;
        g_callbacks = saved_cb;
        if (window != null) msg(void, window, "setAppearance:", .{@as(id, null)});
        if (root_view != null) msg(void, root_view, "setAppearance:", .{@as(id, null)});
    }

    g_store = opts.store;
    g_source = opts.source;
    g_has_cli_tail = opts.cli_tail.len > 0;
    var tb: [512]u8 = undefined;
    g_cli_tail_text.set(logic.formatCliTail(&tb, opts.cli_tail));
    g_expanded = opts.expanded;
    g_port = opts.port;
    g_lan = opts.lan;
    g_server_running = opts.server_running;
    g_home_str.set(opts.home);
    g_callbacks = null;

    build();
    syncEditorContents();
    relayout(false);

    objc.setAppearance(window, dark);
    objc.setAppearance(root_view, dark);
    const bounds = msg(NSRect, root_view, "bounds", .{});
    return objc.writeViewPng(root_view, bounds, path);
}

// ── Test helpers (AppKit unit tests in `sushibar_main.zig`) ──

pub fn openForTest(store: logic.PresetStore, source: logic.ActiveSource, cli_tail: []const []const u8, port: u16, lan: bool, cb: Callbacks) void {
    g_store = store;
    g_source = source;
    g_has_cli_tail = cli_tail.len > 0;
    var tb: [512]u8 = undefined;
    g_cli_tail_text.set(logic.formatCliTail(&tb, cli_tail));
    g_expanded = null;
    g_port = port;
    g_lan = lan;
    g_server_running = false;
    g_home_str.set("");
    g_callbacks = cb;
    build();
    syncEditorContents();
    relayout(false);
}

pub fn expandSlotForTest(idx: ?usize) void {
    g_expanded = idx;
    relayout(false);
}

pub fn setSlotTextForTest(idx: usize, name: []const u8, args: []const u8) void {
    if (idx >= logic.max_presets) return;
    g_store.slots[idx].name.set(name);
    g_store.slots[idx].args.set(args);
    g_suppress_notify = true;
    if (cards[idx].name_field != null) msg(void, cards[idx].name_field, "setStringValue:", .{objc.nsText(g_store.slots[idx].name.get())});
    if (cards[idx].args_text != null) msg(void, cards[idx].args_text, "setString:", .{objc.nsText(g_store.slots[idx].args.get())});
    g_suppress_notify = false;
    updateCardPreview(idx);
    emitChangeNow();
}

pub fn simulateEditorPasteForTest(idx: usize, name: []const u8, args: []const u8) void {
    if (idx >= logic.max_presets) return;
    if (cards[idx].name_field != null) {
        msg(void, cards[idx].name_field, "setStringValue:", .{objc.nsText(name)});
        applyNameEdit(idx, cards[idx].name_field);
    }
    if (cards[idx].args_text != null) {
        msg(void, cards[idx].args_text, "setString:", .{objc.nsText(args)});
        applyArgsEdit(idx, cards[idx].args_text);
    }
}

pub fn nameFieldTextForTest(idx: usize) []const u8 {
    if (cards[idx].name_field == null) return "";
    return nsStringSlice(msg(id, cards[idx].name_field, "stringValue", .{}));
}

pub fn argsEditorTextForTest(idx: usize) []const u8 {
    if (cards[idx].args_text == null) return "";
    return nsStringSlice(msg(id, cards[idx].args_text, "string", .{}));
}

pub fn handleCancelCommandForTest() bool {
    return msg(bool, controller, "textView:doCommandBySelector:", .{ cards[0].args_text, objc.sel("cancelOperation:") });
}

pub fn handleControlCancelCommandForTest() bool {
    return msg(bool, controller, "control:textView:doCommandBySelector:", .{ cards[0].name_field, cards[0].args_text, objc.sel("cancelOperation:") });
}

pub fn argsTextVerticallyResizableForTest(idx: usize) bool {
    return cards[idx].args_text != null and msg(bool, cards[idx].args_text, "isVerticallyResizable", .{});
}

pub fn argsScrollFitsContentViewForTest(idx: usize) bool {
    if (cards[idx].args_box == null or cards[idx].args_scroll == null) return false;
    const box_content = msg(id, cards[idx].args_box, "contentView", .{});
    if (box_content == null) return false;
    const cb = msg(NSRect, box_content, "bounds", .{});
    const sf = msg(NSRect, cards[idx].args_scroll, "frame", .{});
    return sf.x >= 0 and sf.y >= 0 and sf.x + sf.w <= cb.w + 0.01 and sf.y + sf.h <= cb.h + 0.01;
}

pub fn setHomeForTest(home: []const u8) void {
    g_home_str.set(home);
    if (g_expanded) |ei| updateCardPreview(ei);
}

pub fn savePendingForTest() bool {
    return save_pending;
}

pub fn activateSlotForTest(idx: usize) void {
    activateSlot(idx);
}

pub fn clearSlotForTest(idx: usize) void {
    clearSlot(idx);
}

pub fn selectDefaultForTest() void {
    selectDefault();
}

pub fn ghostHiddenForTest(idx: usize) bool {
    return cards[idx].args_ghost != null and msg(bool, cards[idx].args_ghost, "isHidden", .{});
}

pub fn previewTextForTest(idx: usize) []const u8 {
    if (cards[idx].preview_label == null) return "";
    return nsStringSlice(msg(id, cards[idx].preview_label, "stringValue", .{}));
}

pub fn slotCanActivateForTest(idx: usize) bool {
    return slotValid(idx);
}

pub fn expandedForTest() ?usize {
    return g_expanded;
}

pub fn teardownForTest() void {
    cancelSaveTimer();
    save_pending = false;
    g_callbacks = null;
    if (window != null) {
        msg(void, window, "orderOut:", .{@as(id, null)});
        msg(void, window, "setDelegate:", .{@as(id, null)});
        for (0..logic.max_presets) |i| {
            if (cards[i].name_field != null) msg(void, cards[i].name_field, "setDelegate:", .{@as(id, null)});
            if (cards[i].args_text != null) msg(void, cards[i].args_text, "setDelegate:", .{@as(id, null)});
        }
        objc.release(window);
        window = null;
    }
    if (root_view != null) {
        objc.release(root_view);
        root_view = null;
    }
    if (default_pill != null) {
        objc.release(default_pill);
        default_pill = null;
    }
    if (cli_banner != null) {
        objc.release(cli_banner);
        cli_banner = null;
    }
    if (footer_view != null) {
        objc.release(footer_view);
        footer_view = null;
    }
    if (done_button != null) {
        objc.release(done_button);
        done_button = null;
    }
    for (&cards) |*c| {
        if (c.name_field != null) objc.release(c.name_field);
        if (c.args_box != null) objc.release(c.args_box);
        if (c.args_ghost != null) objc.release(c.args_ghost);
        if (c.clear_btn != null) objc.release(c.clear_btn);
        if (c.use_btn != null) objc.release(c.use_btn);
        if (c.view != null) objc.release(c.view);
        c.* = .{};
    }
    title_label = null;
    subtitle_label = null;
    footer_status = null;
    g_store = .{};
    g_source = .default;
    g_cli_tail_text = .{};
    g_has_cli_tail = false;
    g_expanded = null;
    g_home_str = .{};
    resetHoverState();
}
