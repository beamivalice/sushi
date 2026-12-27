//! The menu's two button rows, each one custom menu-item view of rounded buttons: Start/Stop and Load/Unload, and
//! Log, Update and Quit. A button highlights under the pointer and while pressed; a click sends its selector to
//! the app's target, closing the menu first unless the button says it stays open. What each button says and does
//! is decided in `sushibar_logic.zig` (`updateButton`, `toggle`, `modelButton`). Single instance: its state is
//! module-level.
const std = @import("std");
const objc = @import("objc.zig");

const msg = objc.msg;
const id = objc.id;
const NSRect = objc.NSRect;

extern var NSFontAttributeName: id;
extern var NSForegroundColorAttributeName: id;

pub const width: f64 = 300;
pub const height: f64 = 40;
const pad: f64 = 10;
const gap: f64 = 6;
const button_h: f64 = 28;
const radius: f64 = 7;
const symbol_h: f64 = 14;
const symbol_gap: f64 = 5;

const tracking_enter_exit_always_visible: usize = 0x1 | 0x80 | 0x200;

/// `accent` fills the button in the brand orange; `spinner` shows a spinning wheel where the symbol would be;
/// `dot` draws a brand-orange indicator dot at the top-right corner; `selector` replaces the button's own action.
pub const Look = struct { label: []const u8, symbol: []const u8, tip: []const u8 = "", accent: bool = false, enabled: bool = true, closes_menu: bool = true, spinner: bool = false, dot: bool = false, selector: ?[*:0]const u8 = null };

const brand_orange = [3]f64{ 0xEE, 0x5A, 0x2F };

const Btn = struct {
    view: id = null,
    selector: [*:0]const u8,
    action: ?[*:0]const u8 = null,
    label: id = null,
    tip: id = null,
    symbol: id = null,
    accent: bool = false,
    enabled: bool = true,
    closes_menu: bool = true,
    spinner: bool = false,
    dot: bool = false,
    wheel: id = null,
    hover: bool = false,
    pressed: bool = false,
    look_sig: ?u64 = null,
};

const log_i = 0;
const update_i = 1;
const quit_i = 2;
const start_i = 3;
const load_i = 4;
const presets_i = 5;

var btns = [6]Btn{
    .{ .selector = "showLog:" },
    .{ .selector = "updateButton:" },
    .{ .selector = "quit:" },
    .{ .selector = "toggle:" },
    .{ .selector = "loadModel:" },
    .{ .selector = "showPresets:" },
};
var target: id = null;
var menu: id = null;
var opaque_bg = false;

fn btnOf(view: id) ?*Btn {
    for (&btns) |*b| if (b.view == view) return b;
    return null;
}

const color = objc.color;
const alpha = objc.withAlpha;

fn orange() id {
    return msg(id, objc.class("NSColor"), "colorWithSRGBRed:green:blue:alpha:", .{ brand_orange[0] / 255, brand_orange[1] / 255, brand_orange[2] / 255, @as(f64, 1) });
}

fn fill(b: *const Btn) id {
    if (b.accent and b.enabled) {
        const accent = orange();
        const shade: f64 = if (b.pressed) 0.28 else if (b.hover) 0.14 else 0;
        return if (shade == 0) accent else msg(id, accent, "blendedColorWithFraction:ofColor:", .{ shade, color("blackColor") });
    }
    // A disabled button keeps its shape: it shows an answer (Up to date) or a wait (Checking…), not an absence.
    const a: f64 = if (!b.enabled) 0.06 else if (b.pressed) 0.24 else if (b.hover) 0.15 else 0.07;
    return alpha(color("labelColor"), a);
}

fn ink(b: *const Btn) id {
    if (!b.enabled) return color("secondaryLabelColor");
    return if (b.accent) color("whiteColor") else color("labelColor");
}

fn drawRect(self: id, _: objc.SEL, _: NSRect) callconv(.c) void {
    const b = btnOf(self) orelse return;
    const bounds = msg(NSRect, self, "bounds", .{});
    if (opaque_bg) {
        msg(void, color("windowBackgroundColor"), "setFill", .{});
        msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithRect:", .{bounds}), "fill", .{});
    }
    msg(void, fill(b), "setFill", .{});
    msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithRoundedRect:xRadius:yRadius:", .{ bounds, radius, radius }), "fill", .{});

    const c = ink(b);
    const img = if (b.spinner) null else objc.symbolImage(b.symbol, c);
    const lay = layout(b, c, bounds.w, img);
    if (img != null) msg(void, img, "drawInRect:", .{NSRect{ .x = lay.icon_x, .y = (bounds.h - lay.icon_h) / 2, .w = lay.icon_w, .h = lay.icon_h }});
    if (lay.has_text) msg(void, b.label, "drawAtPoint:withAttributes:", .{ objc.NSPoint{ .x = lay.text_x, .y = (bounds.h - lay.text_h) / 2 }, lay.attrs });
    if (b.dot) {
        const dot_d: f64 = 5.5;
        msg(void, orange(), "setFill", .{});
        msg(void, msg(id, objc.class("NSBezierPath"), "bezierPathWithOvalInRect:", .{NSRect{
            .x = bounds.w - dot_d - 3.0,
            .y = bounds.h - dot_d - 3.0,
            .w = dot_d,
            .h = dot_d,
        }}), "fill", .{});
    }
}

const Layout = struct { icon_x: f64, icon_w: f64, icon_h: f64, text_x: f64, text_h: f64, has_text: bool, attrs: id };

/// The icon (the symbol, or the spinner's place) and the label, centred together.
fn layout(b: *const Btn, c: id, w: f64, img: id) Layout {
    const font = msg(id, objc.class("NSFont"), "systemFontOfSize:weight:", .{ @as(f64, 12.5), @as(f64, 0.23) });
    var keys = [_]id{ NSFontAttributeName, NSForegroundColorAttributeName };
    var vals = [_]id{ font, c };
    const attrs = msg(id, objc.class("NSDictionary"), "dictionaryWithObjects:forKeys:count:", .{ @as([*]id, &vals), @as([*]id, &keys), @as(usize, 2) });
    const has_text = b.label != null and msg(usize, b.label, "length", .{}) > 0;
    const tsize = if (has_text) msg(objc.NSSize, b.label, "sizeWithAttributes:", .{attrs}) else objc.NSSize{ .width = 0, .height = 0 };
    const isize_ = if (img != null) msg(objc.NSSize, img, "size", .{}) else objc.NSSize{ .width = 0, .height = 0 };
    var iw: f64 = 0;
    var ih: f64 = symbol_h;
    if (b.spinner) {
        iw = symbol_h;
        ih = symbol_h;
    } else if (isize_.height > 0 and isize_.width > 0) {
        const max_w: f64 = if (has_text) symbol_h * 1.4 else 16.0;
        const scale = @min(symbol_h / isize_.height, max_w / isize_.width);
        iw = isize_.width * scale;
        ih = isize_.height * scale;
    }
    const gap_w: f64 = if (iw > 0 and has_text) symbol_gap else 0;
    const total = iw + gap_w + tsize.width;
    const x = (w - total) / 2;
    return .{ .icon_x = x, .icon_w = iw, .icon_h = ih, .text_x = x + iw + gap_w, .text_h = tsize.height, .has_text = has_text, .attrs = attrs };
}

fn redraw(b: *const Btn) void {
    msg(void, b.view, "setNeedsDisplay:", .{true});
}

fn mouseEntered(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const b = btnOf(self) orelse return;
    b.hover = true;
    objc.fadeNext(self, 0.12);
    redraw(b);
}

fn mouseExited(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const b = btnOf(self) orelse return;
    b.hover = false;
    objc.fadeNext(self, 0.2);
    redraw(b);
}

fn acceptsFirstMouse(_: id, _: objc.SEL, _: id) callconv(.c) bool {
    return true;
}

fn pressedWhileInside(view: id, inside: bool) void {
    const b = btnOf(view) orelse return;
    b.pressed = inside;
    msg(void, view, "display", .{});
}

/// A button stays pressed only while the pointer is over it; releasing over it runs the action.
fn mouseDown(self: id, _: objc.SEL, _: id) callconv(.c) void {
    const b = btnOf(self) orelse return;
    if (!b.enabled) return;
    if (!objc.trackClick(self, &pressedWhileInside)) return redraw(b);
    b.hover = false;
    msg(void, self, "display", .{});
    const selector = b.action orelse b.selector;
    if (!b.closes_menu) return objc.msgDyn(void, target, selector, .{self});
    msg(void, menu, "cancelTracking", .{});
    // After the menu has closed: an action that opens a window or an alert must not run inside menu tracking.
    msg(void, target, "performSelector:withObject:afterDelay:", .{ objc.selDyn(selector), self, @as(f64, 0) });
}

/// `target` receives `showLog:`, `updateButton:`, `quit:`, `toggle:` and `loadModel:`; `top_menu` is closed when
/// one is clicked.
pub fn init(app_target: id, top_menu: id) void {
    target = app_target;
    menu = top_menu;
}

var button_class: id = null;

/// Registered once: both rows draw the same buttons.
fn buttonClass() id {
    if (button_class != null) return button_class;
    button_class = objc.defineSubclass("NSView", "SushiBarMenuButton", &.{
        .{ .selector = "drawRect:", .imp = @ptrCast(&drawRect), .types = "v@:{CGRect={CGPoint=dd}{CGSize=dd}}" },
        .{ .selector = "mouseEntered:", .imp = @ptrCast(&mouseEntered), .types = "v@:@" },
        .{ .selector = "mouseExited:", .imp = @ptrCast(&mouseExited), .types = "v@:@" },
        .{ .selector = "mouseDown:", .imp = @ptrCast(&mouseDown), .types = "v@:@" },
        .{ .selector = "acceptsFirstMouse:", .imp = @ptrCast(&acceptsFirstMouse), .types = "c@:@" },
    });
    return button_class;
}

/// One row view holding `looks.len` buttons that are `btns[first..]`; `widths` sets explicit per-button widths
/// or null divides the row evenly.
fn buildRowWithWidths(first: usize, looks: []const Look, widths: ?[]const f64) id {
    const cls = buttonClass();
    const row = msg(id, msg(id, objc.class("NSView"), "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = 0, .w = width, .h = height }});
    const n: f64 = @floatFromInt(looks.len);
    const even_bw = (width - 2 * pad - (n - 1) * gap) / n;
    var x: f64 = pad;
    for (btns[first..][0..looks.len], looks, 0..) |*b, look, i| {
        const bw = if (widths) |ws| ws[i] else even_bw;
        const frame = NSRect{ .x = x, .y = (height - button_h) / 2, .w = bw, .h = button_h };
        x += bw + gap;
        b.view = msg(id, msg(id, cls, "alloc", .{}), "initWithFrame:", .{frame});
        const area = msg(id, msg(id, objc.class("NSTrackingArea"), "alloc", .{}), "initWithRect:options:owner:userInfo:", .{ NSRect{ .x = 0, .y = 0, .w = 0, .h = 0 }, tracking_enter_exit_always_visible, b.view, @as(id, null) });
        msg(void, b.view, "addTrackingArea:", .{area});
        objc.release(area);
        msg(void, row, "addSubview:", .{b.view});
        b.wheel = msg(id, msg(id, objc.class("NSProgressIndicator"), "alloc", .{}), "initWithFrame:", .{NSRect{ .x = 0, .y = (button_h - symbol_h) / 2, .w = symbol_h, .h = symbol_h }});
        msg(void, b.wheel, "setStyle:", .{@as(isize, 1)});
        msg(void, b.wheel, "setControlSize:", .{@as(isize, 1)});
        msg(void, b.wheel, "setIndeterminate:", .{true});
        msg(void, b.wheel, "setHidden:", .{true});
        msg(void, b.view, "addSubview:", .{b.wheel});
        objc.release(b.wheel);
        set(first + i, look);
    }
    return row;
}

/// Log, Update and Quit.
pub fn createFooter() id {
    return buildRowWithWidths(log_i, &.{
        .{ .label = "Log", .symbol = "doc.text", .tip = "Show the server log" },
        .{ .label = "Check", .symbol = "arrow.triangle.2.circlepath", .tip = "Check for Updates" },
        .{ .label = "Quit", .symbol = "power", .tip = "Quit sushibar (⌘Q)" },
    }, null);
}

/// Start/Stop, Load/Unload, and `⋯` Launch Presets (`118 + 6 + 118 + 6 + 32 = 280 pt` + `2×10 pad = 300 pt`).
pub fn createServerRow() id {
    return buildRowWithWidths(start_i, &.{
        .{ .label = "Start Server", .symbol = "play.fill", .closes_menu = false },
        .{ .label = "Load", .symbol = "arrow.down.circle", .enabled = false, .closes_menu = false },
        .{ .label = "", .symbol = "ellipsis", .tip = "Launch Presets — Custom sushi server arguments", .closes_menu = true },
    }, &.{ 118, 118, 32 });
}

fn lookSignature(look: Look) u64 {
    var w = std.hash.Wyhash.init(0);
    w.update(look.label);
    w.update("\x00");
    w.update(look.symbol);
    w.update("\x00");
    w.update(look.tip);
    w.update("\x00");
    w.update(std.mem.asBytes(&.{ @intFromBool(look.accent), @intFromBool(look.enabled), @intFromBool(look.spinner), @intFromBool(look.dot) }));
    return w.final();
}

fn set(i: usize, look: Look) void {
    const b = &btns[i];
    b.closes_menu = look.closes_menu;
    b.action = look.selector;
    const sig = lookSignature(look);
    if (b.look_sig == sig) return;
    b.look_sig = sig;
    const new_text = @intFromBool(objc.keepText(&b.label, look.label)) | @intFromBool(objc.keepText(&b.symbol, look.symbol)) | @intFromBool(objc.keepText(&b.tip, look.tip));
    if (new_text == 0 and b.accent == look.accent and b.enabled == look.enabled and b.spinner == look.spinner and b.dot == look.dot) return;
    b.accent = look.accent;
    b.enabled = look.enabled;
    b.spinner = look.spinner;
    b.dot = look.dot;
    placeWheel(b);
    msg(void, b.view, "setToolTip:", .{b.tip});
    objc.fadeNext(b.view, 0.18);
    redraw(b);
}

/// The wheel sits where the symbol would, and turns only while the button waits.
fn placeWheel(b: *Btn) void {
    msg(void, b.wheel, "setHidden:", .{!b.spinner});
    if (!b.spinner) return msg(void, b.wheel, "stopAnimation:", .{@as(id, null)});
    const lay = layout(b, ink(b), msg(NSRect, b.view, "bounds", .{}).w, null);
    msg(void, b.wheel, "setFrameOrigin:", .{objc.NSPoint{ .x = lay.icon_x, .y = (button_h - symbol_h) / 2 }});
    msg(void, b.wheel, "startAnimation:", .{@as(id, null)});
}

pub fn setUpdate(look: Look) void {
    set(update_i, look);
}

pub fn setQuit(look: Look) void {
    set(quit_i, look);
}

pub fn setStart(look: Look) void {
    set(start_i, look);
}

pub fn setLoad(look: Look) void {
    set(load_i, look);
}

pub fn setPresets(look: Look) void {
    set(presets_i, look);
}

/// A menu that closed under the pointer sends no exit: the highlight is dropped once the row is off screen.
pub fn dropStaleHover() void {
    for (&btns) |*b| {
        if (!b.hover or b.view == null) continue;
        const win = msg(id, b.view, "window", .{});
        if (win != null and msg(bool, win, "isVisible", .{})) continue;
        b.hover = false;
        redraw(b);
    }
}

/// A row in `dark` or light appearance at 2x on an opaque background; `hover` and `pressed` pick a button
/// (0 Log, 1 Update, 2 Quit, 3 Start, 4 Load) to draw in that state. A `caption` is drawn under it as the menu's
/// inert line is.
pub fn renderPng(row: id, path: [*:0]const u8, dark: bool, hover: ?usize, pressed: ?usize, caption: []const u8) bool {
    opaque_bg = true;
    defer opaque_bg = false;
    for (&btns, 0..) |*b, i| {
        b.hover = hover == i;
        b.pressed = pressed == i;
    }
    defer for (&btns) |*b| {
        b.hover = false;
        b.pressed = false;
    };
    const caption_h: f64 = if (caption.len > 0) 22 else 0;
    const bounds = NSRect{ .x = 0, .y = 0, .w = width, .h = height + caption_h };
    const host = msg(id, msg(id, objc.class("NSView"), "alloc", .{}), "initWithFrame:", .{bounds});
    defer objc.release(host);
    msg(void, row, "setFrameOrigin:", .{objc.NSPoint{ .x = 0, .y = caption_h }});
    msg(void, host, "addSubview:", .{row});
    defer {
        msg(void, row, "removeFromSuperview", .{});
        msg(void, row, "setFrameOrigin:", .{objc.NSPoint{ .x = 0, .y = 0 }});
    }
    if (caption.len > 0) {
        const label = msg(id, objc.class("NSTextField"), "labelWithString:", .{objc.nsText(caption)});
        msg(void, label, "setFrame:", .{NSRect{ .x = 0, .y = 0, .w = width, .h = caption_h }});
        msg(void, label, "setDrawsBackground:", .{true});
        msg(void, label, "setBackgroundColor:", .{color("windowBackgroundColor")});
        msg(void, label, "setTextColor:", .{color("secondaryLabelColor")});
        msg(void, label, "setFont:", .{msg(id, objc.class("NSFont"), "menuFontOfSize:", .{@as(f64, 12)})});
        msg(void, host, "addSubview:", .{label});
    }
    return objc.renderViewPng(host, bounds, path, dark);
}
