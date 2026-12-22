//! What each arch says about chat, tools and tokens: the effort words its template takes, a template it pins, and a
//! pre-tokenizer grammar of its own. Dispatches via `arch/chat_vtable.zig` (100% MLX-free, zero `registry.zig`).
const std = @import("std");
const meta = @import("meta.zig");
const chat_vtable = @import("chat_vtable.zig");
const config_types = @import("config_types.zig");
const effort = @import("../effort.zig");
const chat = @import("../chat.zig");

/// A chat template the arch serves instead of the one in the checkpoint (which does not parse in the engine), and the
/// atom an image becomes when that template reads `content` as a string.
pub const Pin = config_types.ChatPin;

fn tagOfType(model_type: []const u8) ?meta.Tag {
    const tag = meta.ofModelType(model_type) orelse meta.ofConfigType(model_type) orelse return null;
    return if (chat_vtable.getOpt(tag) != null) tag else null;
}

/// The effort offer of the arch that claims `model_type`; null for an arch with none.
pub fn effortOffer(model_type: []const u8) ?*const effort.Offer {
    const tag = tagOfType(model_type) orelse return null;
    const vt = chat_vtable.get(tag);
    for (vt.model_efforts) |*entry| {
        if (std.mem.eql(u8, entry.model_type, model_type)) return &entry.offer;
    }
    if (vt.effort) |*o| return o;
    return null;
}

/// The editable effort table filed under `section` in model-settings.json; null when its arch is not built.
pub fn tableSpec(comptime section: []const u8) ?*const effort.Spec {
    for (chat_vtable.all()) |vt| {
        if (vt.effort) |*o| {
            if (o.* == .table and std.mem.eql(u8, o.table.section, section)) return &o.table;
        }
        for (vt.model_efforts) |*entry| {
            if (entry.offer == .table and std.mem.eql(u8, entry.offer.table.section, section)) return &entry.offer.table;
        }
    }
    return null;
}

/// The 400 body for thinking off on an arch whose template has no off switch; null where the arch can think off.
pub fn thinkOffRefusal(model_type: []const u8) ?[]const u8 {
    const tag = tagOfType(model_type) orelse return null;
    return chat_vtable.get(tag).think_off_refusal;
}

/// The role `model_type`'s template renders a standing reminder under, when its chat face declares one.
pub fn reminderRole(model_type: []const u8) ?[]const u8 {
    const tag = tagOfType(model_type) orelse return null;
    return chat_vtable.get(tag).reminder_role;
}

/// The six quick instructions an encoder writes as a token of their own (a message's `task`).
pub const task_names = [_][]const u8{ "action", "query", "authority", "domain", "title", "read_url" };

/// The `task` names `model_type`'s template renders, when its chat face declares them.
pub fn taskNames(model_type: []const u8) ?[]const []const u8 {
    const tag = tagOfType(model_type) orelse return null;
    return chat_vtable.get(tag).tasks;
}

/// The template with a late system turn rendered in place, when `model_type`'s own face edits it.
pub fn lateSystemTemplate(model_type: []const u8, allocator: std.mem.Allocator, tpl: []const u8) !?[]const u8 {
    if (!editsLateSystem(model_type)) return null;
    const tag = tagOfType(model_type) orelse return null;
    const f = chat_vtable.get(tag).late_system_template orelse return null;
    return f(allocator, tpl).unwrap();
}

/// The template with video content parts emitting the arch's visual placeholder.
pub fn videoTemplate(model_type: []const u8, allocator: std.mem.Allocator, tpl: []const u8) !?[]const u8 {
    const tag = tagOfType(model_type) orelse return null;
    const f = chat_vtable.get(tag).video_template orelse return null;
    return f(allocator, tpl).unwrap();
}

/// Whether `model_type`'s chat face edits its template so a late system turn renders in place.
pub fn editsLateSystem(model_type: []const u8) bool {
    const tag = tagOfType(model_type) orelse return false;
    const vt = chat_vtable.get(tag);
    if (vt.edits_late_system_for) |f| return f(model_type);
    return vt.has_late_system_template;
}

/// Puts `messages` in the order `model_type`'s own encoder renders them in, in place.
pub fn orderMessages(model_type: []const u8, messages: []chat.Message) void {
    const tag = tagOfType(model_type) orelse return;
    if (chat_vtable.get(tag).order_messages) |f| f(messages);
}

/// The first `model_type` the arch `name` serves, or null when the build leaves it out.
pub fn modelTypeOf(comptime name: []const u8) ?[]const u8 {
    return meta.modelTypeOf(name);
}

pub fn pinOf(model_type: []const u8) ?Pin {
    const tag = tagOfType(model_type) orelse return null;
    return chat_vtable.get(tag).pin;
}

/// The pre-tokenizer grammars: `gpt2` (the shared rules in tokenizer.zig) and one per arch that brings its own.
pub const PretokStyle = meta.PretokStyle;

/// The arch grammar whose tokenizer.json spelling `pre_tokenizer` is; `gpt2` when none claims it.
pub fn pretokStyleOf(pre_tokenizer: std.json.Value) PretokStyle {
    for (chat_vtable.all()) |vt| {
        if (vt.pretok_matches) |matches| {
            if (matches(pre_tokenizer)) return vt.pretok_style orelse .gpt2;
        }
    }
    return .gpt2;
}

/// Splits `text` by an arch grammar; the `gpt2` rules are tokenizer.zig's own.
pub fn preTokenize(style: PretokStyle, allocator: std.mem.Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    for (chat_vtable.all()) |vt| {
        if (vt.pretok_style) |s| {
            if (s == style) {
                if (vt.pretok_split) |split| return split(allocator, text, words).unwrap();
            }
        }
    }
    unreachable;
}

/// Release chat template of the arch named `name`, or null when not built / undeclared.
pub fn releaseTemplateOf(comptime name: []const u8) ?[]const u8 {
    if (comptime !@hasField(meta.Tag, name)) return null;
    const vt = chat_vtable.getOpt(@field(meta.Tag, name)) orelse return null;
    return vt.release_template;
}

test "every enabled arch's chat face is registered in chat_vtable" {
    try std.testing.expectEqual(meta.enabled.len, chat_vtable.all().len);
}

// ============================================================================
// Vision processor modes (derived purely from `arch/meta.zig`, MLX-free for chat.zig)
// ============================================================================

pub const Mode = meta.Mode;
pub const modeNamed = meta.modeNamed;
