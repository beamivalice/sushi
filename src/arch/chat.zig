//! What each arch says about chat, tools and tokens: the effort words its template takes, a template it pins, and a
//! pre-tokenizer grammar of its own. The shared files read these here and never name an arch. MLX-free: an arch's
//! `chat` face is a plain file of constants and pure functions.
const std = @import("std");
const registry = @import("registry.zig");
const effort = @import("../effort.zig");

/// A chat template the arch serves instead of the one in the checkpoint (which does not parse in the engine), and the
/// atom an image becomes when that template reads `content` as a string.
pub const Pin = struct { template: []const u8, image_placeholder: ?[]const u8 = null };

fn faceOf(comptime tag: registry.Tag) type {
    return registry.Chat(tag);
}

/// The arch that serves `model_type`, or whose chat face lists it among its `config_types` (a text-only twin the
/// config parse reads as that arch, as a stub's config.json may declare it).
fn tagOfType(model_type: []const u8) ?registry.Tag {
    if (registry.ofModelType(model_type)) |t| return t;
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        if (@hasDecl(faceOf(t), "config_types")) for (faceOf(t).config_types) |c| if (std.mem.eql(u8, c, model_type)) return t;
    }
    return null;
}

/// The effort offer of the arch that claims `model_type`; null for an arch with none.
pub fn effortOffer(model_type: []const u8) ?*const effort.Offer {
    const tag = tagOfType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| {
            if (@hasDecl(faceOf(t), "model_efforts")) {
                inline for (faceOf(t).model_efforts) |entry| {
                    if (std.mem.eql(u8, entry.model_type, model_type)) {
                        const M = struct {
                            const offer: effort.Offer = entry.offer;
                        };
                        return &M.offer;
                    }
                }
            }
            if (!@hasDecl(faceOf(t), "effort")) return null;
            const S = struct {
                const offer: effort.Offer = faceOf(t).effort;
            };
            return &S.offer;
        },
    }
}

/// The editable effort table filed under `section` in model-settings.json; null when its arch is not built.
pub fn tableSpec(comptime section: []const u8) ?*const effort.Spec {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        if (@hasDecl(faceOf(t), "effort")) {
            const offer = faceOf(t).effort;
            if (offer == .table and std.mem.eql(u8, offer.table.section, section)) {
                const S = struct {
                    const spec: effort.Spec = offer.table;
                };
                return &S.spec;
            }
        }
        if (@hasDecl(faceOf(t), "model_efforts")) {
            inline for (faceOf(t).model_efforts) |entry| {
                const offer = entry.offer;
                if (offer == .table and std.mem.eql(u8, offer.table.section, section)) {
                    const M = struct {
                        const spec: effort.Spec = offer.table;
                    };
                    return &M.spec;
                }
            }
        }
    }
    return null;
}

/// The committed fixtures of the arch registered as `name` (its chat face's `fixtures`), for a shared test of that
/// arch's data. An empty struct where the build left the arch out, so the test checks `@hasDecl` and skips.
pub fn Fixtures(comptime name: []const u8) type {
    if (comptime !@hasField(registry.Tag, name)) return struct {};
    const face = faceOf(@field(registry.Tag, name));
    return if (@hasDecl(face, "fixtures")) face.fixtures else struct {};
}

/// The 400 body for thinking off on an arch whose template has no off switch; null where the arch can think off.
pub fn thinkOffRefusal(model_type: []const u8) ?[]const u8 {
    const tag = tagOfType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(faceOf(t), "think_off_refusal")) faceOf(t).think_off_refusal else null,
    }
}

/// The role `model_type`'s template renders a standing reminder under, when its chat face declares one
/// (`reminder_role`); null where the arch has no such turn, and the render refuses the role by name.
pub fn reminderRole(model_type: []const u8) ?[]const u8 {
    const tag = tagOfType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(faceOf(t), "reminder_role")) faceOf(t).reminder_role else null,
    }
}

/// The six quick instructions an encoder writes as a token of their own (a message's `task`). The vocabulary is the
/// encoder's, so the request reader refuses a name outside it on every surface; an arch that renders none of them has
/// no `tasks` declaration and the render refuses the field itself, by name.
pub const task_names = [_][]const u8{ "action", "query", "authority", "domain", "title", "read_url" };

/// The `task` names `model_type`'s template renders, when its chat face declares them (`tasks`); null where the arch
/// has no such field, and the render refuses it by name.
pub fn taskNames(model_type: []const u8) ?[]const []const u8 {
    const tag = tagOfType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(faceOf(t), "tasks")) &faceOf(t).tasks else null,
    }
}

/// The template with a late system turn rendered in place, when `model_type`'s own face edits it (`lateSystemTemplate`
/// of its chat face); null leaves the template and the fold to the caller. No arch's edit reaches another's template.
/// The caller frees it.
pub fn lateSystemTemplate(model_type: []const u8, allocator: std.mem.Allocator, tpl: []const u8) !?[]const u8 {
    if (!editsLateSystem(model_type)) return null;
    const tag = tagOfType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(faceOf(t), "lateSystemTemplate")) faceOf(t).lateSystemTemplate(allocator, tpl) else null,
    }
}

/// The template with video content parts emitting the arch's visual placeholder, when `model_type`'s chat face
/// declares `videoTemplate`; null leaves the template unmodified. Caller frees.
pub fn videoTemplate(model_type: []const u8, allocator: std.mem.Allocator, tpl: []const u8) !?[]const u8 {
    const tag = tagOfType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(faceOf(t), "videoTemplate")) faceOf(t).videoTemplate(allocator, tpl) else null,
    }
}

/// Whether `model_type`'s chat face edits its template so a late system turn renders in place.
pub fn editsLateSystem(model_type: []const u8) bool {
    const tag = tagOfType(model_type) orelse return false;
    switch (tag) {
        inline else => |t| {
            if (@hasDecl(faceOf(t), "editsLateSystemFor")) return faceOf(t).editsLateSystemFor(model_type);
            return @hasDecl(faceOf(t), "lateSystemTemplate");
        },
    }
}

/// Puts `messages` in the order `model_type`'s own encoder renders them in, where its chat face has one
/// (`orderMessages`), in place; no other arch's messages move. A request is ordered once, before its render and
/// before its media are collected, so both read one order.
pub fn orderMessages(model_type: []const u8, messages: anytype) void {
    const tag = tagOfType(model_type) orelse return;
    switch (tag) {
        inline else => |t| if (@hasDecl(faceOf(t), "orderMessages")) faceOf(t).orderMessages(messages),
    }
}

/// The first `model_type` the arch `name` serves, or null when the build leaves it out (tests of shared code).
pub fn modelTypeOf(comptime name: []const u8) ?[]const u8 {
    if (comptime !@hasField(registry.Tag, name)) return null;
    return faceOf(@field(registry.Tag, name)).model_types[0];
}

pub fn pinOf(model_type: []const u8) ?Pin {
    const tag = tagOfType(model_type) orelse return null;
    switch (tag) {
        inline else => |t| return if (@hasDecl(faceOf(t), "pin")) faceOf(t).pin else null,
    }
}

fn pretokNames() []const []const u8 {
    comptime var names: []const []const u8 = &.{"gpt2"};
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        // Archs whose tokenizer.json spells one grammar share its face (DeepSeek's: DeepSeek-V4.1 and Hy4-Flash).
        if (@hasDecl(faceOf(t), "pretokenizer") and !hasName(names, faceOf(t).pretokenizer.name)) names = names ++ &[_][]const u8{faceOf(t).pretokenizer.name};
    }
    return names;
}

fn hasName(names: []const []const u8, name: []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

/// The pre-tokenizer grammars: `gpt2` (the shared rules in tokenizer.zig) and one per arch that brings its own.
pub const PretokStyle = blk: {
    const names = pretokNames();
    var values: [names.len]u8 = undefined;
    for (&values, 0..) |*v, i| v.* = i;
    break :blk @Enum(u8, .exhaustive, names, &values);
};

/// The arch grammar whose tokenizer.json spelling `pre_tokenizer` is; `gpt2` when none claims it.
pub fn pretokStyleOf(pre_tokenizer: std.json.Value) PretokStyle {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        if (@hasDecl(faceOf(t), "pretokenizer")) {
            if (faceOf(t).pretokenizer.matches(pre_tokenizer)) return @field(PretokStyle, faceOf(t).pretokenizer.name);
        }
    }
    return .gpt2;
}

/// Splits `text` by an arch grammar; the `gpt2` rules are tokenizer.zig's own.
pub fn preTokenize(style: PretokStyle, allocator: std.mem.Allocator, text: []const u8, words: *std.ArrayList([]const u8)) !void {
    inline for (comptime std.meta.tags(registry.Tag)) |t| {
        if (@hasDecl(faceOf(t), "pretokenizer")) {
            if (style == @field(PretokStyle, faceOf(t).pretokenizer.name)) return faceOf(t).pretokenizer.split(allocator, text, words);
        }
    }
    unreachable;
}

test "every enabled arch's chat face is part of the build" {
    inline for (comptime std.meta.tags(registry.Tag)) |t| _ = faceOf(t);
}

// ============================================================================
// Vision processor modes (folded from src/arch/media_mode.zig, MLX-free for chat.zig)
// ============================================================================

/// Which image processor produced a request's pixels: `none` when no enabled arch claims the config, or the mode each
/// enabled arch's `media` declares as an enum literal (`pub const mode = .qwen;`).
pub const Mode = blk: {
    const tags = std.meta.tags(registry.Tag);
    var names: [tags.len + 1][]const u8 = undefined;
    var values: [tags.len + 1]u8 = undefined;
    names[0] = "none";
    values[0] = 0;
    for (tags, 1..) |t, i| {
        names[i] = @tagName(registry.Mod(t).media.mode);
        values[i] = i;
    }
    break :blk @Enum(u8, .exhaustive, &names, &values);
};

/// The mode a processor goes by when an enabled arch declares it; null when the build left that arch out.
pub fn modeNamed(comptime name: []const u8) ?Mode {
    return if (@hasField(Mode, name)) @field(Mode, name) else null;
}
