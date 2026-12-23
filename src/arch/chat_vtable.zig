//! MLX-free runtime chat-face dispatch table (`ChatVTable`) for `src/arch/chat.zig`.
//!
//! Kept separate from `src/arch/vtable.zig` so pure host-tier text targets (`test-host-text`)
//! can dispatch chat templates, effort offers, and pre-tokenizers without linking MLX/Metal.
const std = @import("std");
const err_name = @import("../err_name.zig");
const shared_cell = @import("../shared_cell.zig");
const unit_split = @import("../unit_split.zig");
const meta = @import("meta.zig");
const effort = @import("../effort_types.zig");
const chat = @import("../chat_types.zig");
const tokenizer_types = @import("../text/tokenizer_types.zig");

pub const Tag = meta.Tag;

/// A chat template the arch serves instead of the one in the checkpoint.
pub const ChatPin = struct {
    template: []const u8,
    image_placeholder: ?[]const u8 = null,
};

/// Per-`model_type` effort override entry inside a multi-type arch's chat face.
pub const ModelEffort = struct {
    model_type: []const u8,
    offer: effort.Offer,
};

pub const ChatVTable = struct {
    tag: Tag,
    effort: ?effort.Offer = null,
    model_efforts: []const ModelEffort = &.{},
    think_off_refusal: ?[]const u8 = null,
    reminder_role: ?[]const u8 = null,
    tasks: ?[]const []const u8 = null,
    edits_late_system_for: ?*const fn ([]const u8) bool = null,
    has_late_system_template: bool = false,
    late_system_template: ?*const fn (std.mem.Allocator, []const u8) err_name.Result(?[]const u8) = null,
    video_template: ?*const fn (std.mem.Allocator, []const u8) err_name.Result(?[]const u8) = null,
    order_messages: ?*const fn ([]chat.Message) void = null,
    pin: ?ChatPin = null,
    pretok_style: ?meta.PretokStyle = null,
    pretok_matches: ?*const fn (std.json.Value) bool = null,
    pretok_split: ?*const fn (std.mem.Allocator, []const u8, *std.ArrayList([]const u8)) err_name.Result(void) = null,
    release_template: ?[]const u8 = null,
    fixture_config: ?[]const u8 = null,
    reply_edges_survive: ?*const fn (std.mem.Allocator, *const tokenizer_types.TokenizerOpaque, []const u32, []const u32, u32, bool) bool = null,
};

comptime {
    if (@import("builtin").is_test or !unit_split.units_enabled or shared_cell.isUnitOwner(.text_chat)) {
        err_name.assertNoRawErrors(ChatVTable);
    }
}

pub const Table = struct {
    init_state: std.atomic.Value(u8) = .init(0),
    entries: [meta.enabled.len]?*const ChatVTable = @splat(null),
    ordered: [meta.enabled.len]*const ChatVTable = undefined,
    count: usize = 0,
};

pub const table_cell = shared_cell.SharedOwned(.text_chat, Table, "arch_chat_vtable_registry", .{});

extern fn sushi_arch_register_chat_all() callconv(.c) void;

pub fn registerAll(vts: []const *const ChatVTable) void {
    const tbl = table_cell.get();
    while (true) {
        const cur = tbl.init_state.load(.acquire);
        if (cur == 2) return;
        if (cur == 0) {
            if (tbl.init_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                tbl.entries = @splat(null);
                tbl.count = 0;
                for (vts) |vt| {
                    tbl.entries[@intFromEnum(vt.tag)] = vt;
                }
                inline for (comptime std.meta.tags(Tag)) |t| {
                    if (tbl.entries[@intFromEnum(t)]) |vt| {
                        tbl.ordered[tbl.count] = vt;
                        tbl.count += 1;
                    }
                }
                tbl.init_state.store(2, .release);
                return;
            }
        }
        std.atomic.spinLoopHint();
    }
}

fn registerRawC(ptrs: [*]const *const anyopaque, len: usize) callconv(.c) void {
    var buf: [meta.enabled.len]*const ChatVTable = undefined;
    const n = @min(len, buf.len);
    for (0..n) |i| {
        buf[i] = @ptrCast(@alignCast(ptrs[i]));
    }
    registerAll(buf[0..n]);
}

comptime {
    if (shared_cell.isUnitOwner(.text_chat)) {
        @export(&registerRawC, .{ .name = "sushi_arch_chat_vtable_register_raw", .visibility = .hidden });
    }
}

pub fn keepRegisterRaw() void {
    if (shared_cell.isUnitOwner(.text_chat)) {
        std.mem.doNotOptimizeAway(&registerRawC);
    }
}

pub inline fn ensureRegistered() void {
    const tbl = table_cell.get();
    if (tbl.init_state.load(.acquire) == 2) return;
    ensureRegisteredSlow(tbl);
}

fn ensureRegisteredSlow(tbl: *Table) void {
    while (true) {
        const cur = tbl.init_state.load(.acquire);
        if (cur == 2) return;
        if (cur == 0) {
            sushi_arch_register_chat_all();
            return;
        }
        std.atomic.spinLoopHint();
    }
}

pub fn get(tag: Tag) *const ChatVTable {
    ensureRegistered();
    return table_cell.get().entries[@intFromEnum(tag)] orelse @panic("unregistered arch chat vtable");
}

pub fn getOpt(tag: Tag) ?*const ChatVTable {
    ensureRegistered();
    return table_cell.get().entries[@intFromEnum(tag)];
}

pub fn all() []const *const ChatVTable {
    ensureRegistered();
    const tbl = table_cell.get();
    return tbl.ordered[0..tbl.count];
}

/// Builds a `ChatVTable` from a concrete `<arch>_chat.zig` module (MLX-free).
pub fn build(comptime tag: Tag, comptime Chat: type) ChatVTable {
    const model_efforts: []const ModelEffort = if (@hasDecl(Chat, "model_efforts")) blk: {
        const src = Chat.model_efforts;
        var arr: [src.len]ModelEffort = undefined;
        for (src, &arr) |e, *dst| dst.* = .{ .model_type = e.model_type, .offer = e.offer };
        const final = arr;
        break :blk &final;
    } else &.{};

    return .{
        .tag = tag,
        .effort = if (@hasDecl(Chat, "effort")) Chat.effort else null,
        .model_efforts = model_efforts,
        .think_off_refusal = if (@hasDecl(Chat, "think_off_refusal")) Chat.think_off_refusal else null,
        .reminder_role = if (@hasDecl(Chat, "reminder_role")) Chat.reminder_role else null,
        .tasks = if (@hasDecl(Chat, "tasks")) &Chat.tasks else null,
        .edits_late_system_for = if (@hasDecl(Chat, "editsLateSystemFor")) &Chat.editsLateSystemFor else null,
        .has_late_system_template = @hasDecl(Chat, "lateSystemTemplate"),
        .late_system_template = if (@hasDecl(Chat, "lateSystemTemplate")) &struct {
            fn call(a: std.mem.Allocator, tpl: []const u8) err_name.Result(?[]const u8) {
                return .from(Chat.lateSystemTemplate(a, tpl));
            }
        }.call else null,
        .video_template = if (@hasDecl(Chat, "videoTemplate")) &struct {
            fn call(a: std.mem.Allocator, tpl: []const u8) err_name.Result(?[]const u8) {
                return .from(Chat.videoTemplate(a, tpl));
            }
        }.call else null,
        .order_messages = if (@hasDecl(Chat, "orderMessages")) &struct {
            fn call(msgs: []chat.Message) void {
                Chat.orderMessages(msgs);
            }
        }.call else null,
        .pin = if (@hasDecl(Chat, "pin")) Chat.pin else null,
        .pretok_style = meta.pretokStyleOfTag(tag),
        .pretok_matches = if (@hasDecl(Chat, "pretokenizer")) &Chat.pretokenizer.matches else null,
        .pretok_split = if (@hasDecl(Chat, "pretokenizer")) &struct {
            fn call(a: std.mem.Allocator, text: []const u8, words: *std.ArrayList([]const u8)) err_name.Result(void) {
                return .from(Chat.pretokenizer.split(a, text, words));
            }
        }.call else null,
        .release_template = if (@hasDecl(Chat, "release_template")) Chat.release_template else null,
        .fixture_config = if (@hasDecl(Chat, "fixtures") and @hasDecl(Chat.fixtures, "config")) Chat.fixtures.config else null,
        .reply_edges_survive = if (@hasDecl(Chat, "replyEdgesSurvive")) &struct {
            const TokT = blk: {
                const fn_info = @typeInfo(@TypeOf(Chat.replyEdgesSurvive)).@"fn";
                const ptr_info = @typeInfo(fn_info.param_types[1].?).pointer;
                if (ptr_info.size != .one or !ptr_info.attrs.@"const") {
                    @compileError("Chat.replyEdgesSurvive param 1 must be *const Tokenizer");
                }
                break :blk ptr_info.child;
            };
            fn call(a: std.mem.Allocator, tok: *const tokenizer_types.TokenizerOpaque, full_prompt: []const u32, generated: []const u32, stop: u32, has_tools: bool) bool {
                return Chat.replyEdgesSurvive(a, TokT.fromOpaqueConst(tok), full_prompt, generated, stop, has_tools);
            }
        }.call else null,
    };
}

test "chat_vtable: concurrent registerAll while init_state == 2 never clobbers live entries" {
    ensureRegistered();
    const probe_tag = comptime std.meta.tags(Tag)[0];
    const initial_vt = getOpt(probe_tag) orelse return error.TestUnexpectedResult;
    const initial_len = all().len;
    try std.testing.expect(initial_len >= 1);

    const dummy_chat: ChatVTable = .{ .tag = probe_tag };

    var stop = std.atomic.Value(bool).init(false);
    var saw_null = std.atomic.Value(usize).init(0);
    var saw_empty = std.atomic.Value(usize).init(0);
    var saw_changed = std.atomic.Value(usize).init(0);

    const reader = try std.Thread.spawn(.{}, struct {
        fn run(
            stop_flag: *std.atomic.Value(bool),
            null_hits: *std.atomic.Value(usize),
            empty_hits: *std.atomic.Value(usize),
            changed_hits: *std.atomic.Value(usize),
            expected_vt: *const ChatVTable,
        ) void {
            while (!stop_flag.load(.acquire)) {
                const cur = getOpt(probe_tag);
                if (cur == null) {
                    _ = null_hits.fetchAdd(1, .monotonic);
                } else if (cur.? != expected_vt) {
                    _ = changed_hits.fetchAdd(1, .monotonic);
                }
                if (all().len == 0) {
                    _ = empty_hits.fetchAdd(1, .monotonic);
                }
            }
        }
    }.run, .{ &stop, &saw_null, &saw_empty, &saw_changed, initial_vt });

    for (0..50_000) |_| {
        registerAll(&.{&dummy_chat});
        if (saw_null.load(.monotonic) > 0 or saw_empty.load(.monotonic) > 0 or saw_changed.load(.monotonic) > 0) break;
    }
    stop.store(true, .release);
    reader.join();

    try std.testing.expectEqual(@as(usize, 0), saw_null.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), saw_empty.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), saw_changed.load(.monotonic));
    try std.testing.expectEqual(initial_len, all().len);
}
