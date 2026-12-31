//! Flash-Next's chat face: the effort words its template takes (`arch/chat.zig` reads it).
const std = @import("std");
const eff = @import("../effort.zig");

pub const model_types = [_][]const u8{ "qwen4_exp", "qwen4_moe" };
/// The served types and the text-only twins of them, which the config parse reads as the same arch.
pub const config_types = [_][]const u8{ "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text" };

pub const fixtures = @import("qwen4_fixtures.zig");

/// high and max are folds: the template has no such word, so they are served at xhigh, with a notice.
pub const effort: eff.Offer = .{ .table = eff.makeSpec("qwen4_exp", "Qwen3.8FN", &.{ .low, .medium, .xhigh }, &.{}, true, .{ .default = .medium, .rows = .{
    .{ .offered = true },
    .{ .offered = true, .sends = .{ .word = .low }, .cap = 2048 },
    .{ .offered = true, .sends = .{ .word = .medium }, .cap = 8192 },
    .{ .offered = false, .sends = .{ .word = .xhigh }, .fold_to = .xhigh },
    .{ .offered = true, .sends = .{ .word = .xhigh } },
    .{ .offered = false, .sends = .{ .word = .xhigh }, .fold_to = .xhigh },
} }) };

/// Qwen4's native reasoning effort ladder: off | low | high | xhigh, defaulting to high; medium folds to high and max folds to xhigh.
pub const moe_effort: eff.Offer = .{ .table = eff.makeSpec("qwen4_moe", "Qwen4", &.{ .low, .high, .xhigh }, &.{}, true, .{ .default = .high, .rows = .{
    .{ .offered = true },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = false, .sends = .{ .word = .high }, .fold_to = .high },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .xhigh } },
    .{ .offered = false, .sends = .{ .word = .xhigh }, .fold_to = .xhigh },
} }) };

pub const model_efforts = [_]struct { model_type: []const u8, offer: eff.Offer }{
    .{ .model_type = "qwen4_moe", .offer = moe_effort },
    .{ .model_type = "qwen4_moe_text", .offer = moe_effort },
};

/// Only Qwen3.8-Flash-Next (`qwen4_exp`) needs the late-system AST rewrite; `qwen4_moe` renders late system turns natively.
pub fn editsLateSystemFor(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "qwen4_exp") or std.mem.eql(u8, model_type, "qwen4_exp_text");
}

/// The stock Flash-Next template raises on a system turn that is not first. Its edit replaces the body of that one
/// branch, found in the parsed tree at any spacing, so the turn renders in place; every other path keeps its bytes.
/// A template without the branch (or with two) gets null: it keeps its native contract and the fold.
pub fn lateSystemTemplate(allocator: std.mem.Allocator, tpl: []const u8) !?[]const u8 {
    var diag: engine.Diagnostic = .{};
    var t = engine.Template.compile(allocator, tpl, &diag) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer t.deinit();
    if (!definesMacro(t.body, "render_content")) return null;
    var found: ?ast.Branch = null;
    var count: usize = 0;
    findRaise(t.body, &found, &count);
    if (count != 1) return null;
    // The offsets are into the normalized text (CRLF read as LF), which renders as the raw text does.
    const src = t.src;
    const b = found.?;
    const body_start = b.open_end + @as(u32, if (src[b.open_end] == '%') 2 else 3);
    return try std.mem.concat(allocator, u8, &.{
        src[0..body_start],
        "{{- '<|im_start|>system\\n' + (render_content(message.content, false, true)|trim) + '<|im_end|>\\n' }}",
        src[b.close..],
    });
}

const engine = @import("../template/template.zig");
const ast = engine.ast;

fn definesMacro(nodes: []const ast.Node, name: []const u8) bool {
    for (nodes) |n| if (n.kind == .macro and std.mem.eql(u8, n.kind.macro.name, name)) return true;
    return false;
}

/// Every `{% if message.role == "system" %}` whose body opens with `{% if not loop.first %}` holding only a
/// `raise_exception` call: `found` keeps that inner branch, `count` how many there are.
fn findRaise(nodes: []const ast.Node, found: *?ast.Branch, count: *usize) void {
    for (nodes) |n| switch (n.kind) {
        .if_ => |f| {
            for (f.branches) |br| {
                if (isRoleSystem(br.test_)) if (firstSignificant(br.body)) |first| if (raiseUnlessFirst(first)) |inner| {
                    found.* = inner;
                    count.* += 1;
                };
                findRaise(br.body, found, count);
            }
            findRaise(f.else_, found, count);
        },
        .for_ => |f| {
            findRaise(f.body, found, count);
            findRaise(f.else_, found, count);
        },
        .set_block => |sb| findRaise(sb.body, found, count),
        .macro => |m| findRaise(m.body, found, count),
        .call_block => |cb| findRaise(cb.caller.body, found, count),
        .filter_block => |fb| findRaise(fb.body, found, count),
        .generation => |g| findRaise(g, found, count),
        else => {},
    };
}

fn isName(e: *const ast.Expr, name: []const u8) bool {
    return e.kind == .name and std.mem.eql(u8, e.kind.name, name);
}

fn isAttr(e: *const ast.Expr, obj: []const u8, name: []const u8) bool {
    return e.kind == .getattr and isName(e.kind.getattr.obj, obj) and std.mem.eql(u8, e.kind.getattr.name, name);
}

fn isRoleSystem(e: *const ast.Expr) bool {
    if (e.kind != .compare) return false;
    const c = e.kind.compare;
    if (c.ops.len != 1 or c.ops[0].op != .eq or !isAttr(c.first, "message", "role")) return false;
    const rhs = c.ops[0].expr;
    return rhs.kind == .string and std.mem.eql(u8, rhs.kind.string, "system");
}

fn isBlank(n: ast.Node) bool {
    return n.kind == .data and std.mem.trim(u8, n.kind.data, " \t\r\n").len == 0;
}

fn firstSignificant(nodes: []const ast.Node) ?ast.Node {
    for (nodes) |n| if (!isBlank(n)) return n;
    return null;
}

/// The branch of `{% if not loop.first %}{{ raise_exception(...) }}{% endif %}`, else null.
fn raiseUnlessFirst(n: ast.Node) ?ast.Branch {
    if (n.kind != .if_) return null;
    const f = n.kind.if_;
    if (f.branches.len != 1 or f.else_.len != 0) return null;
    const br = f.branches[0];
    if (br.test_.kind != .not_ or !isAttr(br.test_.kind.not_, "loop", "first")) return null;
    var outputs: usize = 0;
    for (br.body) |b| {
        if (isBlank(b)) continue;
        if (b.kind != .output) return null;
        const call = b.kind.output;
        if (call.kind != .call or !isName(call.kind.call.callee, "raise_exception")) return null;
        outputs += 1;
    }
    return if (outputs == 1) br else null;
}

test "Flash-Next's built-in effort table: medium by default, low and medium capped, high and max fold to xhigh" {
    const testing = @import("std").testing;
    const q = effort.table.table;
    try testing.expectEqual(eff.Effort.medium, q.default);
    try testing.expectEqualDeep(eff.Row{ .offered = false, .sends = .{ .word = .xhigh }, .fold_to = .xhigh }, q.row(.high));
    try testing.expectEqualDeep(eff.Row{ .offered = false, .sends = .{ .word = .xhigh }, .fold_to = .xhigh }, q.row(.max));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .low }, .cap = 2048 }, q.row(.low));

    const q4 = moe_effort.table.table;
    try testing.expectEqual(eff.Effort.high, q4.default);
    try testing.expectEqualDeep(eff.Row{ .offered = false, .sends = .{ .word = .high }, .fold_to = .high }, q4.row(.medium));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .high } }, q4.row(.high));
    try testing.expectEqualDeep(eff.Row{ .offered = false, .sends = .{ .word = .xhigh }, .fold_to = .xhigh }, q4.row(.max));
}

test "qwen4_moe chat template: off|low|high|xhigh efforts, compact <think></think>, native tool role, and late system turns" {
    const testing = std.testing;
    const chat = @import("../chat.zig");
    const tool_syntax = @import("../tool_syntax.zig");
    const a = testing.allocator;
    const tpl = fixtures.moe_template;
    var cfg = chat.ChatConfig{
        .chat_template = tpl,
        .bos_token = null,
        .eos_token = "<|im_end|>",
        .add_bos_token = false,
        .allocator = a,
        .model_type = "qwen4_moe",
        .preserve_thinking = true,
        .compiled = try chat.test_hooks.compiledInit(a, tpl, true, "qwen4_moe"),
    };
    defer {
        chat.test_hooks.compiledDeinit(cfg.compiled.?, a);
        cfg.compiled = null;
    }

    const facts = &cfg.compiled.?.main.tree.ok.facts;
    try testing.expect(chat.asks.effortOffLadder(facts));
    try testing.expect(chat.asks.toolRole(facts));
    try testing.expectEqual(@as(?tool_syntax.Dialect, .function_tag), try chat.callDialect(a, &cfg));
    const opener = (try chat.callOpener(a, &cfg)).?;
    defer a.free(opener);
    try testing.expectEqualStrings("<tool_call>", opener);
    const sep = (try chat.answerSeparator(a, &cfg)).?;
    defer a.free(sep);
    try testing.expectEqualStrings("", sep);

    const basic = [_]chat.Message{.{ .role = "user", .content = "hi" }};

    // Default thinking effort is high, opening compact <think>.
    const def_out = try chat.renderChatTemplate(a, &basic, &cfg, null, null, true, null, false);
    defer a.free(def_out);
    try testing.expect(std.mem.indexOf(u8, def_out, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n") != null);
    try testing.expect(std.mem.endsWith(u8, def_out, "<|im_start|>assistant\n<think>"));

    // Explicit low / high / xhigh efforts.
    for ([_][2][]const u8{
        .{ "low", "Reasoning effort is set to low." },
        .{ "high", "Reasoning effort is set to high." },
        .{ "xhigh", "Reasoning effort is set to xhigh." },
    }) |pair| {
        const out = try chat.renderChatTemplate(a, &basic, &cfg, null, null, true, pair[0], false);
        defer a.free(out);
        try testing.expect(std.mem.indexOf(u8, out, pair[1]) != null);
        try testing.expect(std.mem.endsWith(u8, out, "<|im_start|>assistant\n<think>"));
    }

    // enable_thinking = false must send reasoning_effort = "off" (never trip conflict raise) and close compact <think></think> once.
    const off_out = try chat.renderChatTemplate(a, &basic, &cfg, null, null, false, null, false);
    defer a.free(off_out);
    try testing.expect(std.mem.indexOf(u8, off_out, "Reasoning effort is set to off.") != null);
    try testing.expect(std.mem.endsWith(u8, off_out, "<|im_start|>assistant\n<think></think>"));
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, off_out, "</think>"));

    // Native role: "tool" turn and tool call rendering + reordering by tool_call_id.
    const tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";
    const calls = [_]chat.ToolCall{
        .{ .id = "c1", .name = "get_weather", .arguments = "{\"city\":\"Tokyo\"}" },
        .{ .id = "c2", .name = "get_weather", .arguments = "{\"city\":\"Paris\"}" },
    };
    const tool_msgs = [_]chat.Message{
        .{ .role = "user", .content = "Weather?" },
        .{ .role = "assistant", .content = "", .reasoning_content = "check both", .tool_calls = &calls },
        .{ .role = "tool", .content = "18C Paris", .tool_call_id = "c2" },
        .{ .role = "tool", .content = "22C Tokyo", .tool_call_id = "c1" },
    };
    const tool_out = try chat.renderChatTemplate(a, &tool_msgs, &cfg, tools_json, null, true, "high", false);
    defer a.free(tool_out);
    try testing.expect(std.mem.indexOf(u8, tool_out, "<think>check both</think><tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>") != null);
    const tokyo_pos = std.mem.indexOf(u8, tool_out, "<|im_start|>tool\n22C Tokyo\n<|im_end|>\n") orelse return error.MissingTokyoToolTurn;
    const paris_pos = std.mem.indexOf(u8, tool_out, "<|im_start|>tool\n18C Paris\n<|im_end|>\n") orelse return error.MissingParisToolTurn;
    try testing.expect(tokyo_pos < paris_pos);

    // Late system turn renders in place natively.
    const late_msgs = [_]chat.Message{
        .{ .role = "system", .content = "first" },
        .{ .role = "user", .content = "q1" },
        .{ .role = "system", .content = "mid" },
        .{ .role = "user", .content = "q2" },
    };
    const late_out = try chat.renderChatTemplate(a, &late_msgs, &cfg, null, null, true, "low", false);
    defer a.free(late_out);
    try testing.expect(std.mem.indexOf(u8, late_out, "<|im_start|>system\nmid<|im_end|>\n") != null);

    // preserve_thinking = false drops reasoning from turns before the last user turn.
    cfg.preserve_thinking = false;
    const hist_msgs = [_]chat.Message{
        .{ .role = "user", .content = "q1" },
        .{ .role = "assistant", .content = "a1", .reasoning_content = "old thought" },
        .{ .role = "user", .content = "q2" },
    };
    const strip_out = try chat.renderChatTemplate(a, &hist_msgs, &cfg, null, null, true, "high", false);
    defer a.free(strip_out);
    try testing.expect(std.mem.indexOf(u8, strip_out, "old thought") == null);
    try testing.expect(std.mem.indexOf(u8, strip_out, "<think></think>a1<|im_end|>\n") != null);
}

test "qwen4 text-only twins serve their arch's effort ladder and late-system edit" {
    const testing = std.testing;
    const arch_chat = @import("../arch/chat.zig");
    try testing.expectEqual(@as(?eff.Family, .qwen4_moe), eff.Family.of("qwen4_moe_text"));
    try testing.expectEqual(@as(?eff.Family, .qwen4_exp), eff.Family.of("qwen4_exp_text"));
    for ([_][2][]const u8{ .{ "qwen4_moe", "qwen4_moe_text" }, .{ "qwen4_exp", "qwen4_exp_text" } }) |pair| {
        const served = eff.servedArms(pair[0]) orelse return error.TestExpectedArms;
        const twin = eff.servedArms(pair[1]) orelse return error.TestExpectedArms;
        try testing.expectEqualDeep(served.slice(), twin.slice());
    }
    try testing.expect(arch_chat.editsLateSystem("qwen4_exp_text"));
    try testing.expect(!arch_chat.editsLateSystem("qwen4_moe_text"));
    try testing.expect(arch_chat.effortOffer("not_a_served_arch") == null);
}
