//! Hy4.1-Flash's chat face: the effort words its template takes and its pre-tokenizer (`arch/chat.zig` reads it).
const std = @import("std");
const eff = @import("../effort.zig");
const arch_chat = @import("../arch/chat.zig");

pub const model_types = [_][]const u8{"hy_v4_flash"};

pub const fixtures = @import("hy4_fixtures.zig");

/// The release's tokenizer.json spells DeepSeek-V4.x's pre-tokenizer exactly (its three Splits and a ByteLevel that does
/// not split; no normalizer), so it runs DeepSeek's grammar, shared in `src/text/tokenizer_deepseek.zig`.
pub const pretokenizer = @import("../text/tokenizer_deepseek.zig").face;

/// Hy4.1-Flash's template accepts only `no_think` and `high` (passing `max` triggers `raise_exception`).
/// Map high/xhigh/max to `.high`, low and medium to `.high` under thinking budgets, and off/none to `.none` (`no_think`).
pub const effort: eff.Offer = .{ .table = eff.makeSpec("hy_v4_flash", "Hy4.1 Flash", &.{.high}, &.{}, true, .{ .default = .high, .aliases = &.{ .{ .word = .minimal, .takes = .low }, .{ .word = .on, .takes = .high } }, .rows = .{
    .{ .offered = true },
    .{ .offered = true, .sends = .{ .word = .high }, .cap = 2048 },
    .{ .offered = true, .sends = .{ .word = .high }, .cap = 16384 },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .high } },
} }) };

test "Hy4.1's effort table never emits max: off, low/medium under budgets at high, high/xhigh/max at high" {
    const testing = std.testing;
    const t = effort.table.table;
    try testing.expectEqual(eff.Effort.high, t.default);
    try testing.expect(t.row(.off).offered);
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .high }, .cap = 2048 }, t.row(.low));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .high }, .cap = 16384 }, t.row(.medium));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .high } }, t.row(.high));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .high } }, t.row(.xhigh));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .high } }, t.row(.max));
}

test "Hy4.1's effort words map every Sushi word to high or no_think (never max)" {
    const testing = std.testing;
    const arms = eff.effortArms("hy_v4_flash").?;
    const Want = struct { word: []const u8, sends: eff.Sends, budget: ?i32 };
    const cases = [_]Want{
        .{ .word = "off", .sends = .none, .budget = null },
        .{ .word = "none", .sends = .none, .budget = null },
        .{ .word = "minimal", .sends = .{ .word = .high }, .budget = 2048 },
        .{ .word = "low", .sends = .{ .word = .high }, .budget = 2048 },
        .{ .word = "medium", .sends = .{ .word = .high }, .budget = 16384 },
        .{ .word = "on", .sends = .{ .word = .high }, .budget = null },
        .{ .word = "high", .sends = .{ .word = .high }, .budget = null },
        .{ .word = "xhigh", .sends = .{ .word = .high }, .budget = null },
        .{ .word = "max", .sends = .{ .word = .high }, .budget = null },
    };
    for (cases) |c| {
        const arm = eff.armForWord(arms, c.word) orelse {
            std.debug.print("refused: {s}\n", .{c.word});
            return error.TestUnexpectedResult;
        };
        try testing.expectEqualDeep(c.sends, arm.sends);
        try testing.expectEqual(c.budget, arm.budget);
    }
}

test "Hy4.1's template teaches arg_key calls under its :opensource spelling" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    const config = chat.ChatConfig{ .chat_template = release_template, .bos_token = "<\u{ff5c}hy_start:opensource\u{ff5c}>", .eos_token = "<\u{ff5c}hy_end:opensource\u{ff5c}>", .add_bos_token = false, .allocator = a, .model_type = "hy_v4_flash" };
    try std.testing.expectEqual(@as(?@import("../tool_syntax.zig").Dialect, .arg_key), try chat.callDialect(a, &config));
}

test "Hy4.1's tokenizer.json pre-tokenizer is read as DeepSeek's grammar" {
    const a = std.testing.allocator;
    var p = try std.json.parseFromSlice(std.json.Value, a, @embedFile("fixtures/hy4_pre_tokenizer.json"), .{});
    defer p.deinit();
    try std.testing.expect(pretokenizer.matches(p.value));
    try std.testing.expectEqualStrings("deepseek", @tagName(arch_chat.pretokStyleOf(p.value)));
}

/// The release's `chat_template.jinja`, unmodified (NOTICE names it).
pub const release_template = @embedFile("fixtures/hy4_chat_template.jinja");

fn renderRelease(thinking: bool, effort_word: ?[]const u8) ![]const u8 {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    const config = chat.ChatConfig{ .chat_template = release_template, .bos_token = "<\u{ff5c}hy_start:opensource\u{ff5c}>", .eos_token = "<\u{ff5c}hy_end:opensource\u{ff5c}>", .add_bos_token = false, .allocator = a, .model_type = "hy_v4_flash" };
    const messages = [_]chat.Message{.{ .role = "user", .content = "hi" }};
    return chat.renderChatTemplate(a, &messages, &config, null, null, thinking, effort_word, false);
}

test "Hy4.1's template renders high and no_think, and raises on max" {
    const a = std.testing.allocator;
    const head = "<\u{ff5c}hy_start:opensource\u{ff5c}>system<\u{ff5c}hy_middle:opensource\u{ff5c}><\u{ff5c}reasoning_mode:opensource\u{ff5c}>reasoning_effort:";
    const tail = "<\u{ff5c}hy_end:opensource\u{ff5c}><\u{ff5c}hy_start:opensource\u{ff5c}>user<\u{ff5c}hy_middle:opensource\u{ff5c}>hi<\u{ff5c}hy_end:opensource\u{ff5c}>" ++
        "<\u{ff5c}hy_start:opensource\u{ff5c}>assistant<\u{ff5c}hy_middle:opensource\u{ff5c}><think:opensource>";
    const cases = [_]struct { thinking: bool, sends: ?[]const u8, want: []const u8 }{
        .{ .thinking = true, .sends = "high", .want = head ++ "high" ++ tail },
        .{ .thinking = true, .sends = null, .want = head ++ "high" ++ tail },
        .{ .thinking = false, .sends = null, .want = head ++ "no_think" ++ tail ++ "</think:opensource>" },
    };
    for (cases) |c| {
        const out = renderRelease(c.thinking, c.sends) catch |e| {
            std.debug.print("refused: {s}\n", .{@import("../chat.zig").templateRefusal()});
            return e;
        };
        defer a.free(out);
        try std.testing.expectEqualStrings(c.want, out);
    }
    try @import("../test_expect.zig").expectError(error.ChatTemplateUnusable, renderRelease(true, "max"));
    try std.testing.expect(std.mem.indexOf(u8, @import("../chat.zig").templateRefusal(), "reasoning_effort error : max") != null);
}

test "Hy4.1's template renders each reference case: system, history thinking, tools and results" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    const Call = struct { id: []const u8, name: []const u8, arguments: []const u8 };
    const Msg = struct { role: []const u8, content: []const u8, reasoning_content: ?[]const u8 = null, tool_calls: ?[]const Call = null, tool_call_id: ?[]const u8 = null };
    const Case = struct { label: []const u8, messages: []const Msg, tools: ?std.json.Value = null, thinking: bool, sends: ?[]const u8, preserve: bool, want: []const u8 };
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(struct { generator: []const u8, cases: []const Case }, ar, @embedFile("fixtures/hy4_template_cases.json"), .{ .ignore_unknown_fields = true });
    var failed: usize = 0;
    for (doc.cases) |c| {
        const msgs = try ar.alloc(chat.Message, c.messages.len);
        for (c.messages, msgs) |m, *out| {
            var calls: ?[]chat.ToolCall = null;
            if (m.tool_calls) |tc| {
                calls = try ar.alloc(chat.ToolCall, tc.len);
                for (tc, calls.?) |t, *o| o.* = .{ .id = t.id, .name = t.name, .arguments = t.arguments };
            }
            out.* = .{ .role = m.role, .content = m.content, .reasoning_content = m.reasoning_content, .tool_calls = calls, .tool_call_id = m.tool_call_id };
        }
        const tools: ?[]const u8 = if (c.tools) |t| try std.json.Stringify.valueAlloc(ar, t, .{}) else null;
        const config = chat.ChatConfig{ .chat_template = release_template, .bos_token = "<\u{ff5c}hy_start:opensource\u{ff5c}>", .eos_token = "<\u{ff5c}hy_end:opensource\u{ff5c}>", .add_bos_token = false, .allocator = a, .model_type = "hy_v4_flash", .preserve_thinking = if (c.preserve) true else null };
        const got = chat.renderChatTemplate(a, msgs, &config, tools, null, c.thinking, c.sends, false) catch |e| {
            std.debug.print("[{s}] refused: {t} {s}\n", .{ c.label, e, chat.templateRefusal() });
            failed += 1;
            continue;
        };
        defer a.free(got);
        if (!std.mem.eql(u8, got, c.want)) {
            const at = std.mem.indexOfDiff(u8, got, c.want) orelse 0;
            std.debug.print("[{s}] differs at byte {d}:\n  want: {s}\n  got:  {s}\n", .{ c.label, at, c.want[at..@min(c.want.len, at + 160)], got[at..@min(got.len, at + 160)] });
            failed += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}

fn releaseConfig(a: std.mem.Allocator) !@import("../chat.zig").ChatConfig {
    var config = @import("../chat.zig").ChatConfig{ .chat_template = release_template, .bos_token = "<\u{ff5c}hy_start:opensource\u{ff5c}>", .eos_token = "<\u{ff5c}hy_end:opensource\u{ff5c}>", .add_bos_token = false, .allocator = a, .model_type = "hy_v4_flash" };
    try config.compile();
    return config;
}

test "Hy4.1's tool_choice none bans the wrapper token its template opens every call with" {
    const a = std.testing.allocator;
    var config = try releaseConfig(a);
    defer config.dropCompiled();
    const opener = (try @import("../chat.zig").callOpener(a, &config)) orelse return error.NoOpener;
    defer a.free(opener);
    try std.testing.expectEqualStrings("<tool_calls:opensource>", opener);
}

test "Hy4.1's forced tool_choice reads the call its template writes after a closed thought" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    var config = try releaseConfig(a);
    defer config.dropCompiled();
    var forced = (try chat.forcedCallText(a, &config, null)) orelse return error.PromptOnly;
    defer forced.deinit(a);
    try std.testing.expect(std.mem.startsWith(u8, forced.call, "<tool_calls:opensource>"));
}

test "Hy4.1's template writes its answer straight after the closed thought" {
    const a = std.testing.allocator;
    var config = try releaseConfig(a);
    defer config.dropCompiled();
    const sep = (try @import("../chat.zig").answerSeparator(a, &config)) orelse return error.NoCloserBeforeAnswer;
    defer a.free(sep);
    try std.testing.expectEqualStrings("", sep);
}

test "Hy4.1's prose continuation uses raw_last_assistant while thought-bearing continuations keep reasoning" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    var config = try releaseConfig(a);
    defer config.dropCompiled();

    // Prose continuation without reasoning_content: raw_last_assistant=true omits empty
    // `<think:opensource></think:opensource>` and `<｜hy_end:opensource｜>` so mid-word prefill continues cleanly.
    const partial = "Sure. The city you are asking about is Par";
    const prose_msgs = [_]chat.Message{
        .{ .role = "user", .content = "What is the capital of France?" },
        .{ .role = "assistant", .content = partial },
    };
    const prose = try chat.renderChatTemplate(a, &prose_msgs, &config, null, null, true, "high", true);
    defer a.free(prose);
    const want_suffix = "<\u{ff5c}hy_start:opensource\u{ff5c}>assistant<\u{ff5c}hy_middle:opensource\u{ff5c}>" ++ partial;
    try std.testing.expect(std.mem.endsWith(u8, prose, want_suffix));
    try std.testing.expect(std.mem.indexOf(u8, prose, "<think:opensource></think:opensource>") == null);

    // Thought-bearing continuation MUST keep `<think:opensource>...</think:opensource>` (raw_last_assistant stays false).
    const thought_msgs = [_]chat.Message{
        .{ .role = "user", .content = "What is the capital of France?" },
        .{ .role = "assistant", .content = partial, .reasoning_content = "France's capital is Paris." },
    };
    const with_thought = try chat.renderChatTemplate(a, &thought_msgs, &config, null, null, true, "high", true);
    defer a.free(with_thought);
    const want_thought_suffix = "<\u{ff5c}hy_start:opensource\u{ff5c}>assistant<\u{ff5c}hy_middle:opensource\u{ff5c}><think:opensource>France's capital is Paris.</think:opensource>" ++ partial;
    try std.testing.expect(std.mem.endsWith(u8, with_thought, want_thought_suffix));

    // Thought-only continuation (e.g. thought_resume with empty content) keeps the thought closed cleanly.
    const thought_only_msgs = [_]chat.Message{
        .{ .role = "user", .content = "What is the capital of France?" },
        .{ .role = "assistant", .content = "", .reasoning_content = "France's capital is Paris." },
    };
    const thought_only = try chat.renderChatTemplate(a, &thought_only_msgs, &config, null, null, true, "high", true);
    defer a.free(thought_only);
    const want_only_suffix = "<\u{ff5c}hy_start:opensource\u{ff5c}>assistant<\u{ff5c}hy_middle:opensource\u{ff5c}><think:opensource>France's capital is Paris.</think:opensource>";
    try std.testing.expect(std.mem.endsWith(u8, thought_only, want_only_suffix));
}
