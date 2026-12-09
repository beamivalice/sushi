//! Inkling-2's chat face: its effort words, the release template and its o200k pre-tokenizer (`arch/chat.zig` reads
//! it once the arch joins `arch/registry.zig`).
const std = @import("std");
const eff = @import("../effort.zig");

pub const model_types = [_][]const u8{ "inkling2", "inkling2_loop" };
pub const config_types = [_][]const u8{ "inkling2", "inkling2_loop" };

pub const fixtures = @import("inkling2_fixtures.zig");

/// The release's tokenizer.json spells o200k: case-change word splits, then a ByteLevel that does not split.
pub const pretokenizer = @import("../text/tokenizer_o200k.zig").face;

/// The template maps its own words to a level it prints (`Thinking effort level: <n>`): none 0, minimal 0.1, low 0.2,
/// medium 0.7, high 0.9 (its default), xhigh and max 0.99. Off sends `none` (`chat.levelEffortFor`); minimal takes
/// low's row, the table having no row of its own for it.
pub const effort: eff.Offer = .{ .table = eff.makeSpec("inkling2", "Inkling", &.{ .low, .medium, .high, .xhigh, .max }, &.{}, true, .{ .default = .high, .aliases = &.{.{ .word = .minimal, .takes = .low }}, .rows = .{
    .{ .offered = true },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = true, .sends = .{ .word = .medium } },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .xhigh } },
    .{ .offered = true, .sends = .{ .word = .max } },
} }) };

/// The release's `chat_template.jinja`, unmodified.
pub const release_template = fixtures.chat_template;

/// The release opens no sequence with a BOS (its post-processor adds none) and ends a model turn with this token
/// (`generation_config.json` `eos_token_id` 200006).
pub const release_eos = "<|content_model_end_sampling|>";

fn releaseConfig(a: std.mem.Allocator) !@import("../chat.zig").ChatConfig {
    var config = @import("../chat.zig").ChatConfig{
        .chat_template = release_template,
        .bos_token = "",
        .eos_token = release_eos,
        .add_bos_token = false,
        .allocator = a,
        .model_type = "inkling2",
    };
    try config.compile();
    return config;
}

const testing = std.testing;

test "Inkling's effort table: off and low through max offered natively, minimal served at low" {
    const spec = effort.table;
    const t = spec.table;
    try testing.expectEqualStrings("inkling2", spec.section);
    try testing.expect(spec.off_offerable);
    try testing.expectEqual(eff.Effort.high, t.default);
    try testing.expectEqualDeep(eff.Row{ .offered = true }, t.row(.off));
    for ([_]eff.Effort{ .low, .medium, .high, .xhigh, .max }) |w| {
        try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = w } }, t.row(w));
    }
    const arms = t.offeredArms();
    try testing.expectEqual(@as(usize, 7), arms.len);
    const minimal = eff.resolve(arms.slice(), .minimal).?;
    try testing.expectEqualDeep(eff.Sends{ .word = .low }, minimal.arm.sends);
}

test "Inkling's tokenizer.json pre-tokenizer is the o200k grammar" {
    var p = try std.json.parseFromSlice(std.json.Value, testing.allocator, fixtures.pre_tokenizer, .{});
    defer p.deinit();
    try testing.expect(pretokenizer.matches(p.value));
}

// The expected renders are Jinja2 3.1's for the release template, with HF's `generation` block and `tojson`.
test "Inkling's template takes the effort words as its levels, and off as none" {
    const chat = @import("../chat.zig");
    const a = testing.allocator;
    var config = try releaseConfig(a);
    defer config.dropCompiled();
    try testing.expect(chat.asks.effortLevel(config.facts()));
    try testing.expect(chat.templateConsumesEffort(&config));

    const hi = [_]chat.Message{.{ .role = "user", .content = "hi" }};
    for ([_]struct { thinking: bool, sends: ?[]const u8, level: []const u8 }{
        .{ .thinking = true, .sends = null, .level = "0.9" },
        .{ .thinking = false, .sends = null, .level = "0" },
        .{ .thinking = false, .sends = "high", .level = "0" },
        .{ .thinking = true, .sends = "minimal", .level = "0.1" },
        .{ .thinking = true, .sends = "low", .level = "0.2" },
        .{ .thinking = true, .sends = "medium", .level = "0.7" },
        .{ .thinking = true, .sends = "high", .level = "0.9" },
        .{ .thinking = true, .sends = "xhigh", .level = "0.99" },
        .{ .thinking = true, .sends = "max", .level = "0.99" },
        .{ .thinking = true, .sends = "on", .level = "0.9" },
    }) |c| {
        const got = try chat.renderChatTemplate(a, &hi, &config, null, null, c.thinking, c.sends, false);
        defer a.free(got);
        const want = try std.fmt.allocPrint(a, "<|message_system|><|content_text|>Thinking effort level: {s}<|end_message|><|message_user|><|content_text|>hi<|end_message|>", .{c.level});
        defer a.free(want);
        try testing.expectEqualStrings(want, got);
    }
}

test "Inkling's template renders tools, a system turn, past thinking, a tool call and its result" {
    const chat = @import("../chat.zig");
    const a = testing.allocator;
    var config = try releaseConfig(a);
    defer config.dropCompiled();

    const tools_json =
        \\[{"type":"function","function":{"name":"lookup","description":"Find","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
    ;
    const calls = [_]chat.ToolCall{.{ .id = "call_1", .name = "lookup", .arguments = "{\"q\":\"cats\",\"n\":2}" }};
    const msgs = [_]chat.Message{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Compare cats and dogs" },
        .{ .role = "assistant", .content = "", .reasoning_content = "older thought", .tool_calls = &calls },
        .{ .role = "tool", .content = "cats: 2", .tool_call_id = "call_1" },
        .{ .role = "assistant", .content = "Cats win." },
        .{ .role = "user", .content = "Now summarize" },
    };
    const got = try chat.renderChatTemplate(a, &msgs, &config, tools_json, null, true, "low", false);
    defer a.free(got);
    const want = "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Find\",\"name\":\"lookup\",\"parameters\":{\"properties\":{\"q\":{\"type\":\"string\"}},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>" ++
        "<|message_system|><|content_text|>Be concise.<|end_message|>" ++
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>" ++
        "<|message_user|><|content_text|>Compare cats and dogs<|end_message|>" ++
        "<|message_model|><|content_thinking|>older thought<|end_message|>" ++
        "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"n\":2,\"q\":\"cats\"}}<|end_message|><|content_model_end_sampling|>" ++
        "<|message_tool|>lookup<|content_text|>cats: 2<|end_message|>" ++
        "<|message_model|><|content_text|>Cats win.<|end_message|><|content_model_end_sampling|>" ++
        "<|message_user|><|content_text|>Now summarize<|end_message|>";
    try testing.expectEqualStrings(want, got);
}
