//! Step-5's chat face: the effort words its template takes and its pre-tokenizer (`arch/chat.zig` reads it).
const std = @import("std");
const eff = @import("../effort.zig");
const arch_chat = @import("../arch/chat.zig");

pub const model_types = [_][]const u8{"step5_vl"};
/// The served type and the text-only spelling the config parse reads as the same arch.
pub const config_types = [_][]const u8{ "step5_vl", "step5" };

pub const fixtures = @import("step5_fixtures.zig");

/// The release's tokenizer.json spells DeepSeek-V4.x's pre-tokenizer exactly (its three Isolated Splits and a
/// ByteLevel with `use_regex = false`; no normalizer), so it shares `src/tokenizer_deepseek.zig`.
pub const pretokenizer = @import("../text/tokenizer_deepseek.zig").face;

/// The 400 body of a request that thinks off, which Step-5's original template cannot do (it always opens `<think>`).
pub const think_off_refusal = "Step-5 supports thinking low, medium, high, xhigh, max; thinking off is not supported by its original template.";

/// Step-5's template has no thinking-off switch (`Reasoning: low|medium|high|xhigh|max`, default `high`).
pub const effort: eff.Offer = .{ .table = eff.makeSpec("step5_vl", "Step-5", &.{ .low, .medium, .high, .xhigh, .max }, &.{}, false, .{ .default = .high, .rows = .{
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = true, .sends = .{ .word = .medium } },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .xhigh } },
    .{ .offered = true, .sends = .{ .word = .max } },
} }) };

/// The release's `chat_template.jinja`, unmodified.
pub const release_template = fixtures.chat_template;

/// Rewrites Step-5's `item.type == 'image'` branch in the parsed template AST so `item.type == 'video'`
/// emits `<im_patch>` identically, supporting unmodified upstream checkpoints on disk at any spacing.
/// Returns null when the template already compares `'video'` or has no single `<im_patch>` image branch.
pub fn videoTemplate(allocator: std.mem.Allocator, tpl: []const u8) !?[]u8 {
    const engine = @import("../template/template.zig");
    const ast = engine.ast;
    var diag: engine.Diagnostic = .{};
    var t = engine.Template.compile(allocator, tpl, &diag) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer t.deinit();
    if (t.facts.compares("video")) return null;
    var found: ?ast.Branch = null;
    var count: usize = 0;
    findImageBranch(t.body, &found, &count);
    if (count != 1) return null;
    const src = t.src;
    const b = found.?;
    return try std.mem.concat(allocator, u8, &.{
        src[0..b.open_end],
        " or item.type == 'video' ",
        src[b.open_end..],
    });
}

fn findImageBranch(nodes: []const @import("../template/template.zig").ast.Node, found: *?@import("../template/template.zig").ast.Branch, count: *usize) void {
    for (nodes) |n| switch (n.kind) {
        .if_ => |f| {
            for (f.branches) |br| {
                if (isItemTypeImage(br.test_) and bodyEmitsImPatch(br.body)) {
                    found.* = br;
                    count.* += 1;
                }
                findImageBranch(br.body, found, count);
            }
            findImageBranch(f.else_, found, count);
        },
        .for_ => |f| {
            findImageBranch(f.body, found, count);
            findImageBranch(f.else_, found, count);
        },
        .set_block => |sb| findImageBranch(sb.body, found, count),
        .macro => |m| findImageBranch(m.body, found, count),
        .call_block => |cb| findImageBranch(cb.caller.body, found, count),
        .filter_block => |fb| findImageBranch(fb.body, found, count),
        .generation => |g| findImageBranch(g, found, count),
        else => {},
    };
}

fn isItemTypeImage(e: *const @import("../template/template.zig").ast.Expr) bool {
    if (e.kind != .compare) return false;
    const c = e.kind.compare;
    if (c.ops.len != 1 or c.ops[0].op != .eq) return false;
    if (c.first.kind != .getattr) return false;
    const ga = c.first.kind.getattr;
    if (ga.obj.kind != .name or !std.mem.eql(u8, ga.obj.kind.name, "item") or !std.mem.eql(u8, ga.name, "type")) return false;
    const rhs = c.ops[0].expr;
    return rhs.kind == .string and std.mem.eql(u8, rhs.kind.string, "image");
}

fn bodyEmitsImPatch(nodes: []const @import("../template/template.zig").ast.Node) bool {
    for (nodes) |n| {
        if (n.kind == .data and std.mem.eql(u8, n.kind.data, "<im_patch>")) return true;
    }
    return false;
}

const release_bos = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
const release_eos = "<|im_end|>";

fn releaseConfig(a: std.mem.Allocator, preserve_thinking: ?bool) !@import("../chat.zig").ChatConfig {
    var config = @import("../chat.zig").ChatConfig{
        .chat_template = release_template,
        .bos_token = release_bos,
        .eos_token = release_eos,
        .add_bos_token = true,
        .allocator = a,
        .model_type = "step5_vl",
        .preserve_thinking = preserve_thinking,
    };
    try config.compile();
    return config;
}

test "Step-5's built-in effort table: no off, low/medium/high/xhigh/max offered natively" {
    const testing = std.testing;
    const spec = effort.table;
    const t = spec.table;
    try testing.expectEqualStrings("step5_vl", spec.section);
    try testing.expectEqualStrings("Step-5", spec.label);
    try testing.expect(!spec.off_offerable);
    try testing.expectEqual(eff.Effort.high, t.default);
    try testing.expect(!t.row(.off).offered);
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .low } }, t.row(.low));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .medium } }, t.row(.medium));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .high } }, t.row(.high));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .xhigh } }, t.row(.xhigh));
    try testing.expectEqualDeep(eff.Row{ .offered = true, .sends = .{ .word = .max } }, t.row(.max));
    try testing.expect(std.mem.indexOf(u8, think_off_refusal, "low, medium, high, xhigh, max") != null);

    const arms = t.offeredArms();
    try testing.expectEqual(@as(usize, 5), arms.len);
    try testing.expect(eff.resolve(arms.slice(), .off) == null);
    for ([_]eff.Effort{ .low, .medium, .high, .xhigh, .max }) |w| {
        const picked = eff.resolve(arms.slice(), w).?;
        try testing.expectEqual(w, picked.arm.effort);
        try testing.expectEqualDeep(eff.Sends{ .word = w }, picked.arm.sends);
        try testing.expect(picked.rerouted_from == null);
    }
}

test "Step-5's tokenizer.json pre-tokenizer uses the shared isolated-split grammar" {
    const a = std.testing.allocator;
    var p = try std.json.parseFromSlice(std.json.Value, a, fixtures.pre_tokenizer, .{});
    defer p.deinit();
    try std.testing.expect(pretokenizer.matches(p.value));
    try std.testing.expectEqualStrings("deepseek", @tagName(arch_chat.pretokStyleOf(p.value)));
}

test "Step-5's template probes: function_tag dialect, <tool_call> opener, forced call, empty answer separator, and thinking facts" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    var config = try releaseConfig(a, null);
    defer config.dropCompiled();

    try std.testing.expect(chat.templateConsumesEffort(&config));
    try std.testing.expect(chat.templateTakesPreserveThinking(&config));
    try std.testing.expect(chat.templateSupportsThinking(&config));
    try std.testing.expect(!chat.templateUsesChannels(&config));
    try std.testing.expectEqualStrings("<think>", chat.templateThinkOpener(&config).?);

    try std.testing.expectEqual(@as(?@import("../tool_syntax.zig").Dialect, .function_tag), try chat.callDialect(a, &config));

    const opener = (try chat.callOpener(a, &config)) orelse return error.NoOpener;
    defer a.free(opener);
    try std.testing.expectEqualStrings("<tool_call>", opener);

    var forced = (try chat.forcedCallText(a, &config, null)) orelse return error.PromptOnly;
    defer forced.deinit(a);
    try std.testing.expect(std.mem.startsWith(u8, forced.call, "<tool_call>\n<function="));

    const sep = (try chat.answerSeparator(a, &config)) orelse return error.NoCloserBeforeAnswer;
    defer a.free(sep);
    try std.testing.expectEqualStrings("", sep);
}

test "Step-5's template renders reasoning_effort headers, preserve_thinking, tools with fromjson, grouped tool_response, late system turn, and <im_patch>" {
    const chat = @import("../chat.zig");
    const a = std.testing.allocator;
    var config = try releaseConfig(a, null);
    defer config.dropCompiled();

    // 1. reasoning_effort: omitted -> high, explicit low/medium/high/xhigh/max.
    const hi_msgs = [_]chat.Message{.{ .role = "user", .content = "hi" }};
    for ([_]struct { sends: ?[]const u8, word: []const u8 }{
        .{ .sends = null, .word = "high" },
        .{ .sends = "low", .word = "low" },
        .{ .sends = "medium", .word = "medium" },
        .{ .sends = "high", .word = "high" },
        .{ .sends = "xhigh", .word = "xhigh" },
        .{ .sends = "max", .word = "max" },
    }) |c| {
        const got = try chat.renderChatTemplate(a, &hi_msgs, &config, null, null, true, c.sends, false);
        defer a.free(got);
        const want = try std.fmt.allocPrint(a, "{s}<|im_start|>system\nReasoning: {s}\n\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>", .{ release_bos, c.word });
        defer a.free(want);
        try std.testing.expectEqualStrings(want, got);
    }

    // 2. Tools + parallel JSON-string tool_calls (`| fromjson`) + consecutive tool_response grouping + preserve_thinking.
    const tools_json =
        \\[{"type":"function","function":{"name":"lookup","description":"Find","parameters":{"type":"object","properties":{"q":{"type":"string"},"meta":{"type":"object"}}}}}]
    ;
    const calls = [_]chat.ToolCall{
        .{ .id = "call_1", .name = "lookup", .arguments = "{\"q\":\"cats\",\"meta\":{\"n\":2,\"ok\":true}}" },
        .{ .id = "call_2", .name = "lookup", .arguments = "{\"q\":\"dogs\",\"meta\":{\"n\":1,\"ok\":false}}" },
    };
    const multi_msgs = [_]chat.Message{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Compare cats and dogs" },
        .{ .role = "assistant", .content = "", .reasoning_content = "older thought", .tool_calls = &calls },
        .{ .role = "tool", .content = "cats: 2", .tool_call_id = "call_1" },
        .{ .role = "tool", .content = "dogs: 1", .tool_call_id = "call_2" },
        .{ .role = "system", .content = "Late note" },
        .{ .role = "user", .content = "Now summarize" },
    };

    // Default (`preserve_thinking = null` -> template defaults to true): keeps earlier thinking and renders late system in place.
    const kept = try chat.renderChatTemplate(a, &multi_msgs, &config, tools_json, null, true, "low", false);
    defer a.free(kept);
    try std.testing.expect(std.mem.indexOf(u8, kept, "Reasoning: low\n\nBe concise.\n\n# Tools\n") != null);
    const want_calls =
        \\<|im_start|>assistant
        \\<think>older thought</think><tool_call>
        \\<function=lookup>
        \\<parameter=q>
        \\cats
        \\</parameter>
        \\<parameter=meta>
        \\{"n": 2, "ok": true}
        \\</parameter>
        \\</function>
        \\</tool_call><tool_call>
        \\<function=lookup>
        \\<parameter=q>
        \\dogs
        \\</parameter>
        \\<parameter=meta>
        \\{"n": 1, "ok": false}
        \\</parameter>
        \\</function>
        \\</tool_call><|im_end|>
    ++ "\n";
    const asst_at = std.mem.indexOf(u8, kept, "<|im_start|>assistant\n") orelse return error.MissingAssistant;
    try std.testing.expectEqualStrings(want_calls, kept[asst_at..@min(kept.len, asst_at + want_calls.len)]);
    try std.testing.expect(std.mem.indexOf(u8, kept, "<|im_start|>tool_response\n<tool_response>cats: 2</tool_response><tool_response>dogs: 1</tool_response><|im_end|>\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, kept, "<|im_start|>system\nLate note<|im_end|>\n<|im_start|>user\nNow summarize<|im_end|>\n<|im_start|>assistant\n<think>") != null);

    // `preserve_thinking = false`: strips earlier assistant `<think>older thought</think>`, while keeping active post-last-query thoughts.
    var no_keep_cfg = try releaseConfig(a, false);
    defer no_keep_cfg.dropCompiled();
    const stripped = try chat.renderChatTemplate(a, &multi_msgs, &no_keep_cfg, tools_json, null, true, "low", false);
    defer a.free(stripped);
    try std.testing.expect(std.mem.indexOf(u8, stripped, "older thought") == null);
    try std.testing.expect(std.mem.indexOf(u8, stripped, "<|im_start|>assistant\n<tool_call>\n<function=lookup>") != null);

    // Active multi-step tool turn after last user query keeps its thought even when `preserve_thinking = false`.
    const active_msgs = [_]chat.Message{
        .{ .role = "user", .content = "Check weather" },
        .{ .role = "assistant", .content = "", .reasoning_content = "need tool", .tool_calls = calls[0..1] },
        .{ .role = "tool", .content = "sunny", .tool_call_id = "call_1" },
    };
    const active_out = try chat.renderChatTemplate(a, &active_msgs, &no_keep_cfg, tools_json, null, true, "medium", false);
    defer a.free(active_out);
    try std.testing.expect(std.mem.indexOf(u8, active_out, "<|im_start|>assistant\n<think>need tool</think><tool_call>") != null);

    // 3. Multimodal user message: `<im_patch>` rendered at exact `media_parts` offsets (images and videos).
    const parts = [_]chat.MediaPart{ .{ .at = 0, .kind = .image }, .{ .at = 8, .kind = .image } };
    const mm_msgs = [_]chat.Message{.{ .role = "user", .content = "Compare these", .media_parts = &parts }};
    const mm_out = try chat.renderChatTemplate(a, &mm_msgs, &config, null, null, true, "high", false);
    defer a.free(mm_out);
    try std.testing.expect(std.mem.indexOf(u8, mm_out, "<|im_start|>user\n<im_patch>Compare <im_patch>these<|im_end|>\n") != null);

    const vid_parts = [_]chat.MediaPart{ .{ .at = 0, .kind = .image }, .{ .at = 4, .kind = .video } };
    const vid_msgs = [_]chat.Message{.{ .role = "user", .content = "See clip", .media_parts = &vid_parts }};
    const vid_out = try chat.renderChatTemplate(a, &vid_msgs, &config, null, null, true, "max", false);
    defer a.free(vid_out);
    try std.testing.expect(std.mem.indexOf(u8, vid_out, "Reasoning: max\n\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, vid_out, "<|im_start|>user\n<im_patch>See <im_patch>clip<|im_end|>\n") != null);
}

test "Step-5's template renders all 10 HF transformers reference cases byte-identically" {
    const chat = @import("../chat.zig");
    const tpl = @import("../template/template.zig");
    const a = std.testing.allocator;
    const Call = struct { id: []const u8, name: []const u8, arguments: []const u8 };
    const Part = struct { at: usize, kind: []const u8 };
    const Msg = struct {
        role: []const u8,
        content: []const u8,
        reasoning_content: ?[]const u8 = null,
        tool_calls: ?[]const Call = null,
        tool_call_id: ?[]const u8 = null,
        media_parts: ?[]const Part = null,
    };
    const Case = struct {
        label: []const u8,
        messages: []const Msg,
        tools: ?std.json.Value = null,
        sends: ?[]const u8 = null,
        preserve: bool = true,
        want: []const u8,
    };
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(struct { generator: []const u8, cases: []const Case }, ar, fixtures.template_cases, .{ .ignore_unknown_fields = true });
    try std.testing.expectEqual(@as(usize, 10), doc.cases.len);

    var diag: tpl.Diagnostic = .{};
    var compiled = try tpl.Template.compile(a, release_template, &diag);
    defer compiled.deinit();

    var failed: usize = 0;
    for (doc.cases) |c| {
        const msgs = try ar.alloc(chat.Message, c.messages.len);
        for (c.messages, msgs) |m, *out| {
            var calls: ?[]chat.ToolCall = null;
            if (m.tool_calls) |tc| {
                calls = try ar.alloc(chat.ToolCall, tc.len);
                for (tc, calls.?) |t, *o| o.* = .{ .id = t.id, .name = t.name, .arguments = t.arguments };
            }
            var parts: ?[]chat.MediaPart = null;
            if (m.media_parts) |mp| {
                parts = try ar.alloc(chat.MediaPart, mp.len);
                for (mp, parts.?) |p, *o| o.* = .{ .at = p.at, .kind = if (std.mem.eql(u8, p.kind, "video")) .video else .image };
            }
            out.* = .{ .role = m.role, .content = m.content, .reasoning_content = m.reasoning_content, .tool_calls = calls, .tool_call_id = m.tool_call_id, .media_parts = parts };
        }
        const tools: ?[]const u8 = if (c.tools) |t| try std.json.Stringify.valueAlloc(ar, t, .{}) else null;
        if (c.sends) |word| {
            var config = try releaseConfig(a, c.preserve);
            defer config.dropCompiled();
            const got = chat.renderChatTemplate(a, msgs, &config, tools, null, true, word, false) catch |e| {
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
        } else {
            // Cases with omitted `reasoning_effort` (`sends: null`): render with `reasoning_effort` undefined
            // matching upstream `apply_chat_template` without a reasoning_effort kwarg.
            var aw: std.Io.Writer.Allocating = .init(ar);
            const w = &aw.writer;
            try w.writeByte('[');
            for (msgs, 0..) |m, mi| {
                if (mi > 0) try w.writeByte(',');
                try w.writeAll("{\"role\":");
                try std.json.Stringify.encodeJsonString(m.role, .{}, w);
                try w.writeAll(",\"content\":");
                if (m.media_parts) |mp| {
                    try w.writeByte('[');
                    var cur: usize = 0;
                    var first = true;
                    for (mp) |p| {
                        if (p.at > cur) {
                            if (!first) try w.writeByte(',');
                            first = false;
                            try w.writeAll("{\"type\":\"text\",\"text\":");
                            try std.json.Stringify.encodeJsonString(m.content[cur..p.at], .{}, w);
                            try w.writeByte('}');
                            cur = p.at;
                        }
                        if (!first) try w.writeByte(',');
                        first = false;
                        try w.writeAll("{\"type\":\"image\"}");
                    }
                    if (cur < m.content.len) {
                        if (!first) try w.writeByte(',');
                        try w.writeAll("{\"type\":\"text\",\"text\":");
                        try std.json.Stringify.encodeJsonString(m.content[cur..], .{}, w);
                        try w.writeByte('}');
                    }
                    try w.writeByte(']');
                } else {
                    try std.json.Stringify.encodeJsonString(m.content, .{}, w);
                }
                try w.writeByte('}');
            }
            try w.writeByte(']');
            const extra = try std.fmt.allocPrint(ar, "{{\"bos_token\":\"{s}\",\"eos_token\":\"{s}\",\"preserve_thinking\":{s}}}", .{
                release_bos, release_eos, if (c.preserve) "true" else "false",
            });
            const jc: tpl.JsonContext = .{ .messages = aw.written(), .tools = tools, .extra = extra };
            var rdiag: tpl.Diagnostic = .{};
            const got = compiled.render(ar, .{ .context = jc.context(), .add_generation_prompt = true }, &rdiag) catch |e| {
                std.debug.print("[{s}] omitted-effort render failed: {t} {s}\n", .{ c.label, e, rdiag.message() });
                failed += 1;
                continue;
            };
            if (!std.mem.eql(u8, got, c.want)) {
                const at = std.mem.indexOfDiff(u8, got, c.want) orelse 0;
                std.debug.print("[{s}] differs at byte {d}:\n  want: {s}\n  got:  {s}\n", .{ c.label, at, c.want[at..@min(c.want.len, at + 160)], got[at..@min(got.len, at + 160)] });
                failed += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), failed);
}
