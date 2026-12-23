//! Serving reply.settle / ReplyStream tests for Mistral 5 Tekken v15 (host-tier, outside mistral5.o unit closure).
const std = @import("std");
const testing = std.testing;

test "Mistral v15 serving reply.settle and ReplyStream parse Tekken [THINK] and parallel [TOOL_CALLS]" {
    const reply_tags = @import("../text_chat.zig").reply_tags;
    const think_tags = @import("../text_chat.zig").think_tags;
    const reply = @import("../text_chat.zig").reply;
    const reply_stream = @import("../text_chat.zig").reply_stream;
    const tokenizer_mod = @import("../text_chat.zig").tokenizer;
    const a = testing.allocator;

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[CALL_ID]", "[ARGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    const reading = reply_tags.readingOf(&tok);
    try testing.expectEqual(reply_tags.Reading.call_token, reading);

    const think_open_id = tok.specialTokenId("[THINK]").?;
    const think_close_id = tok.specialTokenId("[/THINK]").?;
    const call_open_id = tok.specialTokenId("[TOOL_CALLS]").?;
    const call_id_tok = tok.specialTokenId("[CALL_ID]").?;
    const args_tok = tok.specialTokenId("[ARGS]").?;

    // Build a realistic token stream:
    //   [THINK]plan with [TOOL_CALLS] prose[/THINK]Sure, checking.[TOOL_CALLS]find[CALL_ID]abc[ARGS]{"s":"}[TOOL_CALLS]"}[TOOL_CALLS]next[ARGS]{"n":1}
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try ids.append(a, think_open_id);
    for ("plan with [TOOL_CALLS] prose") |ch| try ids.append(a, ch);
    try ids.append(a, think_close_id);
    for ("Sure, checking.") |ch| try ids.append(a, ch);
    try ids.append(a, call_open_id);
    for ("find") |ch| try ids.append(a, ch);
    try ids.append(a, call_id_tok);
    for ("abc") |ch| try ids.append(a, ch);
    try ids.append(a, args_tok);
    for ("{\"s\":\"}[TOOL_CALLS]\"}") |ch| try ids.append(a, ch);
    try ids.append(a, call_open_id);
    for ("next") |ch| try ids.append(a, ch);
    try ids.append(a, args_tok);
    for ("{\"n\":1}") |ch| try ids.append(a, ch);

    const decoded = try reply_tags.decodeReply(a, &tok, reading, ids.items);
    defer a.free(decoded);

    const tools_json =
        \\[{"type":"function","function":{"name":"find","parameters":{"type":"object"}}},{"type":"function","function":{"name":"next","parameters":{"type":"object"}}}]
    ;

    // 1. Non-streaming settle path.
    const settled = try reply.settle(a, .{
        .text = decoded,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = reading,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools_json,
        .allow_parallel = true,
        .dialect = .mistral,
        .opens_think = false,
    });
    defer settled.deinit(a);

    const split = think_tags.splitThinkBlock(reading, settled.text, true, false);
    try testing.expect(split.closed);
    try testing.expectEqualStrings("plan with [TOOL_CALLS] prose", split.reasoning_content.?);
    try testing.expect(settled.reply != null);
    const tr = settled.reply.?;
    try testing.expectEqualStrings("Sure, checking.", tr.preamble);
    try testing.expectEqual(@as(usize, 2), tr.calls.len);
    try testing.expectEqualStrings("find", tr.calls[0].name);
    try testing.expectEqualStrings("{\"s\":\"}[TOOL_CALLS]\"}", tr.calls[0].arguments);
    try testing.expectEqualStrings("next", tr.calls[1].name);
    try testing.expectEqualStrings("{\"n\":1}", tr.calls[1].arguments);

    // 2. Token-by-token streaming ReplyStream path.
    var rs = try reply_stream.ReplyStream.init(a, .{
        .reading = reading,
        .prompt_opened_think = false,
        .enable_thinking = true,
        .has_tools = true,
        .live_tool_gate = true,
        .tools_json = tools_json,
        .allow_parallel_tools = true,
        .dialect = .mistral,
    });
    defer rs.deinit(a);

    var dec: reply_tags.ReplyDecoder = .{ .reading = reading };
    var tok_buf: std.ArrayList(u8) = .empty;
    defer tok_buf.deinit(a);
    var streamed_reason: std.ArrayList(u8) = .empty;
    defer streamed_reason.deinit(a);
    for (ids.items) |id| {
        const piece = try dec.decodeInto(a, &tok, id, &tok_buf);
        const evs = try rs.pushChunk(a, &tok, piece, false);
        for (evs) |ev| switch (ev) {
            .reasoning_delta => |s| try streamed_reason.appendSlice(a, s),
            else => {},
        };
    }
    var g = try rs.settleGated(a, &tok, null, "stop", null);
    defer g.deinit(a);
    for (g.events) |ev| switch (ev) {
        .reasoning_delta => |s| try streamed_reason.appendSlice(a, s),
        else => {},
    };
    try testing.expectEqualStrings("plan with [TOOL_CALLS] prose", streamed_reason.items);
    try testing.expect(g.settled != null);
    const s_tr = g.settled.?.reply.?;
    try testing.expectEqualStrings("Sure, checking.", s_tr.preamble);
    try testing.expectEqual(@as(usize, 2), s_tr.calls.len);
    try testing.expectEqualStrings("find", s_tr.calls[0].name);
    try testing.expectEqualStrings("next", s_tr.calls[1].name);

    // 3. Leaked [TOOL_CALLS] cut when no tools are declared (and plain BPE prose is NOT cut).
    const no_tools_split = think_tags.splitThinkBlock(reading, decoded, true, false);
    try testing.expectEqualStrings("Sure, checking.", no_tools_split.content);
}

const chat = @import("../text_chat.zig").chat;
fn testChatConfig() !chat.ChatConfig {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    return chat.loadChatConfig(io, testing.allocator, path_buf[0..dir_len], "mistral5");
}

test "mistral5 prompt-opened reasoning uses the bracket closer" {
    const tokenizer_mod = @import("../text_chat.zig").tokenizer;
    const request_arm = @import("../request_arm.zig");
    const rp_mod = @import("../text_chat.zig").reasoning_protocol;
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tok = try tokenizer_mod.byteTokenizerForTests(a, arena.allocator(), &.{
        "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);

    var cfg = try testChatConfig();
    defer cfg.deinit();

    const think_open_id = tok.specialTokenId("[THINK]").?;
    const think_close_id = tok.specialTokenId("[/THINK]").?;
    const prompt_ids = [_]u32{ tok.specialTokenId("<s>").?, tok.specialTokenId("[INST]").?, 'h', 'i', tok.specialTokenId("[/INST]").?, think_open_id };

    try testing.expect(request_arm.promptOpensThink(a, &tok, &prompt_ids));

    const FakeMarker = struct {
        text: []const u8,
        atomic: ?u32,
        open_candidates: []const u32,
        close_candidates: []const u32,
        suffix: []const rp_mod.SuffixRun,
        tokens: []const u32,
    };
    const FakeProvider = struct {
        seen_text: ?[]const u8 = null,
        close_id: u32,
        pub fn reasoningMarker(self: *@This(), _: std.mem.Allocator, _: std.Io, text: []const u8) !FakeMarker {
            self.seen_text = text;
            const atomic: ?u32 = if (std.mem.eql(u8, text, "[/THINK]")) self.close_id else null;
            return .{
                .text = text,
                .atomic = atomic,
                .tokens = &.{},
                .suffix = &.{.{ .offset = 0, .len = 0 }},
                .open_candidates = &.{},
                .close_candidates = &.{},
            };
        }
    };
    var provider = FakeProvider{ .close_id = think_close_id };
    var proto: rp_mod.Protocol = .{};
    const ok = request_arm.resolveReasoningProtocol(a, io, true, &provider, &tok, &cfg, &prompt_ids, &proto, true);
    try testing.expectEqualStrings("[/THINK]", provider.seen_text orelse "(none)");
    try testing.expect(ok);
    try testing.expectEqualStrings("[/THINK]", proto.closerText());
}

test "mistral5 seam: sampling_defaults lives in mistral5_config (single source of truth, no duplicate in mistral5_chat)" {
    const m5_cfg = @import("mistral5_config.zig");
    const m5_chat = @import("mistral5_chat.zig");
    try testing.expect(@hasDecl(m5_cfg, "sampling_defaults"));
    try testing.expect(@hasDecl(m5_cfg, "samplingDefaults"));
    try testing.expect(!@hasDecl(m5_chat, "sampling_defaults"));
    try testing.expect(!@hasDecl(m5_chat, "samplingDefaults"));
}
