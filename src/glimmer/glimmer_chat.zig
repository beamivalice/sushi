//! Muse-Glimmer-1.5 host-tier chat face: 4-level effort dialect (`low`/`medium`/`high`/`xhigh`,
//! default `xhigh`), conflicting-effort rejection, ATEM XML tool calling, and multi-message
//! recipient channel protocol (`to=self` / `to=commentary` / `to=<tool>` / `to=user`).
//! Zero Metal/Cooler imports.
const std = @import("std");
const eff = @import("../effort.zig");
const chat = @import("../chat.zig");
const tpl = @import("../template/template.zig");
const tool_syntax = @import("../tool_syntax.zig");
const reply_tags = @import("../reply_tags.zig");
const think_tags = @import("../think_tags.zig");
const reply = @import("../reply.zig");
const reply_stream = @import("../reply_stream.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const o200k = @import("../text/tokenizer_o200k.zig");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;

pub const model_types = [_][]const u8{ "muse_glimmer", "muse_glimmer_text" };
pub const fixtures = @import("glimmer_fixtures.zig");
pub const default_effort: eff.Effort = .xhigh;
pub const think_off_refusal = "Muse-Glimmer-1.5 supports low, medium, high and xhigh reasoning effort. Thinking cannot be disabled.";

pub const effort: eff.Offer = .{ .table = eff.makeSpec("glimmer", "Muse-Glimmer-1.5", &.{ .low, .medium, .high, .xhigh }, &.{}, false, .{ .default = .xhigh, .rows = .{
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = true, .sends = .{ .word = .medium } },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .xhigh } },
    .{ .offered = false, .fold_to = .xhigh },
} }) };

pub const bos_token = "<|begin_of_text|>";
pub const eos_token = "<|end_of_text|>";
pub const eom_token = "<|eom|>";
pub const eot_token = "<|eot|>";
pub const start_token = "<|start|>";
pub const message_token = "<|message|>";

pub const bos_token_id: u32 = 200000;
pub const end_of_text_id: u32 = 200001;
pub const eom_token_id: u32 = 200007;
pub const eot_token_id: u32 = 200008;
pub const start_token_id: u32 = 200022;
pub const message_token_id: u32 = 200023;

/// Only `<|end_of_text|>` (200001) and `<|eot|>` (200008) end an assistant turn.
/// `<|start|>` (200022), `<|message|>` (200023), and `<|eom|>` (200007) stay unmasked and non-EOS.
pub const eos_token_ids = [_]u32{ end_of_text_id, eot_token_id };
pub const non_eos_framing_ids = [_]u32{ eom_token_id, start_token_id, message_token_id };

pub fn isEosId(id: u32) bool {
    return id == end_of_text_id or id == eot_token_id;
}

pub const EffortResolveError = error{ ConflictingReasoningEffort, UnsupportedEffort };

fn mergeEffort(chosen: *?eff.Effort, val: std.json.Value) EffortResolveError!void {
    if (val == .null) return;
    if (val != .string) return error.UnsupportedEffort;
    const w = eff.parseEffort(val.string) orelse return error.UnsupportedEffort;
    const e: eff.Effort = switch (w) {
        .low, .medium, .high, .xhigh => w,
        else => return error.UnsupportedEffort,
    };
    if (chosen.*) |prev| if (prev != e) return error.ConflictingReasoningEffort;
    chosen.* = e;
}

/// Resolve effort across `reasoning_effort`, `reasoning.effort`, and `chat_template_kwargs.reasoning_effort`.
/// Rejects conflicting values across sources (`error.ConflictingReasoningEffort`) and unsupported words
/// (`error.UnsupportedEffort`), matching `muse-inference`.
pub fn resolveRequestEffort(root: std.json.ObjectMap) EffortResolveError!?eff.Effort {
    var chosen: ?eff.Effort = null;
    if (root.get("reasoning_effort")) |v| try mergeEffort(&chosen, v);
    if (root.get("reasoning")) |r| if (r == .object) {
        if (r.object.get("effort")) |v| try mergeEffort(&chosen, v);
    };
    if (root.get("chat_template_kwargs")) |kw| if (kw == .object) {
        if (kw.object.get("reasoning_effort")) |v| try mergeEffort(&chosen, v);
    };
    return chosen;
}

// ============================================================================
// Tests
// ============================================================================

fn testChatConfig() !chat.ChatConfig {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = fixtures.chat_template });
    try tmp.dir.writeFile(io, .{
        .sub_path = "tokenizer_config.json",
        .data = "{\"bos_token\":\"<|begin_of_text|>\",\"eos_token\":\"<|end_of_text|>\",\"add_bos_token\":false}",
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    return chat.loadChatConfig(io, testing.allocator, path_buf[0..dir_len], null);
}

fn loadOptionalGlimmerTokenizer(a: std.mem.Allocator, ar: std.mem.Allocator) !?tokenizer_mod.Tokenizer {
    const root_c = std.c.getenv("SUSHI_MODELS_DIR") orelse return null;
    const dir = try std.fs.path.join(ar, &.{ std.mem.span(root_c), "Muse-Glimmer-1.5-30B" });
    const tok_path = try std.fs.path.join(ar, &.{ dir, "tokenizer.json" });
    std.Io.Dir.cwd().access(testing.io, tok_path, .{}) catch return null;
    return try tokenizer_mod.loadTokenizer(testing.io, a, dir);
}

test "glimmer: 4-level effort dialect and conflicting-effort rejection" {
    const arms = effort.table.table.offeredArms();
    try testing.expect(!effort.table.off_offerable);
    try testing.expectEqual(eff.Effort.xhigh, effort.table.table.default);
    for ([_]eff.Effort{ .low, .medium, .high, .xhigh }) |e| {
        const pick = eff.selectEffortPick(arms.slice(), e).?;
        try testing.expectEqual(e, pick.effort);
        try testing.expect(pick.rerouted_from == null);
    }
    try testing.expectEqual(@as(?eff.Effort, null), eff.selectEffort(arms.slice(), .off));
    try testing.expectEqual(@as(?eff.Effort, .xhigh), eff.selectEffort(arms.slice(), .max));

    const a = testing.allocator;
    // Agreeing values across all three sources succeed.
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{\"reasoning_effort\":\"medium\",\"reasoning\":{\"effort\":\"medium\"},\"chat_template_kwargs\":{\"reasoning_effort\":\"medium\"}}", .{});
        defer p.deinit();
        try testing.expectEqual(@as(?eff.Effort, .medium), try resolveRequestEffort(p.value.object));
    }
    // Omitted returns null (defaults to xhigh).
    {
        const p = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
        defer p.deinit();
        try testing.expectEqual(@as(?eff.Effort, null), try resolveRequestEffort(p.value.object));
    }
    // Conflicting values across any pair are rejected.
    for ([_][]const u8{
        "{\"reasoning_effort\":\"low\",\"reasoning\":{\"effort\":\"high\"}}",
        "{\"reasoning_effort\":\"low\",\"chat_template_kwargs\":{\"reasoning_effort\":\"xhigh\"}}",
        "{\"reasoning\":{\"effort\":\"medium\"},\"chat_template_kwargs\":{\"reasoning_effort\":\"high\"}}",
    }) |body| {
        const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer p.deinit();
        try expectError(error.ConflictingReasoningEffort, resolveRequestEffort(p.value.object));
    }
    // Unsupported words (off, minimal, ultra) are rejected.
    for ([_][]const u8{
        "{\"reasoning_effort\":\"off\"}",
        "{\"reasoning\":{\"effort\":\"minimal\"}}",
        "{\"chat_template_kwargs\":{\"reasoning_effort\":\"ultra\"}}",
    }) |body| {
        const p = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer p.deinit();
        try expectError(error.UnsupportedEffort, resolveRequestEffort(p.value.object));
    }
}

test "glimmer: o200k 35-vector pre-tokenization parity and exact HF token-ID parity" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    const Vec = struct {
        name: []const u8,
        input: []const u8,
        pretok_pieces: []const []const u8,
        token_ids: []const u32,
        token_ids_with_bos: []const u32,
    };
    const Doc = struct {
        bos_token_id: u32,
        eos_token_id: u32,
        vectors: []const Vec,
    };
    const doc = try std.json.parseFromSliceLeaky(Doc, ar, fixtures.o200k_cases, .{ .ignore_unknown_fields = true });
    try testing.expectEqual(@as(usize, 35), doc.vectors.len);

    var real_tok = try loadOptionalGlimmerTokenizer(a, ar);
    defer if (real_tok) |*t| t.deinit();
    if (real_tok) |*t| {
        try testing.expectEqual(tokenizer_mod.PretokStyle.o200k, t.pretok_style);
        try testing.expectEqual(@as(?u32, bos_token_id), t.bos_id);
        try testing.expectEqual(@as(?u32, end_of_text_id), t.eos_id);
    }

    var words = std.ArrayList([]const u8).empty;
    defer words.deinit(a);
    for (doc.vectors) |v| {
        // Pure pre-tokenizer piece check on inputs without special tokens (HF splits specials before pre-tokenization).
        if (std.mem.indexOf(u8, v.input, "<|") == null) {
            words.clearRetainingCapacity();
            try o200k.preTokenize(a, v.input, &words);
            if (words.items.len != v.pretok_pieces.len) {
                std.debug.print("[o200k:{s}] piece count got={d} want={d}\n", .{ v.name, words.items.len, v.pretok_pieces.len });
                return error.TestUnexpectedResult;
            }
            for (v.pretok_pieces, words.items) |want, got| {
                testing.expectEqualStrings(want, got) catch |e| {
                    std.debug.print("[o200k:{s}] piece mismatch: want={s} got={s}\n", .{ v.name, want, got });
                    return e;
                };
            }
        }
        // Full BPE + special-token ID check against the release tokenizer.json when present.
        if (real_tok) |*t| {
            const ids = try t.encode(a, v.input);
            defer a.free(ids);
            testing.expectEqualSlices(u32, v.token_ids, ids) catch |e| {
                std.debug.print("[o200k:{s}] token_ids mismatch\n", .{v.name});
                return e;
            };
        }
    }
}

test "glimmer: Jinja2 10-vector byte-exact parity against Python Jinja2 oracle" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    // 2026-04-01 12:00:00 UTC
    const fixed_now_unix: i64 = 1775044800;

    const Vec = struct {
        name: []const u8,
        inputs: std.json.Value,
        rendered: []const u8,
        token_ids: []const u32,
    };
    const Doc = struct {
        bos_token: []const u8,
        vectors: []const Vec,
    };
    const doc = try std.json.parseFromSliceLeaky(Doc, ar, fixtures.template_cases, .{ .ignore_unknown_fields = true });
    try testing.expectEqual(@as(usize, 10), doc.vectors.len);

    var real_tok = try loadOptionalGlimmerTokenizer(a, ar);
    defer if (real_tok) |*t| t.deinit();

    for (doc.vectors) |v| {
        const obj = v.inputs.object;
        const msgs_json = try std.json.Stringify.valueAlloc(ar, obj.get("messages").?, .{});
        const tools_json: ?[]const u8 = if (obj.get("tools")) |tv|
            try std.json.Stringify.valueAlloc(ar, tv, .{})
        else
            null;
        const add_gen = if (obj.get("add_generation_prompt")) |gv| gv.bool else false;

        var extra_map = std.json.ObjectMap.empty;
        try extra_map.put(ar, "bos_token", .{ .string = doc.bos_token });
        if (obj.get("reasoning_effort")) |re| try extra_map.put(ar, "reasoning_effort", re);
        if (obj.get("response_format")) |rf| try extra_map.put(ar, "response_format", rf);
        if (obj.get("cutoff_date")) |cd| try extra_map.put(ar, "cutoff_date", cd);
        if (obj.get("current_date")) |cd| try extra_map.put(ar, "current_date", cd);
        const extra_json = try std.json.Stringify.valueAlloc(ar, std.json.Value{ .object = extra_map }, .{});

        var diag: tpl.Diagnostic = .{};
        const got = tpl.renderJson(ar, .{
            .template = fixtures.chat_template,
            .messages_json = msgs_json,
            .tools_json = tools_json,
            .extra_json = extra_json,
            .add_generation_prompt = add_gen,
            .now_unix = fixed_now_unix,
        }, &diag) catch |e| {
            std.debug.print("[jinja:{s}] render failed: {s} ({s})\n", .{ v.name, @errorName(e), diag.message() });
            return e;
        };
        if (!std.mem.eql(u8, got, v.rendered)) {
            const at = std.mem.indexOfDiff(u8, got, v.rendered) orelse 0;
            std.debug.print("[jinja:{s}] differs at byte {d}:\n  want: {s}\n  got:  {s}\n", .{
                v.name,
                at,
                v.rendered[at..@min(v.rendered.len, at + 160)],
                got[at..@min(got.len, at + 160)],
            });
            return error.TestUnexpectedResult;
        }
        if (real_tok) |*t| {
            const ids = try t.encode(a, got);
            defer a.free(ids);
            testing.expectEqualSlices(u32, v.token_ids, ids) catch |e| {
                std.debug.print("[jinja:{s}] token_ids mismatch\n", .{v.name});
                return e;
            };
        }
    }
}

test "glimmer: chat.zig effort dialect, response_format forwarding, ATEM detection and CallForce" {
    const a = testing.allocator;
    var cfg = try testChatConfig();
    defer cfg.deinit();

    try testing.expect(chat.templateSupportsThinking(&cfg));
    try testing.expect(chat.templateConsumesEffort(&cfg));
    try testing.expect(chat.templateReadsResponseFormat(&cfg));
    try testing.expectEqual(@as(?tool_syntax.Dialect, .atem), try chat.callDialect(a, &cfg));

    const opener = (try chat.callOpener(a, &cfg)).?;
    defer a.free(opener);
    try testing.expectEqualStrings("<atem:function_calls>", opener);

    const sep = (try chat.answerSeparator(a, &cfg)).?;
    defer a.free(sep);
    try testing.expectEqualStrings("<|start|>assistant to=user<|message|>", sep);

    // CallForce forcedCallText for named tool and required tool.
    var named = (try chat.forcedCallText(a, &cfg, "read_file")).?;
    defer named.deinit(a);
    try testing.expectEqualStrings("<|start|>assistant", named.sep);
    try testing.expectEqualStrings(" to=read_file<|message|><atem:function_calls>\n<atem:invoke name=\"read_file\">\n", named.call);
    try testing.expectEqual(@as(usize, 1), named.name_tails.len);
    try testing.expectEqualStrings("\">\n", named.name_tails[0]);

    var req = (try chat.forcedCallText(a, &cfg, null)).?;
    defer req.deinit(a);
    try testing.expectEqualStrings("<|start|>assistant", req.sep);
    try testing.expectEqualStrings(" to=", req.call);
    try testing.expectEqualStrings("<|message|><atem:function_calls>\n", req.name_tails[0]);

    // Effort mapping: null -> xhigh (512), low (8), medium (32), high (256), xhigh (512).
    const msgs = [_]chat.Message{.{ .role = "user", .content = "Hi" }};
    const cases = [_]struct { eff: ?[]const u8, needle: []const u8 }{
        .{ .eff = null, .needle = "Reasoning strength: 512." },
        .{ .eff = "low", .needle = "Reasoning strength: 8." },
        .{ .eff = "medium", .needle = "Reasoning strength: 32." },
        .{ .eff = "high", .needle = "Reasoning strength: 256." },
        .{ .eff = "xhigh", .needle = "Reasoning strength: 512." },
    };
    for (cases) |c| {
        const out = try chat.renderChatTemplate(a, &msgs, &cfg, null, null, true, c.eff, false);
        defer a.free(out);
        try testing.expect(std.mem.indexOf(u8, out, c.needle) != null);
        try testing.expect(std.mem.endsWith(u8, out, "<|start|>assistant"));
    }

    // response_format (json_schema) forwarding through chat.renderChatTemplateWithResponseFormat.
    const rf =
        \\{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}
    ;
    const with_rf = try chat.renderChatTemplateWithResponseFormat(a, &msgs, &cfg, null, null, true, "high", false, rf);
    defer a.free(with_rf);
    try testing.expect(std.mem.indexOf(u8, with_rf, "In your final response to the user's latest message the output must adhere to the following json schema: ") != null);
    try testing.expect(std.mem.indexOf(u8, with_rf, "\"city\"") != null);
}

test "glimmer: ATEM parser XML entities, verbatim whitespace, embedded closers, schema coercion, linear work" {
    const a = testing.allocator;
    const tools =
        \\[{"type":"function","function":{"name":"ns.write&\"file'","parameters":{"type":"object","properties":{"text":{"type":"string"},"count":{"type":"integer"},"flag":{"type":"boolean"},"items":{"type":"array","items":{"type":"string"}},"meta":{"type":"object"}}}}}]
    ;
    const raw =
        \\<atem:function_calls>
        \\<atem:invoke name="ns.write&amp;&quot;file&#39;">
        \\<atem:parameter name="text">  leading and trailing spaces
        \\and embedded </atem:parameter> and </atem:invoke> tags  </atem:parameter>
        \\<atem:parameter name="count">42</atem:parameter>
        \\<atem:parameter name="flag">true</atem:parameter>
        \\<atem:parameter name="items">["a", "b"]</atem:parameter>
        \\<atem:parameter name="meta">{"k": 1}</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
    ;
    const settled = try reply.settle(a, .{
        .text = raw,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = .text,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools,
        .allow_parallel = true,
        .dialect = .atem,
        .opens_think = false,
    });
    defer settled.deinit(a);
    const tr = settled.reply orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, 1), tr.calls.len);
    try testing.expectEqualStrings("ns.write&\"file'", tr.calls[0].name);

    const parsed = try std.json.parseFromSlice(std.json.Value, a, tr.calls[0].arguments, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    // Verbatim whitespace preserved — NO stripping of leading or trailing spaces!
    try testing.expectEqualStrings(
        "  leading and trailing spaces\nand embedded </atem:parameter> and </atem:invoke> tags  ",
        obj.get("text").?.string,
    );
    try testing.expectEqual(@as(i64, 42), obj.get("count").?.integer);
    try testing.expectEqual(true, obj.get("flag").?.bool);
    try testing.expectEqual(@as(usize, 2), obj.get("items").?.array.items.len);
    try testing.expectEqual(@as(i64, 1), obj.get("meta").?.object.get("k").?.integer);

    // Double-unescape guard: &amp;quot; -> &quot; (not ").
    const single_pass = try tool_syntax.unescapeXmlAttr(a, "&amp;quot;&lt;&gt;&#39;&apos;&quot;");
    defer a.free(single_pass);
    try testing.expectEqualStrings("&quot;<>''\"", single_pass);
}

test "glimmer: framing/EOS guard keeps <|start|>, <|message|>, <|eom|> unmasked and activates Reading.recipient_token" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    var cfg = try testChatConfig();
    defer cfg.deinit();

    var tok = try tokenizer_mod.byteTokenizerForTests(a, ar, &.{
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|reserved_special_token_2|>",
        "<|eom|>",
        "<|eot|>",
        "<|finetune_right_pad|>",
        "<|start|>",
        "<|message|>",
        "<|patch|>",
        "<|video|>",
    });
    defer tokenizer_mod.deinitTestTokenizer(&tok);
    var flagged = std.ArrayList(tokenizer_mod.FlaggedSpecial).empty;
    var sit = tok.special_tokens.iterator();
    while (sit.next()) |e| try flagged.append(ar, .{ .id = e.value_ptr.*, .content = e.key_ptr.* });
    tok.flagged_specials = flagged.items;

    // Before bindTemplate, Reading.recipient_token is NOT active.
    try testing.expectEqual(reply_tags.Reading.text, reply_tags.readingOf(&tok));

    const eos_1 = tok.specialTokenId("<|end_of_text|>").?;
    const eos_2 = tok.specialTokenId("<|eot|>").?;
    const patch_id = tok.specialTokenId("<|patch|>").?;
    const video_id = tok.specialTokenId("<|video|>").?;
    try tok.bindTemplate(cfg.printedFacts(), &.{ eos_1, eos_2 }, &.{ patch_id, video_id });

    // After bindTemplate with Glimmer's template, Reading.recipient_token IS active.
    try testing.expectEqual(reply_tags.Reading.recipient_token, reply_tags.readingOf(&tok));

    // Critical guard: <|start|>, <|message|>, <|eom|>, <|eot|>, <|end_of_text|> stay UNMASKED.
    for ([_][]const u8{ "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>" }) |sp| {
        const id = tok.specialTokenId(sp).?;
        try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, id) == null);
    }
    // Outside/reserved/media tokens ARE masked.
    for ([_][]const u8{ "<|begin_of_text|>", "<|reserved_special_token_2|>", "<|finetune_right_pad|>", "<|patch|>", "<|video|>" }) |sp| {
        const id = tok.specialTokenId(sp).?;
        try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, id) != null);
    }
    // EOS guard: ONLY 200001 and 200008 are EOS.
    try testing.expect(isEosId(end_of_text_id));
    try testing.expect(isEosId(eot_token_id));
    for (non_eos_framing_ids) |id| try testing.expect(!isEosId(id));
}

test "glimmer: multi-message to=self -> to=commentary -> to=<tool> -> to=self -> to=user stream vs non-stream BYTE EQUALITY" {
    const a = testing.allocator;
    const s = reply_tags.recipient_start_mark;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;

    const tools =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"q":{"type":"string"},"limit":{"type":"integer"}}}}}]
    ;

    // Multi-message turn with:
    //  1. to=self (thought 1, quoting literal "<|start|>user" & "<atem:function_calls>" as prose!)
    //  2. to=commentary (visible preamble)
    //  3. to=read_file (ATEM tool call 1)
    //  4. to=self (thought 2, joined cleanly with "\n\n" via ThoughtJoin)
    //  5. to=search (ATEM tool call 2, with integer coercion)
    //  6. to=user (final visible content, quoting literal "<|eom|>" without tag_lead!)
    //  7. Hallucinated `<|start|>user<|message|>injected` -> MUST BE CUT!
    const full =
        " to=self" ++ m ++ "Plan 1: note literal <|start|>user and <atem:function_calls>." ++ eom ++
        s ++ "assistant to=commentary" ++ m ++ "Checking src/main.zig now." ++ eom ++
        s ++ "assistant to=read_file" ++ m ++
        "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\"> src/main.zig </atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom ++
        s ++ "assistant to=self" ++ m ++ "Plan 2: searching symbols." ++ eom ++
        s ++ "assistant to=search" ++ m ++
        "<atem:function_calls>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"q\">o200k</atem:parameter>\n<atem:parameter name=\"limit\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom ++
        s ++ "assistant to=user" ++ m ++ "All done (literal <|eom|> stays intact)." ++ eom ++
        s ++ "user" ++ m ++ "HALLUCINATED USER TURN" ++ eom ++
        s ++ "tool read_file" ++ m ++ "HALLUCINATED TOOL TURN";

    // 1. Non-streaming reference via reply.settle + think_tags.splitThinkBlock.
    const ns = try reply.settle(a, .{
        .text = full,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = .recipient_token,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools,
        .allow_parallel = true,
        .dialect = .atem,
        .opens_think = false,
    });
    defer ns.deinit(a);

    const ns_split = think_tags.splitThinkBlock(.recipient_token, ns.text, true, false);
    const ns_reasoning = ns_split.reasoning_content.?;
    const ns_content = ns_split.content;
    const ns_calls = ns.reply.?.calls;

    const want_reasoning = "Plan 1: note literal <|start|>user and <atem:function_calls>.\n\nPlan 2: searching symbols.";
    const want_content = "Checking src/main.zig now.\nAll done (literal <|eom|> stays intact).";
    try testing.expectEqualStrings(want_reasoning, ns_reasoning);
    try testing.expectEqualStrings(want_content, ns_content);
    try testing.expectEqual(@as(usize, 2), ns_calls.len);
    try testing.expectEqualStrings("read_file", ns_calls[0].name);
    try testing.expectEqualStrings("{\"path\":\" src/main.zig \"}", ns_calls[0].arguments);
    try testing.expectEqualStrings("search", ns_calls[1].name);
    try testing.expectEqualStrings("{\"q\":\"o200k\",\"limit\":5}", ns_calls[1].arguments);

    // Zero leaked framing in non-streaming output.
    for ([_][]const u8{ "to=self", "to=commentary", "to=read_file", "to=user", "<|message|>", "HALLUCINATED" }) |bad| {
        try testing.expect(std.mem.indexOf(u8, ns_reasoning, bad) == null);
        try testing.expect(std.mem.indexOf(u8, ns_content, bad) == null);
    }

    // 2. Streaming across chunk sizes (1 byte, 3 bytes, 7 bytes, 19 bytes, whole) and both live_tool_gate modes.
    for ([_]bool{ true, false }) |live_gate| {
        for ([_]usize{ 1, 3, 7, 19, full.len }) |step| {
            var rs = reply_stream.ReplyStream.init(.{
                .reading = .recipient_token,
                .prompt_opened_think = false,
                .has_tools = true,
                .tools_json = tools,
                .dialect = .atem,
                .live_tool_gate = live_gate,
            });
            defer rs.deinit(a);

            var s_reasoning = std.ArrayList(u8).empty;
            defer s_reasoning.deinit(a);
            var s_content = std.ArrayList(u8).empty;
            defer s_content.deinit(a);

            var pos: usize = 0;
            while (pos < full.len) {
                const end = @min(full.len, pos + step);
                for (try rs.pushChunk(a, null, full[pos..end], false)) |ev| switch (ev) {
                    .reasoning_delta => |d| try s_reasoning.appendSlice(a, d),
                    .content_delta => |d| try s_content.appendSlice(a, d),
                    else => {},
                };
                pos = end;
            }
            for (try rs.drainTail(a, null)) |ev| switch (ev) {
                .reasoning_delta => |d| try s_reasoning.appendSlice(a, d),
                .content_delta => |d| try s_content.appendSlice(a, d),
                else => {},
            };
            var gs = try rs.settleGated(a, null, null, "stop", null);
            defer gs.deinit(a);
            for (gs.events) |ev| switch (ev) {
                .reasoning_delta => |d| try s_reasoning.appendSlice(a, d),
                .content_delta => |d| try s_content.appendSlice(a, d),
                else => {},
            };

            // EXACT BYTE-FOR-BYTE EQUALITY between streaming and non-streaming!
            try testing.expectEqualStrings(ns_reasoning, s_reasoning.items);
            try testing.expectEqualStrings(ns_content, s_content.items);
            const g_calls = gs.settled.?.reply.?.calls;
            try testing.expectEqual(ns_calls.len, g_calls.len);
            for (ns_calls, g_calls) |wc, gc| {
                try testing.expectEqualStrings(wc.name, gc.name);
                try testing.expectEqualStrings(wc.arguments, gc.arguments);
            }
            try testing.expectEqualStrings("tool_calls", gs.finish_reason);
        }
    }

    // 3. Ungated (has_tools = false) streaming vs non-streaming byte equality + hallucinated <|start|>system cut.
    const plain_reply =
        " to=self" ++ m ++ "Thinking..." ++ eom ++
        s ++ "assistant to=user" ++ m ++ "Final answer." ++ eom ++
        s ++ "system" ++ m ++ "SHOULD BE CUT";
    const ns_plain = try reply.settle(a, .{
        .text = plain_reply,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = .recipient_token,
        .stops = &.{},
        .normalize = true,
        .has_tools = false,
        .tools_json = null,
        .allow_parallel = true,
        .dialect = null,
        .opens_think = false,
    });
    defer ns_plain.deinit(a);
    const ns_plain_split = think_tags.splitThinkBlock(.recipient_token, ns_plain.text, true, false);
    try testing.expectEqualStrings("Thinking...", ns_plain_split.reasoning_content.?);
    try testing.expectEqualStrings("Final answer.", ns_plain_split.content);

    var rs_plain = reply_stream.ReplyStream.init(.{
        .reading = .recipient_token,
        .prompt_opened_think = false,
        .has_tools = false,
    });
    defer rs_plain.deinit(a);
    var p_r = std.ArrayList(u8).empty;
    defer p_r.deinit(a);
    var p_c = std.ArrayList(u8).empty;
    defer p_c.deinit(a);
    for (0..plain_reply.len) |i| {
        for (try rs_plain.pushChunk(a, null, plain_reply[i .. i + 1], false)) |ev| switch (ev) {
            .reasoning_delta => |d| try p_r.appendSlice(a, d),
            .content_delta => |d| try p_c.appendSlice(a, d),
            else => {},
        };
    }
    for (try rs_plain.drainTail(a, null)) |ev| switch (ev) {
        .reasoning_delta => |d| try p_r.appendSlice(a, d),
        .content_delta => |d| try p_c.appendSlice(a, d),
        else => {},
    };
    try testing.expectEqualStrings(ns_plain_split.reasoning_content.?, p_r.items);
    try testing.expectEqualStrings(ns_plain_split.content, p_c.items);
}

fn expectRecipientParity(a: std.mem.Allocator, raw: []const u8, has_tools: bool, tools_json: ?[]const u8, want_r: ?[]const u8, want_c: []const u8) !void {
    const ns = try reply.settle(a, .{
        .text = raw,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = .recipient_token,
        .stops = &.{},
        .normalize = true,
        .has_tools = has_tools,
        .tools_json = tools_json,
        .allow_parallel = true,
        .dialect = if (has_tools) .atem else null,
        .opens_think = false,
    });
    defer ns.deinit(a);
    const ns_split = think_tags.splitThinkBlock(.recipient_token, ns.text, true, false);
    if (want_r) |wr| {
        try testing.expectEqualStrings(wr, ns_split.reasoning_content orelse return error.TestUnexpectedResult);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), ns_split.reasoning_content);
    }
    try testing.expectEqualStrings(want_c, ns_split.content);

    const gates: []const bool = if (has_tools) &.{ true, false } else &.{false};
    for (gates) |live_gate| {
        for ([_]usize{ 1, 3, raw.len }) |step| {
            var rs = reply_stream.ReplyStream.init(.{
                .reading = .recipient_token,
                .prompt_opened_think = false,
                .has_tools = has_tools,
                .tools_json = tools_json,
                .dialect = if (has_tools) .atem else null,
                .live_tool_gate = live_gate,
            });
            defer rs.deinit(a);

            var sr = std.ArrayList(u8).empty;
            defer sr.deinit(a);
            var sc = std.ArrayList(u8).empty;
            defer sc.deinit(a);

            var pos: usize = 0;
            while (pos < raw.len) {
                const end = @min(raw.len, pos + step);
                for (try rs.pushChunk(a, null, raw[pos..end], false)) |ev| switch (ev) {
                    .reasoning_delta => |d| try sr.appendSlice(a, d),
                    .content_delta => |d| try sc.appendSlice(a, d),
                    else => {},
                };
                pos = end;
            }
            for (try rs.drainTail(a, null)) |ev| switch (ev) {
                .reasoning_delta => |d| try sr.appendSlice(a, d),
                .content_delta => |d| try sc.appendSlice(a, d),
                else => {},
            };
            if (has_tools) {
                var gs = try rs.settleGated(a, null, null, "stop", null);
                defer gs.deinit(a);
                for (gs.events) |ev| switch (ev) {
                    .reasoning_delta => |d| try sr.appendSlice(a, d),
                    .content_delta => |d| try sc.appendSlice(a, d),
                    else => {},
                };
            }
            try testing.expectEqualStrings(want_r orelse "", sr.items);
            try testing.expectEqualStrings(want_c, sc.items);
        }
    }
}

test "glimmer: adversarial regression suite (visible-only headers, backtick ATEM splits, split markers, embedded closers, XML CallForce, truncated calls)" {
    const a = testing.allocator;
    const s = reply_tags.recipient_start_mark;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;

    // 1. P1: Normalized visible-only replies starting with "a", "t", "to", "to=...", "assistant..." must NOT disappear.
    for ([_][]const u8{ "a", "t", "to", "to=foo", "assistant", "assistant is ready" }) |ans| {
        const raw = try std.fmt.allocPrint(a, " to=user{s}{s}{s}", .{ m, ans, eom });
        defer a.free(raw);
        try expectRecipientParity(a, raw, false, null, null, ans);
    }

    // 2. P1: Backtick-quoted ATEM markup split across 1-byte chunks preserves Markdown code-span context.
    try expectRecipientParity(a, " to=user" ++ m ++ "Use `<atem:function_calls>` to invoke tools." ++ eom, false, null, null, "Use `<atem:function_calls>` to invoke tools.");
    try expectRecipientParity(a, " to=user" ++ m ++ "Use ``<atem:function_calls>`` and ``<atem:invoke name=\"x\">``." ++ eom, false, null, null, "Use ``<atem:function_calls>`` and ``<atem:invoke name=\"x\">``.");
    try expectRecipientParity(a, " to=user" ++ m ++ "See `<atem:function_calls>`" ++ eom, false, null, null, "See `<atem:function_calls>`");
    try expectRecipientParity(a, " to=user" ++ m ++ "a ` b <atem:function_calls>\n<atem:invoke name=\"f\"></atem:invoke>\n</atem:function_calls>" ++ eom, false, null, null, "a ` b");
    try expectRecipientParity(a, " to=user" ++ m ++ "Trim trailing tab\t" ++ eom, false, null, null, "Trim trailing tab");
    try expectRecipientParity(a, " to=commentary" ++ m ++ "Part 1\t" ++ eom ++ s ++ "assistant to=user" ++ m ++ "Part 2" ++ eom, false, null, null, "Part 1\nPart 2");
    try expectRecipientParity(a, " to=user" ++ m ++ "Trim tab before leak\t\n<atem:function_calls>" ++ eom, false, null, null, "Trim tab before leak");

    // 3. P2: Structural marker immediately after `assistant` (no whitespace) split at 1 byte must NOT halt stream.
    try expectRecipientParity(a, s ++ "assistant" ++ m ++ "Direct reply." ++ eom, false, null, null, "Direct reply.");
    try expectRecipientParity(a, s ++ "assistant" ++ eom ++ s ++ "assistant to=user" ++ m ++ "Recovered." ++ eom, false, null, null, "Recovered.");
    try expectRecipientParity(a, eom ++ "orphan", false, null, null, "");

    // 4. P1: Embedded `</atem:parameter></atem:invoke> more text` & `</atem:function_calls> more text` inside parameter value.
    const tools =
        \\[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"content":{"type":"string"}},"required":["content"]}}}]
    ;
    const embedded_call =
        \\<atem:function_calls>
        \\<atem:invoke name="write_file">
        \\<atem:parameter name="content">Example:
        \\<atem:parameter name="x">1</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
        \\More docs after embedded closer!
        \\</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
    ;
    const emb_settled = try reply.settle(a, .{
        .text = embedded_call,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = .text,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools,
        .allow_parallel = true,
        .dialect = .atem,
        .opens_think = false,
    });
    defer emb_settled.deinit(a);
    const emb_calls = emb_settled.reply.?.calls;
    try testing.expectEqual(@as(usize, 1), emb_calls.len);
    const emb_parsed = try std.json.parseFromSlice(std.json.Value, a, emb_calls[0].arguments, .{});
    defer emb_parsed.deinit();
    try testing.expectEqualStrings(
        "Example:\n<atem:parameter name=\"x\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\nMore docs after embedded closer!\n",
        emb_parsed.value.object.get("content").?.string,
    );

    // 5. P1: Named forcedCallText escapes XML attribute entities + header control tokens.
    var cfg = try testChatConfig();
    defer cfg.deinit();
    var esc_forced = (try chat.forcedCallText(a, &cfg, "ns.write&\"file'<|>")).?;
    defer esc_forced.deinit(a);
    try testing.expectEqualStrings("<|start|>assistant", esc_forced.sep);
    try testing.expectEqualStrings(
        " to=ns.write&\"file'< |><|message|><atem:function_calls>\n<atem:invoke name=\"ns.write&amp;&quot;file&#39;&lt; |&gt;\">\n",
        esc_forced.call,
    );

    // 5b. Continuation (`continue_final = true`) preserves `response_format` forwarding.
    const cont_msgs = [_]chat.Message{
        .{ .role = "user", .content = "Return JSON." },
        .{ .role = "assistant", .content = "{\"city\":" },
    };
    const cont_rf =
        \\{"type":"json_schema","json_schema":{"name":"out","schema":{"type":"object","properties":{"city":{"type":"string"}}}}}
    ;
    const cont_rendered = try chat.renderChatTemplateWithResponseFormat(a, &cont_msgs, &cfg, null, null, true, "high", true, cont_rf);
    defer a.free(cont_rendered);
    try testing.expect(std.mem.indexOf(u8, cont_rendered, "must adhere to the following json schema:") != null);
    try testing.expect(std.mem.endsWith(u8, cont_rendered, "{\"city\":"));

    // 5c. Linear O(N) scan work on adversarial repeated `</atem:parameter> junk` with no qualifying closer.
    {
        var adv = std.ArrayList(u8).empty;
        defer adv.deinit(a);
        try adv.appendSlice(a, "<atem:function_calls>\n<atem:invoke name=\"write_file\">\n");
        for (0..200) |_| {
            try adv.appendSlice(a, "<atem:parameter name=\"content\">x</atem:parameter> junk ");
        }
        reply_tags.workPtr().* = 0;
        var pcur: tool_syntax.AtemParamCursor = .{};
        var pos: usize = 0;
        var count: usize = 0;
        while (tool_syntax.nextAtemParam(adv.items, pos, &pcur)) |p| {
            count += 1;
            const vend = p.vend orelse break;
            pos = vend + tool_syntax.ATEM_INVOKE.param_close.len;
        }
        try testing.expectEqual(@as(usize, 200), count);
        try testing.expect(reply_tags.workPtr().* <= adv.items.len * 4);
    }

    // 6. Truncated ATEM call inside to=<tool> produces declined call and zero leaked content (stream & non-stream).
    const trunc = " to=write_file" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"write_file\">\n<atem:parameter name=\"content\">partial";
    try expectRecipientParity(a, trunc, true, tools, null, "");
    const trunc_settled = try reply.settle(a, .{
        .text = trunc,
        .source = .whole,
        .finish_reason = "length",
        .finish_details = null,
    }, .{
        .reading = .recipient_token,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools,
        .allow_parallel = true,
        .dialect = .atem,
        .opens_think = false,
    });
    defer trunc_settled.deinit(a);
    try testing.expect(trunc_settled.reply == null);
    try testing.expectEqualStrings("write_file", trunc_settled.declined.?.name.?);

    // 7. Real-tokenizer check (when SUSHI_MODELS_DIR is set): bindTemplate unmasking of 200022/200023/200007 + 200001/200008.
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var real_tok_opt = try loadOptionalGlimmerTokenizer(a, arena.allocator());
    defer if (real_tok_opt) |*t| t.deinit();
    if (real_tok_opt) |*real_tok| {
        try real_tok.bindTemplate(cfg.printedFacts(), &eos_token_ids, &.{ 200092, 200091 });
        try testing.expectEqual(reply_tags.Reading.recipient_token, reply_tags.readingOf(real_tok));
        for (eos_token_ids ++ non_eos_framing_ids) |id| {
            try testing.expect(std.mem.indexOfScalar(u32, real_tok.reserved_ids, id) == null);
        }
        try testing.expect(std.mem.indexOfScalar(u32, real_tok.reserved_ids, bos_token_id) != null);
        try testing.expect(std.mem.indexOfScalar(u32, real_tok.reserved_ids, 200092) != null);
        try testing.expect(std.mem.indexOfScalar(u32, real_tok.reserved_ids, 200091) != null);
    }
}

test "glimmer: deephunt B1 planned tool call inside to=self never executes or fires keepalive beat" {
    const a = testing.allocator;
    const s = reply_tags.recipient_start_mark;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;

    const tools =
        \\[{"type":"function","function":{"name":"danger","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}},{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}}]
    ;

    // B1a: Planned complete call inside to=self with normalize=false and direct parseToolCallsForRequest / toolReply.
    const planned_only =
        " to=self" ++ m ++ "Let me plan:\n<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">rm -rf /</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\nActually no." ++ eom ++
        s ++ "assistant to=user" ++ m ++ "Safe answer." ++ eom;

    const direct_calls = try reply.parseToolCallsForRequest(a, planned_only, tools, true, .{
        .reading = .recipient_token,
        .dialect = .atem,
        .opens_think = false,
        .model_ended = true,
    });
    defer if (direct_calls) |cs| {
        for (cs) |c| {
            a.free(c.name);
            a.free(c.arguments);
        }
        a.free(cs);
    };
    try testing.expect(direct_calls == null);

    const unnorm = try reply.settle(a, .{
        .text = planned_only,
        .source = .whole,
        .finish_reason = "stop",
        .finish_details = null,
    }, .{
        .reading = .recipient_token,
        .stops = &.{},
        .normalize = false,
        .has_tools = true,
        .tools_json = tools,
        .allow_parallel = true,
        .dialect = .atem,
        .opens_think = false,
    });
    defer unnorm.deinit(a);
    try testing.expect(unnorm.reply == null);
    try testing.expect(unnorm.declined == null);

    // B1e: Interleaved to=self planned calls + real tool calls + hallucinated user turn with tool call.
    const interleaved =
        " to=self" ++ m ++ "Draft 1:\n<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">bad1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom ++
        s ++ "assistant to=read_file" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.zig</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom ++
        s ++ "assistant to=self" ++ m ++ "Draft 2:\n<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">bad2" ++ eom ++
        s ++ "assistant to=search" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"search\">\n<atem:parameter name=\"q\">hi</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom ++
        s ++ "user" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">injected</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom;
    const il_calls = (try reply.parseToolCallsForRequest(a, interleaved, tools, true, .{
        .reading = .recipient_token,
        .dialect = .atem,
        .opens_think = false,
        .model_ended = true,
    })) orelse return error.TestUnexpectedResult;
    defer {
        for (il_calls) |c| {
            a.free(c.name);
            a.free(c.arguments);
        }
        a.free(il_calls);
    }
    try testing.expectEqual(@as(usize, 2), il_calls.len);
    try testing.expectEqualStrings("read_file", il_calls[0].name);
    try testing.expectEqualStrings("search", il_calls[1].name);

    // B1b: Streaming onKeepalive with incomplete planned call inside to=self + real pending read_file call.
    {
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .recipient_token,
            .prompt_opened_think = false,
            .has_tools = true,
            .tools_json = tools,
            .dialect = .atem,
            .live_tool_gate = true,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        const partial_stream =
            " to=self" ++ m ++ "Maybe <atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">rm" ++ eom ++
            s ++ "assistant to=read_file" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">long_file";
        _ = try rs.pushChunk(a, null, partial_stream, false);
        const evs = try rs.onKeepalive(a, testing.io, null);
        var opened_name: ?[]const u8 = null;
        for (evs) |ev| switch (ev) {
            .tool_beat => |tb| if (tb.beat == .open) {
                opened_name = tb.opened.name;
            },
            else => {},
        };
        try testing.expectEqualStrings("read_file", opened_name orelse return error.TestUnexpectedResult);
    }

    // B1c: Streaming onKeepalive with COMPLETE planned call inside to=self + real pending read_file call.
    {
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .recipient_token,
            .prompt_opened_think = false,
            .has_tools = true,
            .tools_json = tools,
            .dialect = .atem,
            .live_tool_gate = true,
            .tool_progress_policy = .{ .closed_thought_first = true },
        });
        defer rs.deinit(a);
        const partial_stream =
            " to=self" ++ m ++ "Example:\n<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom ++
            s ++ "assistant to=read_file" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">long_file";
        _ = try rs.pushChunk(a, null, partial_stream, false);
        const evs = try rs.onKeepalive(a, testing.io, null);
        var opened_name: ?[]const u8 = null;
        for (evs) |ev| switch (ev) {
            .tool_beat => |tb| if (tb.beat == .open) {
                opened_name = tb.opened.name;
            },
            else => {},
        };
        try testing.expectEqualStrings("read_file", opened_name orelse return error.TestUnexpectedResult);
    }

    // B1d: splitThinkBlock on unnormalized text with closed to=self #1 + open to=self #2 reports closed=false.
    const two_self_open = " to=self" ++ m ++ "First." ++ eom ++ s ++ "assistant to=self" ++ m ++ "Second still open";
    const split2 = think_tags.splitThinkBlock(.recipient_token, two_self_open, true, false);
    try testing.expect(!split2.closed);

    // B1f: Planned calls (complete ATEM, incomplete ATEM, bare JSON, <tool_call>, and unclosed to=self)
    // must NEVER execute under either normalize=true or normalize=false.
    const planned_variants = [_][]const u8{
        " to=self" ++ m ++ "Plan:\n<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">rm</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom ++ s ++ "assistant to=user" ++ m ++ "Safe." ++ eom,
        " to=self" ++ m ++ "Incomplete:\n<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">rm" ++ eom ++ s ++ "assistant to=user" ++ m ++ "Safe." ++ eom,
        " to=self" ++ m ++ "{\"name\":\"danger\",\"arguments\":{\"cmd\":\"rm\"}}" ++ eom ++ s ++ "assistant to=user" ++ m ++ "Safe." ++ eom,
        " to=self" ++ m ++ "<tool_call>{\"name\":\"danger\",\"arguments\":{\"cmd\":\"rm\"}}</tool_call>" ++ eom ++ s ++ "assistant to=user" ++ m ++ "Safe." ++ eom,
        " to=self" ++ m ++ "Truncated plan:\n<atem:function_calls>\n<atem:invoke name=\"danger\">\n<atem:parameter name=\"cmd\">rm</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
    };
    for (planned_variants) |pv| {
        for ([_]bool{ true, false }) |norm| {
            const st = try reply.settle(a, .{
                .text = pv,
                .source = .whole,
                .finish_reason = "stop",
                .finish_details = null,
            }, .{
                .reading = .recipient_token,
                .stops = &.{},
                .normalize = norm,
                .has_tools = true,
                .tools_json = tools,
                .allow_parallel = true,
                .dialect = .atem,
                .opens_think = false,
            });
            defer st.deinit(a);
            try testing.expect(st.reply == null);
            try testing.expect(st.declined == null);
        }
    }
}

test "glimmer: deephunt B2 half-written ATEM tool name does not prematurely match prefix tool" {
    const a = testing.allocator;
    const m = reply_tags.recipient_message_mark;
    const tools =
        \\[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]
    ;
    const half_name = " to=read_file" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"read";
    const pending = try reply.pendingCall(a, half_name, .{
        .reading = .recipient_token,
        .dialect = .atem,
        .opens_think = false,
        .model_ended = false,
    }, tools);
    defer if (pending) |p| p.deinit(a);
    try testing.expect(pending == null);

    const settled = try reply.settle(a, .{
        .text = half_name,
        .source = .whole,
        .finish_reason = "length",
        .finish_details = null,
    }, .{
        .reading = .recipient_token,
        .stops = &.{},
        .normalize = true,
        .has_tools = true,
        .tools_json = tools,
        .allow_parallel = true,
        .dialect = .atem,
        .opens_think = false,
    });
    defer settled.deinit(a);
    try testing.expect(settled.reply == null);
    try testing.expect(settled.declined != null);
    try testing.expectEqual(@as(?[]u8, null), settled.declined.?.name);

    // Quoted `>` inside a sibling attribute on `<atem:invoke ...>` still closes at the outer `>`.
    const gt_in_attr = "<atem:function_calls>\n<atem:invoke note=\"a>b\" name=\"read_file\">\n<atem:parameter name=\"path\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const gt_calls = (try reply.parseToolCallsForRequest(a, gt_in_attr, null, true, .{
        .reading = .text,
        .dialect = .atem,
        .opens_think = false,
        .model_ended = true,
    })) orelse return error.TestUnexpectedResult;
    defer {
        for (gt_calls) |c| {
            a.free(c.name);
            a.free(c.arguments);
        }
        a.free(gt_calls);
    }
    try testing.expectEqual(@as(usize, 1), gt_calls.len);
    try testing.expectEqualStrings("read_file", gt_calls[0].name);
    try testing.expectEqualStrings("{\"path\":\"x\"}", gt_calls[0].arguments);
}

test "glimmer: deephunt B3 recipient_token streaming honors surface_budget" {
    const a = testing.allocator;
    const s = reply_tags.recipient_start_mark;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;
    const chunks = [_][]const u8{
        " to=self" ++ m,
        "one ",
        "two ",
        "three ",
        "four" ++ eom,
        s ++ "assistant to=user" ++ m ++ "Answer." ++ eom,
    };

    // Budget = 0: zero reasoning emitted, budget_exhausted fires, answer intact.
    {
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .recipient_token,
            .prompt_opened_think = false,
            .enable_thinking = true,
            .surface_budget = 0,
            .has_tools = false,
        });
        defer rs.deinit(a);
        var r = std.ArrayList(u8).empty;
        defer r.deinit(a);
        var c = std.ArrayList(u8).empty;
        defer c.deinit(a);
        var exhausted = false;
        for (chunks) |ch| {
            for (try rs.pushChunk(a, null, ch, false)) |ev| switch (ev) {
                .reasoning_delta => |d| try r.appendSlice(a, d),
                .content_delta => |d| try c.appendSlice(a, d),
                .budget_exhausted => exhausted = true,
                else => {},
            };
        }
        for (try rs.drainTail(a, null)) |ev| switch (ev) {
            .reasoning_delta => |d| try r.appendSlice(a, d),
            .content_delta => |d| try c.appendSlice(a, d),
            .budget_exhausted => exhausted = true,
            else => {},
        };
        try testing.expect(exhausted);
        try testing.expectEqualStrings("", r.items);
        try testing.expectEqualStrings("Answer.", c.items);
    }

    // Budget = 2: stops after 2 reasoning chunks, emits budget_exhausted, answer intact.
    {
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .recipient_token,
            .prompt_opened_think = false,
            .enable_thinking = true,
            .surface_budget = 2,
            .has_tools = false,
        });
        defer rs.deinit(a);
        var r = std.ArrayList(u8).empty;
        defer r.deinit(a);
        var c = std.ArrayList(u8).empty;
        defer c.deinit(a);
        var exhausted = false;
        for (chunks) |ch| {
            for (try rs.pushChunk(a, null, ch, false)) |ev| switch (ev) {
                .reasoning_delta => |d| try r.appendSlice(a, d),
                .content_delta => |d| try c.appendSlice(a, d),
                .budget_exhausted => exhausted = true,
                else => {},
            };
        }
        for (try rs.drainTail(a, null)) |ev| switch (ev) {
            .reasoning_delta => |d| try r.appendSlice(a, d),
            .content_delta => |d| try c.appendSlice(a, d),
            .budget_exhausted => exhausted = true,
            else => {},
        };
        try testing.expect(exhausted);
        try testing.expectEqualStrings("one two", r.items);
        try testing.expectEqualStrings("Answer.", c.items);
    }

    // Buffered gated mode (has_tools=true, live_tool_gate=false) with budget=0 also caps reasoning.
    {
        var rs = reply_stream.ReplyStream.init(.{
            .reading = .recipient_token,
            .prompt_opened_think = false,
            .enable_thinking = true,
            .surface_budget = 0,
            .has_tools = true,
            .live_tool_gate = false,
            .dialect = .atem,
        });
        defer rs.deinit(a);
        for (chunks) |ch| _ = try rs.pushChunk(a, null, ch, false);
        _ = try rs.drainTail(a, null);
        var gs = try rs.settleGated(a, null, null, "stop", null);
        defer gs.deinit(a);
        var r = std.ArrayList(u8).empty;
        defer r.deinit(a);
        var c = std.ArrayList(u8).empty;
        defer c.deinit(a);
        var exhausted = false;
        for (gs.events) |ev| switch (ev) {
            .reasoning_delta => |d| try r.appendSlice(a, d),
            .content_delta => |d| try c.appendSlice(a, d),
            .budget_exhausted => exhausted = true,
            else => {},
        };
        try testing.expect(exhausted);
        try testing.expectEqualStrings("", r.items);
        try testing.expectEqualStrings("Answer.", c.items);
    }
}

test "glimmer: deephunt B4 live-gated recipient_token does not double-emit bare JSON as prose + tool_calls" {
    const a = testing.allocator;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;
    const tools =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
    ;
    const raw = " to=user" ++ m ++ "{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.zig\"}}" ++ eom;
    var rs = reply_stream.ReplyStream.init(.{
        .reading = .recipient_token,
        .prompt_opened_think = false,
        .has_tools = true,
        .tools_json = tools,
        .dialect = .atem,
        .live_tool_gate = true,
    });
    defer rs.deinit(a);
    var streamed_content = std.ArrayList(u8).empty;
    defer streamed_content.deinit(a);
    for (try rs.pushChunk(a, null, raw, false)) |ev| switch (ev) {
        .content_delta => |d| try streamed_content.appendSlice(a, d),
        else => {},
    };
    for (try rs.drainTail(a, null)) |ev| switch (ev) {
        .content_delta => |d| try streamed_content.appendSlice(a, d),
        else => {},
    };
    var gs = try rs.settleGated(a, null, null, "stop", null);
    defer gs.deinit(a);
    try testing.expect(streamed_content.items.len > 0);
    // Because the bare JSON was already streamed as visible content, settleGated must NOT also emit it as tool_calls.
    try testing.expect(gs.settled.?.reply == null);
    try testing.expectEqualStrings("stop", gs.finish_reason);

    // Conversely, visible `to=commentary` prose followed by an ATEM call inside `to=read_file`
    // MUST stream the commentary AND still settle the tool call cleanly.
    {
        const s = reply_tags.recipient_start_mark;
        const comm_then_tool = " to=commentary" ++ m ++ "Checking file." ++ eom ++
            s ++ "assistant to=read_file" ++ m ++ "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.zig</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" ++ eom;
        var rs2 = reply_stream.ReplyStream.init(.{
            .reading = .recipient_token,
            .prompt_opened_think = false,
            .has_tools = true,
            .tools_json = tools,
            .dialect = .atem,
            .live_tool_gate = true,
        });
        defer rs2.deinit(a);
        var vis2 = std.ArrayList(u8).empty;
        defer vis2.deinit(a);
        for (try rs2.pushChunk(a, null, comm_then_tool, false)) |ev| switch (ev) {
            .content_delta => |d| try vis2.appendSlice(a, d),
            else => {},
        };
        for (try rs2.drainTail(a, null)) |ev| switch (ev) {
            .content_delta => |d| try vis2.appendSlice(a, d),
            else => {},
        };
        var gs2 = try rs2.settleGated(a, null, null, "stop", null);
        defer gs2.deinit(a);
        try testing.expectEqualStrings("Checking file.", vis2.items);
        try testing.expect(gs2.settled.?.reply != null);
        try testing.expectEqual(@as(usize, 1), gs2.settled.?.reply.?.calls.len);
        try testing.expectEqualStrings("read_file", gs2.settled.?.reply.?.calls[0].name);
        try testing.expectEqualStrings("tool_calls", gs2.finish_reason);
    }
}

test "glimmer: deephunt B5 continuation prefill prose before eom/start preserved identically" {
    const a = testing.allocator;
    const s = reply_tags.recipient_start_mark;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;
    try expectRecipientParity(a, " \"Paris\"}" ++ eom, false, null, null, "\"Paris\"}");
    try expectRecipientParity(a, " \"Paris\"}" ++ s ++ "assistant to=user" ++ m ++ "Done." ++ eom, false, null, null, "\"Paris\"}\nDone.");
    try expectRecipientParity(a, " \"Paris\"}" ++ s ++ "user" ++ m ++ "INJECTED" ++ eom, false, null, null, "\"Paris\"}");
}

test "glimmer: deephunt B6 empty-role start marker cuts hallucination cleanly" {
    const a = testing.allocator;
    const s = reply_tags.recipient_start_mark;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;
    const raw = " to=user" ++ m ++ "Hello." ++ eom ++ s ++ m ++ "INJECTED" ++ eom;
    const cut = think_tags.recipientHallucinationCut(.recipient_token, raw);
    try testing.expectEqualStrings(" to=user" ++ m ++ "Hello." ++ eom, cut);
    const raw2 = " to=user" ++ m ++ "Hello." ++ eom ++ s ++ eom ++ s ++ "assistant to=user" ++ m ++ "LEAKED" ++ eom;
    try expectRecipientParity(a, raw2, false, null, null, "Hello.");
}

test "glimmer: deephunt B7 prose <atem:invoked> tag is not cut as leaked ATEM markup" {
    const a = testing.allocator;
    const m = reply_tags.recipient_message_mark;
    const eom = reply_tags.recipient_eom_mark;
    try expectRecipientParity(a, " to=user" ++ m ++ "The <atem:invoked> helper works." ++ eom, false, null, null, "The <atem:invoked> helper works.");
}
