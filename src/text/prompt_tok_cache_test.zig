const std = @import("std");
const tokenizer_mod = @import("tokenizer.zig");
const prompt_tok_cache_mod = @import("prompt_tok_cache.zig");
const template_value = @import("../template/value.zig");
const chat_mod = @import("../chat.zig");

const testing = std.testing;
const Tokenizer = tokenizer_mod.Tokenizer;
const Run = template_value.Run;
const Str = template_value.Str;

/// Builds a compact byte-level BPE tokenizer JSON covering all 256 single bytes plus
/// realistic multi-byte merges and custom added special tokens (ChatML, fullwidth bars,
/// thinking/tool markers, and overlapping prefix specials).
fn buildTestTokenizerJson(allocator: std.mem.Allocator, enable_nfc: bool) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{");
    if (enable_nfc) {
        try out.appendSlice(allocator, "\"normalizer\":{\"type\":\"NFC\"},");
    }
    try out.appendSlice(allocator, "\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false},");
    try out.appendSlice(allocator, "\"added_tokens\":[");
    const specials = [_]struct { id: u32, content: []const u8, special: bool }{
        .{ .id = 300, .content = "<bos>", .special = true },
        .{ .id = 301, .content = "<|im_start|>", .special = true },
        .{ .id = 302, .content = "<|im_end|>", .special = true },
        .{ .id = 303, .content = "<think>", .special = false },
        .{ .id = 304, .content = "</think>", .special = false },
        .{ .id = 305, .content = "<tool_call>", .special = false },
        .{ .id = 306, .content = "</tool_call>", .special = false },
        .{ .id = 307, .content = "<\xef\xbd\x9cUser\xef\xbd\x9c>", .special = true },
        .{ .id = 308, .content = "<\xef\xbd\x9cAssistant\xef\xbd\x9c>", .special = true },
        .{ .id = 309, .content = "<\xef\xbd\x9cend\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>", .special = true },
        .{ .id = 310, .content = "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c>", .special = true },
        // Overlapping prefix specials to test longest-match crossing-boundary safety.
        .{ .id = 311, .content = "<s>", .special = true },
        .{ .id = 312, .content = "<s>_ext", .special = true },
        .{ .id = 313, .content = "<t>", .special = true },
        .{ .id = 314, .content = "<tag_long>", .special = true },
    };
    for (specials, 0..) |sp, idx| {
        if (idx > 0) try out.append(allocator, ',');
        const line = try std.fmt.allocPrint(allocator, "{{\"id\":{d},\"content\":\"{s}\",\"special\":{s}}}", .{
            sp.id,
            sp.content,
            if (sp.special) "true" else "false",
        });
        defer allocator.free(line);
        try out.appendSlice(allocator, line);
    }
    try out.appendSlice(allocator, "],\"model\":{\"type\":\"BPE\",\"vocab\":{");

    // Populate all 256 byte-to-unicode single-byte tokens (ids 0..255).
    const b2u = buildBytesToUnicodeLocal();
    for (0..256) |b| {
        if (b > 0) try out.append(allocator, ',');
        try out.append(allocator, '"');
        try appendJsonEscapedCp(allocator, &out, b2u[b]);
        const tail = try std.fmt.allocPrint(allocator, "\":{d}", .{b});
        defer allocator.free(tail);
        try out.appendSlice(allocator, tail);
    }

    // Add merged multi-byte tokens (ids 256..265) including UTF-8 "é" (0xC3 0xA9) and common English pairs.
    const merges = [_]struct { id: u32, l: []const u8, r: []const u8 }{
        .{ .id = 256, .l = "h", .r = "e" },
        .{ .id = 257, .l = "he", .r = "l" },
        .{ .id = 258, .l = "hel", .r = "l" },
        .{ .id = 259, .l = "hell", .r = "o" },
        .{ .id = 260, .l = "u", .r = "s" },
        .{ .id = 261, .l = "us", .r = "e" },
        .{ .id = 262, .l = "use", .r = "r" },
        .{ .id = 263, .l = "a", .r = "s" },
        .{ .id = 264, .l = "\xc3\x83", .r = "\xc2\xa9" }, // byte-level UTF-8 for 0xC3 0xA9 ("é")
        .{ .id = 265, .l = "\xc4\xa0", .r = "t" }, // " t" (0x20 -> U+0120 -> C4 A0)
    };
    for (merges) |m| {
        const entry = try std.fmt.allocPrint(allocator, ",\"{s}{s}\":{d}", .{ m.l, m.r, m.id });
        defer allocator.free(entry);
        try out.appendSlice(allocator, entry);
    }
    try out.appendSlice(allocator, "},\"merges\":[");
    for (merges, 0..) |m, idx| {
        if (idx > 0) try out.append(allocator, ',');
        const entry = try std.fmt.allocPrint(allocator, "[\"{s}\",\"{s}\"]", .{ m.l, m.r });
        defer allocator.free(entry);
        try out.appendSlice(allocator, entry);
    }
    try out.appendSlice(allocator, "]}}");
    return out.toOwnedSlice(allocator);
}

fn buildTekkenJson(allocator: std.mem.Allocator) ![]u8 {
    const tekken_mod = @import("tokenizer_tekken.zig");
    const specials = [_]struct { str: []const u8, control: bool }{
        .{ .str = "<unk>", .control = true },
        .{ .str = "<s>", .control = true },
        .{ .str = "</s>", .control = true },
        .{ .str = "[INST]", .control = true },
        .{ .str = "[/INST]", .control = true },
        .{ .str = "[AVAILABLE_TOOLS]", .control = true },
        .{ .str = "[/AVAILABLE_TOOLS]", .control = true },
        .{ .str = "[TOOL_RESULTS]", .control = true },
        .{ .str = "[/TOOL_RESULTS]", .control = true },
        .{ .str = "[TOOL_CALLS]", .control = false },
        .{ .str = "[IMG]", .control = true },
        .{ .str = "[SYSTEM_PROMPT]", .control = true },
        .{ .str = "[/SYSTEM_PROMPT]", .control = true },
        .{ .str = "[ARGS]", .control = true },
        .{ .str = "[CALL_ID]", .control = true },
        .{ .str = "[THINK]", .control = false },
        .{ .str = "[/THINK]", .control = false },
        .{ .str = "<SPECIAL_20>", .control = true },
        .{ .str = "<s>_ext", .control = true },
    };
    const extra_vocab = [_][]const u8{ "he", "hel", "hell", "hello", "_ext", "[T" };
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const head = try std.fmt.allocPrint(allocator, "{{\"config\":{{\"version\":\"v15\",\"default_vocab_size\":{d},\"default_num_special_tokens\":{d},\"pattern\":\"", .{ specials.len + 256 + extra_vocab.len, specials.len });
    defer allocator.free(head);
    try out.appendSlice(allocator, head);
    for (tekken_mod.pattern) |ch| {
        if (ch == '\\' or ch == '"') try out.append(allocator, '\\');
        try out.append(allocator, ch);
    }
    try out.appendSlice(allocator, "\"},\"special_tokens\":[");
    for (specials, 0..) |s, i| {
        if (i > 0) try out.append(allocator, ',');
        const row = try std.fmt.allocPrint(allocator, "{{\"rank\":{d},\"token_str\":\"{s}\",\"is_control\":{s}}}", .{ i, s.str, if (s.control) "true" else "false" });
        defer allocator.free(row);
        try out.appendSlice(allocator, row);
    }
    try out.appendSlice(allocator, "],\"vocab\":[");
    const encoder = std.base64.standard.Encoder;
    var b64_buf: [16]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try out.append(allocator, ',');
        const one = [1]u8{@intCast(b)};
        const enc = encoder.encode(&b64_buf, &one);
        const row = try std.fmt.allocPrint(allocator, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, enc });
        defer allocator.free(row);
        try out.appendSlice(allocator, row);
    }
    for (extra_vocab, 0..) |tok_bytes, idx| {
        const enc = encoder.encode(&b64_buf, tok_bytes);
        const row = try std.fmt.allocPrint(allocator, ",{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ 256 + idx, enc });
        defer allocator.free(row);
        try out.appendSlice(allocator, row);
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

fn loadTekkenTokenizerFromJson(a: std.mem.Allocator, json: []const u8) !Tokenizer {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "tekken.json", .data = json });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    return tokenizer_mod.loadTokenizer(testing.io, a, path_buf[0..dir_len]);
}

fn buildBytesToUnicodeLocal() [256]u21 {
    var table: [256]u21 = @splat(0);
    var mapped: [256]bool = @splat(false);
    for (33..127) |b| {
        table[b] = @intCast(b);
        mapped[b] = true;
    }
    for (161..173) |b| {
        table[b] = @intCast(b);
        mapped[b] = true;
    }
    for (174..256) |b| {
        table[b] = @intCast(b);
        mapped[b] = true;
    }
    var n: u21 = 0;
    for (0..256) |b| {
        if (!mapped[b]) {
            table[b] = 256 + n;
            n += 1;
        }
    }
    return table;
}

fn appendJsonEscapedCp(allocator: std.mem.Allocator, out: *std.ArrayList(u8), cp: u21) !void {
    switch (cp) {
        '"' => try out.appendSlice(allocator, "\\\""),
        '\\' => try out.appendSlice(allocator, "\\\\"),
        else => {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
            try out.appendSlice(allocator, buf[0..n]);
        },
    }
}

fn expectParity(cached: *const Tokenizer, ref: *const Tokenizer, text: Str) !void {
    const a = testing.allocator;
    const got = try cached.encodeSpans(a, text);
    defer a.free(got);
    const want = try ref.encodeSpans(a, text);
    defer a.free(want);
    try testing.expectEqualSlices(u32, want, got);
}

test "prompt_tok_cache: ChatML multi-turn growth achieves bit-exact parity and reuses prefix" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .capacity = 8,
        .max_entry_bytes = 1 << 20,
        .max_total_bytes = 4 << 20,
        .min_prompt_bytes = 64,
        .min_reuse_bytes = 32,
    });

    var prompt = std.ArrayList(u8).empty;
    defer prompt.deinit(a);
    var runs = std.ArrayList(Run).empty;
    defer runs.deinit(a);

    // System turn
    try prompt.appendSlice(a, "<|im_start|>system\n");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
    try prompt.appendSlice(a, "You are a helpful coding assistant working on a large repository with strict tests.");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .input });
    try prompt.appendSlice(a, "<|im_end|>\n");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .template });

    for (0..8) |turn| {
        try prompt.appendSlice(a, "<|im_start|>user\n");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
        const user_msg = try std.fmt.allocPrint(a, "Turn {d}: inspect file_{d}.zig and verify hello user output with unicode \xc3\xa9 and symbols!", .{ turn, turn });
        defer a.free(user_msg);
        try prompt.appendSlice(a, user_msg);
        try runs.append(a, .{ .end = prompt.items.len, .origin = .input });
        try prompt.appendSlice(a, "<|im_end|>\n<|im_start|>assistant\n");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });

        try expectParity(&cached, &ref, .{ .bytes = prompt.items, .origin = .input, .runs = runs.items });

        // Append assistant reply + tool call for next turn
        const reply = try std.fmt.allocPrint(a, "<think>reasoning step {d} about hello user</think>\n<tool_call>{{\"name\":\"read\",\"turn\":{d}}}</tool_call>", .{ turn, turn });
        defer a.free(reply);
        try prompt.appendSlice(a, reply);
        try runs.append(a, .{ .end = prompt.items.len, .origin = .assistant });
        try prompt.appendSlice(a, "<|im_end|>\n");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
    }

    const st = cached.prompt_tok_cache.?.statsSnapshot();
    try testing.expectEqual(@as(u64, 1), st.misses);
    try testing.expectEqual(@as(u64, 7), st.prefix_hits);
    try testing.expectEqual(@as(u64, 7), st.in_place_updates);
    try testing.expectEqual(@as(usize, 1), st.entries);
    try testing.expect(st.reused_tokens > st.encoded_suffix_tokens);
}

test "prompt_tok_cache: fullwidth-bar special tokens with whitespace and UTF-8 after specials" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 32,
        .min_reuse_bytes = 16,
    });

    const t1 = "<bos><\xef\xbd\x9cUser\xef\xbd\x9c>   \n\t  hello user \xe4\xb8\xad\xe6\x96\x87\xc3\xa9<\xef\xbd\x9cAssistant\xef\xbd\x9c>";
    const t2 = t1 ++ "  \n<think>plan</think><\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c>call()<\xef\xbd\x9cend\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c><\xef\xbd\x9cUser\xef\xbd\x9c>\n\nfollow up<\xef\xbd\x9cAssistant\xef\xbd\x9c>";
    const t3 = t2 ++ "\t\r\n  final answer with \xf0\x9f\x9a\x80 rocket";

    try expectParity(&cached, &ref, .{ .bytes = t1 });
    try expectParity(&cached, &ref, .{ .bytes = t2 });
    try expectParity(&cached, &ref, .{ .bytes = t3 });
    // Exact re-encode of t3 hits exact path.
    try expectParity(&cached, &ref, .{ .bytes = t3 });

    const st = cached.prompt_tok_cache.?.statsSnapshot();
    try testing.expectEqual(@as(u64, 2), st.prefix_hits);
    try testing.expectEqual(@as(u64, 1), st.exact_hits);
}

test "prompt_tok_cache: edited earlier turn and shorter prefix fallback stay bit-exact" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 32,
        .min_reuse_bytes = 16,
    });

    const p_base = "<|im_start|>system\nSystem prompt instructions that are long enough to cache.<|im_end|>\n";
    const p_t1 = p_base ++ "<|im_start|>user\nOriginal turn one message.<|im_end|>\n<|im_start|>assistant\nFirst answer.<|im_end|>\n";
    const p_t2 = p_t1 ++ "<|im_start|>user\nSecond question.<|im_end|>\n<|im_start|>assistant\n";

    try expectParity(&cached, &ref, .{ .bytes = p_t2 });

    // Edit Turn 1 in the middle: must still reuse system prompt up to <|im_end|> and re-encode edited suffix cleanly.
    const p_edited = p_base ++ "<|im_start|>user\nEDITED turn one message!<|im_end|>\n<|im_start|>assistant\n";
    try expectParity(&cached, &ref, .{ .bytes = p_edited });

    // Edit byte 0 completely: must miss cleanly and produce exact output.
    const p_total_diff = "<bos>completely different prefix without matching head at all <|im_start|>user\nhi<|im_end|>";
    try expectParity(&cached, &ref, .{ .bytes = p_total_diff });

    // Shorter prefix ending right on a special token (`p_base` without trailing '\n').
    const p_exact_boundary = "<|im_start|>system\nSystem prompt instructions that are long enough to cache.<|im_end|>";
    try expectParity(&cached, &ref, .{ .bytes = p_exact_boundary });

    // Shorter prefix ending mid-text after a special token.
    const p_shorter_mid = p_base ++ "<|im_start|>user\nOriginal";
    try expectParity(&cached, &ref, .{ .bytes = p_shorter_mid });
}

test "prompt_tok_cache: overlapping prefix specials crossing LCP never split unsafely" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });

    // Previous prompt matches "<s>" (id 311) followed by "hello".
    const prev = "<|im_start|>prefix text before boundary<|im_end|><s>hello world";
    // New prompt extends "<s>" into "<s>_ext" (id 312)! LCP ends right after "<s>".
    // Splitting after "<s>" would emit [311, "_ext", ...] instead of [312, ...] — MUST NOT happen!
    const next = "<|im_start|>prefix text before boundary<|im_end|><s>_ext world";

    try expectParity(&cached, &ref, .{ .bytes = prev });
    try expectParity(&cached, &ref, .{ .bytes = next });

    // Verify the cached result actually contains 312 (<s>_ext) and NOT 311 (<s>).
    const got = try cached.encode(a, next);
    defer a.free(got);
    try testing.expect(std.mem.indexOfScalar(u32, got, 312) != null);
    try testing.expect(std.mem.indexOfScalar(u32, got, 311) == null);

    // Also test a prompt where the ONLY boundary is "<s>" (no earlier safe boundary -> must fall back to full encode).
    const prev2 = "plain text prefix without any earlier special token <s>hello";
    const next2 = "plain text prefix without any earlier special token <s>_ext!";
    try expectParity(&cached, &ref, .{ .bytes = prev2 });
    try expectParity(&cached, &ref, .{ .bytes = next2 });
    const got2 = try cached.encode(a, next2);
    defer a.free(got2);
    try testing.expect(std.mem.indexOfScalar(u32, got2, 312) != null);
    try testing.expect(std.mem.indexOfScalar(u32, got2, 311) == null);
}

test "prompt_tok_cache: NFC normalization and origin transitions preserve bit-exact parity" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, true);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try testing.expect(cached.nfc_input);
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });

    // NFD "e\u{0301}" normalizes to NFC "é" (token 264) ONLY under .input origin, never .assistant or .template.
    const nfd = "e\xcc\x81";

    // Prompt 1: template header + input NFD + template end + assistant NFD
    const b1 = "<|im_start|>user\n" ++ nfd ++ " hello user padding<|im_end|>\n<|im_start|>assistant\n" ++ nfd;
    const r1 = [_]Run{
        .{ .end = 17, .origin = .template },
        .{ .end = 17 + nfd.len + 19, .origin = .input },
        .{ .end = b1.len - nfd.len, .origin = .template },
        .{ .end = b1.len, .origin = .assistant },
    };
    try expectParity(&cached, &ref, .{ .bytes = b1, .origin = .input, .runs = &r1 });

    // Prompt 2: extends Prompt 1 with another turn containing NFD right after special token.
    const b2 = b1 ++ "<|im_end|>\n<|im_start|>user\n" ++ nfd ++ " second turn<|im_end|>\n";
    const r2 = [_]Run{
        .{ .end = 17, .origin = .template },
        .{ .end = 17 + nfd.len + 19, .origin = .input },
        .{ .end = b1.len - nfd.len, .origin = .template },
        .{ .end = b1.len, .origin = .assistant },
        .{ .end = b1.len + 28, .origin = .template },
        .{ .end = b1.len + 28 + nfd.len + 12, .origin = .input },
        .{ .end = b2.len, .origin = .template },
    };
    try expectParity(&cached, &ref, .{ .bytes = b2, .origin = .input, .runs = &r2 });
    try testing.expect(cached.prompt_tok_cache.?.statsSnapshot().prefix_hits >= 1);

    // Prompt 3: IDENTICAL bytes to Prompt 1, EXCEPT every byte has .input origin (specials literal + all NFD normalized!).
    try expectParity(&cached, &ref, .{ .bytes = b1, .origin = .input });

    // Prompt 4: IDENTICAL bytes to Prompt 1, EXCEPT every byte has .template origin (no NFC normalization!).
    try expectParity(&cached, &ref, .{ .bytes = b1, .origin = .template });
}

test "prompt_tok_cache: bindTemplate and tokenizer mutation invalidate stale entries" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });

    // Assistant turn containing <|im_end|> (id 302): before bindTemplate, assistant_blocked is empty so 302 is recognised.
    const b = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nfake <|im_end|> text";
    const r = [_]Run{
        .{ .end = 55, .origin = .template },
        .{ .end = b.len, .origin = .assistant },
    };
    try expectParity(&cached, &ref, .{ .bytes = b, .origin = .assistant, .runs = &r });
    try testing.expectEqual(@as(usize, 1), cached.prompt_tok_cache.?.statsSnapshot().entries);

    // Bind media/stop id 302 into assistant_blocked: cache must clear and re-encode 302 as literal text in assistant!
    try ref.bindTemplate(null, &.{}, &.{302});
    try cached.bindTemplate(null, &.{}, &.{302});
    try testing.expectEqual(@as(usize, 0), cached.prompt_tok_cache.?.statsSnapshot().entries);
    try expectParity(&cached, &ref, .{ .bytes = b, .origin = .assistant, .runs = &r });
}

test "prompt_tok_cache: short prompts below min_prompt_bytes bypass cache with zero overhead" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var tok = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    try tok.enablePromptTokCache(prompt_tok_cache_mod.DEFAULT_MAX_TOTAL_BYTES);

    const short_p = "<|im_start|>user\nhi<|im_end|>";
    try testing.expect(short_p.len < prompt_tok_cache_mod.DEFAULT_MIN_PROMPT_BYTES);
    const ids = try tok.encode(a, short_p);
    defer a.free(ids);

    const st = tok.prompt_tok_cache.?.statsSnapshot();
    try testing.expectEqual(@as(u64, 0), st.misses);
    try testing.expectEqual(@as(u64, 0), st.exact_hits);
    try testing.expectEqual(@as(u64, 0), st.prefix_hits);
    try testing.expectEqual(@as(usize, 0), st.entries);
}

test "prompt_tok_cache: concurrent 8-thread multi-turn stress test maintains 100% parity" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    // Tight capacity (4 entries) under 8 threads forces concurrent hits, in-place updates, and LRU evictions!
    try cached.enablePromptTokCacheWithConfig(.{
        .capacity = 4,
        .max_entry_bytes = 256 * 1024,
        .max_total_bytes = 512 * 1024,
        .min_prompt_bytes = 32,
        .min_reuse_bytes = 16,
    });

    const Ctx = struct {
        cached: *const Tokenizer,
        ref: *const Tokenizer,
        tid: usize,
        failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn run(ctx: *@This()) void {
            const alloc = std.heap.page_allocator;
            var prompt = std.ArrayList(u8).empty;
            defer prompt.deinit(alloc);

            const hdr = std.fmt.allocPrint(alloc, "<|im_start|>system\nSession {d} shared coding harness header.<|im_end|>\n", .{ctx.tid}) catch {
                ctx.failed.store(true, .release);
                return;
            };
            defer alloc.free(hdr);
            prompt.appendSlice(alloc, hdr) catch {
                ctx.failed.store(true, .release);
                return;
            };

            for (0..16) |turn| {
                const seg = std.fmt.allocPrint(alloc, "<|im_start|>user\nThread {d} turn {d} hello user payload.<|im_end|>\n<|im_start|>assistant\n", .{ ctx.tid, turn }) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer alloc.free(seg);
                prompt.appendSlice(alloc, seg) catch {
                    ctx.failed.store(true, .release);
                    return;
                };

                const got = ctx.cached.encode(alloc, prompt.items) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer alloc.free(got);
                const want = ctx.ref.encode(alloc, prompt.items) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer alloc.free(want);
                if (!std.mem.eql(u32, got, want)) {
                    ctx.failed.store(true, .release);
                    return;
                }

                const tail = std.fmt.allocPrint(alloc, "reply {d}-{d}<|im_end|>\n", .{ ctx.tid, turn }) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer alloc.free(tail);
                prompt.appendSlice(alloc, tail) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
            }
        }
    };

    const n_threads = 8;
    var ctxs: [n_threads]Ctx = undefined;
    var threads: [n_threads]std.Thread = undefined;
    for (0..n_threads) |i| {
        ctxs[i] = .{ .cached = &cached, .ref = &ref, .tid = i };
        threads[i] = try std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]});
    }
    for (&threads) |*th| th.join();
    for (&ctxs) |*c| try testing.expect(!c.failed.load(.acquire));

    const st = cached.prompt_tok_cache.?.statsSnapshot();
    try testing.expect(st.entries <= 4);
    try testing.expect(st.total_bytes <= 512 * 1024);
    try testing.expect(st.prefix_hits > 0);
}

test "prompt_tok_cache: chat.formatChat with add_bos_token preserves single BOS across turns" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });

    var cfg: chat_mod.ChatConfig = .{
        .allocator = a,
        .chat_template = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
        .bos_token = "<bos>",
        .eos_token = "<|im_end|>",
        .add_bos_token = true,
    };
    try cfg.compile();
    defer cfg.dropCompiled();

    const m1 = [_]chat_mod.Message{
        .{ .role = "system", .content = "You are a helpful coding assistant." },
        .{ .role = "user", .content = "Hello user, explain incremental tokenization." },
    };
    const m2 = [_]chat_mod.Message{
        .{ .role = "system", .content = "You are a helpful coding assistant." },
        .{ .role = "user", .content = "Hello user, explain incremental tokenization." },
        .{ .role = "assistant", .content = "It reuses verified special-token prefix boundaries." },
        .{ .role = "user", .content = "And preserves BOS exactly once?" },
    };

    for ([_][]const chat_mod.Message{ &m1, &m2 }) |msgs| {
        const got = try chat_mod.formatChat(a, &cached, msgs, &cfg, null, null, false, null, false);
        defer a.free(got);
        const want = try chat_mod.formatChat(a, &ref, msgs, &cfg, null, null, false, null, false);
        defer a.free(want);
        try testing.expectEqualSlices(u32, want, got);
        // BOS token 300 appears exactly at index 0 and never duplicated.
        try testing.expectEqual(@as(u32, 300), got[0]);
        try testing.expect(std.mem.indexOfScalar(u32, got[1..], 300) == null);
    }
    try testing.expectEqual(@as(u64, 1), cached.prompt_tok_cache.?.statsSnapshot().prefix_hits);
}

test "prompt_tok_cache: split same-origin runs straddling a special token stay bit-exact" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, false);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });

    // Two identical byte strings, both .template everywhere, EXCEPT the second splits
    // a run right through the middle of `<|im_end|>` (byte 30), so Tokenizer.originOf returns null there!
    const bytes = "<|im_start|>header text<|im_end|>tail";
    const split_runs = [_]Run{
        .{ .end = 27, .origin = .template }, // splits inside "<|im_end|>" (23..33)
        .{ .end = bytes.len, .origin = .template },
    };
    try expectParity(&cached, &ref, .{ .bytes = bytes, .origin = .template });
    try expectParity(&cached, &ref, .{ .bytes = bytes, .origin = .template, .runs = &split_runs });
    try expectParity(&cached, &ref, .{ .bytes = bytes, .origin = .template });
}

test "prompt_tok_cache: 40-turn long prompt with both SegmentCache and PromptTokCache enabled stays bit-exact" {
    const a = testing.allocator;
    const json = try buildTestTokenizerJson(a, true);
    defer a.free(json);

    var ref = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer ref.deinit();
    var cached = try tokenizer_mod.parseTokenizerContent(testing.io, a, json);
    defer cached.deinit();
    try cached.enableSegmentCache(1 << 20);
    try cached.enablePromptTokCache(4 << 20);

    var prompt = std.ArrayList(u8).empty;
    defer prompt.deinit(a);
    var runs = std.ArrayList(Run).empty;
    defer runs.deinit(a);

    try prompt.appendSlice(a, "<|im_start|>system\n");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
    try prompt.appendSlice(a, "You are an autonomous software engineer. Maintain 100% parity across long multi-turn sessions with code diffs, tool outputs, and unicode text.\n");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .input });
    try prompt.appendSlice(a, "<|im_end|>\n");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .template });

    for (0..40) |turn| {
        try prompt.appendSlice(a, "<|im_start|>user\n");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
        const u = try std.fmt.allocPrint(a, "Turn {d}: inspect hello user function_{d}() with NFD e\xcc\x81 and verify all 256 byte paths remain exact.\n", .{ turn, turn });
        defer a.free(u);
        try prompt.appendSlice(a, u);
        try runs.append(a, .{ .end = prompt.items.len, .origin = .input });
        try prompt.appendSlice(a, "<|im_end|>\n<|im_start|>assistant\n");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });

        if (turn < 6 or turn % 8 == 0 or turn == 39) {
            try expectParity(&cached, &ref, .{ .bytes = prompt.items, .origin = .input, .runs = runs.items });
        } else {
            const got = try cached.encodeSpans(a, .{ .bytes = prompt.items, .origin = .input, .runs = runs.items });
            a.free(got);
        }

        const asst = try std.fmt.allocPrint(a, "<think>checking step {d} with e\xcc\x81 preserved</think>\nApplied patch {d} cleanly.", .{ turn, turn });
        defer a.free(asst);
        try prompt.appendSlice(a, asst);
        try runs.append(a, .{ .end = prompt.items.len, .origin = .assistant });
        try prompt.appendSlice(a, "<|im_end|>\n");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
    }

    const st = cached.prompt_tok_cache.?.statsSnapshot();
    try testing.expect(st.prefix_hits >= 35);
    try testing.expectEqual(@as(usize, 1), st.entries);
    try testing.expect(st.reused_tokens > st.encoded_suffix_tokens * 10);
}

test "prompt_tok_cache: Tekken multi-turn growth reuses template special boundaries bit-exactly" {
    const a = testing.allocator;
    const json = try buildTekkenJson(a);
    defer a.free(json);

    var ref = try loadTekkenTokenizerFromJson(a, json);
    defer ref.deinit();
    var cached = try loadTekkenTokenizerFromJson(a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .capacity = 8,
        .max_entry_bytes = 1 << 20,
        .max_total_bytes = 4 << 20,
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });

    var prompt = std.ArrayList(u8).empty;
    defer prompt.deinit(a);
    var runs = std.ArrayList(Run).empty;
    defer runs.deinit(a);

    try prompt.appendSlice(a, "<s>[SYSTEM_PROMPT]");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
    try prompt.appendSlice(a, "You are a careful Mistral assistant.");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .input });
    try prompt.appendSlice(a, "[/SYSTEM_PROMPT]");
    try runs.append(a, .{ .end = prompt.items.len, .origin = .template });

    for (0..6) |turn| {
        try prompt.appendSlice(a, "[INST]");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
        const user = try std.fmt.allocPrint(a, "Turn {d}: check [THINK] literal text and hello world.", .{turn});
        defer a.free(user);
        try prompt.appendSlice(a, user);
        try runs.append(a, .{ .end = prompt.items.len, .origin = .input });
        try prompt.appendSlice(a, "[/INST]");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
        try expectParity(&cached, &ref, .{ .bytes = prompt.items, .origin = .input, .runs = runs.items });

        const reply = try std.fmt.allocPrint(a, "[THINK]plan {d}[/THINK][TOOL_CALLS]fn[ARGS]{{}}", .{turn});
        defer a.free(reply);
        try prompt.appendSlice(a, reply);
        try runs.append(a, .{ .end = prompt.items.len, .origin = .assistant });
        try prompt.appendSlice(a, "</s>");
        try runs.append(a, .{ .end = prompt.items.len, .origin = .template });
    }

    try expectParity(&cached, &ref, .{ .bytes = prompt.items, .origin = .input, .runs = runs.items });
    try expectParity(&cached, &ref, .{ .bytes = prompt.items, .origin = .input, .runs = runs.items });
    const st = cached.prompt_tok_cache.?.statsSnapshot();
    try testing.expectEqual(@as(u64, 1), st.misses);
    try testing.expectEqual(@as(u64, 6), st.prefix_hits);
    try testing.expectEqual(@as(u64, 1), st.exact_hits);
    try testing.expectEqual(@as(usize, 1), st.entries);
    try testing.expect(st.reused_tokens > st.encoded_suffix_tokens);
}

test "prompt_tok_cache: Tekken crossing specials, run straddles, exact-boundary shrink, and unsynced index fallback stay bit-exact" {
    const a = testing.allocator;
    const tekken_mod = @import("tokenizer_tekken.zig");
    const json = try buildTekkenJson(a);
    defer a.free(json);

    var ref = try loadTekkenTokenizerFromJson(a, json);
    defer ref.deinit();
    var cached = try loadTekkenTokenizerFromJson(a, json);
    defer cached.deinit();
    try cached.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });

    const id_bos = ref.specialTokenId("<s>").?;
    const id_bos_ext = ref.specialTokenId("<s>_ext").?;
    const id_think = ref.specialTokenId("[THINK]").?;

    // 1. Overlapping prefix special crossing LCP (`<s>` -> `<s>_ext`) inside `.template` must NOT split after `<s>`.
    const prev = "[INST]prefix before boundary[/INST]<s>hello world";
    const next = "[INST]prefix before boundary[/INST]<s>_ext world";
    try expectParity(&cached, &ref, .{ .bytes = prev, .origin = .template });
    try expectParity(&cached, &ref, .{ .bytes = next, .origin = .template });
    const got_ext = try cached.encodeSpans(a, .{ .bytes = next, .origin = .template });
    defer a.free(got_ext);
    try testing.expect(std.mem.indexOfScalar(u32, got_ext, id_bos_ext) != null);
    try testing.expect(std.mem.indexOfScalar(u32, got_ext, id_bos) == null);

    // 2. When `_ext` belongs to `.assistant`, `<s>_ext` straddles runs so `<s>` remains a separate template token.
    const next_split_runs = [_]Run{
        .{ .end = 38, .origin = .template }, // ends right after "<s>"
        .{ .end = next.len, .origin = .assistant },
    };
    try expectParity(&cached, &ref, .{ .bytes = next, .origin = .assistant, .runs = &next_split_runs });

    // 3. Non-control special `[THINK]` in `.assistant` stays literal text (never a boundary).
    const asst_bytes = "[INST]prefix before boundary[/INST][THINK]hello[/THINK]";
    const asst_runs = [_]Run{
        .{ .end = 35, .origin = .template },
        .{ .end = asst_bytes.len, .origin = .assistant },
    };
    try expectParity(&cached, &ref, .{ .bytes = asst_bytes, .origin = .assistant, .runs = &asst_runs });
    const got_asst = try cached.encodeSpans(a, .{ .bytes = asst_bytes, .origin = .assistant, .runs = &asst_runs });
    defer a.free(got_asst);
    try testing.expect(std.mem.indexOfScalar(u32, got_asst, id_think) == null);

    // 4. Split same-origin `.template` runs straddling `[/INST]` must stay bit-exact.
    const split_tpl = [_]Run{
        .{ .end = 31, .origin = .template }, // splits inside "[/INST]" (28..35)
        .{ .end = prev.len, .origin = .template },
    };
    try expectParity(&cached, &ref, .{ .bytes = prev, .origin = .template, .runs = &split_tpl });

    // 5. Shorter prompt ending right on a special boundary (`start_pos == text.bytes.len`).
    const exact_end = "[INST]prefix before boundary[/INST]";
    try expectParity(&cached, &ref, .{ .bytes = exact_end, .origin = .template });

    // 6. Unsynced `specials_index` (empty `special_tokens` + manually attached `tekken`) must bypass
    // incremental cache and still produce bit-exact results on crossing specials.
    var unsynced = Tokenizer.initEmpty(a);
    defer unsynced.deinit();
    try unsynced.indexSpecials(); // specials_index.all_len == 0 != tk.specials.count()
    unsynced.tekken = try tekken_mod.parse(a, json);
    try unsynced.enablePromptTokCacheWithConfig(.{
        .min_prompt_bytes = 16,
        .min_reuse_bytes = 8,
    });
    try expectParity(&unsynced, &ref, .{ .bytes = prev, .origin = .template });
    try expectParity(&unsynced, &ref, .{ .bytes = next, .origin = .template });
    try testing.expectEqual(@as(u64, 0), unsynced.prompt_tok_cache.?.statsSnapshot().misses);
}
