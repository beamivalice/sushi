// Unit tests extracted from src/text/tokenizer.zig.
const std = @import("std");
const log = @import("../log.zig");
const arch_chat = @import("../arch/chat.zig");
const template_engine = @import("../template/template.zig");
const utf8_seq = @import("utf8_seq.zig");
const tokenizer_unicode = @import("tokenizer_unicode.zig");
const sut = @import("tokenizer.zig");
const expectError = @import("../test_expect.zig").expectError;
const wordRulesFromPreTokenizer = sut.wordRulesFromPreTokenizer;
const ruleLetter = sut.ruleLetter;
const ruleNumber = sut.ruleNumber;
const ruleWord = sut.ruleWord;
const ruleMarkInWord = sut.ruleMarkInWord;
const ruleWhitespace = sut.ruleWhitespace;
const cpLenAt = sut.cpLenAt;
const wsAt = sut.wsAt;
const matchRuleNewline = sut.matchRuleNewline;
const matchRuleTrailingWhitespace = sut.matchRuleTrailingWhitespace;
const FlaggedSpecial = sut.FlaggedSpecial;
const PretokStyle = sut.PretokStyle;
const SpecialScan = sut.SpecialScan;
const Tokenizer = sut.Tokenizer;
const WordRules = sut.WordRules;
const ascii_class = sut.ascii_class;
const buildBytesToUnicode = sut.buildBytesToUnicode;
const byteTokenizerForTests = sut.byteTokenizerForTests;
const byte_to_utf8 = sut.byte_to_utf8;
const checkTokenizerRuleFixtures = sut.checkTokenizerRuleFixtures;
const decodeCodepoint = sut.decodeCodepoint;
const deinitTestTokenizer = sut.deinitTestTokenizer;
const digitGroupFromPreTokenizer = sut.digitGroupFromPreTokenizer;
const gpt2PreTokenize = sut.gpt2PreTokenize;
const gpt2PreTokenizeRules = sut.gpt2PreTokenizeRules;
const isWhitespace = sut.isWhitespace;
const loadTokenizer = sut.loadTokenizer;
const loadTokenizerSlow = sut.loadTokenizerSlow;
const matchTrailingWhitespace = sut.matchTrailingWhitespace;
const matchWhitespaceWithNewline = sut.matchWhitespaceWithNewline;
const parseMergePair = sut.parseMergePair;
const parseTokenizerContent = sut.parseTokenizerContent;
const reservedOutputIds = sut.reservedOutputIds;
const unappliedComponents = sut.unappliedComponents;

const testing = std.testing;

test "speller: a run decodes to its bytes, an added token bounds it, and an id with no text is refused, never read as nothing" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(std.testing.allocator, arena_state.allocator(), &.{"<|im_end|>"});
    defer deinitTestTokenizer(&tok);
    const sp = tok.speller();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try sp.decode(sp.ctx, std.testing.allocator, &.{ 'o', 'k', '\n' }, &out);
    try std.testing.expectEqualStrings("ok\n", out.items);
    try std.testing.expect(sp.is_special(sp.ctx, 256) and !sp.is_special(sp.ctx, 'o') and !sp.is_special(sp.ctx, 9999));
    try expectError(error.TokenWithoutText, sp.decode(sp.ctx, std.testing.allocator, &.{ 'o', 9999 }, &out));
    // Decoding into a pre-reserved buffer allocates zero intermediate heap slices.
    try out.ensureTotalCapacity(std.testing.allocator, 64);
    out.clearRetainingCapacity();
    try sp.decode(sp.ctx, std.testing.failing_allocator, &.{ 'o', 'k', '\n' }, &out);
    try std.testing.expectEqualStrings("ok\n", out.items);
}

test "isAddedId: tracks every added token id directly, even with duplicate content strings" {
    const a = testing.allocator;
    const raw =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
        \\ "added_tokens": [
        \\   {"id": 100, "content": "<dup>", "special": true},
        \\   {"id": 101, "content": "<dup>", "special": true},
        \\   {"id": 102, "content": "<think>", "special": false}
        \\ ],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, raw);
    defer tok.deinit();
    try testing.expect(!tok.isAddedId(0));
    try testing.expect(!tok.isAddedId(1));
    try testing.expect(tok.isAddedId(100));
    try testing.expect(tok.isAddedId(101));
    try testing.expect(tok.isAddedId(102));
}

test "tokenHasNewline: byte-level spells the line break as U+010A" {
    var bl = Tokenizer.initEmpty(std.testing.allocator);
    defer bl.deinit();
    try bl.id_to_token.put(1, "\u{010A}\u{0120}\u{0120}return");
    try bl.id_to_token.put(2, "\u{0120}return");
    try std.testing.expect(bl.tokenHasNewline(1));
    try std.testing.expect(!bl.tokenHasNewline(2));
    try std.testing.expect(!bl.tokenHasNewline(3));
}

test "encode special-token scan: earliest match, longest tie-break, adjacency" {
    // Characterization for the special-token splitter in `encode` — pins the
    // exact semantics (earliest occurrence wins; at the same position the
    // LONGEST special wins; adjacent specials produce no empty segments) so
    // the O(text) bucketed scan that replaced the per-special re-search
    // (12 s per 66 KB prompt on gemma-3's 6415-special vocab) can't drift.
    const allocator = testing.allocator;

    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    try vocab.put("b", 2);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    try id_to_token.put(1, "a");
    try id_to_token.put(2, "b");

    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();
    try special_tokens.put("<tok>", 90);
    try special_tokens.put("<tok>x", 91);
    try special_tokens.put("<s>", 92);
    try special_tokens.put("<u>", 93);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();

    var tok = Tokenizer{
        .vocab = vocab,
        .id_to_token = id_to_token,
        .merge_ranks = merge_ranks,
        .allocator = allocator,
        .special_tokens = special_tokens,
        .byte_to_unicode = buildBytesToUnicode(),
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
    };
    defer tok.unicode_to_byte.deinit();

    // Longest tie-break: "<tok>x" and "<tok>" both match at position 1 —
    // the longer one must win.
    {
        const ids = try tok.encode(allocator, "a<tok>xb");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 91, 2 }, ids);
    }
    // Adjacent specials, special at start, trailing text.
    {
        const ids = try tok.encode(allocator, "<s><s>a");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 92, 92, 1 }, ids);
    }
    // Earliest occurrence wins regardless of hashmap iteration order.
    {
        const ids = try tok.encode(allocator, "b<u>a<s>");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 2, 93, 1, 92 }, ids);
    }
    // No specials present at all: whole text is one segment.
    {
        const ids = try tok.encode(allocator, "ab");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 2 }, ids);
    }
    // Special token at the very end, nothing after it.
    {
        const ids = try tok.encode(allocator, "a<s>");
        defer allocator.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 92 }, ids);
    }
}

// Helper for pre-tokenizer tests: run gpt2PreTokenize and compare the
// emitted word strings to an expected slice. Owns the dupe'd word memory.
fn expectPreTokens(allocator: std.mem.Allocator, input: []const u8, expected: []const []const u8) !void {
    return expectPreTokensG(allocator, input, 1, expected);
}

fn expectPreTokensG(allocator: std.mem.Allocator, input: []const u8, digit_group: u8, expected: []const []const u8) !void {
    var words: std.ArrayList([]const u8) = .empty;
    defer words.deinit(allocator);
    try gpt2PreTokenize(allocator, input, digit_group, &words);
    if (words.items.len != expected.len) {
        std.debug.print("\n  pre-tokenize on {s}: got {d} words, expected {d}\n", .{
            input, words.items.len, expected.len,
        });
        for (words.items, 0..) |w, i| std.debug.print("    [{d}] {s}\n", .{ i, w });
        return error.WordCountMismatch;
    }
    for (words.items, expected, 0..) |got, want, idx| {
        if (!std.mem.eql(u8, got, want)) {
            std.debug.print("\n  pre-tokenize {s}: word[{d}] got `{s}` want `{s}`\n", .{
                input, idx, got, want,
            });
            return error.WordContentMismatch;
        }
    }
}

test "gpt2PreTokenize: multi-space + identifier" {
    // Regression: HF tokenizes `    total = 0` as
    //   ['   ', ' total', ' =', ' ', '0']
    // — the trailing space of the leading run joins with the next word, and
    // single-digit pre-tokens are emitted one at a time. The previous impl
    // emitted 4-space, identifier, single-space, =, single-space, 0 — six
    // words instead of five, with the model receiving a perturbed prior on
    // every subsequent word. Found via byte-diff against a reference tokenizer.
    try expectPreTokens(testing.allocator, "    total = 0", &.{
        "   ", " total", " =", " ", "0",
    });
}

test "gpt2PreTokenize: leading space combines with letters" {
    // Pattern 2 absorbs the optional leading non-LN char.
    try expectPreTokens(testing.allocator, " total", &.{" total"});
    try expectPreTokens(testing.allocator, "def total", &.{ "def", " total" });
}

test "ignore_merges: a word the vocab holds whole is one token, whatever the merges reach" {
    // HF BPE `ignore_merges` (Llama-3 / GLM): the vocab entry wins over the merge chain.
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    for ([_][]const u8{ "_", "t", "o", "k", "e", "n", "s", "_t", "ok", "ens", "_tokens" }, 0..) |w, i| try vocab.put(w, @intCast(i));
    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "_", .right = "t" }, 0);
    try merge_ranks.put(.{ .left = "o", .right = "k" }, 1);
    try merge_ranks.put(.{ .left = "e", .right = "n" }, 2);
    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();
    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    tok.ignore_merges = true;
    const whole = try tok.bpeMerge(allocator, "_tokens");
    defer allocator.free(whole);
    try testing.expectEqualSlices(u32, &[_]u32{10}, whole);

    tok.ignore_merges = false;
    const merged = try tok.bpeMerge(allocator, "_tokens");
    defer allocator.free(merged);
    try testing.expect(merged.len > 1);
}

test "gpt2PreTokenize: leading space combines with punctuation" {
    // Pattern 4 is ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`.
    try expectPreTokens(testing.allocator, " =", &.{" ="});
    try expectPreTokens(testing.allocator, " += foo", &.{ " +=", " foo" });
    // Multi-punct with leading space.
    try expectPreTokens(testing.allocator, " *=", &.{" *="});
}

test "gpt2PreTokenize: digits are single-codepoint pre-tokens" {
    // Pattern 3 is `\p{N}` (no `+`), so each digit is its own pre-token.
    // BPE will not merge across pre-tokens, so this drives final token IDs.
    try expectPreTokens(testing.allocator, "100", &.{ "1", "0", "0" });
    try expectPreTokens(testing.allocator, " 100", &.{ " ", "1", "0", "0" });
}

test "gpt2PreTokenize: {1,3} digit groups when the spec declares them (DSV4 class)" {
    // DeepSeek-V4's tokenizer.json isolates digit runs with `\p{N}{1,3}` —
    // greedy left-to-right groups of up to three. Our per-digit splitting fed
    // the model an alien segmentation of every number: the ROOT CAUSE of the
    // echo-precision slip class (`1o` for `10`, o-for-0, split digits) that
    // was chased through expert quantization for days. Reference HF ids for
    // "1048576": [104][857][6]; our per-digit split can never produce them.
    try expectPreTokensG(testing.allocator, "1048576", 3, &.{ "104", "857", "6" });
    try expectPreTokensG(testing.allocator, "100", 3, &.{"100"});
    try expectPreTokensG(testing.allocator, " 100 units", 3, &.{ " ", "100", " units" });
    try expectPreTokensG(testing.allocator, "26.7.12", 3, &.{ "26", ".", "7", ".", "12" });
    try expectPreTokensG(testing.allocator, "v2", 3, &.{ "v", "2" });
    // group 1 keeps the Qwen behavior byte-identical
    try expectPreTokensG(testing.allocator, "1048576", 1, &.{ "1", "0", "4", "8", "5", "7", "6" });
}

test "tokenizer.json digit-group parse: a trailing Digits(individual) rule overrides {1,3} back to 1" {
    // Spark-X2.5: DeepSeek's {1,3} Split followed by a `Digits` pretokenizer
    // with individual_digits — the later rule re-splits every group.
    const json =
        \\{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
        \\  {"type":"Digits","individual_digits":true},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(u8, 1), digitGroupFromPreTokenizer(parsed.value));
}

test "tokenizer.json digit-group parse: {1,3} Split rule sets digit_group 3" {
    const json_13 =
        \\{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var p1 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_13, .{});
    defer p1.deinit();
    try testing.expectEqual(@as(u8, 3), digitGroupFromPreTokenizer(p1.value));

    const json_single =
        \\{"type":"ByteLevel"}
    ;
    var p2 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_single, .{});
    defer p2.deinit();
    try testing.expectEqual(@as(u8, 1), digitGroupFromPreTokenizer(p2.value));
}

test "tokenizer.json digit-group parse: {1,3} inside a COMBINED Split regex" {
    // One alternation carries the digit rule as a branch, so an exact-match
    // detector reads it as per-digit and every number in the prompt goes
    // off-distribution ("973, 162" served as '9','7','3' / '1','6','2' against
    // HF's '973' / '162').
    const json_combined =
        \\{"type":"Sequence","pretokenizers":[
        \\  {"type":"Split","pattern":{"Regex":"'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s"},"behavior":"Isolated","invert":false},
        \\  {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var p3 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_combined, .{});
    defer p3.deinit();
    try testing.expectEqual(@as(u8, 3), digitGroupFromPreTokenizer(p3.value));

    // A tokenizer with no digit rule at all still groups per digit.
    const json_no_digits =
        \\{"type":"Split","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"},"behavior":"Isolated","invert":false}
    ;
    var p4 = try std.json.parseFromSlice(std.json.Value, testing.allocator, json_no_digits, .{});
    defer p4.deinit();
    try testing.expectEqual(@as(u8, 1), digitGroupFromPreTokenizer(p4.value));
}

test "gpt2PreTokenize: newline run after whitespace" {
    // Pattern 5 `\s*[\r\n]+` consumes leading spaces along with the newline.
    try expectPreTokens(testing.allocator, "x\n", &.{ "x", "\n" });
    try expectPreTokens(testing.allocator, "x   \n", &.{ "x", "   \n" });
    try expectPreTokens(testing.allocator, "x\n\n", &.{ "x", "\n\n" });
}

test "gpt2PreTokenize: trailing whitespace at end of input" {
    // Pattern 6 trivially matches when end-of-input satisfies the lookahead.
    try expectPreTokens(testing.allocator, "x   ", &.{ "x", "   " });
}

test "gpt2PreTokenize: full Python snippet matches HF reference" {
    // Reference output produced by the HuggingFace `tokenizers` library on a
    // Qwen3.5 tokenizer.json (any Qwen3.5/3.6 checkpoint reproduces this):
    //   ['def', ' total', '(items', '):\n', '   ', ' total', ' =', ' ', '0']
    // Note: `):\n` joins because pattern 4 allows trailing `[\r\n]*` after
    // the punct run. The byte-level encode + BPE merge stage downstream
    // turns this into exactly the same token-ids HF produces.
    try expectPreTokens(
        testing.allocator,
        "def total(items):\n    total = 0",
        &.{ "def", " total", "(items", "):\n", "   ", " total", " =", " ", "0" },
    );
}

test "gpt2PreTokenize: contractions still work after rewrite" {
    try expectPreTokens(testing.allocator, "don't", &.{ "don", "'t" });
    try expectPreTokens(testing.allocator, "they're", &.{ "they", "'re" });
    try expectPreTokens(testing.allocator, "we'll", &.{ "we", "'ll" });
}

test "gpt2PreTokenize: punct + letter joins via pattern 2 optional non-LN" {
    // `_start` matches pattern 2 with `_` as the optional non-LN char;
    // pattern 4 would also match `_` alone, but pattern 2 wins by priority.
    // HF reference: ['<|', 'im', '_start', '|>'].
    try expectPreTokens(testing.allocator, "<|im_start|>", &.{
        "<|", "im", "_start", "|>",
    });
}

// ── BPE merge characterization tests ──
// Pin the exact greedy semantics of `bpeMerge` (lowest rank first across the
// whole sequence; leftmost wins rank ties; unknown symbols fall back to
// byte-level pieces) so the merge algorithm can be swapped for a faster one
// without changing a single output id.

fn makeBpeTestTokenizer(
    allocator: std.mem.Allocator,
    vocab: *std.StringHashMap(u32),
    merge_ranks: *std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage),
    id_to_token: *std.AutoHashMap(u32, []const u8),
    special_tokens: *std.StringHashMap(u32),
) Tokenizer {
    return Tokenizer{
        .vocab = vocab.*,
        .id_to_token = id_to_token.*,
        .merge_ranks = merge_ranks.*,
        .allocator = allocator,
        .special_tokens = special_tokens.*,
        .byte_to_unicode = buildBytesToUnicode(),
        .unicode_to_byte = std.AutoHashMap(u21, u8).init(allocator),
        .bos_id = null,
        .eos_id = null,
    };
}

test "bpeMerge: lowest rank merges first regardless of position" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    try vocab.put("b", 2);
    try vocab.put("c", 3);
    try vocab.put("d", 4);
    try vocab.put("ab", 5);
    try vocab.put("cd", 6);
    try vocab.put("abcd", 7);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "c", .right = "d" }, 0);
    try merge_ranks.put(.{ .left = "a", .right = "b" }, 1);
    try merge_ranks.put(.{ .left = "ab", .right = "cd" }, 2);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    const ids = try tok.bpeMerge(allocator, "abcd");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{7}, ids);
}

test "bpeMerge: leftmost pair wins rank ties" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    try vocab.put("aa", 2);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "a", .right = "a" }, 0);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    // "aaa": leftmost (a,a) merges first -> [aa, a]; (aa,a) has no rank.
    const ids = try tok.bpeMerge(allocator, "aaa");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 2, 1 }, ids);
}

test "bpeMerge: cascading merges across merge sites" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("h", 1);
    try vocab.put("e", 2);
    try vocab.put("l", 3);
    try vocab.put("o", 4);
    try vocab.put("he", 5);
    try vocab.put("ll", 6);
    try vocab.put("hell", 7);
    try vocab.put("hello", 8);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();
    try merge_ranks.put(.{ .left = "h", .right = "e" }, 0);
    try merge_ranks.put(.{ .left = "l", .right = "l" }, 1);
    try merge_ranks.put(.{ .left = "he", .right = "ll" }, 2);
    try merge_ranks.put(.{ .left = "hell", .right = "o" }, 3);

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    const ids = try tok.bpeMerge(allocator, "hellohello");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 8, 8 }, ids);
}

test "bpeMerge: symbols missing from vocab fall back to byte pieces" {
    const allocator = testing.allocator;
    var vocab = std.StringHashMap(u32).init(allocator);
    defer vocab.deinit();
    try vocab.put("a", 1);
    // 'z' itself is NOT in vocab; its byte-to-unicode form is.
    const z_cp = buildBytesToUnicode()['z'];
    var z_buf: [4]u8 = undefined;
    const z_len = try std.unicode.utf8Encode(z_cp, &z_buf);
    try vocab.put(z_buf[0..z_len], 99);

    var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(allocator);
    defer merge_ranks.deinit();

    var id_to_token = std.AutoHashMap(u32, []const u8).init(allocator);
    defer id_to_token.deinit();
    var special_tokens = std.StringHashMap(u32).init(allocator);
    defer special_tokens.deinit();

    var tok = makeBpeTestTokenizer(allocator, &vocab, &merge_ranks, &id_to_token, &special_tokens);
    defer tok.unicode_to_byte.deinit();

    const ids = try tok.bpeMerge(allocator, "az");
    defer allocator.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 1, 99 }, ids);
}

test "parseMergePair handles both array and space-joined-string formats" {
    const alloc = testing.allocator;
    // Array format (Qwen3 / Gemma 4): ["left","right"].
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "[\"AB\",\"cd\"]", .{});
        defer p.deinit();
        const mp = parseMergePair(p.value).?;
        try testing.expectEqualStrings("AB", mp.left);
        try testing.expectEqualStrings("cd", mp.right);
    }
    // String format (Qwen2.5 / GPT-2-style): "left right" split on first space.
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"AB cd\"", .{});
        defer p.deinit();
        const mp = parseMergePair(p.value).?;
        try testing.expectEqualStrings("AB", mp.left);
        try testing.expectEqualStrings("cd", mp.right);
    }
    // Malformed → null (no crash): string without a space, short array.
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "\"nospace\"", .{});
        defer p.deinit();
        try testing.expect(parseMergePair(p.value) == null);
    }
    {
        var p = try std.json.parseFromSlice(std.json.Value, alloc, "[\"only\"]", .{});
        defer p.deinit();
        try testing.expect(parseMergePair(p.value) == null);
    }
}

test "reservedOutputIds: specials minus template markers minus eos" {
    // A reserved marker (`<|fim_hole|>` at a collapsed position) in
    // chat output is always a bug; the suppression set is every `special:
    // true` added token MINUS legitimate output. Legitimacy is DERIVED, never
    // hardcoded: EOS/stop ids stay, and so does any special the chat template
    // may print (thinking tags, tool markers, role markers) — a hardcoded list
    // breaks thinking/tool-calling on the next arch.
    const alloc = testing.allocator;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 10, .content = "<|fim_hole|>" },
        .{ .id = 11, .content = "<|fim_begin|>" },
        .{ .id = 20, .content = "<think>" },
        .{ .id = 21, .content = "</think>" },
        .{ .id = 22, .content = "<tool_call>" },
        .{ .id = 30, .content = "<|endoftext|>" },
        .{ .id = 31, .content = "<|role_end|>" },
    };
    const template = "<role>HUMAN</role>{{ content }}<|role_end|>" ++
        "<role>ASSISTANT</role>\n<think></think>{% if tools %}<tool_call>{% endif %}";
    const eos = [_]u32{30};

    const ids = try reservedOf(alloc, &flagged, template, &eos);
    defer alloc.free(ids);
    // Only the FIM markers survive: think/tool/role markers appear in the
    // template, <|endoftext|> is EOS.
    try testing.expectEqualSlices(u32, &[_]u32{ 10, 11 }, ids);

    // No template at all => suppression disabled entirely (fallback-formatted
    // models keep pre-change behavior; ChatML markers are not in any template
    // source we could consult).
    const none = try reservedOutputIds(alloc, &flagged, null, &eos);
    defer alloc.free(none);
    try testing.expectEqual(@as(usize, 0), none.len);
}

test "reservedOutputIds: every flagged special exempt yields empty set" {
    const alloc = testing.allocator;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 5, .content = "<eos>" },
        .{ .id = 6, .content = "<think>" },
    };
    const ids = try reservedOf(alloc, &flagged, "x<think>y", &[_]u32{5});
    defer alloc.free(ids);
    try testing.expectEqual(@as(usize, 0), ids.len);
}

test "tokenizer per-model Unicode rules preserve reference token IDs" {
    try checkTokenizerRuleFixtures();
}

test "tokenizer per-model selection requires exact supported pipeline" {
    const a = testing.allocator;
    const fixture = try std.json.parseFromSlice(std.json.Value, a, @embedFile("../fixtures/tokenizer-rules.json"), .{});
    defer fixture.deinit();
    for (fixture.value.array.items) |entry| {
        const rule = entry.object.get("rule").?.string;
        const pt = entry.object.get("tokenizer").?.object.get("pre_tokenizer").?;
        const expected: WordRules = if (std.mem.eql(u8, rule, "letters_marks")) .letters_marks else .letters;
        try testing.expectEqual(expected, wordRulesFromPreTokenizer(pt));
        const list = pt.object.get("pretokenizers").?.array.items;
        const split = &list[0].object;
        try split.put(a, "invert", .{ .bool = true });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
        try split.put(a, "invert", .{ .bool = false });
        try split.put(a, "behavior", .{ .string = "Removed" });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
        try split.put(a, "behavior", .{ .string = "Isolated" });
        const byte_level = &list[1].object;
        try byte_level.put(a, "use_regex", .{ .bool = true });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
        try byte_level.put(a, "use_regex", .{ .bool = false });
        const pattern = &split.getPtr("pattern").?.object;
        try pattern.put(a, "Regex", .{ .string = "\\p{L}+" });
        try testing.expectEqual(WordRules.legacy, wordRulesFromPreTokenizer(pt));
    }
}

test "real tokenizer reference parity (CPU only, gated)" {
    const path_ptr = std.c.getenv("SUSHI_TOKENIZER_PARITY_FIXTURE") orelse return error.SkipZigTest;
    const a = testing.allocator;
    const file = try std.Io.Dir.openFileAbsolute(testing.io, std.mem.span(path_ptr), .{});
    defer file.close(testing.io);
    var buf: [4096]u8 = undefined;
    var reader = file.reader(testing.io, &buf);
    const data = try reader.interface.allocRemaining(a, .limited(16 * 1024 * 1024));
    defer a.free(data);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, data, .{});
    defer parsed.deinit();
    for (parsed.value.array.items) |model| {
        const dir = model.object.get("model_dir").?.string;
        var tok = try loadTokenizer(testing.io, a, dir);
        defer tok.deinit();
        for (model.object.get("cases").?.array.items) |tc| {
            const input = tc.object.get("text").?.string;
            const actual = try tok.encode(a, input);
            defer a.free(actual);
            const values = tc.object.get("ids").?.array.items;
            const expected = try a.alloc(u32, values.len);
            defer a.free(expected);
            for (values, 0..) |v, i| expected[i] = @intCast(v.integer);
            testing.expectEqualSlices(u32, expected, actual) catch |err| {
                std.debug.print("reference mismatch: model={s}, input={s}\n", .{ dir, input });
                return err;
            };
        }
    }
}

test "pre-tokenizer style: a spelling no arch claims stays gpt2" {
    const a = testing.allocator;
    const qwen =
        \\{"type":"Sequence","pretokenizers":[
        \\{"type":"Split","pattern":{"Regex":"\\p{N}"},"behavior":"Isolated","invert":false},
        \\{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}
    ;
    var q = try std.json.parseFromSlice(std.json.Value, a, qwen, .{});
    defer q.deinit();
    try testing.expectEqual(PretokStyle.gpt2, arch_chat.pretokStyleOf(q.value));
    var plain = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"ByteLevel\"}", .{});
    defer plain.deinit();
    try testing.expectEqual(PretokStyle.gpt2, arch_chat.pretokStyleOf(plain.value));
}

test "reservedOutputIds: a special named only in a comment or a comparison stays reserved" {
    const alloc = testing.allocator;
    const flagged = [_]FlaggedSpecial{
        .{ .id = 10, .content = "<|fim_hole|>" },
        .{ .id = 11, .content = "<|fim_begin|>" },
        .{ .id = 20, .content = "<think>" },
    };
    const ids = try reservedOf(alloc, &flagged, "{# <|fim_hole|> #}{% if m == '<|fim_begin|>' %}{% endif %}<think>", &.{});
    defer alloc.free(ids);
    try testing.expectEqualSlices(u32, &[_]u32{ 10, 11 }, ids);
}

fn reservedOf(alloc: std.mem.Allocator, flagged: []const FlaggedSpecial, source: []const u8, exempt_ids: []const u32) ![]u32 {
    @setRuntimeSafety(true);
    var diag: template_engine.Diagnostic = .{};
    var t = try template_engine.Template.compile(alloc, source, &diag);
    defer t.deinit();
    return reservedOutputIds(alloc, flagged, &t.facts, exempt_ids);
}

/// A BPE tokenizer read the way a load reads one: bytes `a b < > s t u x`, the merge `a b`, and three added tokens,
/// `<s>` and `<t>` flagged special, `<u>` not.
fn spanTestTokenizer(a: std.mem.Allocator) !Tokenizer {
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "<": 3, ">": 4, "s": 5, "t": 6, "u": 7, "x": 8},
        \\  "merges": [["a", "b"]]},
        \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}, {"id": 10, "content": "<t>", "special": true},
        \\  {"id": 11, "content": "<u>", "special": false}],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    return parseTokenizerContent(testing.io, a, content);
}

test "tokenizer: a tokenizer.json of valid JSON but the wrong shape fails by name" {
    const bodies = [_][]const u8{
        "[]",                                                                                      "7",                                                                                    "\"t\"",
        "null",                                                                                    "{}",                                                                                   "{\"model\": 7}",
        "{\"model\": {}}",                                                                         "{\"model\": {\"vocab\": []}}",                                                         "{\"model\": {\"vocab\": {\"a\": \"x\"}}}",
        "{\"model\": {\"vocab\": {\"a\": -1}}}",                                                   "{\"model\": {\"vocab\": {\"a\": 4294967296}}}",                                        "{\"model\": {\"vocab\": {}, \"merges\": 7}}",
        "{\"model\": {\"vocab\": {}}, \"added_tokens\": {}}",                                      "{\"model\": {\"vocab\": {}}, \"added_tokens\": [7]}",                                  "{\"model\": {\"vocab\": {}}, \"added_tokens\": [{\"id\": 1}]}",
        "{\"model\": {\"vocab\": {}}, \"added_tokens\": [{\"id\": \"1\", \"content\": \"<s>\"}]}", "{\"model\": {\"vocab\": {}}, \"added_tokens\": [{\"id\": -2, \"content\": \"<s>\"}]}",
    };
    for (bodies) |body| try expectError(error.InvalidTokenizerJson, parseTokenizerContent(testing.io, testing.allocator, body));
}

test "tokenizer: the special-token matcher is built once, at load" {
    var tok = try spanTestTokenizer(testing.allocator);
    defer tok.deinit();
    try testing.expectEqual(tok.special_tokens.count(), tok.specials_index.?.cands.len);
}

test "encodeSpans: a special's text is its token only where every byte of it is from an origin that allows it" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    // The template prints `<s>`; `<t>` is flagged and never printed, so the sampler masks it.
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}", &diag);
    defer t.deinit();
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{}, .outside = &.{} }, &.{}, &.{});
    const Run = template_engine.Run;
    const Case = struct { bytes: []const u8, runs: []const Run, want: []const u32 };
    const cases = [_]Case{
        // Template text: every special.
        .{ .bytes = "<s><t><u>", .runs = &.{.{ .end = 9, .origin = .template }}, .want = &.{ 9, 10, 11 } },
        // Other input: none, and the bytes around them merge as plain text.
        .{ .bytes = "a<s>b", .runs = &.{.{ .end = 5, .origin = .input }}, .want = &.{ 0, 3, 5, 4, 1 } },
        // An assistant turn: what the model writes in a turn (`<s>` printed, `<u>` unflagged), not what it cannot (`<t>`).
        .{ .bytes = "<s><t><u>", .runs = &.{.{ .end = 9, .origin = .assistant }}, .want = &.{ 9, 3, 6, 4, 11 } },
        // A special put together from two origins is text.
        .{ .bytes = "<s>", .runs = &.{ .{ .end = 1, .origin = .template }, .{ .end = 3, .origin = .input } }, .want = &.{ 3, 5, 4 } },
        .{ .bytes = "<s>", .runs = &.{ .{ .end = 2, .origin = .template }, .{ .end = 3, .origin = .assistant } }, .want = &.{ 3, 5, 4 } },
        // Text is one segment across an origin change: `a` from the template and `b` from input merge to `ab`.
        .{ .bytes = "<s>ab<s>", .runs = &.{ .{ .end = 4, .origin = .template }, .{ .end = 5, .origin = .input }, .{ .end = 8, .origin = .template } }, .want = &.{ 9, 2, 9 } },
    };
    for (cases) |c| {
        const ids = try tok.encodeSpans(a, .{ .bytes = c.bytes, .origin = .input, .runs = c.runs });
        defer a.free(ids);
        try testing.expectEqualSlices(u32, c.want, ids);
    }
}

test "bindTemplate: the sampler masks the flagged specials the template never prints; an assistant turn reads those and the stops as text" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}", &diag);
    defer t.deinit();
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{}, .outside = &.{} }, &.{9}, &.{});
    try testing.expectEqualSlices(u32, &.{10}, tok.reserved_ids);
    try testing.expectEqualSlices(u32, &.{ 9, 10 }, tok.assistant_blocked);
    // No template: nothing masked, and assistant text keeps every special, as before templates were read.
    try tok.bindTemplate(null, &.{9}, &.{});
    try testing.expectEqual(@as(usize, 0), tok.reserved_ids.len);
    try testing.expectEqual(@as(usize, 0), tok.assistant_blocked.len);
}

test "bindTemplate: a token the template prints only outside an assistant turn is masked and is text in a reply, flagged or not" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}{{ '<t>' }}{{ '<u>' }}", &diag);
    defer t.deinit();
    // `<s>` opens every turn and frames the user's; `<t>` (flagged) and `<u>` (not) are printed inside a turn.
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{ "<s>a\n", "\n<s>a\n<t>x<u>" }, .outside = &.{"<s>user\nhi<u>"} }, &.{}, &.{});
    try testing.expectEqualSlices(u32, &.{9}, tok.reserved_ids);
    try testing.expectEqualSlices(u32, &.{9}, tok.assistant_blocked);
    // A turn that starts with no added token has no opener: every token in it is printed inside a turn.
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{"A: <s>"}, .outside = &.{"<s>"} }, &.{}, &.{});
    try testing.expectEqual(@as(usize, 0), tok.reserved_ids.len);
}

/// How a forked child that ran `f(arg)` ended: a crash (a panic, a fault or the alarm on a hang) is the failure the
/// shape tests look for, which an in-process test could not survive.
const ChildEnd = enum { ok, failed, crashed };

fn inChild(comptime f: anytype, arg: anytype) ChildEnd {
    const pid = std.c.fork();
    if (pid == 0) {
        _ = std.c.alarm(20);
        std.c._exit(if (f(arg)) |_| 0 else |_| 3);
    }
    var status: c_int = 0;
    _ = std.c.waitpid(pid, &status, 0);
    const s: u32 = @bitCast(status);
    if (s & 0x7f != 0) return .crashed;
    return switch ((s >> 8) & 0xff) {
        0 => .ok,
        3 => .failed,
        else => .crashed,
    };
}

fn loadTokenizerDir(dir: []const u8) !void {
    var tok = try loadTokenizer(testing.io, std.heap.page_allocator, dir);
    tok.deinit();
}

test "tokenizer: a tokenizer.json of every wrong shape is a named load error, never a crash" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const vocab = "\"vocab\": {\"a\": 0, \"b\": 1}";
    const Case = struct { body: ?[]const u8, loads: bool };
    const cases = [_]Case{
        .{ .body = "[]", .loads = false },                                                                                                                                                                                                  .{ .body = "7", .loads = false },
        .{ .body = "null", .loads = false },                                                                                                                                                                                                .{ .body = "\"x\"", .loads = false },
        .{ .body = "{}", .loads = false },                                                                                                                                                                                                  .{ .body = "{\"model\": []}", .loads = false },
        .{ .body = "{\"model\": null}", .loads = false },                                                                                                                                                                                   .{ .body = "{\"model\": {}}", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": []}}", .loads = false },                                                                                                                                                                        .{ .body = "{\"model\": {\"vocab\": {\"a\": \"x\"}}}", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": {\"a\": -1}}}", .loads = false },                                                                                                                                                               .{ .body = "{\"model\": {\"vocab\": {\"a\": 99999999999}}}", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": {\"a\": 1.5}}}", .loads = false },                                                                                                                                                              .{ .body = "{\"model\": {\"vocab\": {\"a\": 0, \"a\": 1}}}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ ", \"merges\": {}}}", .loads = false },                                                                                                                                                      .{ .body = "{\"model\": {" ++ vocab ++ ", \"merges\": null}}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ ", \"merges\": [5, [\"a\"], [\"a\", 5], null, \"ab\"]}}", .loads = true },                                                                                                                   .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": {}}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [1]}", .loads = false },                                                                                                                                               .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 5}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 5, \"content\": 5}]}", .loads = false },                                                                                                                     .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 5, \"content\": \"\"}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"content\": \"<x>\"}]}", .loads = false },                                                                                                                          .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": \"5\", \"content\": \"<x>\"}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": -5, \"content\": \"<x>\"}]}", .loads = false },                                                                                                              .{ .body = "{\"model\": {" ++ vocab ++ "}, \"added_tokens\": [{\"id\": 99999999999, \"content\": \"<x>\"}]}", .loads = false },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": 5}", .loads = true },                                                                                                                                                 .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": 5}}", .loads = true },
        .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": {\"type\": \"Sequence\", \"pretokenizers\": [5, null, {\"type\": \"Split\", \"pattern\": 5}, {\"type\": \"Split\", \"pattern\": {\"Regex\": 5}}]}}", .loads = true }, .{ .body = "{\"model\": {" ++ vocab ++ "}, \"pre_tokenizer\": {\"type\": \"Split\", \"pattern\": 5}}", .loads = true },
        .{ .body = "", .loads = false },                                                                                                                                                                                                    .{ .body = "{\"model\": {\"vocab\": {\"a\"", .loads = false },
        .{ .body = "{\"model\": {\"vocab\": {\"\xff\xfe\": 0}}}", .loads = false },                                                                                                                                                         .{ .body = null, .loads = false },
    };
    var wrong: usize = 0;
    for (cases, 0..) |c, i| {
        var name_buf: [16]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{d}", .{i});
        var sub = try tmp.dir.createDirPathOpen(io, name, .{});
        defer sub.close(io);
        if (c.body) |b| try sub.writeFile(io, .{ .sub_path = "tokenizer.json", .data = b }) else try sub.createDirPath(io, "tokenizer.json");
        const dir = try sub.realPathFileAlloc(io, ".", testing.allocator);
        defer testing.allocator.free(dir);
        const end = inChild(loadTokenizerDir, dir);
        if (end != (if (c.loads) ChildEnd.ok else ChildEnd.failed)) {
            std.debug.print("\ntokenizer.json case {d} ({?s}): {t}\n", .{ i, c.body, end });
            wrong += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), wrong);
}

const shape_test_tokenizer =
    \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "<": 3, ">": 4, "s": 5, "t": 6, "u": 7, "x": 8},
    \\  "merges": [["a", "b"]]},
    \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}, {"id": 10, "content": "<t>", "special": true},
    \\  {"id": 11, "content": "<u>", "special": false}],
    \\ "pre_tokenizer": {"type": "ByteLevel"}}
;

fn parseAndFree(a: std.mem.Allocator, content: []const u8) !void {
    var tok = try parseTokenizerContent(testing.io, a, content);
    tok.deinit();
}

test "tokenizer: a tokenizer.json read that runs out of memory at any allocation frees all it made" {
    try testing.checkAllAllocationFailures(testing.allocator, parseAndFree, .{shape_test_tokenizer});
}

test "tokenizer: an added token with empty content is a named load error" {
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
        \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}, {"id": 12, "content": "", "special": true}]}
    ;
    try expectError(error.InvalidTokenizerJson, parseTokenizerContent(testing.io, testing.allocator, content));
}

test "tokenizer: a longer special that is not recognised hides neither a shorter one at its start nor one in its tail" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    // `<s>` and `<s>x` share a start; `<s>` also sits in the tail of `y<s>`.
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<s>", "<s>x", "y<s>" });
    defer deinitTestTokenizer(&tok);
    const Run = template_engine.Run;
    const s_id: u32 = 256;
    // The template's `<s>` then a client's `x`: `<s>x` straddles, so it is text, but `<s>` is all the template's.
    const one = try tok.encodeSpans(a, .{ .bytes = "<s>x", .origin = .input, .runs = &[_]Run{ .{ .end = 3, .origin = .template }, .{ .end = 4, .origin = .input } } });
    defer a.free(one);
    try testing.expectEqual(s_id, one[0]);
    // A client's `y` then the template's `<s>`: `y<s>` straddles; the `<s>` inside it is all the template's.
    const two = try tok.encodeSpans(a, .{ .bytes = "y<s>", .origin = .input, .runs = &[_]Run{ .{ .end = 1, .origin = .input }, .{ .end = 4, .origin = .template } } });
    defer a.free(two);
    try testing.expectEqual(s_id, two[two.len - 1]);
}

fn encodeByteFF(tok: *const Tokenizer) !void {
    const ids = try tok.encodeSpans(std.heap.page_allocator, .{ .bytes = "a\xffb<s>", .origin = .template });
    defer std.heap.page_allocator.free(ids);
    if (ids[ids.len - 1] != 256) return error.TestUnexpectedResult;
}

test "tokenizer: an empty special made by hand never enters the matcher, so an encode neither spins nor loses the others" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<s>", "" });
    defer deinitTestTokenizer(&tok);
    try testing.expectEqual(ChildEnd.ok, inChild(encodeByteFF, @as(*const Tokenizer, &tok)));
}

test "tokenizer: the vocab.json and merges.txt load takes only a vocab.json that is one JSON object" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "merges.txt", .data = "#version: 0.2\na b\n" });
    // The last one is not one JSON value: pasted into the document as text, it would add a key of its own.
    for ([_][]const u8{ "[]", "7", "{\"a\": \"x\"}", "{\"a\": 0, \"b\": 1}, \"ignore_merges\": true" }) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "vocab.json", .data = body });
        try expectError(error.InvalidTokenizerJson, loadTokenizerSlow(io, testing.allocator, dir));
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "vocab.json", .data = "{\"a\": 0, \"b\": 1, \"ab\": 2}" });
    var tok = try loadTokenizerSlow(io, testing.allocator, dir);
    defer tok.deinit();
    const ids = try tok.encode(testing.allocator, "ab");
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, &.{2}, ids);
}

fn encodeAndFree(a: std.mem.Allocator, tok: *const Tokenizer, text: []const u8) !void {
    a.free(try tok.encode(a, text));
}

test "tokenizer: an encode that runs out of memory at any allocation frees all it made" {
    var tok = try spanTestTokenizer(testing.allocator);
    defer tok.deinit();
    const text = "ab ab abab  a\n\nb 123 4567 <s>ab<t>x<u> tail words here and there, again and again.";
    try testing.checkAllAllocationFailures(testing.allocator, encodeAndFree, .{ @as(*const Tokenizer, &tok), text });
}

test "bindTemplate: a media placeholder is never sampled, and its text in an assistant turn is text" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    var diag: template_engine.Diagnostic = .{};
    // The template prints `<u>`, the media placeholder, where a request's image sits.
    var t = try template_engine.Template.compile(a, "{{ '<s>' }}{{ '<u>' }}", &diag);
    defer t.deinit();
    try tok.bindTemplate(.{ .facts = &t.facts, .turns = &.{}, .outside = &.{} }, &.{9}, &.{ 0, 11 });
    try testing.expectEqualSlices(u32, &.{ 10, 11 }, tok.reserved_ids);
    const in_turn = try tok.encodeSpans(a, .{ .bytes = "<u>", .origin = .assistant });
    defer a.free(in_turn);
    try testing.expectEqualSlices(u32, &.{ 3, 7, 4 }, in_turn);
    const placed = try tok.encodeSpans(a, .{ .bytes = "<u>", .origin = .template });
    defer a.free(placed);
    try testing.expectEqualSlices(u32, &.{11}, placed);
}

const ignore_merges_json =
    \\{"model": {"type": "BPE", "ignore_merges": true, "vocab": {"/": 0, "x": 1, "a": 2}, "merges": []},
    \\ "added_tokens": [{"id": 9, "content": "/x", "special": false}],
    \\ "pre_tokenizer": {"type": "ByteLevel"}}
;

test "ignore_merges: an added token's text in client input is text, and the template's is the token" {
    const a = testing.allocator;
    var tok = try parseTokenizerContent(testing.io, a, ignore_merges_json);
    defer tok.deinit();
    for ([_][]const u8{ "/x", "a/x" }) |text| {
        const ids = try tok.encodeSpans(a, .{ .bytes = text, .origin = .input });
        defer a.free(ids);
        try testing.expect(std.mem.indexOfScalar(u32, ids, 9) == null);
    }
    const typed = try tok.encodeSpans(a, .{ .bytes = "/x", .origin = .input });
    defer a.free(typed);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, typed);
    const placed = try tok.encodeSpans(a, .{ .bytes = "/x", .origin = .template });
    defer a.free(placed);
    try testing.expectEqualSlices(u32, &.{9}, placed);
    const decoded = try tok.decode(a, &.{9});
    defer a.free(decoded);
    try testing.expectEqualStrings("/x", decoded);
}

test "an added token spelled <tag:opensource> answers to and decodes as <tag> where the pack has no <tag>" {
    const a = testing.allocator;
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "<": 1, ">": 2}, "merges": []},
        \\ "added_tokens": [{"id": 9, "content": "<think:opensource>", "special": false},
        \\  {"id": 10, "content": "</think:opensource>", "special": false},
        \\  {"id": 11, "content": "<tool_call:opensource>", "special": false},
        \\  {"id": 12, "content": "<arg_key:opensource>", "special": false},
        \\  {"id": 13, "content": "<tool_calls:opensource>", "special": false},
        \\  {"id": 14, "content": "<tool_response:opensource>", "special": true}],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, content);
    defer tok.deinit();
    // The server finds the reasoning markers by their plain text (the budget's closer, the prompt's opener).
    try testing.expectEqual(@as(?u32, 9), tok.specialTokenId("<think>"));
    try testing.expectEqual(@as(?u32, 10), tok.specialTokenId("</think>"));
    const closer = try tok.encode(a, "</think>");
    defer a.free(closer);
    try testing.expectEqualSlices(u32, &.{10}, closer);
    // The template's own spelling still encodes to its token.
    const own = try tok.encode(a, "<think:opensource>");
    defer a.free(own);
    try testing.expectEqualSlices(u32, &.{9}, own);
    // Decoded output reads in the plain spelling every splitter and parser takes; the calls' outer wrapper and the
    // tool-result tags (a prompt-side special) keep theirs.
    const text = try tok.decode(a, &.{ 9, 0, 10, 11, 12, 13, 14 });
    defer a.free(text);
    try testing.expectEqualStrings("<think>a</think><tool_call><arg_key><tool_calls:opensource><tool_response:opensource>", text);
}

test "a load names the tokenizer.json components it does not apply in one [load] line, and the NFC it applies" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const log_path = try std.fmt.allocPrint(a, "{s}/t.log", .{root});
    defer a.free(log_path);
    const content =
        \\{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "normalizer": {"type": "NFC"},
        \\ "decoder": {"type": "Metaspace"}, "post_processor": {"type": "ByteLevel"},
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    try log.openFile(log_path, 0);
    var tok = parseTokenizerContent(io, a, content) catch |e| {
        log.closeFile();
        return e;
    };
    defer tok.deinit();
    log.closeFile();
    const logged = try tmp.dir.readFileAlloc(io, "t.log", a, .limited(1 << 20));
    defer a.free(logged);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, logged, "[load] tokenizer.json components the engine does not apply: "));
    try testing.expect(std.mem.indexOf(u8, logged, ": pre_tokenizer (read with the legacy word rules) ByteLevel; decoder Metaspace\n") != null);
    // An NFC normalizer is applied, to request text only, and the load says so.
    try testing.expect(std.mem.indexOf(u8, logged, "[load] tokenizer.json normalizer NFC: applied to request text, never to a reply\n") != null);
    try testing.expect(tok.nfc_input);
}

test "a tokenizer.json whose pipeline the engine applies in full names nothing" {
    const a = testing.allocator;
    const json =
        \\{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "normalizer": null,
        \\ "decoder": {"type": "ByteLevel"}, "post_processor": {"type": "ByteLevel"}, "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    try testing.expect(tok.parsed_json == null);
    tok.word_rules = .letters;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const unapplied = try unappliedComponents(a, parsed.value.object, &tok);
    defer a.free(unapplied);
    try testing.expectEqualStrings("", unapplied);
}

test "a normalizer that is an empty Sequence normalizes nothing, so the load names no unapplied normalizer; one with a step is named" {
    const a = testing.allocator;
    for ([_]struct { normalizer: []const u8, want: []const u8 }{
        .{ .normalizer = "{\"type\": \"Sequence\", \"normalizers\": []}", .want = "" },
        .{ .normalizer = "{\"type\": \"Sequence\", \"normalizers\": [{\"type\": \"Lowercase\"}]}", .want = "normalizer Sequence" },
        .{ .normalizer = "{\"type\": \"Sequence\"}", .want = "normalizer Sequence" },
    }) |case| {
        const json = try std.fmt.allocPrint(a,
            \\{{"model": {{"type": "BPE", "vocab": {{"a": 0}}, "merges": []}}, "normalizer": {s},
            \\ "decoder": {{"type": "ByteLevel"}}, "post_processor": {{"type": "ByteLevel"}}, "pre_tokenizer": {{"type": "ByteLevel"}}}}
        , .{case.normalizer});
        defer a.free(json);
        var tok = try parseTokenizerContent(testing.io, a, json);
        defer tok.deinit();
        tok.word_rules = .letters;
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer parsed.deinit();
        const unapplied = try unappliedComponents(a, parsed.value.object, &tok);
        defer a.free(unapplied);
        try testing.expectEqualStrings(case.want, unapplied);
    }
}

test "tokenizer: parseTokenizerContent releases its page_allocator JSON AST and keeps compact pooled strings owned by caller allocator" {
    const a = testing.allocator;
    const raw = try a.dupe(u8,
        \\{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2},
        \\  "merges": [["a", "b"], "x y"]},
        \\ "added_tokens": [{"id": 9, "content": "<s>", "special": true}],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    );
    var tok = try parseTokenizerContent(testing.io, a, raw);
    defer tok.deinit();
    // Overwrite and free input buffer: tokenizer must hold no slices into it or the unmapped JSON AST.
    @memset(raw, 'Z');
    a.free(raw);
    try testing.expect(tok.parsed_json == null);
    try testing.expect(tok.borrowed_strings);
    // "a" + "b" + "ab" (4) + non-vocab merge halves "x" + "y" (2) + "<s>" (3) = 9 bytes (dedups vocab merge halves "a","b").
    try testing.expectEqual(@as(usize, 9), tok.string_pool.len);
    const ids = try tok.encode(a, "ab<s>");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{ 2, 9 }, ids);
    const text = try tok.decode(a, ids);
    defer a.free(text);
    try testing.expectEqualStrings("ab<s>", text);
}

test "tokenizer: empty pool, empty-key vocab, duplicate non-vocab merges, and loadTokenizerSlow clean up with zero leaks" {
    const a = testing.allocator;
    // Empty vocab/merges/added_tokens -> 0-byte pool.
    {
        var empty_tok = try parseTokenizerContent(testing.io, a, "{\"model\": {\"type\": \"BPE\", \"vocab\": {}}}");
        defer empty_tok.deinit();
        try testing.expect(empty_tok.parsed_json == null);
        try testing.expectEqual(@as(usize, 0), empty_tok.string_pool.len);
    }
    // Empty-string vocab key + duplicate non-vocab merge halves.
    {
        var tok = try parseTokenizerContent(testing.io, a, "{\"model\": {\"type\": \"BPE\", \"vocab\": {\"\": 0}, \"merges\": [\"u v\", \"u v\"]}}");
        defer tok.deinit();
        try testing.expectEqual(@as(usize, 4), tok.string_pool.len);
        try testing.expectEqual(@as(?u32, 0), tok.vocab.get(""));
    }
    // Slow loader (`vocab.json` + `merges.txt`): unmaps page_allocator ASTs and encodes/decodes cleanly.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "vocab.json", .data = "{\"a\": 0, \"b\": 1, \"ab\": 2}" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "merges.txt", .data = "#version: 0.2\na b\n" });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_path = path_buf[0..try tmp.dir.realPath(testing.io, &path_buf)];
    var slow = try loadTokenizerSlow(testing.io, a, dir_path);
    defer slow.deinit();
    try testing.expect(slow.parsed_json == null);
    try testing.expect(slow.borrowed_strings);
    const ids = try slow.encode(a, "ab");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{2}, ids);
    const decoded = try slow.decode(a, ids);
    defer a.free(decoded);
    try testing.expectEqualStrings("ab", decoded);
}

test "encode: a lead byte cut off at the end of a segment is read as one byte, whatever follows" {
    const a = testing.allocator;
    var tok = try spanTestTokenizer(a);
    defer tok.deinit();
    for ([_][]const u8{ "ab\xe4\xb8", "ab\xf0\x9f\x98", "ab\xc3", "\xe4" }) |text| {
        const alone = try tok.encode(a, text);
        defer a.free(alone);
        const spelled = try std.mem.concat(a, u8, &.{ text, "<s>" });
        defer a.free(spelled);
        const closed = try tok.encode(a, spelled);
        defer a.free(closed);
        try testing.expectEqualSlices(u32, alone, closed[0 .. closed.len - 1]);
        try testing.expectEqual(@as(u32, 9), closed[closed.len - 1]);
    }
}

test "Qwen pack: request text in NFD encodes as transformers encodes it, and an NFD reply keeps the ids it was generated as" {
    const a = testing.allocator;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try @import("../test_models.zig").packPath(&buf, "Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw");
    var tok = loadTokenizer(testing.io, a, dir) catch return error.SkipZigTest;
    defer tok.deinit();
    try testing.expect(tok.nfc_input);
    // transformers 5.22.2, AutoTokenizer.encode on the pack's tokenizer.json.
    const cases = [_]struct { text: []const u8, ids: []const u32 }{
        .{ .text = "e\u{301}", .ids = &.{933} },
        .{ .text = "caf\u{e9} cafe\u{301}", .ids = &.{ 895, 56868, 50203 } },
        .{ .text = "\u{c5}ngstr\u{f6}m A\u{30a}ngstro\u{308}m", .ids = &.{ 169111, 938, 485, 82628, 76533, 938, 485, 82628 } },
        .{ .text = "\u{1100}\u{1161}\u{11a8}", .ids = &.{149252} },
    };
    for (cases) |c| {
        const ids = try tok.encodeSpans(a, .{ .bytes = c.text, .origin = .input });
        defer a.free(ids);
        try testing.expectEqualSlices(u32, c.ids, ids);
        const reply = try tok.encodeSpans(a, .{ .bytes = c.text, .origin = .assistant });
        defer a.free(reply);
        const back = try tok.decode(a, reply);
        defer a.free(back);
        try testing.expectEqualStrings(c.text, back);
    }
    const nfd_reply = try tok.encodeSpans(a, .{ .bytes = "e\u{301}", .origin = .assistant });
    defer a.free(nfd_reply);
    try testing.expect(!std.mem.eql(u32, &.{933}, nfd_reply));
}

test "loadTokenizer falls back to tokenizer-compat/tokenizer.json when root tokenizer.json is absent" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tokenizer-compat");
    const compat_json =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "model":{"type":"BPE","ignore_merges":true,
        \\   "vocab":{"a":0,"b":1,"ab":2},"merges":[]}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = compat_json });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var tok = try loadTokenizer(io, a, dir);
    defer tok.deinit();
    try testing.expect(tok.ignore_merges);
    const ids = try tok.encode(a, "ab");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{2}, ids);

    // Root tokenizer.json still takes precedence when present.
    const root_json =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "model":{"type":"BPE","ignore_merges":false,
        \\   "vocab":{"a":0,"b":1,"ab":2},"merges":[]}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = root_json });
    var tok_root = try loadTokenizer(io, a, dir);
    defer tok_root.deinit();
    try testing.expect(!tok_root.ignore_merges);
    const root_ids = try tok_root.encode(a, "ab");
    defer a.free(root_ids);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, root_ids);
}

test "Tokenizer.encodeRequest applies NFC normalization matching encodeSpans(.input) while encode keeps template specials" {
    const a = testing.allocator;
    const json =
        \\{"normalizer":{"type":"NFC"},
        \\ "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "added_tokens":[{"id":4,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"e":0,"\u00c3":1,"\u00a9":2,"\u00c3\u00a9":3,"<|im_end|>":4},"merges":["\u00c3 \u00a9"]}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    try testing.expect(tok.nfc_input);

    // Byte-level UTF-8 of NFD "e\u{0301}" (0x65, 0xCC, 0x81) normalizes under NFC to UTF-8 "é" (0xC3, 0xA9 -> token 3).
    const nfd = "e\u{0301}";
    const nfc_s = "\u{00e9}";
    const req_nfd = try tok.encodeRequest(a, nfd);
    defer a.free(req_nfd);
    const req_nfc = try tok.encodeRequest(a, nfc_s);
    defer a.free(req_nfc);
    const span_nfd = try tok.encodeSpans(a, .{ .bytes = nfd, .origin = .input });
    defer a.free(span_nfd);
    try testing.expectEqualSlices(u32, &.{3}, req_nfc);
    try testing.expectEqualSlices(u32, req_nfc, req_nfd);
    try testing.expectEqualSlices(u32, span_nfd, req_nfd);

    // Engine/template `encode` keeps special tokens intact while `encodeRequest` treats them as literal text.
    const sp = try tok.encode(a, "<|im_end|>");
    defer a.free(sp);
    try testing.expectEqualSlices(u32, &.{4}, sp);
    const req_sp = try tok.encodeRequest(a, "<|im_end|>");
    defer a.free(req_sp);
    try testing.expect(!std.mem.eql(u32, &.{4}, req_sp));
}

test "encodeSpans with NFC advances origin-run cursor monotonically across many turns and preserves exact parity" {
    const a = testing.allocator;
    const Run = template_engine.Run;
    const json =
        \\{"normalizer":{"type":"NFC"},
        \\ "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "added_tokens":[{"id":7,"content":"<|im_start|>","special":true},{"id":8,"content":"<|im_end|>","special":true}],
        \\ "model":{"type":"BPE",
        \\   "vocab":{"e":0,"\u00c3":1,"\u00a9":2,"\u00c3\u00a9":3,"\u00cc":4,"\u0123":5,"a":6,"<|im_start|>":7,"<|im_end|>":8},
        \\   "merges":["\u00c3 \u00a9"]}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    try testing.expect(tok.nfc_input);

    // Byte-level UTF-8 of NFD "e\u{0301}" (0x65, 0xCC, 0x81 -> tokens 0, 4, 5) vs NFC "é" (0xC3, 0xA9 -> token 3).
    const nfd = "e\u{0301}";
    const input_only = try tok.encodeSpans(a, .{ .bytes = nfd, .origin = .input });
    defer a.free(input_only);
    try testing.expectEqualSlices(u32, &.{3}, input_only);
    const assistant_only = try tok.encodeSpans(a, .{ .bytes = nfd, .origin = .assistant });
    defer a.free(assistant_only);
    try testing.expectEqualSlices(u32, &.{ 0, 4, 5 }, assistant_only);

    // Build a 512-turn prompt with ~2.5k origin runs alternating template specials, input NFD, and assistant NFD.
    const n_turns: usize = 512;
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(a);
    var runs: std.ArrayList(Run) = .empty;
    defer runs.deinit(a);
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(a);

    for (0..n_turns) |_| {
        try bytes.appendSlice(a, "<|im_start|>");
        try runs.append(a, .{ .end = bytes.items.len, .origin = .template });
        try expected.append(a, 7);

        // Multi-run segment without an intervening special: template "a" + input NFD "e\u{0301}".
        try bytes.appendSlice(a, "a");
        try runs.append(a, .{ .end = bytes.items.len, .origin = .template });
        try bytes.appendSlice(a, nfd);
        try runs.append(a, .{ .end = bytes.items.len, .origin = .input });
        try expected.appendSlice(a, &.{ 6, 3 });

        try bytes.appendSlice(a, "<|im_end|>");
        try runs.append(a, .{ .end = bytes.items.len, .origin = .template });
        try expected.append(a, 8);

        // Assistant NFD must NOT be normalized to NFC.
        try bytes.appendSlice(a, nfd);
        try runs.append(a, .{ .end = bytes.items.len, .origin = .assistant });
        try expected.appendSlice(a, &.{ 0, 4, 5 });
    }

    const got = try tok.encodeSpans(a, .{ .bytes = bytes.items, .origin = .template, .runs = runs.items });
    defer a.free(got);
    try testing.expectEqualSlices(u32, expected.items, got);
}

test "SpecialScan.findNextStart matches scalar reference for 0..6 distinct starts, all lanes 0..15, and tails" {
    const a = testing.allocator;
    const Scalar = struct {
        fn findNext(scan: *const SpecialScan, bytes: []const u8, from: usize) ?usize {
            var pos = from;
            while (pos < bytes.len) : (pos += 1) {
                if (scan.startingWith(bytes[pos]).len > 0) return pos;
            }
            return null;
        }
    };

    // Distinct first-byte sets covering 0, 1, 2, 3, 4 (SIMD), and 5, 6 (scalar fallback),
    // including 0x00 and 0xFF boundary bytes.
    const cases = [_]struct {
        tokens: []const []const u8,
        expected_count: u8,
    }{
        .{ .tokens = &.{}, .expected_count = 0 },
        .{ .tokens = &.{""}, .expected_count = 0 },
        .{ .tokens = &.{ "<|a|>", "<|b|>" }, .expected_count = 1 },
        .{ .tokens = &.{ "<|a|>", "[BOS]" }, .expected_count = 2 },
        .{ .tokens = &.{ "<|a|>", "[BOS]", "{X}" }, .expected_count = 3 },
        .{ .tokens = &.{ "\x00a", "<|a|>", "[BOS]", "\xffz" }, .expected_count = 4 },
        .{ .tokens = &.{ "<|a|>", "[BOS]", "{X}", "(Y)", "#Z" }, .expected_count = 5 },
        .{ .tokens = &.{ "<|a|>", "[BOS]", "{X}", "(Y)", "#Z", "@W" }, .expected_count = 5 },
    };

    for (cases) |c| {
        const json =
            \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
            \\ "model":{"type":"BPE","vocab":{"a":0},"merges":[]}}
        ;
        var tok = try parseTokenizerContent(testing.io, a, json);
        defer tok.deinit();
        for (c.tokens, 0..) |sp, idx| {
            try tok.special_tokens.put(sp, @intCast(100 + idx));
        }

        var scan = try SpecialScan.init(&tok, a);
        defer scan.deinit(a);
        try testing.expectEqual(c.expected_count, scan.start_count);

        // No-match buffer across lengths 0..55 (including 15, 16, 17, 31, 32, 33).
        var buf: [55]u8 = @splat('q');
        for ([_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 55 }) |len| {
            try testing.expectEqual(Scalar.findNext(&scan, buf[0..len], 0), scan.findNextStart(buf[0..len], 0));
            try testing.expectEqual(@as(?usize, null), scan.findNextStart(buf[0..len], len));
        }

        // Single hit placed at EVERY offset 0..54 (covers lanes 0..15 in chunks 0/1/2, esp. lane 15, and tail 48..54).
        for (c.tokens) |sp| {
            if (sp.len == 0) continue;
            const first_byte = sp[0];
            for (0..buf.len) |hit_pos| {
                buf[hit_pos] = first_byte;
                // Check from=0, from=hit_pos (lane 0), and from=hit_pos+1 (past match).
                try testing.expectEqual(Scalar.findNext(&scan, &buf, 0), scan.findNextStart(&buf, 0));
                try testing.expectEqual(@as(?usize, hit_pos), scan.findNextStart(&buf, 0));
                try testing.expectEqual(@as(?usize, hit_pos), scan.findNextStart(&buf, hit_pos));
                try testing.expectEqual(@as(?usize, null), scan.findNextStart(&buf, hit_pos + 1));
                // Also verify with a non-zero `from` that shifts `hit_pos` onto lane 15 of a chunk.
                if (hit_pos >= 15) {
                    const from_lane15 = hit_pos - 15;
                    try testing.expectEqual(@as(?usize, hit_pos), scan.findNextStart(&buf, from_lane15));
                }
                buf[hit_pos] = 'q';
            }
        }
    }
}

test "encodeSpans SIMD special scan handles lane 0..15 false positives, origin-blocked specials, and tail matches" {
    const a = testing.allocator;
    const Run = template_engine.Run;
    // Small byte-level vocab containing ASCII letters, '<', '[', '>', ']', '|', 's', 'e', 'x', ' '.
    const json =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "added_tokens":[
        \\   {"id":20,"content":"<|s|>","special":true},
        \\   {"id":21,"content":"[E]","special":true}
        \\ ],
        \\ "model":{"type":"BPE",
        \\   "vocab":{"a":0,"b":1,"<":2,">":3,"|":4,"s":5,"[":6,"]":7,"E":8,"x":9,"<|s|>":20,"[E]":21},
        \\   "merges":[]}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    // Block id 20 (`<|s|>`) in assistant origin while keeping id 21 (`[E]`) allowed.
    const blocked = try a.dupe(u32, &.{20});
    tok.assistant_blocked = blocked;

    // 1. Place false-positive '<' and real '<|s|>' at every lane 0..15 and in the tail.
    for (0..22) |lane| {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(a);
        try bytes.appendNTimes(a, 'a', lane);
        try bytes.append(a, '<'); // false positive at `lane` (especially lane 15!)
        try bytes.appendSlice(a, "b<|s|>a[E]x");

        const got = try tok.encodeSpans(a, .{ .bytes = bytes.items, .origin = .template });
        defer a.free(got);

        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(a);
        try expected.appendNTimes(a, 0, lane);
        try expected.appendSlice(a, &.{ 2, 1, 20, 0, 21, 9 });
        try testing.expectEqualSlices(u32, expected.items, got);
    }

    // 2. Origin-blocked special followed immediately by valid special inside the SAME 16-byte chunk:
    //    bytes = "a<|s|>[E]b" (len 10) + padded to 32 bytes.
    //    `assistant` origin blocks <|s|> (20) -> literal tokens [2, 4, 5, 4, 3], then recognises [E] (21).
    {
        const s = "a<|s|>[E]baaaaaaaaaaaaaaaa<|s|>";
        const runs = [_]Run{
            .{ .end = 10, .origin = .assistant },
            .{ .end = s.len, .origin = .template },
        };
        const got = try tok.encodeSpans(a, .{ .bytes = s, .origin = .template, .runs = &runs });
        defer a.free(got);

        var expected: std.ArrayList(u32) = .empty;
        defer expected.deinit(a);
        try expected.appendSlice(a, &.{ 0, 2, 4, 5, 4, 3, 21, 1 });
        try expected.appendNTimes(a, 0, 16);
        try expected.append(a, 20);
        try testing.expectEqualSlices(u32, expected.items, got);
    }

    // 3. Input-origin run containing a special immediately followed by a template-origin special within 16 bytes.
    {
        const s = "<|s|><|s|>";
        const runs = [_]Run{
            .{ .end = 5, .origin = .input },
            .{ .end = 10, .origin = .template },
        };
        const got = try tok.encodeSpans(a, .{ .bytes = s, .origin = .template, .runs = &runs });
        defer a.free(got);
        try testing.expectEqualSlices(u32, &.{ 2, 4, 5, 4, 3, 20 }, got);
    }
}

test "Tokenizer.utf8ReplaceAlloc SIMD ASCII scan matches scalar reference across lengths 0..257, lane offsets, and ill-formed UTF-8" {
    const a = testing.allocator;
    const Scalar = struct {
        fn ref(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
            const fffd = "\xef\xbf\xbd";
            var out = std.ArrayList(u8).empty;
            errdefer out.deinit(allocator);
            var i: usize = 0;
            while (i < bytes.len) {
                const b0 = bytes[i];
                if (b0 < 0x80) {
                    try out.append(allocator, b0);
                    i += 1;
                } else if (b0 >= 0xC2 and b0 <= 0xDF) {
                    if (i + 1 < bytes.len and bytes[i + 1] >= 0x80 and bytes[i + 1] <= 0xBF) {
                        try out.appendSlice(allocator, bytes[i .. i + 2]);
                        i += 2;
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 1;
                    }
                } else if (b0 >= 0xE0 and b0 <= 0xEF) {
                    const b1_lo: u8 = if (b0 == 0xE0) 0xA0 else 0x80;
                    const b1_hi: u8 = if (b0 == 0xED) 0x9F else 0xBF;
                    if (i + 1 < bytes.len and bytes[i + 1] >= b1_lo and bytes[i + 1] <= b1_hi) {
                        if (i + 2 < bytes.len and bytes[i + 2] >= 0x80 and bytes[i + 2] <= 0xBF) {
                            try out.appendSlice(allocator, bytes[i .. i + 3]);
                            i += 3;
                        } else {
                            try out.appendSlice(allocator, fffd);
                            i += 2;
                        }
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 1;
                    }
                } else if (b0 >= 0xF0 and b0 <= 0xF4) {
                    const b1_lo: u8 = if (b0 == 0xF0) 0x90 else 0x80;
                    const b1_hi: u8 = if (b0 == 0xF4) 0x8F else 0xBF;
                    if (i + 1 < bytes.len and bytes[i + 1] >= b1_lo and bytes[i + 1] <= b1_hi) {
                        if (i + 2 < bytes.len and bytes[i + 2] >= 0x80 and bytes[i + 2] <= 0xBF) {
                            if (i + 3 < bytes.len and bytes[i + 3] >= 0x80 and bytes[i + 3] <= 0xBF) {
                                try out.appendSlice(allocator, bytes[i .. i + 4]);
                                i += 4;
                            } else {
                                try out.appendSlice(allocator, fffd);
                                i += 3;
                            }
                        } else {
                            try out.appendSlice(allocator, fffd);
                            i += 2;
                        }
                    } else {
                        try out.appendSlice(allocator, fffd);
                        i += 1;
                    }
                } else {
                    try out.appendSlice(allocator, fffd);
                    i += 1;
                }
            }
            return out.toOwnedSlice(allocator);
        }
    };

    // 1. Pure ASCII for every length 0..257 (inclusive).
    var ascii: [257]u8 = undefined;
    for (&ascii, 0..) |*b, idx| b.* = @intCast(idx % 0x80);
    for (0..ascii.len + 1) |len| {
        const got = try Tokenizer.utf8ReplaceAlloc(a, ascii[0..len]);
        defer a.free(got);
        try testing.expectEqualSlices(u8, ascii[0..len], got);
    }

    // 2. Valid multi-byte UTF-8 and every ill-formed UTF-8 category placed at every lane 0..15,
    //    straddling 16-byte boundaries (offsets 12..19), and at EOF.
    const sequences = [_][]const u8{
        "\xc3\xa9", // valid 2-byte (é)
        "\xed\x95\x9c", // valid 3-byte (한)
        "\xf0\x9f\x9a\x80", // valid 4-byte (🚀)
        "\xc0\x80", // overlong 2-byte
        "\xc1\xbf", // overlong 2-byte
        "\xe0\x80\x80", // overlong 3-byte
        "\xed\xa0\x80", // UTF-16 high surrogate
        "\xed\xbf\xbf", // UTF-16 low surrogate
        "\xf0\x80\x80\x80", // overlong 4-byte
        "\xf4\x90\x80\x80", // > U+10FFFF
        "\xf5\x80\x80\x80", // invalid 4-byte lead
        "\xc3", // truncated 2-byte
        "\xe2\x82", // truncated 3-byte
        "\xf0\x9f\x9a", // truncated 4-byte
        "\x80", // lone continuation (min)
        "\xbf", // lone continuation (max)
        "\xff", // invalid byte
        "\xc3\xa9\x80\xf0\x9f\x9a\x80\xff", // mixed valid + invalid
    };

    for (sequences) |seq| {
        // Test prefix lengths 0..33 (every lane 0..15 twice + boundary straddles) with suffix 0, 1, 16, 19.
        for (0..34) |prefix_len| {
            for ([_]usize{ 0, 1, 16, 19 }) |suffix_len| {
                var input: std.ArrayList(u8) = .empty;
                defer input.deinit(a);
                try input.appendNTimes(a, 'x', prefix_len);
                try input.appendSlice(a, seq);
                try input.appendNTimes(a, 'y', suffix_len);

                const expected = try Scalar.ref(a, input.items);
                defer a.free(expected);
                const got = try Tokenizer.utf8ReplaceAlloc(a, input.items);
                defer a.free(got);
                try testing.expectEqualSlices(u8, expected, got);
            }
        }
    }
}

test "byte_to_utf8 comptime LUT matches buildBytesToUnicode for all 256 bytes" {
    const cp_table = buildBytesToUnicode();
    for (0..256) |b| {
        var expected_buf: [4]u8 = undefined;
        const expected_len = try std.unicode.utf8Encode(cp_table[b], &expected_buf);
        try testing.expect(expected_len == 1 or expected_len == 2);
        const entry = byte_to_utf8[b];
        try testing.expectEqual(@as(usize, entry.len), expected_len);
        try testing.expectEqualSlices(u8, expected_buf[0..expected_len], entry.slice());
        if (entry.len == 1) try testing.expectEqual(@as(u8, 0), entry.buf[1]);
    }
}

test "encodeByteLevel scratch reuse: bit-exact parity and dramatically lower allocation count" {
    const CountingAllocator = struct {
        child: std.mem.Allocator,
        alloc_count: usize = 0,
        remap_count: usize = 0,
        free_count: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }

        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.alloc_count += 1;
            return self.child.rawAlloc(len, alignment, ret_addr);
        }

        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.child.rawResize(memory, alignment, new_len, ret_addr);
        }

        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.remap_count += 1;
            return self.child.rawRemap(memory, alignment, new_len, ret_addr);
        }

        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.free_count += 1;
            self.child.rawFree(memory, alignment, ret_addr);
        }
    };

    const NaiveRef = struct {
        fn encodeByteLevel(tok: *const Tokenizer, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
            var words = std.ArrayList([]const u8).empty;
            defer words.deinit(allocator);
            try gpt2PreTokenizeRules(allocator, text, tok.digit_group, tok.word_rules, &words);

            var all_ids = std.ArrayList(u32).empty;
            errdefer all_ids.deinit(allocator);

            for (words.items) |word| {
                var unicode_str = std.ArrayList(u8).empty;
                defer unicode_str.deinit(allocator);
                for (word) |byte| {
                    const cp = tok.byte_to_unicode[byte];
                    var utf8_buf: [4]u8 = undefined;
                    const len = std.unicode.utf8Encode(cp, &utf8_buf) catch 1;
                    try unicode_str.appendSlice(allocator, utf8_buf[0..len]);
                }
                const ids = try tok.bpeMerge(allocator, unicode_str.items);
                defer allocator.free(ids);
                try all_ids.appendSlice(allocator, ids);
            }
            return all_ids.toOwnedSlice(allocator);
        }
    };

    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tok = try byteTokenizerForTests(a, arena, &.{ "<|im_start|>", "<|im_end|>" });
    defer deinitTestTokenizer(&tok);

    const g = "\u{0120}";
    const merge_pairs = [_][2][]const u8{
        .{ "h", "e" },
        .{ "l", "l" },
        .{ "he", "ll" },
        .{ "hell", "o" },
        .{ g, "h" },
        .{ g ++ "h", "e" },
        .{ g ++ "he", "ll" },
        .{ g ++ "hell", "o" },
        .{ "t", "h" },
        .{ "th", "e" },
        .{ g, "t" },
        .{ g ++ "t", "h" },
        .{ g ++ "th", "e" },
        .{ "i", "n" },
        .{ "in", "g" },
        .{ "c", "o" },
        .{ "co", "n" },
        .{ "con", "s" },
        .{ "cons", "t" },
        .{ g, g },
    };
    var next_id: u32 = 300;
    for (merge_pairs, 0..) |mp, rank| {
        const l = try arena.dupe(u8, mp[0]);
        const r = try arena.dupe(u8, mp[1]);
        const merged = try std.mem.concat(arena, u8, &.{ l, r });
        if (!tok.vocab.contains(merged)) {
            try tok.vocab.put(merged, next_id);
            try tok.id_to_token.put(next_id, merged);
            next_id += 1;
        }
        try tok.merge_ranks.put(.{ .left = l, .right = r }, @intCast(rank));
    }
    // Add a whole-word vocab entry unreachable by merges to exercise `ignore_merges = true`.
    const whole_word = try arena.dupe(u8, g ++ "world");
    try tok.vocab.put(whole_word, next_id);
    try tok.id_to_token.put(next_id, whole_word);

    // 1. Empty input: exact parity and zero heap allocations.
    {
        var counter = CountingAllocator{ .child = a };
        const got = try tok.encodeByteLevel(counter.allocator(), "");
        defer counter.allocator().free(got);
        try testing.expectEqual(@as(usize, 0), got.len);
        try testing.expectEqual(@as(usize, 0), counter.alloc_count);
    }

    // 2. Single word, repeated words, and multi-KB prose/code/UTF-8 prompts.
    var multi_kb: std.ArrayList(u8) = .empty;
    defer multi_kb.deinit(a);
    const sample_chunk =
        \\The quick brown fox jumps over the lazy dog; hello world!
        \\const value: usize = 123456; // café naïve résumé 日本語 🚀
        \\fn encode(text: []const u8) ![]u32 { return testing_hello(text); }
        \\
    ;
    while (multi_kb.items.len < 8192) {
        try multi_kb.appendSlice(a, sample_chunk);
    }

    var repeated: std.ArrayList(u8) = .empty;
    defer repeated.deinit(a);
    for (0..300) |_| try repeated.appendSlice(a, " hello world");

    var mixed: std.ArrayList(u8) = .empty;
    defer mixed.deinit(a);
    for (0..32) |_| try mixed.appendSlice(a, " abc\x00\xff\xc0 hello 世界 🚀 world!");

    const cases = [_][]const u8{
        "hello",
        repeated.items,
        mixed.items,
        multi_kb.items,
    };

    for ([_]bool{ false, true }) |ignore_merges| {
        tok.ignore_merges = ignore_merges;
        for (cases) |input| {
            var ref_counter = CountingAllocator{ .child = a };
            const expected = try NaiveRef.encodeByteLevel(&tok, ref_counter.allocator(), input);
            defer ref_counter.allocator().free(expected);

            var opt_counter = CountingAllocator{ .child = a };
            const got = try tok.encodeByteLevel(opt_counter.allocator(), input);
            defer opt_counter.allocator().free(got);

            try testing.expectEqualSlices(u32, expected, got);

            // On multi-KB inputs, scratch reuse eliminates >95% of allocations.
            if (input.len >= 4096) {
                try testing.expect(ref_counter.alloc_count > 1000);
                try testing.expect(opt_counter.alloc_count * 20 < ref_counter.alloc_count);
            }
        }
    }
    tok.ignore_merges = false;

    // 3. Multi-segment `encode` with special tokens shares scratch across segments too.
    {
        var chat_prompt: std.ArrayList(u8) = .empty;
        defer chat_prompt.deinit(a);
        for (0..32) |_| {
            try chat_prompt.appendSlice(a, "<|im_start|>user\n");
            try chat_prompt.appendSlice(a, sample_chunk);
            try chat_prompt.appendSlice(a, "<|im_end|>\n");
        }
        var counter = CountingAllocator{ .child = a };
        const ids = try tok.encode(counter.allocator(), chat_prompt.items);
        const allocs_before_free = counter.alloc_count;
        counter.allocator().free(ids);
        try testing.expectEqual(allocs_before_free, counter.free_count);
        // 32 segments (~1,500+ words) should require only O(log N) total allocations.
        try testing.expect(allocs_before_free <= 64);
    }

    // 4. Unknown-byte fallback inside `bpeMergeInto`: missing vocab symbol falls back via `byte_to_utf8`.
    {
        var vocab = std.StringHashMap(u32).init(a);
        defer vocab.deinit();
        try vocab.put("a", 1);
        // Put the UTF-8 byte-mapped form of 0xC3 and 0xA9 (UTF-8 bytes of 'é'),
        // while omitting 'é' itself so `bpeMergeInto` executes the byte fallback.
        try vocab.put(byte_to_utf8[0xC3].slice(), 201);
        try vocab.put(byte_to_utf8[0xA9].slice(), 202);

        var merge_ranks = std.HashMap(Tokenizer.MergePair, u32, Tokenizer.MergePairContext, std.hash_map.default_max_load_percentage).init(a);
        defer merge_ranks.deinit();
        var id_to_token = std.AutoHashMap(u32, []const u8).init(a);
        defer id_to_token.deinit();
        var special_tokens = std.StringHashMap(u32).init(a);
        defer special_tokens.deinit();

        var unk_tok = makeBpeTestTokenizer(a, &vocab, &merge_ranks, &id_to_token, &special_tokens);
        defer unk_tok.unicode_to_byte.deinit();

        const ids = try unk_tok.bpeMerge(a, "a\xc3\xa9");
        defer a.free(ids);
        try testing.expectEqualSlices(u32, &[_]u32{ 1, 201, 202 }, ids);
    }
}

test "gpt2PreTokenizeRules: vector ASCII runs match the scalar reference across edge lengths and adversarial input" {
    const a = testing.allocator;
    const Scalar = struct {
        fn scalarMatchOptionalNonLnnAndLetters(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (start >= text.len) return null;
            const cp_start = decodeCodepoint(text, start) orelse return null;
            if (!ruleLetter(cp_start.cp, rules) and !ruleNumber(cp_start.cp, rules) and
                cp_start.cp != '\r' and cp_start.cp != '\n')
            {
                const after_opt = start + cp_start.len;
                if (after_opt < text.len) {
                    const next_cp = decodeCodepoint(text, after_opt);
                    if (next_cp != null and ruleWord(next_cp.?.cp, rules)) {
                        var i: usize = after_opt + next_cp.?.len;
                        while (i < text.len) {
                            const c = decodeCodepoint(text, i) orelse break;
                            if (!ruleWord(c.cp, rules)) break;
                            i += c.len;
                        }
                        return i;
                    }
                }
            }
            if (ruleWord(cp_start.cp, rules)) {
                var i: usize = start + cp_start.len;
                while (i < text.len) {
                    const c = decodeCodepoint(text, i) orelse break;
                    if (!ruleWord(c.cp, rules)) break;
                    i += c.len;
                }
                return i;
            }
            return null;
        }

        fn scalarMatchOptionalSpaceAndPunct(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (start >= text.len) return null;
            var p_start: usize = start;
            if (text[start] == ' ') p_start = start + 1;
            if (p_start >= text.len) return null;
            const first_cp = decodeCodepoint(text, p_start) orelse return null;
            if (ruleWhitespace(first_cp.cp, rules) or ruleLetter(first_cp.cp, rules) or
                ruleMarkInWord(first_cp.cp, rules) or ruleNumber(first_cp.cp, rules)) return null;
            var i: usize = p_start + first_cp.len;
            while (i < text.len) {
                const c = decodeCodepoint(text, i) orelse break;
                if (ruleWhitespace(c.cp, rules) or ruleLetter(c.cp, rules) or ruleMarkInWord(c.cp, rules) or ruleNumber(c.cp, rules)) break;
                i += c.len;
            }
            while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
            return i;
        }

        fn scalarMatchRuleNewline(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchWhitespaceWithNewline(text, start);
            var i = start;
            var last_newline: ?usize = null;
            while (decodeCodepoint(text, i)) |c| {
                if (!ruleWhitespace(c.cp, rules)) break;
                i += c.len;
                if (c.cp == '\r' or c.cp == '\n') last_newline = i;
            }
            return last_newline;
        }

        fn scalarMatchRuleTrailingWhitespace(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchTrailingWhitespace(text, start);
            var i = start;
            var previous = start;
            while (decodeCodepoint(text, i)) |c| {
                if (!ruleWhitespace(c.cp, rules)) break;
                previous = i;
                i += c.len;
            }
            if (i == start) return null;
            if (i == text.len) return i;
            return if (previous > start) previous else null;
        }

        fn preTokenize(allocator: std.mem.Allocator, text: []const u8, digit_group: u8, rules: WordRules, words: *std.ArrayList([]const u8)) !void {
            var i: usize = 0;
            while (i < text.len) {
                const start = i;
                if (text[i] == '\'' and i + 1 < text.len) {
                    const next = std.ascii.toLower(text[i + 1]);
                    if (next == 's' or next == 't' or next == 'm' or next == 'd') {
                        i += 2;
                        try words.append(allocator, text[start..i]);
                        continue;
                    }
                    if (i + 2 < text.len) {
                        const next2 = std.ascii.toLower(text[i + 2]);
                        if ((next == 'r' and next2 == 'e') or (next == 'v' and next2 == 'e') or (next == 'l' and next2 == 'l')) {
                            i += 3;
                            try words.append(allocator, text[start..i]);
                            continue;
                        }
                    }
                }
                if (scalarMatchOptionalNonLnnAndLetters(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (decodeCodepoint(text, i)) |cp_info| {
                    if (ruleNumber(cp_info.cp, rules)) {
                        i += cp_info.len;
                        var taken: u8 = 1;
                        while (taken < digit_group) : (taken += 1) {
                            const next = decodeCodepoint(text, i) orelse break;
                            if (!ruleNumber(next.cp, rules)) break;
                            i += next.len;
                        }
                        try words.append(allocator, text[start..i]);
                        continue;
                    }
                }
                if (scalarMatchOptionalSpaceAndPunct(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (scalarMatchRuleNewline(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (scalarMatchRuleTrailingWhitespace(text, i, rules)) |new_i| {
                    i = new_i;
                    try words.append(allocator, text[start..i]);
                    continue;
                }
                if (decodeCodepoint(text, i)) |first| {
                    if (ruleWhitespace(first.cp, rules)) {
                        while (decodeCodepoint(text, i)) |c| {
                            if (!ruleWhitespace(c.cp, rules)) break;
                            i += c.len;
                        }
                        try words.append(allocator, text[start..i]);
                        continue;
                    }
                }
                i += 1;
                try words.append(allocator, text[start..i]);
            }
        }
    };

    // 0. The ASCII class table is the exact answer for every ASCII byte, in all three rule sets.
    for (0..128) |b| {
        const cp: u21 = @intCast(b);
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| {
            try testing.expectEqual(ruleWord(cp, rules), ascii_class[b].word);
            try testing.expectEqual(ruleWhitespace(cp, rules), ascii_class[b].ws);
            try testing.expectEqual(ruleNumber(cp, rules), ascii_class[b].num);
        }
    }

    var want: std.ArrayList([]const u8) = .empty;
    defer want.deinit(a);
    var got: std.ArrayList([]const u8) = .empty;
    defer got.deinit(a);
    const check = struct {
        fn run(allocator: std.mem.Allocator, want_buf: *std.ArrayList([]const u8), got_buf: *std.ArrayList([]const u8), text: []const u8, digit_group: u8, rules: WordRules) !void {
            want_buf.clearRetainingCapacity();
            got_buf.clearRetainingCapacity();
            try Scalar.preTokenize(allocator, text, digit_group, rules, want_buf);
            try gpt2PreTokenizeRules(allocator, text, digit_group, rules, got_buf);
            try testing.expectEqual(want_buf.items.len, got_buf.items.len);
            for (want_buf.items, got_buf.items) |x, y| try testing.expectEqualSlices(u8, x, y);
        }
    }.run;

    // 1. Every 1-byte input in every rule set, and every 2-byte input in the richest rule set.
    var pair: [2]u8 = undefined;
    for (0..256) |b0| {
        pair[0] = @intCast(b0);
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| {
            try check(a, &want, &got, pair[0..1], 1, rules);
            try check(a, &want, &got, pair[0..1], 3, rules);
        }
        // The 2-byte sweep runs the richest rule set only: it is the one that can disagree.
        for (0..256) |b1| {
            pair[1] = @intCast(b1);
            try check(a, &want, &got, pair[0..2], 3, .letters_marks);
        }
    }

    // 2. Random text over an alphabet that mixes ASCII classes with multi-byte UTF-8, at every edge length.
    var prng = std.Random.DefaultPrng.init(0x7E57_0001);
    const rnd = prng.random();
    const alphabet = "abcXYZ019 \t\n\r.,;:!?'\"-_/\\<>{}[]()|@#$%^&*+=~`" ++
        "\xc3\xa9\xce\xb1\xd0\xb0\xe4\xb8\xad\xe3\x81\x82\xea\xb0\x80\xcc\x80\xe0\xa4\x95\xd8\xa7\xf0\x9f\x98\x80";
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129, 255, 256, 257 }) |n| {
        for (0..16) |_| {
            const text = try a.alloc(u8, n);
            defer a.free(text);
            for (text) |*c| c.* = alphabet[rnd.uintLessThan(usize, alphabet.len)];
            for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| {
                for ([_]u8{ 1, 3 }) |dg| try check(a, &want, &got, text, dg, rules);
            }
        }
    }

    // 3. Adversarial: long single-class runs straddling every 16-byte boundary, and a run that
    //    ends exactly on a boundary followed by a non-ASCII byte.
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129 }) |n| {
        const text = try a.alloc(u8, n);
        defer a.free(text);
        for ([_]u8{ 'a', 'Z', '!', ' ', '\n', '0' }) |fill| {
            @memset(text, fill);
            for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| try check(a, &want, &got, text, 3, rules);
        }
        @memset(text, 'a');
        text[n - 1] = 0xC3;
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| try check(a, &want, &got, text, 3, rules);
        @memset(text, '!');
        text[n - 1] = 0xE4;
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| try check(a, &want, &got, text, 3, rules);
    }
}

test "Tokenizer.expandByteLevelWord: printable-ASCII block copy matches the per-byte expansion" {
    const a = testing.allocator;
    const expand = struct {
        fn ref(allocator: std.mem.Allocator, table: *const [256]u21, word: []const u8) ![]u8 {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(allocator);
            for (word) |byte| {
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(table[byte], &buf) catch 1;
                try out.appendSlice(allocator, buf[0..n]);
            }
            return out.toOwnedSlice(allocator);
        }
    }.ref;

    const table = comptime buildBytesToUnicode();
    const check = struct {
        fn run(allocator: std.mem.Allocator, word: []const u8) !void {
            const want = try expand(allocator, &table, word);
            defer allocator.free(want);
            const dst = try allocator.alloc(u8, word.len * 2);
            defer allocator.free(dst);
            const n = Tokenizer.expandByteLevelWord(dst, word);
            try testing.expectEqual(want.len, n);
            try testing.expectEqualSlices(u8, want, dst[0..n]);
        }
    }.run;

    // Every byte value at every edge length, so each 16-byte block is exercised in every lane.
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129 }) |n| {
        const word = try a.alloc(u8, n);
        defer a.free(word);
        for (0..n) |k| word[k] = @intCast((k * 37 + n) % 256);
        try check(a, word);
    }

    // Printable ASCII runs straddling 16-byte boundaries, and a block that ends exactly on one
    // followed by a byte outside the identity range.
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 47, 48, 49 }) |n| {
        const word = try a.alloc(u8, n);
        defer a.free(word);
        @memset(word, 'q');
        try check(a, word);
        for ([_]u8{ '!', '~', 0x20, 0x7f, 0x80, 0xff, 0x00 }) |tail| {
            @memset(word, 'q');
            word[n - 1] = tail;
            try check(a, word);
        }
    }
}

test "Tokenizer.decode/decodeAppend: printable-ASCII block copy matches the per-codepoint reverse map" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{});
    defer deinitTestTokenizer(&tok);

    const ref = struct {
        fn append(allocator: std.mem.Allocator, t: *const Tokenizer, token: []const u8, out: *std.ArrayList(u8)) !void {
            var i: usize = 0;
            while (i < token.len) {
                const cp_len = std.unicode.utf8ByteSequenceLength(token[i]) catch 1;
                const end = @min(i + cp_len, token.len);
                const cp = utf8_seq.decode(token[i..end]) orelse {
                    try out.append(allocator, token[i]);
                    i += 1;
                    continue;
                };
                if (t.unicode_to_byte.get(cp)) |byte| {
                    try out.append(allocator, byte);
                } else {
                    try out.appendSlice(allocator, token[i..end]);
                }
                i = end;
            }
        }
    };

    // The byte tokenizer's id_to_token holds exactly the reverse-map input for every byte.
    for ([_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 129 }) |n| {
        const ids = try a.alloc(u32, n);
        defer a.free(ids);
        for (0..n) |k| ids[k] = @intCast((k * 53 + n) % 256);

        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(a);
        for (ids) |id| try ref.append(a, &tok, tok.id_to_token.get(id).?, &want);

        const got = try tok.decode(a, ids);
        defer a.free(got);
        try testing.expectEqualSlices(u8, want.items, got);

        var got_append: std.ArrayList(u8) = .empty;
        defer got_append.deinit(a);
        for (ids) |id| try tok.decodeAppend(a, id, &got_append);
        try testing.expectEqualSlices(u8, want.items, got_append.items);
    }

    // A token whose text is a >= 16-byte printable-ASCII run takes the vector path: register one
    // per edge length (ids past the 256 byte ids) and decode it alone and in a stream.
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 127, 128, 129 }) |n| {
        const text = try arena_state.allocator().alloc(u8, n);
        @memset(text, 'q');
        const id: u32 = @intCast(256 + n);
        try tok.id_to_token.put(id, text);

        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(a);
        try ref.append(a, &tok, text, &want);

        const got = try tok.decode(a, &.{id});
        defer a.free(got);
        try testing.expectEqualSlices(u8, want.items, got);

        var got_append: std.ArrayList(u8) = .empty;
        defer got_append.deinit(a);
        try tok.decodeAppend(a, id, &got_append);
        try testing.expectEqualSlices(u8, want.items, got_append.items);

        // The same long token between two short ones: the vector path must not swallow a neighbour.
        const got_stream = try tok.decode(a, &.{ 'a', id, 'b' });
        defer a.free(got_stream);
        try testing.expectEqual(n + 2, got_stream.len);
        try testing.expectEqual(@as(u8, 'a'), got_stream[0]);
        try testing.expectEqual(@as(u8, 'b'), got_stream[n + 1]);
        try testing.expectEqualSlices(u8, want.items, got_stream[1 .. n + 1]);
    }
}

test "tokenizer: SIMD whitespace/newline matchers match scalar reference across lanes, tails, and Unicode whitespace" {
    const Scalar = struct {
        fn matchWsNl(text: []const u8, start: usize) ?usize {
            var i: usize = start;
            while (i < text.len and isWhitespace(text[i]) and text[i] != '\r' and text[i] != '\n') i += 1;
            if (i >= text.len or (text[i] != '\r' and text[i] != '\n')) return null;
            while (i < text.len and (text[i] == '\r' or text[i] == '\n')) i += 1;
            return i;
        }
        fn matchTrailingWs(text: []const u8, start: usize) ?usize {
            if (start >= text.len or !isWhitespace(text[start])) return null;
            var end: usize = start;
            while (end < text.len and isWhitespace(text[end])) end += 1;
            if (end == text.len) return end;
            return if (end - start >= 2) end - 1 else null;
        }
        fn matchRuleNl(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchWsNl(text, start);
            var i = start;
            var last_newline: ?usize = null;
            while (i < text.len and wsAt(text, i, rules)) {
                const b = text[i];
                i += cpLenAt(text, i);
                if (b == '\r' or b == '\n') last_newline = i;
            }
            return last_newline;
        }
        fn matchRuleTrailing(text: []const u8, start: usize, rules: WordRules) ?usize {
            if (rules == .legacy) return matchTrailingWs(text, start);
            var i = start;
            var previous = start;
            while (i < text.len and wsAt(text, i, rules)) {
                previous = i;
                i += cpLenAt(text, i);
            }
            if (i == start) return null;
            if (i == text.len) return i;
            return if (previous > start) previous else null;
        }
    };

    const lengths = [_]usize{ 0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64 };
    const rules_all = [_]WordRules{ .legacy, .letters, .letters_marks };
    var buf: [80]u8 = undefined;

    for ([_]u8{ ' ', '\t', '\n', '\r', 0x0B, 0x0C, 'x' }) |fill| {
        @memset(&buf, fill);
        for (lengths) |len| {
            for (rules_all) |rules| {
                try testing.expectEqual(Scalar.matchRuleNl(buf[0..len], 0, rules), matchRuleNewline(buf[0..len], 0, rules));
                try testing.expectEqual(Scalar.matchRuleTrailing(buf[0..len], 0, rules), matchRuleTrailingWhitespace(buf[0..len], 0, rules));
            }
        }
    }

    // Place newlines, non-whitespace stoppers, and U+3000 Unicode whitespace at every lane 0..32.
    const probes = [_][]const u8{ "\n", "\r", "\r\n", "x", "\xe3\x80\x80", "\xc2\xa0", "\x80" };
    for (probes) |p| {
        for (0..33) |lane| {
            @memset(&buf, ' ');
            @memcpy(buf[lane..][0..p.len], p);
            for ([_]usize{ lane + p.len, 33, 40, 48 }) |len| {
                for (rules_all) |rules| {
                    try testing.expectEqual(Scalar.matchRuleNl(buf[0..len], 0, rules), matchRuleNewline(buf[0..len], 0, rules));
                    try testing.expectEqual(Scalar.matchRuleTrailing(buf[0..len], 0, rules), matchRuleTrailingWhitespace(buf[0..len], 0, rules));
                }
            }
            // Followed by a second newline after Unicode whitespace to exercise scalar fallback after SIMD break.
            if (lane + p.len + 2 < 48) {
                buf[lane + p.len] = ' ';
                buf[lane + p.len + 1] = '\n';
                for (rules_all) |rules| {
                    try testing.expectEqual(Scalar.matchRuleNl(buf[0..48], 0, rules), matchRuleNewline(buf[0..48], 0, rules));
                    try testing.expectEqual(Scalar.matchRuleTrailing(buf[0..48], 0, rules), matchRuleTrailingWhitespace(buf[0..48], 0, rules));
                }
            }
        }
    }
}

test "T1 Tokenizer.definedVocabSize: O(1) cache matches linear keyIterator across empty, sparse, indexed, and mutated vocabs" {
    const a = testing.allocator;
    const refDefined = struct {
        fn run(tok: *const Tokenizer) usize {
            var highest: ?u32 = null;
            var it = tok.id_to_token.keyIterator();
            while (it.next()) |id| {
                if (highest == null or id.* > highest.?) highest = id.*;
            }
            return if (highest) |h| @as(usize, h) + 1 else 0;
        }
    }.run;

    var tok = Tokenizer.initEmpty(a);
    defer deinitTestTokenizer(&tok);
    try testing.expectEqual(@as(usize, 0), tok.definedVocabSize());
    try testing.expectEqual(refDefined(&tok), tok.definedVocabSize());

    // Unindexed sparse IDs -> fallback matches reference.
    try tok.id_to_token.put(0, "a");
    try tok.id_to_token.put(7, "b");
    try tok.id_to_token.put(42, "c");
    try testing.expectEqual(refDefined(&tok), tok.definedVocabSize());
    try testing.expectEqual(@as(usize, 43), tok.definedVocabSize());

    // After indexSpecials -> cached O(1) hit matches reference.
    try tok.indexSpecials();
    try testing.expectEqual(tok.id_to_token.count(), tok.defined_vocab_count);
    try testing.expectEqual(@as(usize, 43), tok.defined_vocab_size);
    try testing.expectEqual(refDefined(&tok), tok.definedVocabSize());

    // Post-index mutation invalidates cache count -> fallback stays exact.
    try tok.id_to_token.put(12345, "z");
    try testing.expectEqual(refDefined(&tok), tok.definedVocabSize());
    try testing.expectEqual(@as(usize, 12346), tok.definedVocabSize());

    // Re-indexing caches the new max.
    try tok.indexSpecials();
    try testing.expectEqual(@as(usize, 12346), tok.defined_vocab_size);
    try testing.expectEqual(refDefined(&tok), tok.definedVocabSize());
}

test "T2 SpecialScan 2-byte radix & encodeSpans .input skip: exact parity on 1283-special pack, 1-byte specials, and straddling runs" {
    const a = testing.allocator;

    // Linear 1-byte reference matching the pre-radix scan semantics.
    const RefScan = struct {
        fn matchAt(tok: *const Tokenizer, scan: *const SpecialScan, text: template_engine.Str, pos: usize) ?struct { len: usize, id: u32 } {
            const bytes = text.bytes;
            var best_len: usize = 0;
            var best_id: u32 = 0;
            for (scan.startingWith(bytes[pos])) |c| {
                const end = pos + c.bytes.len;
                if (end > bytes.len or c.bytes.len <= best_len) continue;
                if (!std.mem.startsWith(u8, bytes[pos..], c.bytes)) continue;
                // Compute origin strictly on [pos..end).
                const orig: ?template_engine.Origin = if (text.runs.len == 0)
                    text.origin
                else blk: {
                    var found_orig: ?template_engine.Origin = null;
                    for (text.runs) |r| {
                        if (pos < r.end) {
                            found_orig = if (end <= r.end) r.origin else null;
                            break;
                        }
                    }
                    break :blk found_orig;
                };
                const rec = switch (orig orelse continue) {
                    .template => true,
                    .assistant => std.mem.indexOfScalar(u32, tok.assistant_blocked, c.id) == null,
                    .input => false,
                };
                if (rec) {
                    best_len = c.bytes.len;
                    best_id = c.id;
                }
            }
            return if (best_len > 0) .{ .len = best_len, .id = best_id } else null;
        }

        fn encodeRef(allocator: std.mem.Allocator, tok: *const Tokenizer, scan: *const SpecialScan, text: template_engine.Str) ![]u32 {
            var out: std.ArrayList(u32) = .empty;
            errdefer out.deinit(allocator);
            var pos: usize = 0;
            var seg_start: usize = 0;
            while (pos < text.bytes.len) {
                if (matchAt(tok, scan, text, pos)) |m| {
                    if (pos > seg_start) {
                        const seg = try tok.encodeByteLevel(allocator, text.bytes[seg_start..pos]);
                        defer allocator.free(seg);
                        try out.appendSlice(allocator, seg);
                    }
                    try out.append(allocator, m.id);
                    pos += m.len;
                    seg_start = pos;
                } else {
                    pos += 1;
                }
            }
            if (seg_start < text.bytes.len) {
                const seg = try tok.encodeByteLevel(allocator, text.bytes[seg_start..]);
                defer allocator.free(seg);
                try out.appendSlice(allocator, seg);
            }
            return out.toOwnedSlice(allocator);
        }
    };

    // 1. Real dsv41 pack (1,283 specials, 1,282 starting with '<') across HTML/code, real specials, and mixed runs.
    {
        var arena_state = std.heap.ArenaAllocator.init(a);
        defer arena_state.deinit();
        var pack = try sut.packTokenizerForTests(a, arena_state.allocator(), "dsv41");
        defer deinitTestTokenizer(&pack.tok);
        const scan = &pack.tok.specials_index.?;

        const s_template = "<｜begin▁of▁sentence｜>";
        const s_input = "<div>if (a < b && c <= d) return vec<T>; <｜begin▁of▁sentence｜> <|im_start|> << 1</div>";
        const s_tail = "<｜end▁of▁sentence｜><";
        const full = s_template ++ s_input ++ s_tail;

        // Mixed .template + .input + .template runs: special inside .input must NOT be recognised.
        const runs = [_]template_engine.Run{
            .{ .end = s_template.len, .origin = .template },
            .{ .end = s_template.len + s_input.len, .origin = .input },
            .{ .end = full.len, .origin = .template },
        };
        for ([_]template_engine.Str{
            .{ .bytes = full, .origin = .template },
            .{ .bytes = full, .origin = .input },
            .{ .bytes = full, .origin = .template, .runs = &runs },
        }) |str| {
            const want = try RefScan.encodeRef(a, &pack.tok, scan, str);
            defer a.free(want);
            const got = try pack.tok.encodeSpans(a, str);
            defer a.free(got);
            try testing.expectEqualSlices(u32, want, got);
        }
    }

    // 2. 1-byte specials alongside longer specials sharing the same first byte, including straddling a run boundary.
    {
        var arena_state = std.heap.ArenaAllocator.init(a);
        defer arena_state.deinit();
        var tok = try byteTokenizerForTests(a, arena_state.allocator(), &.{ "<", "<|a|>", "<|ab|>", "$" });
        defer deinitTestTokenizer(&tok);
        const scan = &tok.specials_index.?;

        const txt = "<|ab|><|a|><x<$";
        // Split right inside "<|ab|>" at byte 3 so "<|ab|>" straddles the run boundary and 1-byte "<" must win!
        const straddle_runs = [_]template_engine.Run{
            .{ .end = 3, .origin = .template },
            .{ .end = txt.len, .origin = .template },
        };
        for ([_]template_engine.Str{
            .{ .bytes = txt, .origin = .template },
            .{ .bytes = txt, .origin = .template, .runs = &straddle_runs },
            .{ .bytes = "<", .origin = .template },
            .{ .bytes = "$", .origin = .template },
            .{ .bytes = "", .origin = .template },
        }) |str| {
            const want = try RefScan.encodeRef(a, &tok, scan, str);
            defer a.free(want);
            const got = try tok.encodeSpans(a, str);
            defer a.free(got);
            try testing.expectEqualSlices(u32, want, got);
        }
    }
}

test "T5 Tokenizer.decode/decodeAppend/decodeTokenForLogprobs: comptime LUT & 1-pass SIMD exact parity with HashMap reference" {
    const a = testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tok = try byteTokenizerForTests(a, arena, &.{"<|im_end|>"});
    defer deinitTestTokenizer(&tok);

    // Reference decoders using only `unicode_to_byte.get(cp)` and 2-pass `decode` / `utf8ReplaceAlloc`.
    const Ref = struct {
        fn decodeOne(allocator: std.mem.Allocator, t: *const Tokenizer, token: []const u8, out: *std.ArrayList(u8)) !void {
            var i: usize = 0;
            while (i < token.len) {
                const cp_len = std.unicode.utf8ByteSequenceLength(token[i]) catch 1;
                const end = @min(i + cp_len, token.len);
                const cp = utf8_seq.decode(token[i..end]) orelse {
                    try out.append(allocator, token[i]);
                    i += 1;
                    continue;
                };
                if (t.unicode_to_byte.get(cp)) |byte| {
                    try out.append(allocator, byte);
                } else {
                    try out.appendSlice(allocator, token[i..end]);
                }
                i = end;
            }
        }

        fn decodeLogprob(allocator: std.mem.Allocator, t: *const Tokenizer, id: u32) ![]u8 {
            for (t.added_tokens) |at| if (at.id == id) return allocator.dupe(u8, at.content);
            const tok_str = t.id_to_token.get(id) orelse return std.fmt.allocPrint(allocator, "<unk:{d}>", .{id});
            var raw = std.ArrayList(u8).empty;
            defer raw.deinit(allocator);
            var i: usize = 0;
            while (i < tok_str.len) {
                const cp_len = std.unicode.utf8ByteSequenceLength(tok_str[i]) catch return allocator.dupe(u8, tok_str);
                if (i + cp_len > tok_str.len) return allocator.dupe(u8, tok_str);
                const cp = utf8_seq.decode(tok_str[i .. i + cp_len]) orelse return allocator.dupe(u8, tok_str);
                if (t.unicode_to_byte.get(cp)) |byte| {
                    try raw.append(allocator, byte);
                } else {
                    return allocator.dupe(u8, tok_str);
                }
                i += cp_len;
            }
            return Tokenizer.utf8ReplaceAlloc(allocator, raw.items);
        }
    };

    // Register diverse multi-byte tokens covering:
    // - `'Ġ'` (0xC4 0xA0) embedded inside >=16B printable runs at various lanes
    // - unmapped ASCII (0x00, 0x20, 0x7F)
    // - unmapped 0xC2..0xC5 codepoints (U+0080, U+00AD soft hyphen, U+0144)
    // - multi-byte raw UTF-8 (Japanese, emoji)
    // - truncated/invalid UTF-8 decoded bytes (U+FFFD replacement in logprobs)
    // - >128-byte token (heap buffer fallback in `decodeTokenForLogprobs`)
    var long_tok: [160]u8 = undefined;
    @memset(&long_tok, 'a');
    long_tok[0] = 0xC4;
    long_tok[1] = 0xA0; // 'Ġ'
    long_tok[40] = 0xC4;
    long_tok[41] = 0x8A; // 'Ċ' (\n)

    const samples = [_][]const u8{
        "",
        "\xc4\xa0hello",
        "\xc4\xa0world\xc4\x8a",
        "0123456789abcdef\xc4\xa0tail",
        "01234\xc4\xa056789abcdef0123456",
        "a b\x00\x7f",
        "\xc2\x80\xc2\xad\xc5\x84", // unmapped U+0080, U+00AD, U+0144
        "\xc3\x83", // U+00C3 -> decoded byte 0xC3 (truncated UTF-8 -> U+FFFD in logprobs!)
        "\xe6\x97\xa5\xe6\x9c\xac\xf0\x9f\x98\x80", // raw Japanese + emoji
        "\xff\x80raw",
        &long_tok,
    };

    var sample_ids: [samples.len + 2]u32 = undefined;
    for (samples, 0..) |s, idx| {
        const id: u32 = @intCast(300 + idx);
        try tok.id_to_token.put(id, s);
        sample_ids[idx] = id;
    }
    sample_ids[samples.len] = 256; // `<|im_end|>`
    sample_ids[samples.len + 1] = 999999; // unknown id

    // 1. Check `decodeAppend` and `decodeTokenForLogprobs` on every single sample + all 256 byte ids.
    for (sample_ids) |id| {
        var want_ap = std.ArrayList(u8).empty;
        defer want_ap.deinit(a);
        if (tok.id_to_token.get(id)) |t| try Ref.decodeOne(a, &tok, t, &want_ap);
        var got_ap = std.ArrayList(u8).empty;
        defer got_ap.deinit(a);
        try tok.decodeAppend(a, id, &got_ap);
        try testing.expectEqualSlices(u8, want_ap.items, got_ap.items);

        const want_lp = try Ref.decodeLogprob(a, &tok, id);
        defer a.free(want_lp);
        const got_lp = try tok.decodeTokenForLogprobs(a, id);
        defer a.free(got_lp);
        try testing.expectEqualSlices(u8, want_lp, got_lp);
    }

    // 2. Check multi-token 1-pass `decode` across all samples combined + empty slice.
    {
        const empty_got = try tok.decode(a, &.{});
        defer a.free(empty_got);
        try testing.expectEqual(@as(usize, 0), empty_got.len);

        var want_all = std.ArrayList(u8).empty;
        defer want_all.deinit(a);
        for (sample_ids) |id| if (tok.id_to_token.get(id)) |t| try Ref.decodeOne(a, &tok, t, &want_all);
        const got_all = try tok.decode(a, &sample_ids);
        defer a.free(got_all);
        try testing.expectEqualSlices(u8, want_all.items, got_all);
    }

    // 3. Custom `unicode_to_byte` override (`uses_std_byte_map == false`) must still use HashMap.
    {
        var custom = Tokenizer.initEmpty(a);
        defer deinitTestTokenizer(&custom);
        for (0..256) |b| try custom.unicode_to_byte.put(@intCast(b), @intCast(b));
        try custom.id_to_token.put(1, "hello world");
        const got = try custom.decode(a, &.{1});
        defer a.free(got);
        try testing.expectEqualStrings("hello world", got);
    }
}

test "T7 tokenizer_unicode: 2-stage BMP LUT + supplementary tail + fused ruleWord exact parity across all 0x000000..0x10FFFF" {
    try testing.expect(tokenizer_unicode.bmpUniqueBlockCount() <= 64);
    var cp: u32 = 0;
    while (cp <= 0x10FFFF) : (cp += 1) {
        const c: u21 = @intCast(cp);
        try testing.expectEqual(tokenizer_unicode.categoryBinarySearchRef(c), tokenizer_unicode.category(c));
        for ([_]WordRules{ .legacy, .letters, .letters_marks }) |rules| {
            try testing.expectEqual(ruleLetter(c, rules) or ruleMarkInWord(c, rules), ruleWord(c, rules));
        }
    }
}

test "Tokenizer.tokenHasNewline: L1 bitset bit-exact parity across word boundaries, gaps, and mutated fallback" {
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer deinitTestTokenizer(&tok);

    // Populate tokens spanning multiple 64-bit bitset words, with gaps and mixed newline/non-newline tokens.
    const entries = [_]struct { id: u32, text: []const u8, nl: bool }{
        .{ .id = 0, .text = "hello", .nl = false },
        .{ .id = 1, .text = "\u{010A}", .nl = true },
        .{ .id = 63, .text = "end\u{010A}", .nl = true },
        .{ .id = 64, .text = "\u{010A}start", .nl = true },
        .{ .id = 65, .text = "plain", .nl = false },
        .{ .id = 127, .text = "mid\u{010A}dle", .nl = true },
        .{ .id = 128, .text = "no_nl", .nl = false },
        .{ .id = 255, .text = "\u{010A}\u{010A}", .nl = true },
        .{ .id = 256, .text = "tail", .nl = false },
    };
    for (entries) |e| try tok.id_to_token.put(e.id, e.text);

    // Before indexSpecials(): unindexed fallback matches directly.
    try testing.expectEqual(@as(usize, 0), tok.newline_vocab);
    for (0..300) |id_usize| {
        const id: u32 = @intCast(id_usize);
        const ref = if (tok.id_to_token.get(id)) |t| std.mem.indexOf(u8, t, "\u{010A}") != null else false;
        try testing.expectEqual(ref, tok.tokenHasNewline(id));
    }

    // After indexSpecials(): L1 bitset is active and agrees on every id (hits, gaps, out-of-range).
    try tok.indexSpecials();
    try testing.expectEqual(@as(usize, 257), tok.newline_vocab);
    try testing.expectEqual(@as(usize, 5), tok.newline_bits.len);
    for (0..320) |id_usize| {
        const id: u32 = @intCast(id_usize);
        const ref = if (tok.id_to_token.get(id)) |t| std.mem.indexOf(u8, t, "\u{010A}") != null else false;
        try testing.expectEqual(ref, tok.tokenHasNewline(id));
    }

    // If a test mutates id_to_token after indexSpecials(), count mismatch falls back seamlessly.
    try tok.id_to_token.put(299, "late\u{010A}");
    try testing.expect(tok.tokenHasNewline(299));
    try testing.expect(!tok.tokenHasNewline(298));
}

test "Tokenizer.tokenHasNewline: parity on special, added, <0x0A>, CR, LF, direct buildNewlineBitset, and maxInt(u32)" {
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer deinitTestTokenizer(&tok);

    const cases = [_]struct { id: u32, text: []const u8 }{
        .{ .id = 0, .text = "<0x0A>" }, // literal byte-token spelling (NOT U+010A)
        .{ .id = 1, .text = "\n" }, // raw LF (NOT U+010A)
        .{ .id = 2, .text = "\r" }, // raw CR (NOT U+010A)
        .{ .id = 3, .text = "\r\n" }, // raw CRLF (NOT U+010A)
        .{ .id = 4, .text = "\u{010A}" }, // GPT-2 byte-level 0x0A
        .{ .id = 5, .text = "<|im_end|>\u{010A}" }, // special carrying U+010A
        .{ .id = 62, .text = "a\u{010A}" },
        .{ .id = 63, .text = "b\u{010A}" },
        .{ .id = 64, .text = "c\u{010A}" },
        .{ .id = 65, .text = "d" },
        .{ .id = 127, .text = "e\u{010A}" },
        .{ .id = 128, .text = "f\u{010A}" },
        .{ .id = 191, .text = "g" },
        .{ .id = 192, .text = "h\u{010A}" },
    };
    for (cases) |c| try tok.id_to_token.put(c.id, c.text);
    try tok.special_tokens.put("<|im_end|>\u{010A}", 5);

    // Check parity before indexing, after direct buildNewlineBitset() without refreshDefinedVocabSize(),
    // and after full indexSpecials() + late mutation + direct buildNewlineBitset() refresh.
    for (0..3) |phase| {
        if (phase == 1) {
            try tok.buildNewlineBitset();
            try testing.expectEqual(@as(usize, 193), tok.newline_vocab);
        } else if (phase == 2) {
            try tok.indexSpecials();
            try tok.id_to_token.put(255, "late_high\u{010A}");
            try tok.buildNewlineBitset();
            try testing.expectEqual(@as(usize, 256), tok.newline_vocab);
        }
        for (0..260) |id_u| {
            const id: u32 = @intCast(id_u);
            const ref = if (tok.id_to_token.get(id)) |t| std.mem.indexOf(u8, t, "\u{010A}") != null else false;
            try testing.expectEqual(ref, tok.tokenHasNewline(id));
        }
        try testing.expect(!tok.tokenHasNewline(std.math.maxInt(u32)));
        try testing.expect(!tok.tokenHasNewline(std.math.maxInt(u32) - 1));
    }
}

test "tokenizer BPE preserves missing intermediate symbols, duplicate ranks and long merges" {
    const a = testing.allocator;
    const json =
        \\{"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false},
        \\ "model":{"type":"BPE","vocab":{"abdef":0,"ab":1,"bc":2,"a":3,"c":4,"a\u0000":5,"b":6},
        \\ "merges":["b c","a b","b c","ab d","abd e","abde f",["a","\u0000"]]}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, json);
    defer tok.deinit();
    const ids = try tok.encode(a, "abc");
    defer a.free(ids);
    try testing.expectEqualSlices(u32, &.{ 1, 4 }, ids);
    const long = try tok.encode(a, "abdef");
    defer a.free(long);
    try testing.expectEqualSlices(u32, &.{0}, long);

    // The existing ("a", "b") rule must not match ("a\\0", "b").
    const nul = try tok.bpeMerge(a, "a\x00b");
    defer a.free(nul);
    try testing.expectEqualSlices(u32, &.{ 5, 6 }, nul);
}

test "tokenizer short BPE matches greedy rescan across ties and heap boundary" {
    const a = testing.allocator;
    var tok = Tokenizer.initEmpty(a);
    defer deinitTestTokenizer(&tok);
    const symbols = [_][]const u8{ "a", "b", "aa", "ab", "ba", "bb", "aba", "bab", "abab", "baba" };
    for (symbols, 0..) |s, id| try tok.vocab.put(s, @intCast(id));
    for (symbols[2..], 2..) |s, id| {
        for (1..s.len) |i| try tok.merge_ranks.put(.{ .left = s[0..i], .right = s[i..] }, if (id == 5) std.math.maxInt(u32) else @intCast(id % 2));
    }
    var seed: u32 = 42;
    for (1..15) |len| {
        for (0..32) |_| {
            var word: [14]u8 = undefined;
            var bounds: [15]usize = undefined;
            bounds[0] = 0;
            for (0..len) |i| {
                seed = seed *% 1664525 +% 1013904223;
                word[i] = if (seed >> 31 == 0) 'a' else 'b';
                bounds[i + 1] = i + 1;
            }
            var n = len;
            while (n > 1) {
                var best: ?u32 = null;
                var split: usize = 0;
                for (1..n) |i| {
                    const rank = tok.merge_ranks.get(.{ .left = word[bounds[i - 1]..bounds[i]], .right = word[bounds[i]..bounds[i + 1]] }) orelse continue;
                    if (best == null or rank < best.?) {
                        best = rank;
                        split = i;
                    }
                }
                if (best == null) break;
                for (split..n) |i| bounds[i] = bounds[i + 1];
                n -= 1;
            }
            const got = try tok.bpeMerge(a, word[0..len]);
            defer a.free(got);
            try testing.expectEqual(n, got.len);
            for (got, 0..) |id, i| try testing.expectEqual(tok.vocab.get(word[bounds[i]..bounds[i + 1]]).?, id);
        }
    }

    // An odd-length run must pair from the left, even beyond 16-bit offsets.
    const run = try a.alloc(u8, 65537);
    defer a.free(run);
    @memset(run, 'a');
    const ids = try tok.encodeByteLevel(a, run);
    defer a.free(ids);
    try testing.expectEqual(@as(usize, 32769), ids.len);
    for (ids[0..32768]) |id| try testing.expectEqual(@as(u32, 2), id);
    try testing.expectEqual(@as(u32, 0), ids[32768]);
}

test "integer-id BPE & lock-free piece memo: phantom symbols, maxInt rank, ignore_merges, NUL bytes, and multi-thread parity" {
    const a = testing.allocator;
    // Includes:
    // - phantom intermediate merge ("a" + "b" -> "ab" NOT in vocab, then "ab" + "c" -> "abc" = 10 in vocab)
    // - phantom surviving merge ("x" + "y" -> "xy" NOT in vocab, must fall back to byte ids "x"=3, "y"=4)
    // - rank == 4294967295 (maxInt(u32)) tie-break and validity
    // - leading spaces ("Ġ") and newlines ("Ċ") across <=8B memo, 9..32B short-ID mask, and >32B heap
    const raw =
        \\{"model": {
        \\   "type": "BPE",
        \\   "ignore_merges": true,
        \\   "vocab": {
        \\     "a": 0, "b": 1, "c": 2, "x": 3, "y": 4,
        \\     "\u0120": 5, "\u010a": 6, "\u0100": 7,
        \\     "abc": 10, "\u0120a": 11, "\u0120abc": 12,
        \\     "wholeword": 13, "w": 14, "h": 15, "o": 16, "l": 17, "e": 18, "r": 19, "d": 20,
        \\     "aa": 21, "\u0120whole": 22, "\u0120eightch": 23, "\u0120wholeword": 24
        \\   },
        \\   "merges": [
        \\     ["a", "b"],
        \\     ["ab", "c"],
        \\     ["\u0120", "abc"],
        \\     ["x", "y"],
        \\     ["a", "a"]
        \\   ]
        \\ },
        \\ "added_tokens": [{"id": 100, "content": "<|sep|>", "special": true}],
        \\ "pre_tokenizer": {"type": "ByteLevel"}}
    ;
    var tok = try parseTokenizerContent(testing.io, a, raw);
    defer tok.deinit();
    try testing.expect(tok.hasCompiledIdBpe());

    // Add a maxInt(u32) rank merge and verify dynamic invalidation -> re-index restores compiled ID BPE.
    try tok.merge_ranks.put(.{ .left = tok.vocab.getKey("\u{0120}").?, .right = tok.vocab.getKey("a").? }, std.math.maxInt(u32));
    try testing.expect(!tok.hasCompiledIdBpe());
    try tok.indexSpecials();
    try testing.expect(tok.hasCompiledIdBpe());

    // Build an uncompiled oracle clone (mutated merge count bypasses compiled ID BPE + piece memo)
    // so every assertion compares compiled ID-BPE + memo directly against the legacy string BPE engine.
    var oracle = try parseTokenizerContent(testing.io, a, raw);
    defer oracle.deinit();
    try oracle.merge_ranks.put(.{ .left = oracle.vocab.getKey("\u{0120}").?, .right = oracle.vocab.getKey("a").? }, std.math.maxInt(u32));
    try testing.expect(!oracle.hasCompiledIdBpe());

    const samples = [_][]const u8{
        "abc abc  abc\nabc",
        "xy xy xya ab",
        "wholeword wholeword wholer",
        " whole eightch  wholeword eightchx",
        " a a  a",
        "a\x00b\x00abc\x00wholeword",
        // 9..32B (>8B memo, <=32B bitmask ID BPE)
        " abcabcabcabcabcabcabc",
        // >32B (heap ID BPE)
        " abcabcabcabcabcabcabcabcabcabcabcabcabcabcxy",
        "aaaaa aaaaaaa aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    };

    for (samples) |s| {
        const want = try oracle.encodeRequest(a, s);
        defer a.free(want);
        const got1 = try tok.encodeRequest(a, s);
        defer a.free(got1);
        const got2 = try tok.encodeRequest(a, s);
        defer a.free(got2);
        try testing.expectEqualSlices(u32, want, got1);
        try testing.expectEqualSlices(u32, want, got2);
    }

    // Concurrent lock-free piece-memo stress across 4 threads sharing `tok`.
    const Ctx = struct {
        tok_ptr: *const Tokenizer,
        oracle_ptr: *const Tokenizer,
        corpus: []const []const u8,
        failed: std.atomic.Value(bool) = .init(false),

        fn worker(ctx: *@This(), start_offset: usize) void {
            const page = std.heap.page_allocator;
            for (0..64) |iter| {
                const text = ctx.corpus[(iter + start_offset) % ctx.corpus.len];
                const got = ctx.tok_ptr.encodeRequest(page, text) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer page.free(got);
                const want = ctx.oracle_ptr.encodeRequest(page, text) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer page.free(want);
                if (!std.mem.eql(u32, want, got)) {
                    ctx.failed.store(true, .release);
                    return;
                }
            }
        }
    };
    var ctx: Ctx = .{ .tok_ptr = &tok, .oracle_ptr = &oracle, .corpus = &samples };
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, tid| {
        t.* = try std.Thread.spawn(.{}, Ctx.worker, .{ &ctx, tid * 3 });
    }
    for (threads) |t| t.join();
    try testing.expect(!ctx.failed.load(.acquire));

    // Regression 1: multiple >256-byte vocab keys of varying lengths under `ignore_merges = true`
    // must not shrink `heap_raw` across `StringHashMap` iteration passes.
    const long_a: [380]u8 = @splat('a');
    const long_b: [265]u8 = @splat('b');
    const long_c: [520]u8 = @splat('c');
    const long_d: [270]u8 = @splat('d');
    const long_sp_d_json = "\\u0120" ++ long_d;
    const long_sp_d_raw = " " ++ long_d;
    const long_json =
        "{\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{" ++
        "\"a\":0,\"b\":1,\"c\":2,\"\\u010a\":3,\"d\":4,\"\\u0120\":5," ++
        "\"" ++ long_a ++ "\":30," ++
        "\"" ++ long_b ++ "\":31," ++
        "\"" ++ long_c ++ "\":32," ++
        "\"" ++ long_sp_d_json ++ "\":33" ++
        "},\"merges\":[]},\"pre_tokenizer\":{\"type\":\"ByteLevel\"}}";
    var long_tok = try parseTokenizerContent(testing.io, a, long_json);
    defer long_tok.deinit();
    try testing.expect(long_tok.hasCompiledIdBpe());
    const long_ids = try long_tok.encodeRequest(a, long_c ++ "\n" ++ long_a ++ "\n" ++ long_b ++ long_sp_d_raw);
    defer a.free(long_ids);
    try testing.expectEqualSlices(u32, &.{ 32, 3, 30, 3, 31, 33 }, long_ids);

    // Regression 2: non-injective `model.vocab` (two distinct strings sharing one `u32` ID)
    // must decline `IdBpeIndex` compilation and preserve exact string-BPE semantics.
    const dup_json =
        \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":0,"ab":10},"merges":[["a","b"]]},
        \\ "pre_tokenizer":{"type":"ByteLevel"}}
    ;
    var dup_tok = try parseTokenizerContent(testing.io, a, dup_json);
    defer dup_tok.deinit();
    try testing.expect(!dup_tok.hasCompiledIdBpe());
    const dup_cb = try dup_tok.encodeRequest(a, "cb");
    defer a.free(dup_cb);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, dup_cb);
    const dup_ab = try dup_tok.encodeRequest(a, "ab");
    defer a.free(dup_ab);
    try testing.expectEqualSlices(u32, &.{10}, dup_ab);

    // Regression 3: `IdBpeIndex.init` hitting `SymbolOverflow` or `base_u64` headroom guard
    // after/before allocation must free all internal buffers cleanly under `testing.allocator`.
    const near_max_json =
        \\{"model":{"type":"BPE","vocab":{"a":4294000000,"b":1},"merges":[["a","b"]]},
        \\ "pre_tokenizer":{"type":"ByteLevel"}}
    ;
    var near_max_tok = try parseTokenizerContent(testing.io, a, near_max_json);
    defer near_max_tok.deinit();
    try testing.expect(!near_max_tok.hasCompiledIdBpe());
}

test "loadTokenizer: falls back to tekken.json and populates special_tokens for bindTemplate" {
    const a = testing.allocator;
    const io = testing.io;
    const tekken_mod = @import("tokenizer_tekken.zig");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal valid Tekken v15 JSON with 256 byte tokens + 1 CJK token + 18 specials.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"version\":\"v15\",\"default_vocab_size\":275,\"default_num_special_tokens\":18,\"pattern\":\"");
    for (tekken_mod.pattern) |ch| {
        if (ch == '\\' or ch == '"') try buf.append(a, '\\');
        try buf.append(a, ch);
    }
    try buf.appendSlice(a, "\"},\"special_tokens\":[");
    const specials = [_]struct { rank: u32, s: []const u8, ctrl: bool }{
        .{ .rank = 0, .s = "<unk>", .ctrl = true },
        .{ .rank = 1, .s = "<s>", .ctrl = true },
        .{ .rank = 2, .s = "</s>", .ctrl = true },
        .{ .rank = 3, .s = "[INST]", .ctrl = true },
        .{ .rank = 4, .s = "[/INST]", .ctrl = true },
        .{ .rank = 5, .s = "[AVAILABLE_TOOLS]", .ctrl = true },
        .{ .rank = 6, .s = "[/AVAILABLE_TOOLS]", .ctrl = true },
        .{ .rank = 7, .s = "[TOOL_RESULTS]", .ctrl = true },
        .{ .rank = 8, .s = "[/TOOL_RESULTS]", .ctrl = true },
        .{ .rank = 9, .s = "[TOOL_CALLS]", .ctrl = true },
        .{ .rank = 10, .s = "[IMG]", .ctrl = true },
        .{ .rank = 11, .s = "[SYSTEM_PROMPT]", .ctrl = true },
        .{ .rank = 12, .s = "[/SYSTEM_PROMPT]", .ctrl = true },
        .{ .rank = 13, .s = "[ARGS]", .ctrl = true },
        .{ .rank = 14, .s = "[CALL_ID]", .ctrl = true },
        .{ .rank = 15, .s = "[THINK]", .ctrl = false },
        .{ .rank = 16, .s = "[/THINK]", .ctrl = false },
        .{ .rank = 17, .s = "<SPECIAL_20>", .ctrl = true },
    };
    for (specials, 0..) |sp, idx| {
        if (idx > 0) try buf.append(a, ',');
        const row = try std.fmt.allocPrint(a, "{{\"rank\":{d},\"token_str\":\"{s}\",\"is_control\":{}}}", .{ sp.rank, sp.s, sp.ctrl });
        defer a.free(row);
        try buf.appendSlice(a, row);
    }
    try buf.appendSlice(a, "],\"vocab\":[");
    const encoder = std.base64.standard.Encoder;
    var b64_buf: [8]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try buf.append(a, ',');
        const one = [1]u8{@intCast(b)};
        const enc = encoder.encode(&b64_buf, &one);
        const row = try std.fmt.allocPrint(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, enc });
        defer a.free(row);
        try buf.appendSlice(a, row);
    }
    const cjk_enc = encoder.encode(&b64_buf, "中");
    const cjk_row = try std.fmt.allocPrint(a, ",{{\"rank\":256,\"token_bytes\":\"{s}\"}}]", .{cjk_enc});
    defer a.free(cjk_row);
    try buf.appendSlice(a, cjk_row);
    try buf.append(a, '}');

    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = buf.items });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..dir_len];

    var tok = try loadTokenizer(io, a, dir_path);
    defer tok.deinit();

    try testing.expectEqual(@as(?u32, 1), tok.bos_id);
    try testing.expectEqual(@as(?u32, 2), tok.eos_id);
    try testing.expectEqual(@as(?u32, 3), tok.special_tokens.get("[INST]"));
    try testing.expectEqual(@as(?u32, 9), tok.special_tokens.get("[TOOL_CALLS]"));
    try testing.expectEqual(@as(?u32, 15), tok.special_tokens.get("[THINK]"));
    try testing.expectEqual(@as(?u32, 16), tok.special_tokens.get("[/THINK]"));
    try testing.expectEqualStrings("[INST]", tok.id_to_token.get(3).?);
    try testing.expect(tok.added_ids.contains(9));

    // script_ban.collectIds must scan Tekken's normal BPE tokens (not only special tokens in id_to_token).
    const script_ban = @import("script_ban.zig");
    const banned_cjk = try script_ban.collectIds(a, &tok, .cjk, &.{});
    defer a.free(banned_cjk);
    try testing.expect(std.mem.indexOfScalar(u32, banned_cjk, 18 + 256) != null);
    try testing.expect(std.mem.indexOfScalar(u32, banned_cjk, 18 + 'a') == null);

    const pin = arch_chat.pinOf("mistral5") orelse return error.SkipZigTest;
    var diag: template_engine.Diagnostic = .{};
    var compiled = try template_engine.Template.compile(a, pin.template, &diag);
    defer compiled.deinit();

    const outside = [_][]const u8{"<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][AVAILABLE_TOOLS][][/AVAILABLE_TOOLS][INST]hi[/INST]"};
    const turns = [_][]const u8{"[THINK]hmm[/THINK][TOOL_CALLS]fn[ARGS]{}</s>"};
    try tok.bindTemplate(.{ .facts = &compiled.facts, .outside = &outside, .turns = &turns }, &.{2}, &.{10});

    // Framing and unused control tokens (including legacy [CALL_ID]) are masked in reserved_ids.
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 3) != null); // [INST]
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 4) != null); // [/INST]
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 10) != null); // [IMG]
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 11) != null); // [SYSTEM_PROMPT]
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 14) != null); // [CALL_ID] (unused in v15)
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 17) != null); // <SPECIAL_20>
    // Stop token, think tokens, and in-turn tool call tokens stay unmasked.
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 2) == null); // </s>
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 9) == null); // [TOOL_CALLS]
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 13) == null); // [ARGS]
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 15) == null); // [THINK]
    try testing.expect(std.mem.indexOfScalar(u32, tok.reserved_ids, 16) == null); // [/THINK]
}

test "byteTokenizerForTests frees partial maps on OOM without leaking" {
    const Runner = struct {
        fn run(gpa: std.mem.Allocator) !void {
            var arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer arena.deinit();
            var tok = try byteTokenizerForTests(gpa, arena.allocator(), &.{ "<think>", "</think>" });
            deinitTestTokenizer(&tok);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Runner.run, .{});
}
