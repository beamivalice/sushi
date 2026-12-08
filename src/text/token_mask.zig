//! Token-level mask for grammar-constrained sampling.
//!
//! Given a `Grammar` (current state) and a `TokenBytes` table (decoded bytes for
//! every vocab id), `buildMask` simulates feeding each token's bytes through the
//! grammar and records which tokens would be accepted. The result is a
//! `[vocab_size]bool` slice the sampler uses to mask invalid logits.
//!
//! Performance
//! -----------
//! A step probes only tokens whose first two bytes the grammar can accept
//! (`by_first` + `second_off` under `allowedBytes`), and inside a string body
//! every quote-free token is admitted without a walk. The naive full-vocab
//! walk cost up to a second per generated token on a 248k vocabulary.

const std = @import("std");
const grammar_mod = @import("json_grammar.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

pub const Grammar = grammar_mod.Grammar;

/// Plain JSON-string token entry stored in `TokenBytes.string_plain` (SoA).
pub const PlainToken = struct {
    id: u32,
    chars: u32,
};

/// Decoded byte sequence for every token id in a tokenizer's vocabulary.
/// Built once per server load and reused across all requests.
pub const TokenBytes = struct {
    /// `bytes[id]` is the byte sequence the model would emit when sampling token
    /// `id`. `null` for tokens that have no plain-byte interpretation (special
    /// tokens like BOS/EOS, padding, and chat template tags). The grammar should
    /// never sample a `null`-bytes token while constrained — except for EOS,
    /// which is allowed only when the grammar is complete.
    bytes: []const ?[]const u8,
    /// EOS token id, if known. Allowed only when the grammar's root value is fully parsed.
    eos_id: ?u32,
    /// Probe-able token ids (non-null, non-empty, not EOS) grouped by first
    /// byte, each bucket ordered by `secondClass`.
    by_first: [256][]const u32,
    /// `by_first[b][second_off[b][k]..second_off[b][k+1]]` is the run of
    /// second-byte class `k` inside bucket `b`.
    second_off: [256][SECOND_CLASSES + 1]u32,
    /// Probe-able tokens legal anywhere in a JSON string body: valid complete
    /// UTF-8 with no quote, backslash, or control byte, stored in a SoA layout
    /// with precomputed UTF-8 character counts.
    string_plain: std.MultiArrayList(PlainToken).Slice,
    /// Maximum `chars` across all entries in `string_plain` (0 when empty).
    max_plain_chars: u32,
    /// The remaining probe-able tokens, walked individually inside a string.
    string_other: []const u32,
    arena: std.heap.ArenaAllocator,

    /// Index `bytes` (which must live in `arena`); takes ownership of the arena.
    pub fn init(arena: std.heap.ArenaAllocator, bytes: []const ?[]const u8, eos_id: ?u32) BuildError!TokenBytes {
        var self: TokenBytes = .{
            .bytes = bytes,
            .eos_id = eos_id,
            .by_first = undefined,
            .second_off = undefined,
            .string_plain = .empty,
            .max_plain_chars = 0,
            .string_other = &.{},
            .arena = arena,
        };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();

        var counts: [256]u32 = @splat(0);
        var n_plain: usize = 0;
        var n_other: usize = 0;
        for (bytes, 0..) |maybe, id| {
            const b = probeable(maybe, id, eos_id) orelse continue;
            counts[b[0]] += 1;
            if (isStringPlain(b)) n_plain += 1 else n_other += 1;
        }
        var buckets: [256][]u32 = undefined;
        for (&buckets, counts) |*bucket, n| bucket.* = try a.alloc(u32, n);
        var plain: std.MultiArrayList(PlainToken) = .empty;
        if (n_plain > 0) try plain.setCapacity(a, n_plain);
        const other = try a.alloc(u32, n_other);
        var fill: [256]usize = @splat(0);
        var max_plain_chars: u32 = 0;
        n_other = 0;
        for (bytes, 0..) |maybe, id| {
            const b = probeable(maybe, id, eos_id) orelse continue;
            const id32: u32 = @intCast(id);
            buckets[b[0]][fill[b[0]]] = id32;
            fill[b[0]] += 1;
            if (isStringPlain(b)) {
                const chars: u32 = @intCast(charCount(b));
                std.debug.assert(chars > 0);
                plain.appendAssumeCapacity(.{ .id = id32, .chars = chars });
                if (chars > max_plain_chars) max_plain_chars = chars;
            } else {
                other[n_other] = id32;
                n_other += 1;
            }
        }
        for (buckets, 0..) |ids, b| {
            std.mem.sort(u32, ids, bytes, struct {
                fn lt(ctx: []const ?[]const u8, x: u32, y: u32) bool {
                    return secondClass(ctx[x].?) < secondClass(ctx[y].?);
                }
            }.lt);
            var i: u32 = 0;
            for (&self.second_off[b], 0..) |*off, k| {
                while (i < ids.len and secondClass(bytes[ids[i]].?) < k) i += 1;
                off.* = i;
            }
            self.by_first[b] = ids;
        }
        self.string_plain = plain.slice();
        self.max_plain_chars = max_plain_chars;
        self.string_other = other;
        return self;
    }

    pub fn deinit(self: *TokenBytes) void {
        self.arena.deinit();
    }
};

/// Class 0 = single-byte token, 1 + c = second byte c.
const SECOND_CLASSES = 257;

fn probeable(maybe: ?[]const u8, id: usize, eos_id: ?u32) ?[]const u8 {
    const b = maybe orelse return null;
    if (b.len == 0 or (eos_id != null and id == eos_id.?)) return null;
    return b;
}

fn secondClass(b: []const u8) usize {
    return if (b.len == 1) 0 else 1 + @as(usize, b[1]);
}

fn isStringPlain(b: []const u8) bool {
    var or_bits: u8 = 0;
    var i: usize = 0;
    if (b.len >= 16) {
        const V16 = @Vector(16, u8);
        const ctrl_lim: V16 = @splat(0x20);
        const quote: V16 = @splat('"');
        const bslash: V16 = @splat('\\');
        var vec_or: V16 = @splat(0);
        while (i + 16 <= b.len) : (i += 16) {
            const v: V16 = b[i..][0..16].*;
            const bad = (v < ctrl_lim) | (v == quote) | (v == bslash);
            if (@reduce(.Or, bad)) return false;
            vec_or |= v;
        }
        or_bits = @reduce(.Or, vec_or);
    }
    while (i < b.len) : (i += 1) {
        const c = b[i];
        if (c == '"' or c == '\\' or c < 0x20) return false;
        or_bits |= c;
    }
    return or_bits < 0x80 or std.unicode.utf8ValidateSlice(b);
}

pub const BuildError = error{OutOfMemory};

/// Precompute the byte sequence for every token id in `tokenizer`.
///
/// This reverses the GPT-2 byte→unicode mapping. Special tokens
/// (BOS/EOS/PAD/chat-template tags) decode to `null`.
pub fn build(gpa: std.mem.Allocator, tokenizer: *const Tokenizer) BuildError!TokenBytes {
    var arena = std.heap.ArenaAllocator.init(gpa);
    var arena_owned = true;
    errdefer if (arena_owned) arena.deinit();
    const a = arena.allocator();

    // Vocab size = max id + 1 (id_to_token may have gaps; treat missing ids as null).
    var max_id: u32 = 0;
    var it = tokenizer.id_to_token.iterator();
    while (it.next()) |entry| {
        if (entry.key_ptr.* > max_id) max_id = entry.key_ptr.*;
    }
    var sit = tokenizer.special_tokens.iterator();
    while (sit.next()) |entry| {
        if (entry.value_ptr.* > max_id) max_id = entry.value_ptr.*;
    }
    const vocab_size: usize = @as(usize, max_id) + 1;

    var bytes = try a.alloc(?[]const u8, vocab_size);
    @memset(bytes, null);

    // Build a set of special-token ids (always null bytes).
    var special_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer special_ids.deinit(gpa);
    var sit2 = tokenizer.special_tokens.iterator();
    while (sit2.next()) |entry| {
        try special_ids.put(gpa, entry.value_ptr.*, {});
    }

    var tit = tokenizer.id_to_token.iterator();
    while (tit.next()) |entry| {
        const id = entry.key_ptr.*;
        if (special_ids.contains(id)) continue;
        const decoded = decodeSingle(a, tokenizer, id) catch continue;
        bytes[id] = decoded;
    }

    arena_owned = false;
    return TokenBytes.init(arena, bytes, tokenizer.eos_id);
}

fn decodeSingle(arena: std.mem.Allocator, tokenizer: *const Tokenizer, id: u32) ![]const u8 {
    const ids: [1]u32 = .{id};
    // The tokenizer's existing decode reverses the byte-level unicode→byte mapping.
    return try tokenizer.decode(arena, &ids);
}

pub const MaskResult = struct { allowed: u32, probed: u32 };

/// Build the mask of allowed token ids given the grammar's current state.
///
/// `mask` must be `vocab_size` long; written entries are `true` (allowed) or
/// `false` (forbidden). Returns the allowed count and how many tokens were
/// walked through the grammar to get there.
///
/// Special handling:
///   * EOS token is allowed iff `grammar.isComplete()`.
///   * If `grammar.isDead()`, the entire vocab is permitted (graceful fallback,
///     matching the user-selected `ignore_mask` policy).
pub fn buildMask(
    grammar: *Grammar,
    token_bytes: *const TokenBytes,
    mask: []bool,
) std.mem.Allocator.Error!MaskResult {
    std.debug.assert(mask.len == token_bytes.bytes.len);

    if (grammar.isDead()) {
        @memset(mask, true);
        return .{ .allowed = @intCast(mask.len), .probed = 0 };
    }

    @memset(mask, false);
    var count: u32 = 0;

    if (token_bytes.eos_id) |eos| {
        if (eos < mask.len and grammar.isComplete()) {
            mask[eos] = true;
            count += 1;
        }
    }

    // Outer snapshot — the per-token loop restores from this each iteration so
    // we don't pay for per-byte snap/restore inside the grammar.
    const snap = try grammar.snapshot();
    defer grammar.discardSnapshot(snap);

    var probed: u32 = 0;
    if (grammar.stringBodyRoom()) |room| {
        const ids = token_bytes.string_plain.items(.id);
        if (room >= token_bytes.max_plain_chars) {
            for (ids) |id| mask[id] = true;
            count += @intCast(ids.len);
        } else if (room > 0) {
            const chars = token_bytes.string_plain.items(.chars);
            for (ids, chars) |id, ch| {
                const ok = ch <= room;
                mask[id] = ok;
                count += @intFromBool(ok);
            }
        }
        for (token_bytes.string_other) |id| {
            probed += 1;
            if (try probeToken(grammar, snap, token_bytes.bytes[id].?)) {
                mask[id] = true;
                count += 1;
            }
        }
    } else {
        // Two-level trie walk: a token is legal only if its first byte is,
        // and then only if its second byte is legal in the state the first
        // byte leaves behind. Single-byte tokens are decided by the first
        // level alone.
        const first = try grammar.allowedBytes();
        for (token_bytes.by_first, 0..) |bucket, b| {
            if (!first.contains(@intCast(b))) continue;
            const off = token_bytes.second_off[b];
            for (bucket[off[0]..off[1]]) |id| {
                mask[id] = true;
                count += 1;
            }
            try grammar.restoreFrom(snap);
            _ = try grammar.acceptByteFast(@intCast(b));
            const second = try grammar.allowedBytes();
            for (1..SECOND_CLASSES) |k| {
                if (!second.contains(@intCast(k - 1))) continue;
                for (bucket[off[k]..off[k + 1]]) |id| {
                    probed += 1;
                    if (try probeToken(grammar, snap, token_bytes.bytes[id].?)) {
                        mask[id] = true;
                        count += 1;
                    }
                }
            }
        }
    }

    try grammar.restoreFrom(snap);
    return .{ .allowed = count, .probed = probed };
}

/// The characters a quote-free token adds to a string body, as the grammar counts them: every byte that does not
/// continue a UTF-8 sequence.
fn charCount(bytes: []const u8) usize {
    if (bytes.len < 8) {
        var n: usize = 0;
        for (bytes) |b| n += @intFromBool(b & 0xC0 != 0x80);
        return n;
    }
    var n: usize = 0;
    var rest = bytes;
    if (rest.len >= 16) {
        const V16 = @Vector(16, u8);
        const mask16: V16 = @splat(0xC0);
        const cont16: V16 = @splat(0x80);
        while (rest.len >= 16) : (rest = rest[16..]) {
            const v: V16 = rest[0..16].*;
            const is_lead = (v & mask16) != cont16;
            n += std.simd.countTrues(is_lead);
        }
    }
    if (rest.len >= 8) {
        const V8 = @Vector(8, u8);
        const v: V8 = rest[0..8].*;
        const is_lead = (v & @as(V8, @splat(0xC0))) != @as(V8, @splat(0x80));
        n += std.simd.countTrues(is_lead);
        rest = rest[8..];
    }
    for (rest) |b| n += @intFromBool(b & 0xC0 != 0x80);
    return n;
}

fn probeToken(grammar: *Grammar, snap: Grammar.Snapshot, bytes: []const u8) !bool {
    try grammar.restoreFrom(snap);
    for (bytes) |b| {
        if (!try grammar.acceptByteFast(b)) return false;
    }
    return true;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;
const schema_mod = @import("json_schema.zig");

fn parseSchema(gpa: std.mem.Allocator, src: []const u8) !grammar_mod.Schema {
    const v = try std.json.parseFromSlice(std.json.Value, gpa, src, .{});
    defer v.deinit();
    return schema_mod.parse(gpa, v.value);
}

test "buildMask: only valid first bytes are allowed for object schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    // Vocab: 0={, 1=[, 2="hello", 3=" ", 4=EOS
    const vocab: [5]?[]const u8 = .{
        try a.dupe(u8, "{"),
        try a.dupe(u8, "["),
        try a.dupe(u8, "\"hello\""),
        try a.dupe(u8, " "),
        null, // EOS
    };
    var tb = try TokenBytes.init(arena, &vocab, 4);
    defer tb.deinit();

    var mask: [5]bool = undefined;
    const count = (try buildMask(&g, &tb, &mask)).allowed;

    try testing.expect(mask[0]); // `{` is the start of the object
    try testing.expect(!mask[1]); // `[` not allowed
    try testing.expect(!mask[2]); // `"hello"` not allowed (string, but root is object)
    try testing.expect(!mask[3]); // no whitespace before value
    try testing.expect(!mask[4]); // EOS not allowed; grammar is incomplete
    try testing.expectEqual(@as(u32, 1), count);
}

test "buildMask: EOS is allowed when grammar is complete" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"boolean\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    _ = try g.acceptByte('t');
    _ = try g.acceptByte('r');
    _ = try g.acceptByte('u');
    _ = try g.acceptByte('e');
    try testing.expect(g.isComplete());

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    const vocab: [3]?[]const u8 = .{
        try a.dupe(u8, "x"),
        try a.dupe(u8, " "),
        null, // EOS
    };
    var tb = try TokenBytes.init(arena, &vocab, 2);
    defer tb.deinit();

    var mask: [3]bool = undefined;
    _ = try buildMask(&g, &tb, &mask);

    try testing.expect(!mask[0]); // garbage byte rejected
    try testing.expect(!mask[1]); // no trailing whitespace
    try testing.expect(mask[2]); // EOS allowed because root is accepted
}

test "buildMask: rejects multi-byte tokens that violate schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    _ = try g.acceptByte('{');

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    const vocab: [3]?[]const u8 = .{
        try a.dupe(u8, "\"name"), // valid: starts the only key
        try a.dupe(u8, "\"foo"), // invalid: `f` doesn't start any property
        try a.dupe(u8, "}"), // invalid: required `name` not yet seen
    };
    var tb = try TokenBytes.init(arena, &vocab, null);
    defer tb.deinit();

    var mask: [3]bool = undefined;
    _ = try buildMask(&g, &tb, &mask);

    try testing.expect(mask[0]);
    try testing.expect(!mask[1]);
    try testing.expect(!mask[2]);
}

test "buildMask: dead grammar permits everything (graceful fallback)" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"boolean\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // Force a dead state by feeding garbage that doesn't match.
    g.dead = true;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();

    const vocab: [3]?[]const u8 = .{
        try a.dupe(u8, "anything"),
        try a.dupe(u8, "[]"),
        try a.dupe(u8, "garbage"),
    };
    var tb = try TokenBytes.init(arena, &vocab, null);
    defer tb.deinit();

    var mask: [3]bool = undefined;
    const count = (try buildMask(&g, &tb, &mask)).allowed;

    try testing.expect(mask[0]);
    try testing.expect(mask[1]);
    try testing.expect(mask[2]);
    try testing.expectEqual(@as(u32, 3), count);
}

/// Reference: the naive full-vocabulary walk the fast path must agree with.
fn bruteMask(grammar: *Grammar, tb: *const TokenBytes, mask: []bool) !void {
    @memset(mask, false);
    if (grammar.isDead()) {
        @memset(mask, true);
        return;
    }
    if (tb.eos_id) |eos| mask[eos] = grammar.isComplete();
    const snap = try grammar.snapshot();
    defer grammar.discardSnapshot(snap);
    for (tb.bytes, 0..) |maybe, id| {
        const bytes = maybe orelse continue;
        if (bytes.len == 0) continue;
        if (tb.eos_id) |eos| if (id == eos) continue;
        try grammar.restoreFrom(snap);
        var ok = true;
        for (bytes) |b| {
            if (!try grammar.acceptByteFast(b)) {
                ok = false;
                break;
            }
        }
        mask[id] = ok;
    }
    try grammar.restoreFrom(snap);
}

/// A vocabulary shaped like a byte-level BPE: every single byte, JSON
/// fragments, escapes, and deterministic multi-byte junk.
fn syntheticVocab(a: std.mem.Allocator) ![]?[]const u8 {
    var list: std.ArrayList(?[]const u8) = .empty;
    for (0..256) |b| try list.append(a, try a.dupe(u8, &[_]u8{@intCast(b)}));
    const frags = [_][]const u8{
        "{\"",     "\"name\"", "\":",     "\": \"", "\", \"", "\"}",    "}",  "],",  "[\"",  "\\\"", "\\n",  "\\u00", "12",  "3.5", "-7",
        "true",    "false",    "null",    "ab",     "hello",  " world",
        "ción",
        "日本",
        "\"age\"", "\"tags\"", "\"red\"", "red",    "blue",   "e+3",    "0.", ",\"", "\n  ", "a\"b", "\"\"", "\t",    "x\\",
    };
    for (frags) |f| try list.append(a, try a.dupe(u8, f));
    var seed: u32 = 0x9e3779b9;
    for (0..1500) |_| {
        seed = seed *% 1664525 +% 1013904223;
        const len = 2 + (seed >> 28) % 4;
        const buf = try a.alloc(u8, len);
        for (buf) |*c| {
            seed = seed *% 1664525 +% 1013904223;
            c.* = @intCast(0x20 + (seed >> 24) % 0x5f);
        }
        try list.append(a, buf);
    }
    try list.append(a, null); // EOS
    return list.toOwnedSlice(a);
}

test "buildMask: the fast path agrees with the full walk at every byte of a document" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string","maxLength":12},"age":{"type":"integer"},
        \\ "tags":{"type":"array","items":{"type":"string"}},"color":{"enum":["red","blue"]}},
        \\ "required":["name","age","tags","color"],"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();

    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);

    const doc = "{\"name\":\"a\\\"b \\u00e9\",\"age\":-12,\"tags\":[\"x\",\"日本\"],\"color\":\"blue\"}";
    for (doc, 0..) |byte, i| {
        _ = try buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        for (fast, brute, 0..) |f, b, id| {
            if (f != b) {
                std.debug.print("mismatch at doc[{d}] token {d} {s}: fast={} brute={}\n", .{ i, id, vocab[id].?, f, b });
                return error.MaskMismatch;
            }
        }
        try testing.expect(try g.acceptByte(byte));
    }
    try testing.expect(g.isComplete());
}

test "buildMask: a step walks only tokens that can start in the current state" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();
    const mask = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(mask);

    // Structural state: only `{` can start a token.
    var r = try buildMask(&g, &tb, mask);
    try testing.expect(r.probed < 64);
    // String body: the quote-free majority is admitted without a walk.
    for ("{\"name\":\"he") |b| try testing.expect(try g.acceptByte(b));
    r = try buildMask(&g, &tb, mask);
    try testing.expect(r.probed <= tb.string_other.len);
    try testing.expect(r.allowed > tb.string_plain.len);
}

// `maxLength` counts characters, so the string fast path admits a quote-free token by its character count.
test "buildMask: a multi-byte token fits a string's room by characters, and agrees with the full walk" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":3}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();
    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);

    var nihon: ?usize = null;
    for (vocab, 0..) |t, id| if (t != null and std.mem.eql(u8, t.?, "日本")) {
        nihon = id;
    };
    const doc = "\"é日本\"";
    for (doc, 0..) |byte, i| {
        _ = try buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, brute, fast);
        if (i == 1) try testing.expect(fast[nihon.?]);
        try testing.expect(try g.acceptByte(byte));
    }
    try testing.expect(g.isComplete());
}

test "buildMask: maxLength: 0 rejects continuation-byte tokens and agrees with bruteMask" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":0}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var tb_arena: std.heap.ArenaAllocator = .init(testing.allocator);
    const a = tb_arena.allocator();
    const pieces = try a.alloc(?[]const u8, 5);
    pieces[0] = try a.dupe(u8, "\"");
    pieces[1] = try a.dupe(u8, "a");
    pieces[2] = try a.dupe(u8, "\x80");
    pieces[3] = try a.dupe(u8, "\x80\xBF");
    pieces[4] = null; // EOS
    var tb = try TokenBytes.init(tb_arena, pieces, 4);
    defer tb.deinit();

    try testing.expect(try g.acceptByte('"'));
    var mask: [5]bool = undefined;
    var brute: [5]bool = undefined;
    _ = try buildMask(&g, &tb, &mask);
    try bruteMask(&g, &tb, &brute);

    try testing.expectEqualSlices(bool, &brute, &mask);
    try testing.expect(mask[0]);
    try testing.expect(!mask[1]);
    try testing.expect(!mask[2]);
    try testing.expect(!mask[3]);
}

fn isStringPlainScalarRef(b: []const u8) bool {
    for (b) |c| if (c == '"' or c == '\\' or c < 0x20) return false;
    return std.unicode.utf8ValidateSlice(b);
}

fn charCountScalarRef(bytes: []const u8) usize {
    var n: usize = 0;
    for (bytes) |b| n += @intFromBool(b & 0xC0 != 0x80);
    return n;
}

test "isStringPlain: SIMD parity across lengths, UTF-8, and forbidden bytes at every lane" {
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [280]u8 = undefined;

    // 1. Plain printable ASCII (excluding '"' and '\\').
    for (&buf, 0..) |*c, idx| {
        const ch: u8 = @intCast(0x20 + (idx % 0x5f));
        c.* = if (ch == '"' or ch == '\\') 'a' else ch;
    }
    for (lengths) |len| {
        try testing.expectEqual(isStringPlainScalarRef(buf[0..len]), isStringPlain(buf[0..len]));
        try testing.expect(isStringPlain(buf[0..len]));
    }

    // 2. Non-ASCII valid UTF-8 (2/3/4-byte) must remain plain; invalid UTF-8 must be rejected.
    const utf8_seqs = [_][]const u8{ "\xc3\xa9", "\xe4\xb8\xad", "\xf0\x9f\x98\x80" };
    for (utf8_seqs) |seq| {
        for (0..16) |lane| {
            @memset(&buf, 'a');
            @memcpy(buf[lane .. lane + seq.len], seq);
            try testing.expectEqual(isStringPlainScalarRef(buf[0 .. lane + seq.len]), isStringPlain(buf[0 .. lane + seq.len]));
            try testing.expect(isStringPlain(buf[0 .. lane + seq.len]));
            try testing.expectEqual(isStringPlainScalarRef(buf[0..33]), isStringPlain(buf[0..33]));
            try testing.expect(isStringPlain(buf[0..33]));

            @memset(&buf, 'a');
            @memcpy(buf[16 + lane .. 16 + lane + seq.len], seq);
            try testing.expectEqual(isStringPlainScalarRef(buf[0..36]), isStringPlain(buf[0..36]));
            try testing.expect(isStringPlain(buf[0..36]));
        }
        // Invalid continuation/truncated lead at every lane and in tail.
        for (0..16) |lane| {
            @memset(&buf, 'a');
            buf[lane] = 0x80;
            try testing.expectEqual(isStringPlainScalarRef(buf[0..33]), isStringPlain(buf[0..33]));
            try testing.expect(!isStringPlain(buf[0..33]));
            @memset(&buf, 'a');
            buf[16 + lane] = seq[0];
            try testing.expectEqual(isStringPlainScalarRef(buf[0..33]), isStringPlain(buf[0..33]));
            try testing.expect(!isStringPlain(buf[0..33]));
        }
    }

    // 3. Every forbidden byte ('"', '\\', 0x00..0x1F) at every lane offset 0..15, chunk 1, and tail.
    var forbidden: [34]u8 = undefined;
    for (0..0x20) |c| forbidden[c] = @intCast(c);
    forbidden[32] = '"';
    forbidden[33] = '\\';

    for (forbidden) |bad| {
        for (0..16) |lane| {
            @memset(&buf, 'p');
            buf[lane] = bad;
            try testing.expectEqual(isStringPlainScalarRef(buf[0 .. lane + 1]), isStringPlain(buf[0 .. lane + 1]));
            try testing.expect(!isStringPlain(buf[0 .. lane + 1]));
            try testing.expectEqual(isStringPlainScalarRef(buf[0..16]), isStringPlain(buf[0..16]));
            try testing.expect(!isStringPlain(buf[0..16]));
            try testing.expectEqual(isStringPlainScalarRef(buf[0..33]), isStringPlain(buf[0..33]));
            try testing.expect(!isStringPlain(buf[0..33]));

            @memset(&buf, 'p');
            buf[16 + lane] = bad;
            try testing.expectEqual(isStringPlainScalarRef(buf[0..33]), isStringPlain(buf[0..33]));
            try testing.expect(!isStringPlain(buf[0..33]));
        }
        for (lengths) |len| {
            if (len == 0) continue;
            @memset(buf[0..len], 'q');
            buf[len - 1] = bad;
            try testing.expectEqual(isStringPlainScalarRef(buf[0..len]), isStringPlain(buf[0..len]));
            try testing.expect(!isStringPlain(buf[0..len]));
        }
    }
}

test "charCount: SIMD parity across lengths, multi-byte UTF-8, and chunk boundaries" {
    const lengths = [_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 64, 257 };
    var buf: [280]u8 = undefined;

    // 1. Pure ASCII across all required lengths + every short length 0..15.
    for (&buf, 0..) |*b, idx| b.* = @intCast('a' + (idx % 26));
    for (0..16) |len| {
        try testing.expectEqual(len, charCount(buf[0..len]));
        try testing.expectEqual(charCountScalarRef(buf[0..len]), charCount(buf[0..len]));
    }
    for (lengths) |len| {
        try testing.expectEqual(len, charCount(buf[0..len]));
        try testing.expectEqual(charCountScalarRef(buf[0..len]), charCount(buf[0..len]));
    }

    // 2. Repeated 2/3/4-byte UTF-8 sequences across all lengths (exercises continuations across 8/16/32 boundaries).
    const utf8_seqs = [_][]const u8{ "\xc3\xa9", "\xe4\xb8\xad", "\xf0\x9f\x98\x80" };
    for (utf8_seqs) |seq| {
        var pos: usize = 0;
        while (pos < buf.len) {
            const take = @min(seq.len, buf.len - pos);
            @memcpy(buf[pos .. pos + take], seq[0..take]);
            pos += take;
        }
        for (lengths) |len| {
            try testing.expectEqual(charCountScalarRef(buf[0..len]), charCount(buf[0..len]));
        }
        // Straddle 8-byte and 16-byte boundaries at every lane offset.
        for (0..16) |lane| {
            @memset(&buf, 'a');
            @memcpy(buf[lane .. lane + seq.len], seq);
            try testing.expectEqual(charCountScalarRef(buf[0..20]), charCount(buf[0..20]));
            try testing.expectEqual(charCountScalarRef(buf[0..33]), charCount(buf[0..33]));
        }
    }

    // 3. All-continuation bytes and full 0x00..0xFF byte sweep across all required lengths.
    @memset(&buf, 0x80);
    for (lengths) |len| {
        try testing.expectEqual(@as(usize, 0), charCount(buf[0..len]));
        try testing.expectEqual(charCountScalarRef(buf[0..len]), charCount(buf[0..len]));
    }
    for (&buf, 0..) |*b, idx| b.* = @intCast(idx & 0xFF);
    for (lengths) |len| {
        try testing.expectEqual(charCountScalarRef(buf[0..len]), charCount(buf[0..len]));
    }
}

/// Naive string-body reference implementing the pre-SoA `bytes.len <= room or charCount(bytes) <= room` rule.
fn naiveStringBodyMask(grammar: *Grammar, tb: *const TokenBytes, mask: []bool) !u32 {
    @memset(mask, false);
    const room = grammar.stringBodyRoom().?;
    const snap = try grammar.snapshot();
    defer grammar.discardSnapshot(snap);

    var allowed: u32 = 0;
    for (tb.bytes, 0..) |maybe, id| {
        const b = probeable(maybe, id, tb.eos_id) orelse continue;
        if (isStringPlain(b)) {
            if (b.len <= room or charCount(b) <= room) {
                mask[id] = true;
                allowed += 1;
            }
        } else {
            if (try probeToken(grammar, snap, b)) {
                mask[id] = true;
                allowed += 1;
            }
        }
    }
    try grammar.restoreFrom(snap);
    return allowed;
}

fn utf8RichVocab(a: std.mem.Allocator) ![]?[]const u8 {
    const pieces = [_]?[]const u8{
        // ASCII plain tokens of lengths 1..17
        "a",
        "ab",
        "abc",
        "abcd",
        "12345678",
        "0123456789abcdef",
        "0123456789abcdefg",
        // 2-byte UTF-8 (bytes.len > charCount)
        "\xc3\xa9", // é: 2B, 1ch
        "\xc3\xa9\xc3\xa9", // éé: 4B, 2ch
        "\xc3\xa9\xc3\xa9\xc3\xa9", // ééé: 6B, 3ch
        "ci\xc3\xb3n", // ción: 5B, 4ch
        "\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9\xc3\xa9", // 16B, 8ch
        // 3-byte UTF-8 (bytes.len > charCount)
        "\xe4\xb8\xad", // 中: 3B, 1ch
        "\xe6\x97\xa5\xe6\x9c\xac", // 日本: 6B, 2ch
        "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", // 日本語: 9B, 3ch
        "\xe3\x81\x82\xe3\x81\x84\xe3\x81\x86\xe3\x81\x88", // あいうえ: 12B, 4ch
        "\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad\xe4\xb8\xad", // 27B, 9ch
        // 4-byte UTF-8 (bytes.len > charCount)
        "\xf0\x9f\x98\x80", // 😀: 4B, 1ch
        "\xf0\x9f\x98\x80\xf0\x9f\x98\x80", // 😀😀: 8B, 2ch
        "\xf0\x9f\x98\x80\xf0\x9f\x98\x80\xf0\x9f\x98\x80", // 😀😀😀: 12B, 3ch
        "\xf0\x9f\x98\x80a\xf0\x9f\x98\x80b", // 😀a😀b: 10B, 4ch
        "\xf0\x9f\x98\x80\xf0\x9f\x98\x80\xf0\x9f\x98\x80\xf0\x9f\x98\x80\xf0\x9f\x98\x80", // 20B, 5ch
        // Mixed 1/2/3/4-byte token: 1 + 2 + 3 + 4 = 10B, 4ch; and 16ch / 40B
        "a\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80",
        "a\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80a\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80a\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80a\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80",
        // string_other tokens (quotes, escapes, control bytes, invalid UTF-8)
        "\"",
        "\\",
        "\\n",
        "a\"b",
        "\n",
        "\x00",
        "\x80",
        "\xc3",
        // Non-probeable entries
        "",
        null,
        null, // EOS
    };
    const vocab = try a.alloc(?[]const u8, pieces.len);
    for (pieces, 0..) |maybe, i| {
        vocab[i] = if (maybe) |p| try a.dupe(u8, p) else null;
    }
    return vocab;
}

test "TokenBytes.string_plain SoA: items(.id), items(.chars), and max_plain_chars invariants" {
    for ([_]bool{ false, true }) |use_synth| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        const vocab = if (use_synth) try syntheticVocab(arena.allocator()) else try utf8RichVocab(arena.allocator());
        var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
        defer tb.deinit();

        const ids = tb.string_plain.items(.id);
        const chars = tb.string_plain.items(.chars);
        try testing.expectEqual(tb.string_plain.len, ids.len);
        try testing.expectEqual(tb.string_plain.len, chars.len);
        try testing.expect(ids.len > 0);

        var expected_max: u32 = 0;
        for (ids, chars) |id, ch| {
            const b = tb.bytes[id].?;
            try testing.expect(isStringPlain(b));
            try testing.expect(ch > 0);
            try testing.expectEqual(@as(u32, @intCast(charCount(b))), ch);
            if (ch > expected_max) expected_max = ch;
        }
        try testing.expectEqual(expected_max, tb.max_plain_chars);
    }
}

test "buildMask: SoA parity with naive charCount rule for unbounded and bounded maxLength strings" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try utf8RichVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();

    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const naive = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(naive);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);

    // 1. Unbounded string (`maxLength` unset => room == maxInt(u32) >= max_plain_chars).
    {
        var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expect(try g.acceptByte('"'));
        try testing.expectEqual(@as(?u32, std.math.maxInt(u32)), g.stringBodyRoom());

        const res = try buildMask(&g, &tb, fast);
        const naive_allowed = try naiveStringBodyMask(&g, &tb, naive);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, naive, fast);
        try testing.expectEqualSlices(bool, brute, fast);
        try testing.expectEqual(naive_allowed, res.allowed);
    }

    // 2. Bounded strings across maxLength = 1, 2, 3, 4, 8, 16, 17 (= max_plain_chars), 20 (> max_plain_chars),
    // stepping down to room == 0, explicitly verifying multi-byte UTF-8 tokens where bytes.len > room
    // but charCount <= room, as well as the room >= max_plain_chars fast-path boundary.
    const max_lengths = [_]u32{ 1, 2, 3, 4, 8, 16, 17, 20 };
    for (max_lengths) |max_len| {
        var schema_buf: [64]u8 = undefined;
        const schema_src = try std.fmt.bufPrint(&schema_buf, "{{\"type\":\"string\",\"maxLength\":{d}}}", .{max_len});
        var schema = try parseSchema(testing.allocator, schema_src);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expect(try g.acceptByte('"'));

        // Walk room from max_len down to 0 by feeding single ASCII characters.
        var step: u32 = 0;
        while (step <= max_len) : (step += 1) {
            const room = g.stringBodyRoom().?;
            try testing.expectEqual(max_len - step, room);

            const res = try buildMask(&g, &tb, fast);
            const naive_allowed = try naiveStringBodyMask(&g, &tb, naive);
            try bruteMask(&g, &tb, brute);
            try testing.expectEqualSlices(bool, naive, fast);
            try testing.expectEqualSlices(bool, brute, fast);
            try testing.expectEqual(naive_allowed, res.allowed);

            // Spot-check multi-byte UTF-8 where bytes.len > room but charCount <= room.
            for (vocab, 0..) |maybe, id| {
                const b = probeable(maybe, id, tb.eos_id) orelse continue;
                if (!isStringPlain(b)) continue;
                const ch = charCount(b);
                if (b.len > room and ch <= room) {
                    try testing.expect(fast[id]);
                } else if (ch > room) {
                    try testing.expect(!fast[id]);
                }
            }

            if (step < max_len) {
                try testing.expect(try g.acceptByte('x'));
            }
        }
    }
}

test "buildMask: empty string_plain has max_plain_chars == 0 and matches bruteMask" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();
    const vocab = try a.alloc(?[]const u8, 6);
    vocab[0] = try a.dupe(u8, "\"");
    vocab[1] = try a.dupe(u8, "\\");
    vocab[2] = try a.dupe(u8, "\n");
    vocab[3] = try a.dupe(u8, "\x80");
    vocab[4] = try a.dupe(u8, "");
    vocab[5] = null; // EOS

    var tb = try TokenBytes.init(arena, vocab, 5);
    defer tb.deinit();

    try testing.expectEqual(@as(usize, 0), tb.string_plain.len);
    try testing.expectEqual(@as(u32, 0), tb.max_plain_chars);
    try testing.expectEqual(@as(usize, 0), tb.string_plain.items(.id).len);
    try testing.expectEqual(@as(usize, 0), tb.string_plain.items(.chars).len);

    const schemas = [_][]const u8{
        "{\"type\":\"string\"}",
        "{\"type\":\"string\",\"maxLength\":0}",
        "{\"type\":\"string\",\"maxLength\":4}",
    };
    var fast: [6]bool = undefined;
    var naive: [6]bool = undefined;
    var brute: [6]bool = undefined;
    for (schemas) |src| {
        var schema = try parseSchema(testing.allocator, src);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expect(try g.acceptByte('"'));

        const res = try buildMask(&g, &tb, &fast);
        const naive_allowed = try naiveStringBodyMask(&g, &tb, &naive);
        try bruteMask(&g, &tb, &brute);
        try testing.expectEqualSlices(bool, &naive, &fast);
        try testing.expectEqualSlices(bool, &brute, &fast);
        try testing.expectEqual(naive_allowed, res.allowed);
    }
}
