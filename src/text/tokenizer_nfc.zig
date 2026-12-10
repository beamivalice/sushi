//! Unicode NFC (UAX #15): canonical decomposition, canonical ordering, canonical composition. The tables are
//! `tokenizer_nfc_tables.zig`, generated with the Unicode version of the category tables.
const std = @import("std");
const tables = @import("tokenizer_nfc_tables.zig");
const utf8_seq = @import("utf8_seq.zig");

const s_base: u21 = 0xAC00;
const l_base: u21 = 0x1100;
const v_base: u21 = 0x1161;
const t_base: u21 = 0x11A7;
const l_count = 19;
const v_count = 21;
const t_count = 28;
const n_count = v_count * t_count;
const s_count = l_count * n_count;

const min_decomp_cp: u21 = blk: {
    @setEvalBranchQuota(10_000);
    var m: u21 = std.math.maxInt(u21);
    for (tables.decomp) |d| {
        if (d.cp < m) m = d.cp;
    }
    break :blk m;
};

const min_pair_second: u21 = blk: {
    @setEvalBranchQuota(10_000);
    var m: u21 = @min(v_base, t_base + 1);
    for (tables.pairs) |p| {
        if (p.second < m) m = p.second;
    }
    break :blk m;
};

comptime {
    std.debug.assert(min_decomp_cp < 0x300);
}

const NfcSafeTables = struct {
    /// Bit `cp` is 1 iff `cp < 0x10000` is NOT an NFC-isolated-safe starter.
    bmp_unsafe: [1024]u64,
    /// Sorted list of supplementary (`>= 0x10000`) codepoints that are NOT NFC-isolated-safe starters.
    supp_unsafe: []const u21,
};

/// Comptime-verified table of codepoints that cannot be skipped by `quickCheckNfc`.
/// A codepoint `cp` is NFC-isolated-safe iff:
///   1. `ccc(cp) == 0`,
///   2. `cp` is not a Hangul V/T jamo and not `p.second` in `tables.pairs`, and
///   3. either `cp` has no canonical decomposition, or its decomposition starts with
///      a non-pair-second starter and `reorder + compose` round-trips it to `[cp]`.
/// A valid UTF-8 string whose codepoints are all NFC-isolated-safe is mathematically
/// guaranteed to be in NFC.
const nfc_safe_tables: NfcSafeTables = blk: {
    @setEvalBranchQuota(2_000_000);
    var bmp: [1024]u64 = @splat(0);
    var supp_buf: [2048]u21 = undefined;
    var supp_len: usize = 0;

    var second_bmp: [1024]u64 = @splat(0);
    var second_supp_buf: [512]u21 = undefined;
    var second_supp_len: usize = 0;

    const mark = struct {
        fn setBit(bits: *[1024]u64, cp: u21) void {
            bits[cp >> 6] |= @as(u64, 1) << @intCast(cp & 63);
        }
        fn hasBit(bits: *const [1024]u64, cp: u21) bool {
            return (bits[cp >> 6] >> @intCast(cp & 63)) & 1 != 0;
        }
        fn addSupp(buf: []u21, len: *usize, cp: u21) void {
            for (buf[0..len.*]) |x| if (x == cp) return;
            buf[len.*] = cp;
            len.* += 1;
        }
        fn hasSupp(buf: []const u21, cp: u21) bool {
            for (buf) |x| if (x == cp) return true;
            return false;
        }
        fn isPairSecond(sbmp: *const [1024]u64, ssupp: []const u21, cp: u21) bool {
            if (cp >= v_base and cp < v_base + v_count) return true;
            if (cp > t_base and cp < t_base + t_count) return true;
            if (cp < 0x10000) return hasBit(sbmp, cp);
            return hasSupp(ssupp, cp);
        }
        fn comptimeReorder(entries: []Entry) void {
            var i: usize = 0;
            while (i < entries.len) {
                if (entries[i].ccc == 0) {
                    i += 1;
                    continue;
                }
                const start = i;
                i += 1;
                while (i < entries.len and entries[i].ccc != 0) : (i += 1) {}
                // Stable insertion sort for tiny canonical decomposition runs (len <= 4).
                var j = start + 1;
                while (j < i) : (j += 1) {
                    const key = entries[j];
                    var k = j;
                    while (k > start and entries[k - 1].ccc > key.ccc) : (k -= 1) {
                        entries[k] = entries[k - 1];
                    }
                    entries[k] = key;
                }
            }
        }
    };

    for (tables.ccc) |e| {
        if (e.cp < 0x10000) mark.setBit(&bmp, e.cp) else mark.addSupp(&supp_buf, &supp_len, e.cp);
    }
    for (tables.pairs) |p| {
        if (p.second < 0x10000) {
            mark.setBit(&second_bmp, p.second);
            mark.setBit(&bmp, p.second);
        } else {
            mark.addSupp(&second_supp_buf, &second_supp_len, p.second);
            mark.addSupp(&supp_buf, &supp_len, p.second);
        }
    }
    for (@as(usize, v_base)..@as(usize, v_base + v_count)) |c| mark.setBit(&bmp, @intCast(c));
    for (@as(usize, t_base + 1)..@as(usize, t_base + t_count)) |c| mark.setBit(&bmp, @intCast(c));

    // Verify Hangul L jamo never appear as pair.second or non-starters (Hangul syllables are safe).
    for (@as(usize, l_base)..@as(usize, l_base + l_count)) |c| {
        std.debug.assert(!mark.isPairSecond(&second_bmp, second_supp_buf[0..second_supp_len], @intCast(c)));
        std.debug.assert(combiningClass(@intCast(c)) == 0);
    }

    for (tables.decomp) |d| {
        const already_unsafe = if (d.cp < 0x10000)
            mark.hasBit(&bmp, d.cp)
        else
            mark.hasSupp(supp_buf[0..supp_len], d.cp);
        if (already_unsafe) continue;

        const seq = tables.decomp_cps[d.at..][0..d.len];
        var safe = seq.len > 0;
        if (safe) {
            const first_cp = seq[0];
            if (combiningClass(first_cp) != 0 or mark.isPairSecond(&second_bmp, second_supp_buf[0..second_supp_len], first_cp)) {
                safe = false;
            }
        }
        if (safe) {
            var buf: [16]Entry = undefined;
            std.debug.assert(seq.len <= buf.len);
            for (seq, 0..) |c, idx| {
                buf[idx] = .{ .cp = c, .ccc = combiningClass(c) };
            }
            mark.comptimeReorder(buf[0..seq.len]);
            const n = compose(buf[0..seq.len]);
            if (n != 1 or buf[0].cp != d.cp) safe = false;
        }
        if (!safe) {
            if (d.cp < 0x10000) mark.setBit(&bmp, d.cp) else mark.addSupp(&supp_buf, &supp_len, d.cp);
        }
    }

    const supp_slice = supp_buf[0..supp_len];
    if (supp_slice.len > 1) {
        for (1..supp_slice.len) |i| {
            const key = supp_slice[i];
            var j = i;
            while (j > 0 and supp_slice[j - 1] > key) : (j -= 1) {
                supp_slice[j] = supp_slice[j - 1];
            }
            supp_slice[j] = key;
        }
    }

    const final_supp = supp_buf[0..supp_len].*;
    break :blk .{
        .bmp_unsafe = bmp,
        .supp_unsafe = &final_supp,
    };
};

inline fn isNfcSafeStarter(cp: u21) bool {
    if (cp < min_decomp_cp) return true;
    if (cp < 0x10000) {
        return (nfc_safe_tables.bmp_unsafe[cp >> 6] >> @intCast(cp & 63)) & 1 == 0;
    }
    const supp = nfc_safe_tables.supp_unsafe;
    const i = branchlessLowerBound(u21, supp, cp, struct {
        fn lt(a: u21, b: u21) bool {
            return a < b;
        }
    }.lt);
    return i >= supp.len or supp[i] != cp;
}

const QuickResult = union(enum) {
    nfc_or_invalid,
    needs_normalize: usize,
};

/// Single-pass zero-allocation `@Vector(32, u8)` NFC quick check + UTF-8 validator.
/// Returns `.nfc_or_invalid` when `text` is pure ASCII, invalid UTF-8, or provably already NFC.
/// Returns `.{ .needs_normalize = pos }` at the first codepoint boundary `pos` requiring full NFC
/// (`text[0..pos]` is already validated UTF-8).
fn quickCheckNfc(text: []const u8) QuickResult {
    const V32 = @Vector(32, u8);
    const V16 = @Vector(16, u8);
    const high32: V32 = @splat(0x80);
    const high16: V16 = @splat(0x80);
    var i: usize = 0;
    while (i < text.len) {
        while (i + 32 <= text.len) {
            const v: V32 = text[i..][0..32].*;
            if (@reduce(.Max, v) >= 0x80) {
                i += std.simd.firstTrue(v >= high32).?;
                break;
            }
            i += 32;
        }
        while (i + 16 <= text.len and text[i] < 0x80) {
            const v: V16 = text[i..][0..16].*;
            if (@reduce(.Max, v) >= 0x80) {
                i += std.simd.firstTrue(v >= high16).?;
                break;
            }
            i += 16;
        }
        while (i < text.len and text[i] < 0x80) : (i += 1) {}
        if (i >= text.len) return .nfc_or_invalid;

        const seq_len = std.unicode.utf8ByteSequenceLength(text[i]) catch return .nfc_or_invalid;
        if (i + seq_len > text.len) return .nfc_or_invalid;
        const cp = utf8_seq.decode(text[i..][0..seq_len]) orelse return .nfc_or_invalid;
        if (!isNfcSafeStarter(cp)) return .{ .needs_normalize = i };
        i += seq_len;
    }
    return .nfc_or_invalid;
}

/// Codepoint paired with its precomputed Canonical Combining Class (`@sizeOf(Entry) == 4`,
/// identical to `u21`), eliminating repeated CCC binary searches during sorting and composition.
const Entry = packed struct(u32) {
    cp: u21,
    ccc: u8,
    _pad: u3 = 0,
};

/// True when every byte in `text` is ASCII (`< 0x80`).
fn isAscii(text: []const u8) bool {
    const V32 = @Vector(32, u8);
    const V16 = @Vector(16, u8);
    var i: usize = 0;
    while (i + 32 <= text.len) : (i += 32) {
        const v: V32 = text[i..][0..32].*;
        if (@reduce(.Max, v) >= 0x80) return false;
    }
    if (i + 16 <= text.len) {
        const v: V16 = text[i..][0..16].*;
        if (@reduce(.Max, v) >= 0x80) return false;
        i += 16;
    }
    while (i < text.len) : (i += 1) {
        if (text[i] >= 0x80) return false;
    }
    return true;
}

/// `text` in NFC, or null when it already is. Invalid UTF-8 is left as it is: only a valid text is normalized.
pub fn normalize(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    const start_pos = switch (quickCheckNfc(text)) {
        .nfc_or_invalid => return null,
        .needs_normalize => |pos| pos,
    };
    if (!std.unicode.utf8ValidateSlice(text[start_pos..])) return null;

    var cps = std.ArrayList(Entry).empty;
    defer cps.deinit(allocator);
    try cps.ensureTotalCapacity(allocator, text.len);
    var it = std.unicode.Utf8View.initUnchecked(text).iterator();
    while (it.nextCodepoint()) |cp| try decompose(allocator, &cps, cp);
    reorder(cps.items);
    const RefCompose = struct {
        fn compositeUnchecked(first: u21, second: u21) ?u21 {
            if (first >= l_base and first < l_base + l_count and second >= v_base and second < v_base + v_count)
                return s_base + ((first - l_base) * v_count + (second - v_base)) * t_count;
            if (first >= s_base and first < s_base + s_count and (first - s_base) % t_count == 0 and second > t_base and second < t_base + t_count)
                return first + (second - t_base);
            for (tables.pairs) |p| {
                if (p.first == first and p.second == second) return p.composite;
            }
            return null;
        }
        fn composeRef(items: []Entry) usize {
            if (items.len == 0) return 0;
            var starter: ?usize = if (items[0].ccc == 0) 0 else null;
            var last_class: u16 = if (starter == null) 256 else 0;
            var len: usize = 1;
            for (items[1..]) |e| {
                const class = e.ccc;
                if (starter) |s| if (last_class < class or last_class == 0) if (compositeUnchecked(items[s].cp, e.cp)) |c| {
                    items[s] = .{ .cp = c, .ccc = 0 };
                    continue;
                };
                if (class == 0) starter = len;
                last_class = class;
                items[len] = e;
                len += 1;
            }
            return len;
        }
    };
    const n = RefCompose.composeRef(cps.items);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, text.len);
    for (cps.items[0..n]) |e| {
        if (e.cp < 0x80) {
            try out.append(allocator, @intCast(e.cp));
        } else {
            var buf: [4]u8 = undefined;
            const len = std.unicode.utf8Encode(e.cp, &buf) catch unreachable;
            try out.appendSlice(allocator, buf[0..len]);
        }
    }
    if (std.mem.eql(u8, out.items, text)) {
        out.deinit(allocator);
        return null;
    }
    return try out.toOwnedSlice(allocator);
}

/// Branchless Khuong/Morin lower-bound binary search with `@branchHint(.unpredictable)`.
/// Breaks the `lo`/`hi` critical-path dependency so ARM64 emits a single `csel` per step.
inline fn branchlessLowerBound(
    comptime T: type,
    slice: []const T,
    key: anytype,
    comptime lessThan: fn (T, @TypeOf(key)) bool,
) usize {
    var base: usize = 0;
    var n: usize = slice.len;
    while (n > 1) {
        const half = n >> 1;
        const probe = base + half;
        if (lessThan(slice[probe], key)) {
            @branchHint(.unpredictable);
            base = probe;
        }
        n -= half;
    }
    return base + @intFromBool(n > 0 and lessThan(slice[base], key));
}

fn decompose(allocator: std.mem.Allocator, out: *std.ArrayList(Entry), cp: u21) !void {
    if (cp < min_decomp_cp) {
        return out.append(allocator, .{ .cp = cp, .ccc = 0 });
    }
    if (cp >= s_base and cp < s_base + s_count) {
        const s = cp - s_base;
        try out.append(allocator, .{ .cp = l_base + s / n_count, .ccc = 0 });
        try out.append(allocator, .{ .cp = v_base + (s % n_count) / t_count, .ccc = 0 });
        if (s % t_count != 0) try out.append(allocator, .{ .cp = t_base + s % t_count, .ccc = 0 });
        return;
    }
    const i = branchlessLowerBound(tables.Decomp, &tables.decomp, cp, struct {
        fn lt(d: tables.Decomp, c: u21) bool {
            return d.cp < c;
        }
    }.lt);
    if (i >= tables.decomp.len or tables.decomp[i].cp != cp) {
        return out.append(allocator, .{ .cp = cp, .ccc = combiningClass(cp) });
    }
    const d = tables.decomp[i];
    try out.ensureUnusedCapacity(allocator, d.len);
    for (tables.decomp_cps[d.at..][0..d.len]) |c| {
        out.appendAssumeCapacity(.{ .cp = c, .ccc = combiningClass(c) });
    }
}

fn combiningClass(cp: u21) u8 {
    if (cp < 0x300) return 0;
    const i = branchlessLowerBound(tables.Ccc, &tables.ccc, cp, struct {
        fn lt(e: tables.Ccc, c: u21) bool {
            return e.cp < c;
        }
    }.lt);
    if (i >= tables.ccc.len or tables.ccc[i].cp != cp) return 0;
    return tables.ccc[i].class;
}

fn lessThanCcc(_: void, a: Entry, b: Entry) bool {
    return a.ccc < b.ccc;
}

/// Canonical ordering: a stable O(N log N) sort by combining class of each run of non-starters.
fn reorder(cps: []Entry) void {
    var i: usize = 0;
    while (i < cps.len) {
        if (cps[i].ccc == 0) {
            i += 1;
            continue;
        }
        const start = i;
        i += 1;
        while (i < cps.len and cps[i].ccc != 0) : (i += 1) {}
        const run = cps[start..i];
        if (run.len == 2) {
            if (run[0].ccc > run[1].ccc) std.mem.swap(Entry, &run[0], &run[1]);
        } else if (run.len > 2) {
            std.sort.block(Entry, run, {}, lessThanCcc);
        }
    }
}

fn composite(first: u21, second: u21) ?u21 {
    if (second < min_pair_second) return null;
    if (first >= l_base and first < l_base + l_count and second >= v_base and second < v_base + v_count)
        return s_base + ((first - l_base) * v_count + (second - v_base)) * t_count;
    if (first >= s_base and first < s_base + s_count and (first - s_base) % t_count == 0 and second > t_base and second < t_base + t_count)
        return first + (second - t_base);
    const key = [2]u21{ first, second };
    const i = branchlessLowerBound(tables.Pair, &tables.pairs, key, struct {
        fn lt(p: tables.Pair, k: [2]u21) bool {
            return p.first < k[0] or (p.first == k[0] and p.second < k[1]);
        }
    }.lt);
    if (i >= tables.pairs.len) return null;
    const p = tables.pairs[i];
    if (p.first != first or p.second != second) return null;
    return p.composite;
}

/// Canonical composition in place; returns the new length.
fn compose(cps: []Entry) usize {
    if (cps.len == 0) return 0;
    var starter: ?usize = if (cps[0].ccc == 0) 0 else null;
    var last_class: u16 = if (starter == null) 256 else 0;
    var n: usize = 1;
    for (cps[1..]) |e| {
        const class = e.ccc;
        if (starter) |s| if (last_class < class or last_class == 0) if (composite(cps[s].cp, e.cp)) |c| {
            cps[s] = .{ .cp = c, .ccc = 0 };
            continue;
        };
        if (class == 0) starter = n;
        last_class = class;
        cps[n] = e;
        n += 1;
    }
    return n;
}

test "nfc: every oracle case composes as Python's unicodedata does" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice([]const [2][]const u8, a, @embedFile("../fixtures/nfc_cases.json"), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.len > 1000);
    for (parsed.value) |c| {
        const got = (try normalize(a, c[0])) orelse return error.NotNormalized;
        defer a.free(got);
        try std.testing.expectEqualStrings(c[1], got);
        try std.testing.expect((try normalize(a, c[1])) == null);
    }
}

test "nfc: ASCII, composed text and invalid UTF-8 are left as they are" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "", "plain ascii", "caf\u{e9} \u{d55c}\u{ad6d}\u{c5b4}", "bad \xff byte e\u{301}" }) |t| try std.testing.expect((try normalize(a, t)) == null);
}

test "nfc: 20,000 alternating combining marks sort stably in O(N log N) under 50ms (M-14)" {
    const a = std.testing.allocator;
    const repeats: usize = 5_000; // 4 marks * 5,000 = 20,000 combining marks
    var input = std.ArrayList(u8).empty;
    defer input.deinit(a);
    try input.append(a, 'x');
    for (0..repeats) |_| {
        // U+0301 (ccc=230), U+0316 (ccc=220), U+0300 (ccc=230), U+0317 (ccc=220)
        try input.appendSlice(a, "\u{0301}\u{0316}\u{0300}\u{0317}");
    }

    var expected = std.ArrayList(u8).empty;
    defer expected.deinit(a);
    try expected.append(a, 'x');
    // Canonical ordering: all ccc=220 marks first (preserving relative order 0316,0317),
    // then all ccc=230 marks (preserving relative order 0301,0300).
    for (0..repeats) |_| try expected.appendSlice(a, "\u{0316}\u{0317}");
    for (0..repeats) |_| try expected.appendSlice(a, "\u{0301}\u{0300}");

    const t0 = std.Io.Clock.awake.now(std.testing.io);
    const got = (try normalize(a, input.items)) orelse return error.NotNormalized;
    defer a.free(got);
    const elapsed_ns = t0.durationTo(std.Io.Clock.awake.now(std.testing.io)).toNanoseconds();

    try std.testing.expectEqualStrings(expected.items, got);
    try std.testing.expect(elapsed_ns < 50 * std.time.ns_per_ms);
}

test "nfc: vectorized isAscii and normalize parity across lengths, lane offsets, and tails" {
    const a = std.testing.allocator;
    const Scalar = struct {
        fn isAsciiRef(text: []const u8) bool {
            for (text) |b| if (b >= 0x80) return false;
            return true;
        }
    };

    // Pure ASCII across boundary lengths (including 0x00 and 0x7F boundary bytes).
    const ascii_lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 129 };
    var ascii_buf: [129]u8 = undefined;
    for (&ascii_buf, 0..) |*b, idx| b.* = @intCast(idx % 0x80);
    for (ascii_lens) |len| {
        const s = ascii_buf[0..len];
        try std.testing.expectEqual(Scalar.isAsciiRef(s), isAscii(s));
        try std.testing.expect(isAscii(s));
        try std.testing.expect((try normalize(a, s)) == null);
    }

    // All-0x7F buffer (maximum ASCII byte) stays ASCII; flipping any lane 0..32 or tail to >= 0x80 flips false.
    var buf: [71]u8 = @splat(0x7F);
    try std.testing.expect(isAscii(&buf));
    try std.testing.expect((try normalize(a, &buf)) == null);

    // Non-ASCII byte at every offset 0..32 (first 32-byte chunk + next chunk start) and in the 16-byte / scalar tail.
    const test_offsets = [_]usize{
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 47, 48, 63, 64, 69, 70,
    };
    for (test_offsets) |off| {
        for ([_]u8{ 0x80, 0xC3, 0xFF }) |hi| {
            buf[off] = hi;
            try std.testing.expectEqual(Scalar.isAsciiRef(&buf), isAscii(&buf));
            try std.testing.expect(!isAscii(&buf));
            // Single non-ASCII byte is invalid UTF-8, so normalize still returns null without failing.
            try std.testing.expect((try normalize(a, &buf)) == null);
            buf[off] = 0x7F;
        }
    }

    // Valid NFD sequence "e\u{0301}" (0x65, 0xCC, 0x81) placed so the first non-ASCII byte (0xCC)
    // lands at every offset 0..32 and in the tail (buffer len 71 = 32 + 32 + 7).
    var nfd_buf: [71]u8 = undefined;
    var exp_buf: [70]u8 = undefined;
    for (test_offsets) |non_ascii_off| {
        if (non_ascii_off == 0 or non_ascii_off + 2 > nfd_buf.len) continue;
        @memset(&nfd_buf, 'a');
        nfd_buf[non_ascii_off - 1] = 'e';
        nfd_buf[non_ascii_off] = 0xCC;
        nfd_buf[non_ascii_off + 1] = 0x81;

        @memset(&exp_buf, 'a');
        exp_buf[non_ascii_off - 1] = 0xC3;
        exp_buf[non_ascii_off] = 0xA9;

        try std.testing.expect(!isAscii(&nfd_buf));
        const got = (try normalize(a, &nfd_buf)) orelse return error.NotNormalized;
        defer a.free(got);
        try std.testing.expectEqualStrings(&exp_buf, got);
    }

    // Also test non-ASCII at offset 0 with valid NFD ("e\u{0301}" starts at 0 -> 0xCC at 1; "\u{00C5}" vs U+212B at 0).
    // U+212B (ANGSTROM SIGN: 0xE2 0x84 0xAB) normalizes to U+00C5 (0xC3 0x85).
    for ([_]usize{ 0, 15, 16, 31, 32, 63, 64, 68 }) |off| {
        @memset(&nfd_buf, 'z');
        nfd_buf[off] = 0xE2;
        nfd_buf[off + 1] = 0x84;
        nfd_buf[off + 2] = 0xAB;

        @memset(&exp_buf, 'z');
        exp_buf[off] = 0xC3;
        exp_buf[off + 1] = 0x85;

        try std.testing.expect(!isAscii(&nfd_buf));
        const got = (try normalize(a, &nfd_buf)) orelse return error.NotNormalized;
        defer a.free(got);
        try std.testing.expectEqualStrings(&exp_buf, got);
    }
}

/// Reference full NFC normalization (no `quickCheckNfc`, no `min_decomp_cp` / `min_pair_second` guards).
fn normalizeRef(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    if (!std.unicode.utf8ValidateSlice(text)) return null;
    var cps = std.ArrayList(Entry).empty;
    defer cps.deinit(allocator);
    var it = std.unicode.Utf8View.initUnchecked(text).iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp >= s_base and cp < s_base + s_count) {
            const s = cp - s_base;
            try cps.append(allocator, .{ .cp = l_base + s / n_count, .ccc = 0 });
            try cps.append(allocator, .{ .cp = v_base + (s % n_count) / t_count, .ccc = 0 });
            if (s % t_count != 0) try cps.append(allocator, .{ .cp = t_base + s % t_count, .ccc = 0 });
        } else {
            const idx = branchlessLowerBound(tables.Decomp, &tables.decomp, cp, struct {
                fn lt(d: tables.Decomp, c: u21) bool {
                    return d.cp < c;
                }
            }.lt);
            if (idx >= tables.decomp.len or tables.decomp[idx].cp != cp) {
                try cps.append(allocator, .{ .cp = cp, .ccc = combiningClass(cp) });
            } else {
                const d = tables.decomp[idx];
                for (tables.decomp_cps[d.at..][0..d.len]) |c| {
                    try cps.append(allocator, .{ .cp = c, .ccc = combiningClass(c) });
                }
            }
        }
    }
    reorder(cps.items);
    const RefCompose = struct {
        fn compositeUnchecked(first: u21, second: u21) ?u21 {
            if (first >= l_base and first < l_base + l_count and second >= v_base and second < v_base + v_count)
                return s_base + ((first - l_base) * v_count + (second - v_base)) * t_count;
            if (first >= s_base and first < s_base + s_count and (first - s_base) % t_count == 0 and second > t_base and second < t_base + t_count)
                return first + (second - t_base);
            for (tables.pairs) |p| {
                if (p.first == first and p.second == second) return p.composite;
            }
            return null;
        }
        fn composeRef(items: []Entry) usize {
            if (items.len == 0) return 0;
            var starter: ?usize = if (items[0].ccc == 0) 0 else null;
            var last_class: u16 = if (starter == null) 256 else 0;
            var len: usize = 1;
            for (items[1..]) |e| {
                const class = e.ccc;
                if (starter) |s| if (last_class < class or last_class == 0) if (compositeUnchecked(items[s].cp, e.cp)) |c| {
                    items[s] = .{ .cp = c, .ccc = 0 };
                    continue;
                };
                if (class == 0) starter = len;
                last_class = class;
                items[len] = e;
                len += 1;
            }
            return len;
        }
    };
    const n = RefCompose.composeRef(cps.items);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (cps.items[0..n]) |e| {
        var buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(e.cp, &buf) catch unreachable;
        try out.appendSlice(allocator, buf[0..len]);
    }
    if (std.mem.eql(u8, out.items, text)) {
        out.deinit(allocator);
        return null;
    }
    return try out.toOwnedSlice(allocator);
}

test "nfc: quickCheckNfc & guarded decompose/composite exact parity on tricky NFC/NFD/exclusion/invalid cases" {
    const a = std.testing.allocator;
    const cases = [_][]const u8{
        "",
        "plain ASCII 0123456789 ~!@#$%^&*()",
        // Already-NFC with em-dash, smart quotes, Latin-1 composed, Vietnamese 3-cp composite, CJK, Hangul, emoji
        "Hello — it’s a café with ế, 日本語, 한국어, and 😀!",
        // Composed starter followed by lower-CCC combining mark: must NOT falsely quick-skip!
        "\u{00E9}\u{0323}",
        // Hangul LV syllable + trailing T jamo -> composes to LVT
        "\u{AC00}\u{11A8}",
        // Hangul L + V + T -> composes to LVT
        "\u{1100}\u{1161}\u{11A8}",
        // Composition exclusion (Devanagari QA U+0958 -> U+0915 U+093C)
        "\u{0958}",
        // Singleton decomposition (Angstrom U+212B -> U+00C5; Ohm U+2126 -> U+03A9)
        "\u{212B} and \u{2126}",
        // Supplementary codepoint whose decomposition starts with a pair-second (U+1611E + U+16121)
        "\u{1611E}\u{16121}",
        // Invalid UTF-8 before AND after an NFD sequence
        "e\u{0301} bad \xff tail",
        "bad \xff head e\u{0301}",
        "ok — \xc3",
        // Multiple combining marks needing reorder + compose
        "a\u{0301}\u{0323}b\u{0323}\u{0301}",
    };

    for (cases) |input| {
        const want = try normalizeRef(a, input);
        defer if (want) |w| a.free(w);
        const got = try normalize(a, input);
        defer if (got) |g| a.free(g);
        if (want) |w| {
            try std.testing.expect(got != null);
            try std.testing.expectEqualStrings(w, got.?);
            // Output of normalize must itself be a fixed point (returns null).
            try std.testing.expect((try normalize(a, got.?)) == null);
        } else {
            try std.testing.expect(got == null);
        }
    }

    // Large 4 KiB English text with sporadic NFC non-ASCII (`—`, `’`, `é`) must take zero-alloc quick path.
    var big: [4096]u8 = @splat('a');
    @memcpy(big[100..103], "\u{2014}");
    @memcpy(big[1024..1027], "\u{2019}");
    @memcpy(big[3500..3502], "\u{00E9}");
    try std.testing.expectEqual(QuickResult.nfc_or_invalid, quickCheckNfc(&big));
    try std.testing.expect((try normalize(a, &big)) == null);
    try std.testing.expect((try normalizeRef(a, &big)) == null);
}
