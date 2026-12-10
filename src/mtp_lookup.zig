//! Prompt-lookup drafts for the MTP round, ported from mlx-serve #523 (Samuel Reed). When
//! the last committed tokens plus the round's first token occurred earlier in the prompt or
//! output, the tokens that followed make a draft with no head forward; `gate` decides when
//! that beats the MTP chain. Only committed tokens are indexed.

const std = @import("std");

pub const NGRAM: usize = 4;
/// Shorter context matches land too few drafts to pay for their verify.
pub const MIN_SUFFIX: u32 = 8;
pub const MAX_DRAFT: u32 = 7;
/// Nine verify rows: the widest verify whose rows match the decode tick and whose history
/// stash fits `MtpHistStash` (upstream drafts 14 here); `mtpLookupDraftCap` lowers it per arch.
pub const MAX_DRAFT_STRONG: u32 = 8;
pub const STRONG_SUFFIX: u32 = 32;
const SUFFIX_CAP: u32 = 64;
/// Earlier occurrences `matchBest` compares.
const CANDIDATES: u32 = 8;

/// Round costs in one unit (the caller's EV cost units): an MTP round at the chain's
/// width, and a lookup round by draft count.
pub const Costs = struct {
    mtp: f32,
    lookup: [MAX_DRAFT_STRONG + 1]f32,
};

/// Accepted drafts per round, smoothed.
pub fn emaStep(ema: f32, accepted: u32) f32 {
    return 0.7 * ema + 0.3 * @as(f32, @floatFromInt(accepted));
}

/// Pulls the lookup EMA back toward its prior on MTP rounds, so lookups get retried.
pub fn driftStep(ema: f32) f32 {
    return 0.98 * ema + 0.02 * @as(f32, @floatFromInt(MAX_DRAFT));
}

pub const Match = struct {
    /// Borrowed from the index.
    draft: []const u32,
    /// Tokens the two sites agree on going back, n-gram included, capped.
    suffix: u32,
    /// The agreement runs past the start of a line: the output copies lines, not the tail of
    /// one line whose next line it will not follow (a diff's `-`/`+`/` ` prefix, a quote).
    crosses_line: bool = true,
    /// Committed history distance from the matched continuation (`p`) to the current committed end (`toks.len - p`).
    age: usize = 0,
};

/// Flat open-addressed n-gram table: `keys` holds a mixed 64-bit hash of the four token ids
/// (never 0, which marks an empty slot) and `vals` the position of the token after the n-gram.
/// A probe hit is only believed after the caller re-checks the four tokens at the stored
/// position, so a hash collision costs a probe and never a false match — while the table keeps
/// 12 bytes per entry instead of the 24 an `AutoHashMapUnmanaged(u128, u32)` slot takes.
pub const Table = struct {
    keys: []u64 = &.{},
    vals: []u32 = &.{},
    /// Occupied slots.
    len: usize = 0,

    /// Hash of a 4-gram; 0 stays reserved for "empty", so a zero hash maps to 1. All 64 bits stay uniform.
    pub inline fn hash4(a: u32, b: u32, c: u32, d: u32) u64 {
        var h: u64 = @as(u64, a) *% 0x9E37_79B9_7F4A_7C15;
        h ^= (@as(u64, b) *% 0xC2B2_AE3D_27D4_EB4F) >> 29;
        h ^= (@as(u64, c) *% 0x1656_67B1_9E37_79F9) >> 17;
        h ^= @as(u64, d) *% 0x27D4_EB2F_1656_67B1;
        h ^= h >> 33;
        h *%= 0xFF51_AFD7_ED55_8CCD;
        h ^= h >> 33;
        return if (h == 0) 1 else h;
    }

    pub fn count(self: *const Table) usize {
        return self.len;
    }

    pub fn deinit(self: *Table, allocator: std.mem.Allocator) void {
        if (self.keys.len > 0) allocator.free(self.keys);
        if (self.vals.len > 0) allocator.free(self.vals);
        self.* = .{};
    }

    pub fn clearRetainingCapacity(self: *Table) void {
        if (self.keys.len > 0) @memset(self.keys, 0);
        self.len = 0;
    }

    inline fn mask(self: *const Table) usize {
        return self.keys.len - 1;
    }

    /// Index of the first slot a probe for `h` lands on.
    pub inline fn probeStart(self: *const Table, h: u64) usize {
        return @as(usize, @truncate(h)) & self.mask();
    }

    pub inline fn nextSlot(self: *const Table, i: usize) usize {
        return (i + 1) & self.mask();
    }

    /// Grows to hold at least `additional` more entries at a load factor of at most 1/2.
    pub fn ensureUnusedCapacity(self: *Table, allocator: std.mem.Allocator, additional: usize) !void {
        const needed = std.math.add(usize, self.len, additional) catch return error.OutOfMemory;
        const doubled = std.math.mul(usize, needed, 2) catch return error.OutOfMemory;
        if (self.keys.len > 0 and doubled <= self.keys.len) return;
        try self.rehash(allocator, needed);
    }

    /// Grows to hold at least `total` entries at a load factor of at most 1/2.
    pub fn ensureTotalCapacity(self: *Table, allocator: std.mem.Allocator, total: usize) !void {
        const doubled = std.math.mul(usize, total, 2) catch return error.OutOfMemory;
        if (self.keys.len > 0 and doubled <= self.keys.len) return;
        try self.rehash(allocator, total);
    }

    fn rehash(self: *Table, allocator: std.mem.Allocator, total: usize) !void {
        const doubled = std.math.mul(usize, total, 2) catch return error.OutOfMemory;
        const want = std.math.ceilPowerOfTwo(usize, @max(doubled, 16)) catch return error.OutOfMemory;
        if (want == self.keys.len) return;
        const keys = try allocator.alloc(u64, want);
        errdefer allocator.free(keys);
        const vals = try allocator.alloc(u32, want);
        errdefer allocator.free(vals);
        @memset(keys, 0);
        const old_keys = self.keys;
        const old_vals = self.vals;
        self.keys = keys;
        self.vals = vals;
        self.len = 0;
        for (old_keys, old_vals) |k, v| {
            if (k == 0) continue;
            var i = self.probeStart(k);
            while (self.keys[i] != 0) : (i = self.nextSlot(i)) {}
            self.keys[i] = k;
            self.vals[i] = v;
            self.len += 1;
        }
        if (old_keys.len > 0) allocator.free(old_keys);
        if (old_vals.len > 0) allocator.free(old_vals);
    }
};

pub const Index = struct {
    allocator: std.mem.Allocator,
    toks: std.ArrayList(u32) = .empty,
    /// Per position: the token carries a line break.
    breaks: std.ArrayList(bool) = .empty,
    /// n-gram -> position of the token after its latest occurrence.
    next: Table = .{},
    /// By the position of an n-gram's token after it: the same position for the n-gram's previous occurrence, or `none`.
    prev: std.ArrayList(u32) = .empty,

    const none: u32 = std.math.maxInt(u32);

    pub fn init(allocator: std.mem.Allocator) Index {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Index) void {
        self.toks.deinit(self.allocator);
        self.breaks.deinit(self.allocator);
        self.next.deinit(self.allocator);
        self.prev.deinit(self.allocator);
    }

    /// `lines.hasNewline(id)` says which tokens carry a line break.
    pub fn extend(self: *Index, ids: []const u32, lines: anytype) !void {
        const new_total = std.math.add(usize, self.toks.items.len, ids.len) catch return error.OutOfMemory;
        const max_new_ngrams = std.math.cast(u32, new_total -| @max(self.toks.items.len, NGRAM)) orelse return error.OutOfMemory;
        try self.toks.ensureUnusedCapacity(self.allocator, ids.len);
        try self.breaks.ensureUnusedCapacity(self.allocator, ids.len);
        try self.prev.ensureTotalCapacity(self.allocator, new_total);
        if (max_new_ngrams > 0) try self.next.ensureUnusedCapacity(self.allocator, max_new_ngrams);
        for (ids) |id| {
            self.toks.appendAssumeCapacity(id);
            self.breaks.appendAssumeCapacity(lines.hasNewline(id));
            const n = self.toks.items.len;
            self.prev.items.len = n;
            self.prev.items[n - 1] = none;
            if (n <= NGRAM) continue;
            const toks = self.toks.items;
            // The n-gram is the NGRAM tokens before the newest one, whose position is the continuation.
            const a = toks[n - 5];
            const b = toks[n - 4];
            const c = toks[n - 3];
            const d = toks[n - 2];
            const h = Table.hash4(a, b, c, d);
            const pos = n - 1;
            var slot = self.next.probeStart(h);
            while (true) : (slot = self.next.nextSlot(slot)) {
                const k = self.next.keys[slot];
                if (k == h) {
                    const old = self.next.vals[slot];
                    if (sameGram(toks, old, a, b, c, d)) {
                        self.prev.items[pos] = old;
                        self.next.vals[slot] = @intCast(pos);
                        break;
                    }
                    // Same hash, another n-gram: keep probing; it lands in its own slot, and `lookup` verifies tokens.
                } else if (k == 0) {
                    self.next.keys[slot] = h;
                    self.next.vals[slot] = @intCast(pos);
                    self.next.len += 1;
                    break;
                }
            }
        }
    }

    /// Continuation after the latest earlier occurrence of the last NGRAM-1
    /// committed tokens plus `t1` (not yet committed).
    pub fn match(self: *const Index, t1: u32, max_draft: u32) ?Match {
        const toks = self.toks.items;
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        const p: usize = self.lookup(t[0], t[1], t[2], t1) orelse return null;
        return self.matchAt(p, &.{t1}, max_draft);
    }

    /// `match`, but of the last `CANDIDATES` occurrences the one that agrees furthest back (the latest among equals): an
    /// edit that left the latest occurrence on the wrong copy still finds the right one.
    pub fn matchBest(self: *const Index, t1: u32, max_draft: u32) ?Match {
        return self.matchTail(&.{t1}, max_draft);
    }

    pub fn matchTail(self: *const Index, tail: []const u32, max_draft: u32) ?Match {
        const total = self.toks.items.len + tail.len;
        if (tail.len == 0 or total < NGRAM or max_draft == 0) return null;
        var gram: [NGRAM]u32 = undefined;
        for (&gram, total - NGRAM..) |*v, i| v.* = self.at(tail, i);
        var p: usize = self.lookup(gram[0], gram[1], gram[2], gram[3]) orelse return null;
        var best = self.matchAt(p, tail, max_draft);
        var seen: u32 = 1;
        while (seen < CANDIDATES and best.suffix < SUFFIX_CAP and self.prev.items[p] != none) : (seen += 1) {
            p = self.prev.items[p];
            const m = self.matchAt(p, tail, max_draft);
            if (m.suffix > best.suffix) best = m;
        }
        return best;
    }

    fn at(self: *const Index, tail: []const u32, pos: usize) u32 {
        const toks = self.toks.items;
        return if (pos < toks.len) toks[pos] else tail[pos - toks.len];
    }

    /// How far past `block` the history backs `best`: as far as a second occurrence agrees, and no further than any
    /// equally long match agrees (one-backed short copies kept 6 of 24 tokens, two-backed 20 of 20). 0: no copy.
    pub fn copyAvailable(self: *const Index, t1: u32, best: Match, block: usize) usize {
        if (best.draft.len <= block) return 0;
        const toks = self.toks.items;
        if (toks.len < NGRAM - 1) return 0;
        const t = toks[toks.len - (NGRAM - 1) ..];
        var pos = self.lookup(t[0], t[1], t[2], t1) orelse return 0;
        var supported = copyLen(best, best.draft.len, block, COPY_SUFFIX);
        var unanimous = best.draft.len;
        for (0..CANDIDATES) |_| {
            const other = self.matchAt(pos, &.{t1}, @intCast(best.draft.len));
            if (other.draft.ptr != best.draft.ptr and other.suffix >= @min(best.suffix, 6)) {
                const shared = std.mem.findDiff(u32, best.draft, other.draft) orelse best.draft.len;
                supported = @max(supported, shared);
                if (other.suffix == best.suffix) unanimous = @min(unanimous, shared);
                if (unanimous <= block) return 0;
            }
            pos = self.prev.items[pos];
            if (pos == none) break;
        }
        const n = @min(supported, unanimous);
        return if (n > block) n else 0;
    }

    fn matchAt(self: *const Index, p: usize, tail: []const u32, max_draft: u32) Match {
        const toks = self.toks.items;
        var suffix: u32 = 0;
        var crosses = false;
        var a: usize = p;
        var b: usize = toks.len + tail.len;
        while (suffix < SUFFIX_CAP and a > 0) : (suffix += 1) {
            a -= 1;
            b -= 1;
            if (toks[a] != self.at(tail, b)) break;
            // A break counts only with agreement after it: a line's last token (a code line
            // ends in e.g. `):\n`) agrees whatever the next line starts with.
            crosses = crosses or (suffix > 0 and self.breaks.items[a]);
        }
        return .{
            .draft = toks[p..@min(p + max_draft, toks.len)],
            .suffix = suffix,
            .crosses_line = crosses,
            .age = toks.len - p,
        };
    }

    /// Position of the token after the n-gram `a, b, c, d`, or null. A probe hit is only
    /// returned when the four tokens at that position really are the n-gram, so a hash
    /// collision never reports a match it cannot back.
    fn lookup(self: *const Index, a: u32, b: u32, c: u32, d: u32) ?u32 {
        if (self.next.keys.len == 0) return null;
        const toks = self.toks.items;
        const h = Table.hash4(a, b, c, d);
        var i = self.next.probeStart(h);
        while (true) : (i = self.next.nextSlot(i)) {
            const k = self.next.keys[i];
            if (k == 0) return null;
            if (k != h) continue;
            const p = self.next.vals[i];
            if (sameGram(toks, p, a, b, c, d)) return p;
        }
    }

};

/// True when the n-gram whose continuation sits at `p` in `toks` is `a, b, c, d`.
inline fn sameGram(toks: []const u32, p: usize, a: u32, b: u32, c: u32, d: u32) bool {
    return p >= NGRAM and p <= toks.len and
        toks[p - NGRAM] == a and toks[p - NGRAM + 1] == b and
        toks[p - NGRAM + 2] == c and toks[p - NGRAM + 3] == d;
}

/// DSpark copy rounds: agreement that marks a quoted span; a shorter one lands too few drafts to pay for the wider verify.
pub const COPY_SUFFIX: u32 = 16;

/// Drafts a DSpark copy round takes from a match agreeing `min_suffix` back (`COPY_SUFFIX`), or 0 for the stage draft: only a quoted span whose copy outruns the
/// stage `block` is worth the wider verify.
pub fn copyLen(found: ?Match, cap: usize, block: usize, min_suffix: u32) usize {
    const f = found orelse return 0;
    if (f.suffix < min_suffix) return 0;
    const n = @min(f.draft.len, cap);
    return if (n > block) n else 0;
}

/// When a request stops taking DSpark copies: each copy round is priced in ms per token against the stage rounds'; copies
/// that lose make the next matches be skipped, the stretch doubling to a cap.
pub const CopyBackoff = struct {
    owed: u32 = 0,
    period: u32 = 1,
    /// Decayed ms a copy round saved against stage rounds for its tokens; negative while copies lose.
    edge: f32 = 0,
    stage_ms_per_token: f32 = 12,
    /// Drafts kept per copy round, smoothed, and the copy rounds in a row that kept every draft.
    kept: f32 = 5,
    whole: u8 = 0,
    /// Whole rounds in a row before one goes past the narrow width: doubled by a wide round that missed, back to 2 when
    /// one lands whole.
    wide_after: u8 = 2,

    pub const max_wide_after: u8 = 16;
    pub const max_period: u32 = 16;
    const decay: f32 = 0.8;

    /// Drafts the next copy round verifies, of `cap`. Up to `narrow` (the widest pass at the cheapest schedule): what
    /// copies have been landing plus 2, or all of them right after one landed whole. Past it only after `wide_after`
    /// landed whole in a row: a wide pass saves one pass's fixed cost when it lands whole and loses about a narrow
    /// pass when it misses.
    pub fn width(self: *const CopyBackoff, cap: usize, narrow: usize) usize {
        const near = @min(cap, narrow);
        if (self.whole == 0) return @min(near, @as(usize, @intFromFloat(@ceil(@max(self.kept, 0)))) + 2);
        return if (self.whole < self.wide_after) near else cap;
    }

    /// Whether to take a match worth copying.
    pub fn take(self: *CopyBackoff) bool {
        if (self.owed == 0) return true;
        self.owed -= 1;
        return false;
    }

    /// A stage or plain round that committed `tokens` in `ms`.
    pub fn observeStage(self: *CopyBackoff, tokens: usize, ms: f32) void {
        if (tokens == 0 or !std.math.isFinite(ms) or ms <= 0) return;
        self.stage_ms_per_token = decay * self.stage_ms_per_token + (1 - decay) * ms / @as(f32, @floatFromInt(tokens));
    }

    /// A copy round that verified `drafted` copies, kept `kept` of them and took `ms`; `narrow` as `width` takes it.
    pub fn observeCopy(self: *CopyBackoff, drafted: usize, kept: usize, ms: f32, narrow: usize) void {
        self.kept = emaStep(self.kept, @intCast(kept));
        const landed = kept == drafted;
        self.whole = if (landed) self.whole +| 1 else 0;
        if (drafted > narrow) self.wide_after = if (landed) 2 else @min(self.wide_after * 2, max_wide_after);
        if (!std.math.isFinite(ms) or ms <= 0) return;
        const saved = @as(f32, @floatFromInt(1 + kept)) * self.stage_ms_per_token - ms;
        self.edge = decay * self.edge + (1 - decay) * saved;
        if (self.edge < 0) {
            self.owed = self.period;
            self.period = @min(self.period * 2, max_period);
        } else self.period = 1;
    }
};

/// Draft length for a match, or 0 to run MTP: an ordinary match must agree across a line
/// break (a strong one need not); sized to what lookups have been landing, or
/// to the cap right after one landed every draft (`streak`), and taken only when it
/// promises more tokens per cost than the MTP chain it replaces. Never past `remaining` or
/// the draft itself.
pub fn gate(m: ?Match, remaining: u32, lookup_ema: f32, mtp_ema: f32, streak: bool, costs: Costs) u32 {
    const got = m orelse return 0;
    if (got.suffix < MIN_SUFFIX or (got.suffix < STRONG_SUFFIX and !got.crosses_line)) return 0;
    const cap = if (got.suffix >= STRONG_SUFFIX) MAX_DRAFT_STRONG else MAX_DRAFT;
    const sized: u32 = if (streak) cap else @as(u32, @intFromFloat(@ceil(std.math.clamp(lookup_ema, 0, @as(f32, @floatFromInt(cap)))))) + 2;
    const k = @min(@min(cap, sized), @min(@as(u32, @intCast(got.draft.len)), remaining));
    if (k == 0) return 0;
    const kf: f32 = @floatFromInt(k);
    const lookup_rate = ((if (streak) kf else @min(lookup_ema, kf)) + 1) / costs.lookup[k];
    return if (lookup_rate > (mtp_ema + 1) / costs.mtp) k else 0;
}

const testing = std.testing;

/// A verify row at `row`, a head draft step at `draft`, in units of one serial forward.
fn linearCosts(mtp_width: u32, row: f32, draft: f32) Costs {
    var c = Costs{ .mtp = 1 + @as(f32, @floatFromInt(mtp_width)) * (row + draft), .lookup = undefined };
    for (&c.lookup, 0..) |*x, k| x.* = 1 + @as(f32, @floatFromInt(k)) * row;
    return c;
}

/// Token 0 is the line break in the index tests.
const TestLines = struct {
    fn hasNewline(_: TestLines, id: u32) bool {
        return id == 0;
    }
};

test "lookup: latest earlier continuation, keyed on the tail plus t1, with how far back it agrees" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    // Two earlier "1 2 3 4" sites; the later one agrees back through "0 11 12 13".
    try idx.extend(&.{ 1, 2, 3, 4, 10, 50, 0, 11, 12, 13, 1, 2, 3, 4, 77, 5 }, TestLines{});
    try idx.extend(&.{ 60, 0, 11, 12, 13, 1, 2, 3 }, TestLines{});
    const m = idx.match(4, 3) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 77, 5, 60 }, m.draft);
    try testing.expectEqual(@as(u32, 8), m.suffix);
    try testing.expect(m.crosses_line);
    try testing.expect(idx.match(9, 3) == null);
}

test "lookup: a match that agrees only within one line does not cross it" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    // The context line "0 21 22 23 24 25 26 27 28 29 30 31" is echoed behind a prefix token 9.
    try idx.extend(&.{ 0, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 40 }, TestLines{});
    try idx.extend(&.{ 0, 9, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 }, TestLines{});
    const m = idx.match(31, 2) orelse return error.NoMatch;
    try testing.expectEqual(@as(u32, 11), m.suffix);
    try testing.expect(!m.crosses_line);
    try testing.expectEqualSlices(u32, &.{ 0, 40 }, m.draft);
    // The line echoed to its end: t1 is the break, which agrees whatever comes next.
    try idx.extend(&.{31}, TestLines{});
    const end = idx.match(0, 2) orelse return error.NoMatch;
    try testing.expectEqual(@as(u32, 12), end.suffix);
    try testing.expect(!end.crosses_line);
}

test "lookup gate: short matches, weak lookups and exhausted budgets run MTP" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    const w6 = linearCosts(6, 0.23, 0.05);
    try testing.expectEqual(@as(u32, 0), gate(.{ .draft = &d, .suffix = MIN_SUFFIX - 1 }, 100, 8, 0, true, w6));
    // Within one line only an agreement past STRONG_SUFFIX drafts.
    try testing.expectEqual(@as(u32, 0), gate(.{ .draft = &d, .suffix = STRONG_SUFFIX - 1, .crosses_line = false }, 100, 8, 0, true, w6));
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(.{ .draft = &d, .suffix = STRONG_SUFFIX, .crosses_line = false }, 100, 8, 0, true, w6));
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 3.5, 4.6, false, w6));
    try testing.expectEqual(@as(u32, 0), gate(ordinary, 100, 4.0, 5.3, false, w6));
    try testing.expectEqual(@as(u32, 0), gate(strong, 0, 8, 0, true, w6));
}

test "lookup gate: a landing streak drafts to the cap; otherwise the draft tracks the EMA" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    const w6 = linearCosts(6, 0.23, 0.05);
    try testing.expectEqual(MAX_DRAFT_STRONG, gate(strong, 100, 6.0, 4.6, true, w6));
    try testing.expectEqual(MAX_DRAFT, gate(.{ .draft = &d, .suffix = MIN_SUFFIX }, 100, 6.0, 4.6, true, w6));
    try testing.expectEqual(@as(u32, 7), gate(strong, 100, 5.0, 1.0, false, linearCosts(3, 0.23, 0.05)));
    try testing.expectEqual(@as(u32, 5), gate(strong, 5, 6.0, 1.0, true, w6));
    try testing.expectEqual(@as(u32, 3), gate(.{ .draft = d[0..3], .suffix = STRONG_SUFFIX }, 100, 6.0, 1.0, true, w6));
}

test "lookup gate: the draft never passes the strong cap, whatever the EMA says" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const strong = Match{ .draft = &d, .suffix = SUFFIX_CAP };
    const costs = linearCosts(1, 0.01, 0.5);
    for ([_]f32{ 0, 3, 8, 50, std.math.inf(f32) }) |ema| {
        for ([_]bool{ false, true }) |streak| try testing.expect(gate(strong, 1000, ema, 0, streak, costs) <= MAX_DRAFT_STRONG);
    }
}

test "lookup gate: the prices decide, not the draft length" {
    var d: [20]u32 = undefined;
    for (&d, 0..) |*x, i| x.* = @intCast(i);
    const ordinary = Match{ .draft = &d, .suffix = MIN_SUFFIX };
    // At linear prices MTP wins (6.3 tokens per 2.68 against 5 per 2.38); a lookup measured
    // cheap on this machine wins.
    var cheap = linearCosts(6, 0.23, 0.05);
    try testing.expectEqual(@as(u32, 0), gate(ordinary, 100, 4.0, 5.3, false, cheap));
    cheap.lookup[6] = 1.5;
    try testing.expectEqual(@as(u32, 6), gate(ordinary, 100, 4.0, 5.3, false, cheap));
    // At linear prices the lookup wins at seven drafts; measured dear, MTP runs.
    const strong = Match{ .draft = &d, .suffix = STRONG_SUFFIX };
    var dear = linearCosts(3, 0.23, 0.05);
    try testing.expectEqual(@as(u32, 7), gate(strong, 100, 5.0, 1.0, false, dear));
    dear.lookup[7] = 20.0;
    try testing.expectEqual(@as(u32, 0), gate(strong, 100, 5.0, 1.0, false, dear));
}

test "lookup EMAs: landed drafts pull toward the round, MTP rounds drift back to the prior" {
    try testing.expectApproxEqAbs(@as(f32, 0.7 * 7.0 + 0.3 * 2.0), emaStep(7.0, 2), 1e-6);
    var ema: f32 = 0;
    for (0..400) |_| ema = driftStep(ema);
    try testing.expectApproxEqAbs(@as(f32, MAX_DRAFT), ema, 0.01);
}

test "lookup best: the earlier site that agrees furthest back wins over a later one an edit left on another copy" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 20, 21, 22, 23, 1, 2, 3, 4, 5, 6, 40, 41, 1, 2, 3, 4, 99 }, TestLines{});
    try idx.extend(&.{ 20, 21, 22, 23, 1, 2, 3 }, TestLines{});
    const m = idx.matchBest(4, 2) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 5, 6 }, m.draft);
    // Equal agreement: the latest site.
    var tie = Index.init(testing.allocator);
    defer tie.deinit();
    try tie.extend(&.{ 1, 2, 3, 4, 7, 1, 2, 3, 4, 8, 1, 2, 3 }, TestLines{});
    try testing.expectEqualSlices(u32, &.{ 8, 1 }, (tie.matchBest(4, 2) orelse return error.NoMatch).draft);
    try testing.expect(tie.matchBest(9, 2) == null);
}

test "drafter copy: only a long agreement whose draft outruns the stage block is copied" {
    const draft: [15]u32 = @splat(0);
    try testing.expectEqual(@as(usize, 15), copyLen(.{ .draft = &draft, .suffix = COPY_SUFFIX }, 15, 5, COPY_SUFFIX));
    try testing.expectEqual(@as(usize, 9), copyLen(.{ .draft = &draft, .suffix = COPY_SUFFIX }, 9, 5, COPY_SUFFIX));
    try testing.expectEqual(@as(usize, 0), copyLen(null, 15, 5, COPY_SUFFIX));
    try testing.expectEqual(@as(usize, 0), copyLen(.{ .draft = &draft, .suffix = COPY_SUFFIX - 1 }, 15, 5, COPY_SUFFIX));
    try testing.expectEqual(@as(usize, 0), copyLen(.{ .draft = draft[0..5], .suffix = COPY_SUFFIX }, 15, 5, COPY_SUFFIX));
    try testing.expectEqual(@as(usize, 0), copyLen(.{ .draft = &draft, .suffix = COPY_SUFFIX }, 5, 5, COPY_SUFFIX));
}

test "drafter copy backoff: copies that lose to stage rounds are skipped for a doubling stretch; a winning copy clears it" {
    var b = CopyBackoff{};
    for (0..10) |_| b.observeStage(3, 30);
    try testing.expect(b.take());
    b.observeCopy(15, 2, 60, 7);
    try testing.expectEqual(@as(u32, 1), b.owed);
    try testing.expect(!b.take());
    try testing.expect(b.take());
    b.observeCopy(15, 2, 60, 7);
    try testing.expectEqual(@as(u32, 2), b.owed);
    for (0..8) |_| {
        b.owed = 0;
        b.observeCopy(15, 2, 60, 7);
    }
    try testing.expectEqual(CopyBackoff.max_period, b.period);
    b.owed = 0;
    for (0..4) |_| b.observeCopy(15, 15, 60, 7);
    try testing.expect(b.edge > 0);
    try testing.expectEqual(@as(u32, 1), b.period);
}

test "drafter copy backoff: a round verifies what copies have landed plus 2, a narrow pass after one landed whole, the cap after two" {
    var b = CopyBackoff{};
    try testing.expectEqual(@as(usize, 7), b.width(15, 7));
    b.observeCopy(7, 7, 50, 7);
    try testing.expectEqual(@as(usize, 7), b.width(15, 7));
    b.observeCopy(7, 7, 50, 7);
    try testing.expectEqual(@as(usize, 15), b.width(15, 7));
    b.observeCopy(15, 1, 50, 7);
    try testing.expectEqual(@as(usize, 7), b.width(15, 7));
    for (0..6) |_| b.observeCopy(7, 1, 50, 7);
    try testing.expect(b.width(15, 7) <= 5);
    try testing.expectEqual(@as(usize, 4), b.width(4, 7));
    // A cap inside the narrow pass is reached after one whole round, as before.
    var c = CopyBackoff{};
    c.observeCopy(5, 5, 40, 7);
    try testing.expectEqual(@as(usize, 6), c.width(6, 7));
}

test "drafter copy backoff: a wide round that misses doubles the whole rounds the next one waits for, and one that lands whole takes them back to 2" {
    var b = CopyBackoff{};
    for (0..2) |_| b.observeCopy(7, 7, 60, 7);
    try testing.expectEqual(@as(usize, 15), b.width(15, 7));
    b.observeCopy(15, 6, 120, 7);
    for (0..3) |_| {
        b.observeCopy(7, 7, 60, 7);
        try testing.expectEqual(@as(usize, 7), b.width(15, 7));
    }
    b.observeCopy(7, 7, 60, 7);
    try testing.expectEqual(@as(usize, 15), b.width(15, 7));
    // A wide round that lands whole keeps the next ones wide, and a narrow miss leaves the wait as it was.
    b.observeCopy(15, 15, 120, 7);
    try testing.expectEqual(@as(usize, 15), b.width(15, 7));
    b.observeCopy(7, 3, 60, 7);
    for (0..2) |_| b.observeCopy(7, 7, 60, 7);
    try testing.expectEqual(@as(usize, 15), b.width(15, 7));
    for (0..8) |_| b.observeCopy(15, 0, 120, 7);
    try testing.expectEqual(CopyBackoff.max_wide_after, b.wide_after);
}

test "lookup tail: a proposed block keeps the longest preceding context and leaves the index at the committed token" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 20, 21, 7, 8, 9, 10, 11, 12, 100, 101, 102, 99, 88, 7, 8, 9, 10, 11, 12, 210, 211, 212, 20, 21 }, TestLines{});
    const before = idx.toks.items.len;
    const m = idx.matchTail(&.{ 7, 8, 9, 10, 11, 12 }, 3) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 100, 101, 102 }, m.draft);
    try testing.expectEqual(@as(u32, 8), m.suffix);
    try testing.expectEqual(before, idx.toks.items.len);
    try testing.expect(idx.matchTail(&.{ 8, 9, 10, 13 }, 3) == null);
}

test "lookup copy: equally long contexts stop a copy at their first disagreement" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    var prefix: [22]u32 = undefined;
    for (&prefix, 0..) |*token, i| token.* = @intCast(100 + i);
    for ([_]u32{ 76, 77, 77 }) |variant| {
        try idx.extend(&prefix, TestLines{});
        try idx.extend(&.{ 31, 32, 33, 34, 35, 36, variant, 38, 39, 40, 41, 42 }, TestLines{});
    }
    try idx.extend(&.{999}, TestLines{});
    try idx.extend(prefix[0 .. prefix.len - 1], TestLines{});
    const last = prefix[prefix.len - 1];
    const candidate = idx.matchBest(last, 12) orelse return error.NoMatch;
    try testing.expectEqual(@as(usize, 6), idx.copyAvailable(last, candidate, 5));
}

test "lookup age: reports history distance from match continuation to end of committed history" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();

    // Place a 5-token prefix + continuation at index 0..9 (continuation starts at p = 5).
    try idx.extend(&.{ 10, 11, 12, 13, 14, 70, 71, 72, 73 }, TestLines{});
    // Pad with unique tokens so committed history reaches 4096 + 5 - 3 = 4098, then trailing 3 tokens -> len = 4101.
    var filler: [4088]u32 = undefined;
    for (&filler, 0..) |*t, i| t.* = @intCast(1000 + i);
    try idx.extend(&filler, TestLines{});
    // History len is now 9 + 4088 = 4097; append 4 tokens ending in {11, 12, 13} so len = 4101 (age = 4101 - 5 = 4096).
    try idx.extend(&.{ 9999, 11, 12, 13 }, TestLines{});
    try testing.expectEqual(@as(usize, 4101), idx.toks.items.len);

    // Boundary check: age == 4096 is still in-window for window == 4096.
    const at_boundary = idx.matchBest(14, 4) orelse return error.NoMatch;
    try testing.expectEqual(@as(usize, 4096), at_boundary.age);
    try testing.expectEqual(@as(u32, 4), at_boundary.suffix);
    try testing.expectEqualSlices(u32, &.{ 70, 71, 72, 73 }, at_boundary.draft);

    // One more token pushes the earlier continuation strictly into the blind zone (age > 4096).
    var blind = Index.init(testing.allocator);
    defer blind.deinit();
    try blind.extend(&.{ 10, 11, 12, 13, 14, 70, 71, 72, 73 }, TestLines{});
    try blind.extend(&filler, TestLines{});
    // Also place a shorter in-window occurrence of {11, 12, 13, 14} with different prefix (9998) near the tail.
    try blind.extend(&.{ 9998, 11, 12, 13, 14, 80, 81, 82, 83, 10, 11, 12, 13 }, TestLines{});
    const blind_len = blind.toks.items.len;
    try testing.expect(blind_len - 5 > 4096);

    // Prefix {10, 11, 12, 13, 14} has suffix 5 at p = 5 (blind zone) vs suffix 4 at the recent site -> picks blind-zone match.
    const picked = blind.matchBest(14, 4) orelse return error.NoMatch;
    try testing.expectEqual(@as(u32, 5), picked.suffix);
    try testing.expectEqual(blind_len - 5, picked.age);
    try testing.expect(picked.age > 4096);
    try testing.expectEqualSlices(u32, &.{ 70, 71, 72, 73 }, picked.draft);

    // `matchTail` with an equal-length recent match picks the recent in-window occurrence.
    const recent = blind.matchTail(&.{ 9998, 11, 12, 13, 14 }, 4) orelse return error.NoMatch;
    try testing.expect(recent.age <= 4096);
    try testing.expectEqualSlices(u32, &.{ 80, 81, 82, 83 }, recent.draft);
}

test "lookup extend: mid-call OOM leaves toks, breaks, prev, and next atomic and unmodified" {
    const seed = [_]u32{ 1, 2, 3, 4, 10, 50 };
    var extra: [64]u32 = undefined;
    for (&extra, 0..) |*tok, i| tok.* = @intCast(1000 + i);

    // Exhaustively fail every allocation index triggered during the second `extend` call.
    var fail_idx: usize = 0;
    while (fail_idx < 16) : (fail_idx += 1) {
        var fa = testing.FailingAllocator.init(testing.allocator, .{});
        var idx = Index.init(fa.allocator());
        defer idx.deinit();

        try idx.extend(&seed, TestLines{});
        const baseline_len = idx.toks.items.len;
        const baseline_next_count = idx.next.count();

        fa.fail_index = fa.alloc_index + fail_idx;
        if (idx.extend(&extra, TestLines{})) |_| {
            try testing.expectEqual(baseline_len + extra.len, idx.toks.items.len);
            try testing.expectEqual(idx.toks.items.len, idx.breaks.items.len);
            try testing.expectEqual(idx.toks.items.len, idx.prev.items.len);
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            try testing.expectEqual(baseline_len, idx.toks.items.len);
            try testing.expectEqual(baseline_len, idx.breaks.items.len);
            try testing.expectEqual(baseline_len, idx.prev.items.len);
            try testing.expectEqual(baseline_next_count, idx.next.count());
            try testing.expectEqualSlices(u32, &seed, idx.toks.items);
        }
    }
    try testing.expect(fail_idx > 0);
}

test "table: hash4 never returns the empty marker and matches an exact-token probe" {
    for ([_][4]u32{ .{ 0, 0, 0, 0 }, .{ 1, 0, 0, 0 }, .{ 262143, 262143, 262143, 262143 }, .{ 7, 9, 11, 13 } }) |g| {
        try testing.expect(Table.hash4(g[0], g[1], g[2], g[3]) != 0);
    }
}

test "table: grows by doubling, keeps every entry, and clears in place" {
    var t: Table = .{};
    defer t.deinit(testing.allocator);
    try t.ensureUnusedCapacity(testing.allocator, 200);
    for (0..200) |i| {
        const h = Table.hash4(@intCast(i), @intCast(i + 1), @intCast(i + 2), @intCast(i + 3));
        var slot = t.probeStart(h);
        while (t.keys[slot] != 0 and t.keys[slot] != h) : (slot = t.nextSlot(slot)) {}
        t.keys[slot] = h;
        t.vals[slot] = @intCast(i);
        t.len += 1;
    }
    try testing.expectEqual(@as(usize, 200), t.count());
    for (0..200) |i| {
        const h = Table.hash4(@intCast(i), @intCast(i + 1), @intCast(i + 2), @intCast(i + 3));
        try testing.expectEqual(@as(u32, @intCast(i)), testGet(&t, h).?);
    }
    t.clearRetainingCapacity();
    try testing.expectEqual(@as(usize, 0), t.count());
    try testing.expect(testGet(&t, Table.hash4(3, 4, 5, 6)) == null);
}

fn testGet(t: *const Table, h: u64) ?u32 {
    if (t.keys.len == 0) return null;
    var i = t.probeStart(h);
    while (true) : (i = t.nextSlot(i)) {
        if (t.keys[i] == h) return t.vals[i];
        if (t.keys[i] == 0) return null;
    }
}

test "table: home buckets cover both even and odd slots" {
    var t: Table = .{};
    defer t.deinit(testing.allocator);
    try t.ensureTotalCapacity(testing.allocator, 64);
    var even: usize = 0;
    var odd: usize = 0;
    for (0..512) |i| {
        const h = Table.hash4(@intCast(i), @intCast(i * 7 + 1), @intCast(i ^ 0x55), 3);
        if (t.probeStart(h) & 1 == 0) even += 1 else odd += 1;
    }
    try testing.expect(even > 128);
    try testing.expect(odd > 128);
}

test "table: capacity requests that overflow usize report OutOfMemory" {
    var t: Table = .{};
    defer t.deinit(testing.allocator);
    try testing.expectError(error.OutOfMemory, t.ensureTotalCapacity(testing.allocator, std.math.maxInt(usize)));
    try testing.expectError(error.OutOfMemory, t.ensureUnusedCapacity(testing.allocator, std.math.maxInt(usize)));
}

test "lookup: a 4-gram repeated at many sites keeps the latest continuation and links prev" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    // `1 2 3 4` recurs three times; the latest continuation is `20`, and `prev` chains the sites.
    try idx.extend(&.{ 1, 2, 3, 4, 10, 1, 2, 3, 4, 11, 1, 2, 3, 4, 20, 1, 2, 3 }, TestLines{});
    // 14 positions have a 4-gram before them, and the three sites of `1 2 3 4` share one slot (the latest).
    try testing.expectEqual(@as(usize, 12), idx.next.count());
    const m = idx.match(4, 4) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 20, 1, 2, 3 }, m.draft);
    try testing.expectEqual(@as(u32, 4), m.suffix);
    // `prev` chains the three sites of `1 2 3 4` backwards: 14 -> 9 -> 4 -> none.
    try testing.expectEqual(@as(u32, 9), idx.prev.items[14]);
    try testing.expectEqual(@as(u32, 4), idx.prev.items[9]);
    try testing.expectEqual(Index.none, idx.prev.items[4]);
    const best = idx.matchBest(4, 4) orelse return error.NoMatch;
    try testing.expectEqualSlices(u32, &.{ 20, 1, 2, 3 }, best.draft);
    try testing.expectEqual(@as(u32, 4), best.suffix);
}
