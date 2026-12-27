//! Prompt-lookup drafts for the MTP round, ported from mlx-serve #523 (Samuel Reed). When
//! the last committed tokens plus the round's first token occurred earlier in the prompt or
//! output, the tokens that followed make a draft with no head forward; `gate` decides when
//! that beats the MTP chain. Only committed tokens are indexed.

const std = @import("std");
const expectError = @import("test_expect.zig").expectError;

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
/// Candidates this far forward of the last copy's end count as the same file occurrence.
const CURSOR_WINDOW: usize = 512;
/// Extended forward cursor window used by BurstEdit across multi-line edits.
pub const BURST_CURSOR_WINDOW: usize = 2048;
/// Forward window for 3-gram cursor resync after a short edit inside an active cursor.
pub const BURST_RESYNC_3GRAM_WINDOW: usize = 512;
/// Minimum suffix agreement for a direct high-precision BurstEdit match without a second occurrence.
pub const BURST_LONG_SUFFIX: u32 = 8;
/// Minimum suffix agreement to arm the warm forward cursor in BurstEdit mode.
pub const BURST_LOCK_SUFFIX: u32 = 6;
/// View ID reserved for the client-supplied OpenAI `prediction` buffer.
pub const PREDICTION_VIEW_ID: u8 = 4;
/// View ID reserved for the opt-in cross-request suffix corpus snapshot (`SUSHI_CROSS_REQ_SUFFIX=1`).
pub const CROSS_REQ_VIEW_ID: u8 = 5;
/// Hard boundary token separating distinct requests inside a `CROSS_REQ_VIEW_ID` snapshot.
pub const CROSS_REQ_SENTINEL: u32 = std.math.maxInt(u32);
/// Effective suffix a candidate inside the cursor window gains over one outside it.
const CURSOR_BONUS: u32 = 16;
/// Agreement a copy needs to arm the cursor: a short coincidence never does.
const LOCK_SUFFIX: u32 = 10;
/// Agreement a locked match needs to skip the second-occurrence check of `copyAvailable`.
const CURSOR_MIN_SUFFIX: u32 = 5;
/// Agreement a shadow-view match needs: three views triple the haystack for coincidences.
const SHADOW_MIN_SUFFIX: u32 = 5;
/// Prompt text a shadow view is built from (its tail).
const SHADOW_MAX_BYTES: usize = 128 * 1024;
const SHADOW_MAX_TOKENS: usize = 40 * 1024;
/// Prompt tokens per decoded chunk; a shadow match's age is exact to the chunks after its piece.
const SHADOW_CHUNK: usize = 512;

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
    /// Committed history distance from the matched continuation (`p`) to the current committed end (`toks.len - p`); for a
    /// shadow match, the distance from where its view's text began in the prompt (an upper bound).
    age: usize = 0,
    /// Position of `draft[0]` in its view, and the uncommitted query tokens the match already covers.
    pos: usize = 0,
    tail_len: u32 = 0,
    /// Found in a shadow view (JSON-escaped or diff-prefixed prompt text).
    shadow: bool = false,
    /// The view it was found in: 0 the raw history, 1 the JSON-escaped view, 2 the `+`-prefixed, 3 the ` `-prefixed, 4 the OpenAI prediction buffer.
    view: u8 = 0,
    /// The match sits inside the warm cursor's window: an edit's next hunk, not a stale duplicate copy.
    locked_cursor: bool = false,
};

pub const BurstTier = enum {
    cursor_direct,
    prediction,
    cursor_resync,
    long_ngram,
    consensus,
};

pub const BurstMatch = struct {
    match: Match,
    tier: BurstTier,
    available: usize,
    from_prediction: bool = false,
};

/// Whether a copy round may verify past the narrow pass: a warm cursor backs it, or the agreement is a quoted span.
pub fn wideCopyOk(m: Match) bool {
    return m.locked_cursor or m.suffix >= STRONG_SUFFIX;
}

/// Query tokens: the committed history plus a not yet committed tail.
const Query = struct {
    head: []const u32,
    tail: []const u32,

    fn len(self: Query) usize {
        return self.head.len + self.tail.len;
    }

    fn at(self: Query, pos: usize) u32 {
        return if (pos < self.head.len) self.head[pos] else self.tail[pos - self.head.len];
    }
};

fn effective(m: Match) u32 {
    return m.suffix + if (m.locked_cursor) CURSOR_BONUS else 0;
}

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

/// The three renderings of the prompt's tail, each an index of its own.
const Shadow = struct {
    views: [3]Index,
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
    /// The prompt's tail re-rendered as the model emits it inside tool calls: one index per view, so every view keeps its
    /// own `prev` chain and `CANDIDATES` budget.
    shadow: ?*Shadow = null,
    /// Client-supplied OpenAI `prediction` token buffer indexed as its own view (`PREDICTION_VIEW_ID = 4`).
    prediction: ?*Index = null,
    /// Opt-in cross-request suffix corpus snapshot indexed as its own view (`CROSS_REQ_VIEW_ID = 5`).
    cross_req: ?*Index = null,
    /// Set on a shadow view: the prompt token its text began at, the prompt's length, the pieces it holds, the position
    /// where each piece begins, and the prompt tokens that lie wholly after each piece. `view_id` is its `Match.view`.
    shadow_origin: ?usize = null,
    shadow_prompt_len: usize = 0,
    shadow_pieces: usize = 0,
    view_id: u8 = 0,
    piece_starts: std.ArrayList(u32) = .empty,
    piece_after: std.ArrayList(u32) = .empty,
    /// Warm cursor: where the last copy's source stands, aligned to the next committed token. It follows agreeing
    /// committed tokens, waits at an edit, and goes after a copy that never landed or `CURSOR_WINDOW` idle tokens.
    /// `last_match_view` is the view it stands in (`Match.view`).
    last_match_end: ?usize = null,
    last_match_view: u8 = 0,
    cursor_lead: u32 = 0,
    cursor_proven: bool = false,
    /// The cursor was armed by a copy no committed token has agreed with yet: until one does, it steers only a query
    /// whose first token the source agrees with, so a copy that accepted nothing does not keep a stale lock.
    cursor_pending_prove: bool = false,
    cursor_idle: u32 = 0,
    /// Active forward cursor window (default `CURSOR_WINDOW`; BurstEdit raises to `BURST_CURSOR_WINDOW`).
    cursor_window: usize = CURSOR_WINDOW,
    /// History length when `initPrediction` was called so 1-2 token prediction anchors fire on generation start.
    prediction_origin: usize = 0,

    const none: u32 = std.math.maxInt(u32);

    pub fn init(allocator: std.mem.Allocator) Index {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Index) void {
        self.toks.deinit(self.allocator);
        self.breaks.deinit(self.allocator);
        self.next.deinit(self.allocator);
        self.prev.deinit(self.allocator);
        self.piece_starts.deinit(self.allocator);
        self.piece_after.deinit(self.allocator);
        if (self.shadow) |s| {
            for (&s.views) |*v| v.deinit();
            self.allocator.destroy(s);
        }
        if (self.prediction) |pred| {
            pred.deinit();
            self.allocator.destroy(pred);
        }
        if (self.cross_req) |cr| {
            cr.deinit();
            self.allocator.destroy(cr);
        }
    }

    /// Indexes a sentinel-separated cross-request corpus snapshot as a dedicated read-only view (`CROSS_REQ_VIEW_ID`).
    /// Skips any 4-gram containing `CROSS_REQ_SENTINEL` so matches never bridge across requests.
    pub fn initCrossReq(self: *Index, tokens: []const u32, lines: anytype) !void {
        if (self.cross_req != null or tokens.len <= NGRAM) return;
        const cr = try self.allocator.create(Index);
        errdefer self.allocator.destroy(cr);
        cr.* = Index.init(self.allocator);
        errdefer cr.deinit();
        cr.view_id = CROSS_REQ_VIEW_ID;
        const max_new_ngrams = std.math.cast(u32, tokens.len -| NGRAM) orelse return error.OutOfMemory;
        try cr.toks.ensureUnusedCapacity(cr.allocator, tokens.len);
        try cr.breaks.ensureUnusedCapacity(cr.allocator, tokens.len);
        try cr.prev.ensureTotalCapacity(cr.allocator, tokens.len);
        if (max_new_ngrams > 0) try cr.next.ensureUnusedCapacity(cr.allocator, max_new_ngrams);
        for (tokens) |id| {
            cr.toks.appendAssumeCapacity(id);
            cr.breaks.appendAssumeCapacity(id != CROSS_REQ_SENTINEL and lines.hasNewline(id));
            const n = cr.toks.items.len;
            cr.prev.items.len = n;
            cr.prev.items[n - 1] = none;
            if (n <= NGRAM or id == CROSS_REQ_SENTINEL) continue;
            const toks = cr.toks.items;
            const g = toks[n - 1 - NGRAM .. n - 1];
            const a = g[0];
            const b = g[1];
            const c = g[2];
            const d = g[3];
            if (a == CROSS_REQ_SENTINEL or b == CROSS_REQ_SENTINEL or c == CROSS_REQ_SENTINEL or d == CROSS_REQ_SENTINEL) continue;
            const h = Table.hash4(a, b, c, d);
            const pos = n - 1;
            var slot = cr.next.probeStart(h);
            while (true) : (slot = cr.next.nextSlot(slot)) {
                const k = cr.next.keys[slot];
                if (k == h) {
                    const old = cr.next.vals[slot];
                    if (sameGram(toks, old, a, b, c, d)) {
                        cr.prev.items[pos] = old;
                        cr.next.vals[slot] = @intCast(pos);
                        break;
                    }
                } else if (k == 0) {
                    cr.next.keys[slot] = h;
                    cr.next.vals[slot] = @intCast(pos);
                    cr.next.len += 1;
                    break;
                }
            }
        }
        self.cross_req = cr;
    }

    /// Indexes client-supplied OpenAI `prediction` tokens as a dedicated lookup view (`PREDICTION_VIEW_ID`).
    /// Never modifies prompt tokens or KV/prefix state.
    pub fn initPrediction(self: *Index, pred_ids: []const u32, lines: anytype) !void {
        if (self.prediction != null or pred_ids.len == 0) return;
        const pred = try self.allocator.create(Index);
        errdefer self.allocator.destroy(pred);
        pred.* = Index.init(self.allocator);
        errdefer pred.deinit();
        pred.view_id = PREDICTION_VIEW_ID;
        try pred.extend(pred_ids, lines);
        self.prediction = pred;
        self.prediction_origin = self.toks.items.len;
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
            self.followCursor(id);
            if (n <= NGRAM) continue;
            const toks = self.toks.items;
            // The n-gram is the NGRAM tokens before the newest one, whose position is the continuation.
            const g = toks[n - 1 - NGRAM .. n - 1];
            const a = g[0];
            const b = g[1];
            const c = g[2];
            const d = g[3];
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

    /// Indexes the prompt's tail as the model re-emits it inside tool calls: JSON-escaped (a `write_file` string), then every
    /// line `+`-prefixed and ` `-prefixed (a unified diff), as three separate views, each its own index. `codec` decodes ids to
    /// bytes and encodes bytes to ids. The tail is up to `SHADOW_MAX_BYTES` of text from its first full line; each view
    /// holds all of it, encoded in pieces that end at a line break near every `SHADOW_CHUNK` prompt tokens, so a shadow
    /// position maps back to the prompt. A prompt with no text leaves no shadow. Call once per index.
    pub fn buildShadow(self: *Index, codec: anytype, lines: anytype, prompt_ids: []const u32) !void {
        if (self.shadow != null or prompt_ids.len <= NGRAM) return;
        var chunks: std.ArrayList([]u8) = .empty;
        defer {
            for (chunks.items) |c| self.allocator.free(c);
            chunks.deinit(self.allocator);
        }
        var bytes: usize = 0;
        var begin = prompt_ids.len;
        while (begin > 0 and chunks.items.len < SHADOW_MAX_TOKENS / SHADOW_CHUNK) {
            const start = begin -| SHADOW_CHUNK;
            const buf = try codec.decode(self.allocator, prompt_ids[start..begin]);
            if (bytes + buf.len > SHADOW_MAX_BYTES and chunks.items.len > 0) {
                self.allocator.free(buf);
                break;
            }
            chunks.append(self.allocator, buf) catch |err| {
                self.allocator.free(buf);
                return err;
            };
            bytes += buf.len;
            begin = start;
        }
        if (bytes == 0) return;

        const joined = try self.allocator.alloc(u8, bytes);
        defer self.allocator.free(joined);
        const chunk_at = try self.allocator.alloc(usize, chunks.items.len);
        defer self.allocator.free(chunk_at);
        var at: usize = 0;
        for (chunk_at, 0..) |*chunk_start, i| {
            const c = chunks.items[chunks.items.len - 1 - i];
            chunk_start.* = at;
            @memcpy(joined[at..][0..c.len], c);
            at += c.len;
        }
        // A tail that starts mid-prompt starts at its first full line, whichever chunk that falls in.
        const lead = if (begin > 0) (std.mem.findScalar(u8, joined, '\n') orelse return) + 1 else 0;
        const text = joined[lead..];
        if (text.len == 0) return;
        for (chunk_at) |*chunk_start| chunk_start.* -|= lead;
        var ends: std.ArrayList(usize) = .empty;
        defer ends.deinit(self.allocator);
        for (chunk_at[1..]) |chunk_start| {
            const last = if (ends.items.len > 0) ends.items[ends.items.len - 1] else 0;
            if (chunk_start < last) continue;
            const nl = std.mem.findScalar(u8, text[chunk_start..], '\n') orelse break;
            if (chunk_start + nl + 1 < text.len) try ends.append(self.allocator, chunk_start + nl + 1);
        }
        try ends.append(self.allocator, text.len);

        const shadow = try self.allocator.create(Shadow);
        shadow.* = .{ .views = .{ Index.init(self.allocator), Index.init(self.allocator), Index.init(self.allocator) } };
        errdefer {
            for (&shadow.views) |*v| v.deinit();
            self.allocator.destroy(shadow);
        }
        for (&shadow.views, 0..) |*view, kind| {
            view.shadow_origin = begin;
            view.shadow_prompt_len = prompt_ids.len;
            view.shadow_pieces = ends.items.len;
            view.view_id = @intCast(kind + 1);
            for (ends.items) |end| {
                var after: usize = 0;
                for (chunk_at) |chunk_start| after += if (chunk_start >= end) SHADOW_CHUNK else 0;
                try view.piece_after.append(self.allocator, @intCast(after));
            }
            var from: usize = 0;
            for (ends.items) |end| {
                defer from = end;
                try view.piece_starts.append(self.allocator, @intCast(view.toks.items.len));
                const rendered = switch (kind) {
                    0 => try jsonEscape(self.allocator, text[from..end]),
                    1 => try prefixLines(self.allocator, text[from..end], '+'),
                    else => try prefixLines(self.allocator, text[from..end], ' '),
                };
                defer self.allocator.free(rendered);
                const ids = try codec.encode(self.allocator, rendered);
                defer self.allocator.free(ids);
                try view.extend(ids, lines);
            }
        }
        self.shadow = shadow;
    }

    /// Records that a round drafted from `m`, so the next matches prefer the same occurrence's forward neighbourhood.
    pub fn lock(self: *Index, m: Match) void {
        if (!m.locked_cursor and m.suffix < LOCK_SUFFIX) return;
        const end = std.math.sub(usize, m.pos, m.tail_len) catch return;
        self.cursor_proven = self.cursor_proven and m.locked_cursor and self.last_match_view == m.view;
        self.cursor_pending_prove = !self.cursor_proven;
        self.last_match_end = end;
        self.last_match_view = m.view;
        self.cursor_lead = m.tail_len;
        self.cursor_idle = 0;
    }

    fn clearCursor(self: *Index) void {
        self.last_match_end = null;
        self.last_match_view = 0;
        self.cursor_lead = 0;
        self.cursor_proven = false;
        self.cursor_pending_prove = false;
        self.cursor_idle = 0;
        self.cursor_window = CURSOR_WINDOW;
    }

    /// The tokens of the view the cursor stands in; `committed` bounds the raw history.
    fn cursorView(self: *const Index, committed: usize) []const u32 {
        if (self.last_match_view == 0) return self.toks.items[0..committed];
        if (self.last_match_view == PREDICTION_VIEW_ID) {
            const pred = self.prediction orelse return &.{};
            return pred.toks.items;
        }
        if (self.last_match_view == CROSS_REQ_VIEW_ID) {
            const cr = self.cross_req orelse return &.{};
            return cr.toks.items;
        }
        const shadow = self.shadow orelse return &.{};
        if (self.last_match_view - 1 >= shadow.views.len) return &.{};
        return shadow.views[self.last_match_view - 1].toks.items;
    }

    fn cursorViewIndex(self: *const Index) ?*const Index {
        if (self.last_match_view == 0) return self;
        if (self.last_match_view == PREDICTION_VIEW_ID) return self.prediction;
        if (self.last_match_view == CROSS_REQ_VIEW_ID) return self.cross_req;
        const shadow = self.shadow orelse return null;
        if (self.last_match_view - 1 >= shadow.views.len) return null;
        return &shadow.views[self.last_match_view - 1];
    }

    /// A committed token `id` was just appended: the cursor steps over it while the source agrees.
    fn followCursor(self: *Index, id: u32) void {
        const end = self.last_match_end orelse return;
        if (self.cursor_idle == 0) {
            const view = self.cursorView(self.toks.items.len - 1);
            if (end < view.len and view[end] == id) {
                self.last_match_end = end + 1;
                if (self.cursor_lead > 0) {
                    self.cursor_lead -= 1;
                } else {
                    self.cursor_proven = true;
                    self.cursor_pending_prove = false;
                }
                return;
            }
            if (!self.cursor_proven) return self.clearCursor();
        }
        self.cursor_idle += 1;
        if (self.cursor_idle > self.cursor_window) self.clearCursor();
    }

    /// BurstEdit cursor lock: arms at `BURST_LOCK_SUFFIX` (6), any prediction match, or a locked cursor hit,
    /// and widens the idle cursor window to `BURST_CURSOR_WINDOW` (2048).
    pub fn lockBurst(self: *Index, bm: BurstMatch) void {
        const m = bm.match;
        if (!bm.from_prediction and !m.locked_cursor and m.suffix < BURST_LOCK_SUFFIX) return;
        const end = std.math.sub(usize, m.pos, m.tail_len) catch return;
        self.cursor_proven = (self.cursor_proven and m.locked_cursor and self.last_match_view == m.view) or
            bm.tier == .cursor_direct;
        self.cursor_pending_prove = !self.cursor_proven;
        self.last_match_end = end;
        self.last_match_view = m.view;
        self.cursor_lead = m.tail_len;
        self.cursor_idle = 0;
        self.cursor_window = BURST_CURSOR_WINDOW;
    }

    /// Continuation after the latest earlier occurrence of the last NGRAM-1
    /// committed tokens plus `t1` (not yet committed).
    pub fn match(self: *const Index, t1: u32, max_draft: u32) ?Match {
        const toks = self.toks.items;
        if (toks.len < NGRAM - 1 or max_draft == 0) return null;
        const t = toks[toks.len - (NGRAM - 1) ..];
        const p: usize = self.lookup(t[0], t[1], t[2], t1) orelse return null;
        return self.matchAt(.{ .head = toks, .tail = &.{t1} }, p, max_draft);
    }

    /// `match`, but of the last `CANDIDATES` occurrences the one that agrees furthest back (the latest among equals): an
    /// edit that left the latest occurrence on the wrong copy still finds the right one.
    pub fn matchBest(self: *const Index, t1: u32, max_draft: u32) ?Match {
        return self.matchTail(&.{t1}, max_draft);
    }

    /// `matchBest` over a proposed block, across the raw history and the shadow views. A candidate inside the warm
    /// cursor's window ranks `CURSOR_BONUS` tokens longer than it agrees.
    pub fn matchTail(self: *const Index, tail: []const u32, max_draft: u32) ?Match {
        const q = Query{ .head = self.toks.items, .tail = tail };
        if (tail.len == 0 or q.len() < NGRAM or max_draft == 0) return null;
        const cursor = self.activeCursor(tail);
        var best = self.search(q, if (self.last_match_view == 0) cursor else null, max_draft);
        if (self.prediction) |pred| {
            if (pred.search(q, if (self.last_match_view == PREDICTION_VIEW_ID) cursor else null, max_draft)) |pm| {
                // Prediction content is an explicit client draft hint: prefer it over history matches of equal or shorter suffix.
                if (best == null or effective(pm) + CURSOR_BONUS >= effective(best.?)) best = pm;
            }
        }
        if (self.cross_req) |cr| {
            if (cr.search(q, if (self.last_match_view == CROSS_REQ_VIEW_ID) cursor else null, max_draft)) |cm| {
                // Raw request history wins ties; cross-request hits require at least `BURST_LONG_SUFFIX` unless cursor-locked.
                if ((cm.locked_cursor or cm.suffix >= BURST_LONG_SUFFIX) and (best == null or effective(cm) > effective(best.?))) {
                    best = cm;
                }
            }
        }
        const shadow = self.shadow orelse return best;
        for (&shadow.views) |*view| {
            const alt = view.search(q, if (self.last_match_view == view.view_id) cursor else null, max_draft) orelse continue;
            if (alt.suffix < SHADOW_MIN_SUFFIX) continue;
            if (best == null or effective(alt) > effective(best.?)) best = alt;
        }
        return best;
    }

    /// The warm cursor, unless it is armed by a copy nothing has confirmed and the query's first token leaves its source.
    fn activeCursor(self: *const Index, tail: []const u32) ?usize {
        const end = self.last_match_end orelse return null;
        if (self.cursor_pending_prove and self.cursor_lead == 0) {
            const view = self.cursorView(self.toks.items.len);
            if (end >= view.len or view[end] != tail[0]) return null;
        }
        return end;
    }

    /// The best of the latest `CANDIDATES` occurrences of the query's last n-gram in this view, and the one inside the
    /// cursor window after `cursor`, the source position aligned to the next committed token.
    fn search(self: *const Index, q: Query, cursor: ?usize, max_draft: u32) ?Match {
        var gram: [NGRAM]u32 = undefined;
        for (&gram, q.len() - NGRAM..) |*v, i| v.* = q.at(i);
        var best: ?Match = null;
        if (cursor) |end| if (self.cursorCandidate(gram, end + q.tail.len)) |p| {
            var m = self.matchAt(q, p, max_draft);
            m.locked_cursor = true;
            best = m;
        };
        var p: usize = self.lookup(gram[0], gram[1], gram[2], gram[3]) orelse return best;
        var seen: u32 = 0;
        while (true) {
            seen += 1;
            const m = self.matchAt(q, p, max_draft);
            if (best == null or effective(m) > effective(best.?)) best = m;
            if (seen >= CANDIDATES or effective(best.?) >= SUFFIX_CAP or self.prev.items[p] == none) break;
            p = self.prev.items[p];
        }
        return best;
    }

    /// The first position within `window` of `from` whose preceding n-gram is `gram`, in this view.
    fn cursorCandidateWithin(self: *const Index, gram: []const u32, from: usize, window: usize) ?usize {
        const toks = self.toks.items;
        const k = gram.len;
        if (k == 0 or toks.len <= k) return null;
        const limit = @min(from +| window +| 1, toks.len);
        var p = @max(from, k);
        while (p < limit) : (p += 1) {
            if (std.mem.eql(u32, toks[p - k .. p], gram)) return p;
        }
        return null;
    }

    /// The first position within `CURSOR_WINDOW` of `from` whose preceding n-gram is `gram`, in this view.
    fn cursorCandidate(self: *const Index, gram: [NGRAM]u32, from: usize) ?usize {
        return self.cursorCandidateWithin(&gram, from, CURSOR_WINDOW);
    }

    /// Dual-order BurstEdit matcher:
    /// 1. O(1) warm forward cursor direct continuation (`view[cursor] == t1`).
    /// 2. Direct OpenAI `prediction` anchor (including generation-start prefix match and 3-gram cursor resync).
    /// 3. Forward cursor resync within `BURST_CURSOR_WINDOW` (4-gram) or `BURST_RESYNC_3GRAM_WINDOW` (3-gram).
    /// 4. High-precision 8-gram+ unambiguous match or 4-gram consensus across prediction, raw history, and shadow views.
    pub fn matchBurst(self: *const Index, t1: u32, max_draft: u32, block: usize) ?BurstMatch {
        if (max_draft == 0) return null;
        const q = Query{ .head = self.toks.items, .tail = &.{t1} };

        // 1. O(1) warm cursor direct hit: the newly committed token `t1` continues the locked stream verbatim.
        if (self.activeCursor(&.{t1})) |end| {
            if (self.cursorViewIndex()) |cview| {
                const vtoks = cview.toks.items;
                if (end < vtoks.len and vtoks[end] == t1 and end + 1 < vtoks.len) {
                    var m = cview.matchAt(q, end + 1, max_draft);
                    m.locked_cursor = true;
                    if (m.draft.len > 0) {
                        return .{
                            .match = m,
                            .tier = .cursor_direct,
                            .available = m.draft.len,
                            .from_prediction = cview.view_id == PREDICTION_VIEW_ID,
                        };
                    }
                }
            }
        }

        // 2. OpenAI `prediction` start/short anchor when cursor is not yet locked on prediction.
        if (self.prediction) |pred| {
            const ptoks = pred.toks.items;
            if (ptoks.len > 1 and ptoks[0] == t1 and (self.last_match_end == null or self.last_match_view != PREDICTION_VIEW_ID)) {
                // Only fire 1-token prefix prediction when we have just started or previous token matches nothing yet.
                if (q.len() < 3 or self.cursorCandidateWithin(&.{ q.at(q.len() - 3), q.at(q.len() - 2), t1 }, 3, 64) == null) {
                    const draft_end = @min(1 + @as(usize, max_draft), ptoks.len);
                    if (draft_end > 1) {
                        const m: Match = .{
                            .draft = ptoks[1..draft_end],
                            .suffix = 1,
                            .crosses_line = true,
                            .age = 0,
                            .pos = 1,
                            .tail_len = 1,
                            .shadow = false,
                            .view = PREDICTION_VIEW_ID,
                            .locked_cursor = true,
                        };
                        const gen_len = q.len() -| self.prediction_origin;
                        if (gen_len > 0 and gen_len < NGRAM) {
                            return .{ .match = m, .tier = .prediction, .available = m.draft.len, .from_prediction = true };
                        }
                    }
                }
            }
            // If prediction has a 3-gram match near the start (first 512 tokens) when generation is young, latch early.
            if (q.len() >= 3 and self.last_match_end == null) {
                const tri = [_]u32{ q.at(q.len() - 3), q.at(q.len() - 2), t1 };
                if (pred.cursorCandidateWithin(&tri, 3, BURST_RESYNC_3GRAM_WINDOW)) |p| {
                    var m = pred.matchAt(q, p, max_draft);
                    m.locked_cursor = true;
                    if (m.draft.len > 0) {
                        return .{ .match = m, .tier = .prediction, .available = m.draft.len, .from_prediction = true };
                    }
                }
            }
        }

        // 3. Forward cursor resync after a short edit hunk (4-gram within 2048, or 3-gram within 512 when proven).
        if (self.activeCursor(&.{t1})) |end| {
            if (self.cursorViewIndex()) |cview| {
                const is_pred = cview.view_id == PREDICTION_VIEW_ID;
                if (q.len() >= NGRAM) {
                    const gram4 = [_]u32{ q.at(q.len() - 4), q.at(q.len() - 3), q.at(q.len() - 2), t1 };
                    if (cview.cursorCandidateWithin(&gram4, end + 1, BURST_CURSOR_WINDOW)) |p| {
                        var m = cview.matchAt(q, p, max_draft);
                        m.locked_cursor = true;
                        if (m.draft.len > 0 and (m.suffix >= CURSOR_MIN_SUFFIX or is_pred or self.cursor_proven)) {
                            return .{
                                .match = m,
                                .tier = if (is_pred) .prediction else .cursor_resync,
                                .available = m.draft.len,
                                .from_prediction = is_pred,
                            };
                        }
                    }
                }
                if (self.cursor_proven and q.len() >= 3) {
                    const gram3 = [_]u32{ q.at(q.len() - 3), q.at(q.len() - 2), t1 };
                    if (cview.cursorCandidateWithin(&gram3, end + 1, BURST_RESYNC_3GRAM_WINDOW)) |p| {
                        var m = cview.matchAt(q, p, max_draft);
                        m.locked_cursor = true;
                        if (m.draft.len > 0) {
                            return .{
                                .match = m,
                                .tier = if (is_pred) .prediction else .cursor_resync,
                                .available = m.draft.len,
                                .from_prediction = is_pred,
                            };
                        }
                    }
                }
            }
        }

        // 4. Global history / prediction / shadow 4-gram & 8-gram+ lookup.
        if (q.len() < NGRAM) return null;
        const best = self.matchTail(&.{t1}, max_draft) orelse return null;
        if (best.draft.len == 0) return null;
        const is_pred = best.view == PREDICTION_VIEW_ID;
        if (is_pred and best.suffix >= NGRAM) {
            return .{ .match = best, .tier = .prediction, .available = best.draft.len, .from_prediction = true };
        }
        if (best.locked_cursor and best.suffix >= CURSOR_MIN_SUFFIX) {
            return .{ .match = best, .tier = .cursor_resync, .available = best.draft.len, .from_prediction = false };
        }
        // Check consensus & disambiguate against equally-long conflicting occurrences.
        const view: *const Index = if (best.view == PREDICTION_VIEW_ID)
            (self.prediction orelse return null)
        else if (best.view == CROSS_REQ_VIEW_ID)
            (self.cross_req orelse return null)
        else if (best.view > 0) blk: {
            const sh = self.shadow orelse return null;
            if (best.view - 1 >= sh.views.len) return null;
            break :blk &sh.views[best.view - 1];
        } else self;
        const gram = [_]u32{ q.at(q.len() - 4), q.at(q.len() - 3), q.at(q.len() - 2), t1 };
        var pos = view.lookup(gram[0], gram[1], gram[2], gram[3]) orelse return null;
        var unanimous = best.draft.len;
        var second_supported: usize = 0;
        for (0..CANDIDATES) |_| {
            const other = view.matchAt(q, pos, @intCast(best.draft.len));
            if (other.draft.ptr != best.draft.ptr and other.suffix >= @min(best.suffix, 6)) {
                const shared = std.mem.findDiff(u32, best.draft, other.draft) orelse best.draft.len;
                second_supported = @max(second_supported, shared);
                if (other.suffix == best.suffix) unanimous = @min(unanimous, shared);
            }
            pos = view.prev.items[pos];
            if (pos == none) break;
        }
        if (best.suffix >= BURST_LONG_SUFFIX) {
            const avail = @min(best.draft.len, unanimous);
            if (avail > block) {
                return .{ .match = best, .tier = .long_ngram, .available = avail, .from_prediction = false };
            }
        }
        const avail = @min(second_supported, unanimous);
        if (avail > block) {
            return .{ .match = best, .tier = .consensus, .available = avail, .from_prediction = false };
        }
        return null;
    }

    /// How far past `block` the history backs `best`: as far as a second occurrence agrees, and no further than any
    /// equally long match agrees (one-backed short copies kept 6 of 24 tokens, two-backed 20 of 20). 0: no copy. A match
    /// on the warm cursor needs no second occurrence: the cursor is what picked it among the duplicates.
    pub fn copyAvailable(self: *const Index, t1: u32, best: Match, block: usize) usize {
        if (best.draft.len <= block) return 0;
        if (best.locked_cursor and best.suffix >= CURSOR_MIN_SUFFIX) return best.draft.len;
        const q = Query{ .head = self.toks.items, .tail = &.{t1} };
        if (q.len() < NGRAM) return 0;
        const view: *const Index = if (best.view == PREDICTION_VIEW_ID)
            (self.prediction orelse return 0)
        else if (best.view == CROSS_REQ_VIEW_ID)
            (self.cross_req orelse return 0)
        else if (best.view > 0) blk: {
            const sh = self.shadow orelse return 0;
            if (best.view - 1 >= sh.views.len) return 0;
            break :blk &sh.views[best.view - 1];
        } else self;
        if (best.view == PREDICTION_VIEW_ID and best.suffix >= NGRAM) return best.draft.len;
        var gram: [NGRAM]u32 = undefined;
        for (&gram, q.len() - NGRAM..) |*v, i| v.* = q.at(i);
        var pos = view.lookup(gram[0], gram[1], gram[2], gram[3]) orelse return 0;
        var supported = copyLen(best, best.draft.len, block, COPY_SUFFIX);
        var unanimous = best.draft.len;
        for (0..CANDIDATES) |_| {
            const other = view.matchAt(q, pos, @intCast(best.draft.len));
            if (other.draft.ptr != best.draft.ptr and other.suffix >= @min(best.suffix, 6)) {
                const shared = std.mem.findDiff(u32, best.draft, other.draft) orelse best.draft.len;
                supported = @max(supported, shared);
                if (other.suffix == best.suffix) unanimous = @min(unanimous, shared);
                if (unanimous <= block) return 0;
            }
            pos = view.prev.items[pos];
            if (pos == none) break;
        }
        const n = @min(supported, unanimous);
        return if (n > block) n else 0;
    }

    fn matchAt(self: *const Index, q: Query, p: usize, max_draft: u32) Match {
        const toks = self.toks.items;
        var suffix: u32 = 0;
        var crosses = false;
        var a: usize = p;
        var b: usize = q.len();
        while (suffix < SUFFIX_CAP and a > 0 and b > 0) : (suffix += 1) {
            a -= 1;
            b -= 1;
            if (self.view_id == CROSS_REQ_VIEW_ID and toks[a] == CROSS_REQ_SENTINEL) break;
            if (toks[a] != q.at(b)) break;
            // A break counts only with agreement after it: a line's last token (a code line
            // ends in e.g. `):\n`) agrees whatever the next line starts with.
            crosses = crosses or (suffix > 0 and self.breaks.items[a]);
        }
        var end = @min(p + max_draft, toks.len);
        if (self.view_id == CROSS_REQ_VIEW_ID) {
            if (std.mem.findScalar(u32, toks[p..end], CROSS_REQ_SENTINEL)) |rel| end = p + rel;
        }
        return .{
            .draft = toks[p..end],
            .suffix = suffix,
            .crosses_line = crosses,
            .age = if (self.shadow_origin != null) self.shadowAge(q.head.len, p) else toks.len - p,
            .pos = p,
            .tail_len = @intCast(q.tail.len),
            .shadow = self.shadow_origin != null,
            .view = self.view_id,
        };
    }

    /// A shadow match's age: the tokens committed since the prompt plus the prompt tokens wholly after its piece, a
    /// lower bound whatever the view's expansion.
    fn shadowAge(self: *const Index, committed: usize, p: usize) usize {
        const starts = self.piece_starts.items;
        var lo: usize = 0;
        var hi: usize = starts.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (starts[mid] <= p) lo = mid + 1 else hi = mid;
        }
        return committed -| self.shadow_prompt_len + self.piece_after.items[(lo -| 1) % self.shadow_pieces];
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

/// `text` as the inside of a JSON string.
pub fn jsonEscape(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    var out = try std.ArrayList(u8).initCapacity(allocator, text.len + text.len / 8);
    errdefer out.deinit(allocator);
    for (text) |c| switch (c) {
        '\n' => try out.appendSlice(allocator, "\\n"),
        '\r' => try out.appendSlice(allocator, "\\r"),
        '\t' => try out.appendSlice(allocator, "\\t"),
        '"' => try out.appendSlice(allocator, "\\\""),
        '\\' => try out.appendSlice(allocator, "\\\\"),
        0...8, 11, 12, 14...31 => try out.appendSlice(allocator, &.{ '\\', 'u', '0', '0', "0123456789abcdef"[c >> 4], "0123456789abcdef"[c & 15] }),
        else => try out.append(allocator, c),
    };
    return out.toOwnedSlice(allocator);
}

/// `text` with `prefix` at the start of every line, as a unified diff's added (`+`) and context (` `) lines.
pub fn prefixLines(allocator: std.mem.Allocator, text: []const u8, prefix: u8) ![]u8 {
    var out = try std.ArrayList(u8).initCapacity(allocator, text.len + text.len / 16 + 1);
    errdefer out.deinit(allocator);
    var line_start = true;
    for (text) |c| {
        if (line_start) try out.append(allocator, prefix);
        try out.append(allocator, c);
        line_start = c == '\n';
    }
    return out.toOwnedSlice(allocator);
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
        if (drafted == 0) return;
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

/// AIMD burst width controller for BurstEdit (`SUSHI_DSV41_BURST_EDIT=1`):
/// ramps rapidly (`15 -> 31 -> 63` drafts = `16 -> 32 -> 64` verify rows) on resident hardware when a warm cursor,
/// OpenAI prediction buffer, or long n-gram lands cleanly, trims gently at hunk boundaries, and backs off on cold misses.
pub const BurstController = struct {
    window: u16 = 15,
    streak: u8 = 0,
    cooldown: u8 = 0,
    miss_period: u8 = 1,

    pub const min_window: usize = 7;
    pub const init_window: usize = 15;
    pub const max_cooldown: u8 = 8;

    /// Chooses draft count (`0` means fall back to DSpark stage drafting) for a `BurstMatch`.
    pub fn propose(
        self: *BurstController,
        bm: BurstMatch,
        cap: usize,
        copy_floor: usize,
        resident: bool,
        narrow: usize,
    ) usize {
        if (cap == 0 or bm.available == 0) return 0;
        const high_trust = bm.tier == .cursor_direct or bm.from_prediction;
        if (self.cooldown > 0 and !(high_trust and self.miss_period <= 2)) {
            self.cooldown -= 1;
            return 0;
        }
        const eff_floor: usize = if (high_trust) @min(copy_floor, 3) else copy_floor;
        if (bm.available <= eff_floor) return 0;

        const base_win: usize = @intCast(self.window);
        var tier_cap: usize = switch (bm.tier) {
            .cursor_direct, .prediction => @min(cap, if (self.miss_period == 1) @max(base_win, init_window) else base_win),
            .cursor_resync => if (self.streak >= 1) @min(cap, base_win) else @min(cap, @min(base_win, init_window)),
            .long_ngram => blk: {
                if (bm.match.suffix >= COPY_SUFFIX) {
                    break :blk if (self.streak >= 1) @min(cap, base_win) else @min(cap, @min(base_win, init_window));
                }
                break :blk @min(cap, @min(base_win, 11));
            },
            .consensus => @min(cap, @min(base_win, @max(narrow, min_window))),
        };
        if (!resident and self.streak < 2 and !bm.from_prediction) {
            tier_cap = @min(tier_cap, @max(narrow, 1));
        }
        const n = @min(bm.available, tier_cap);
        return if (n > eff_floor) n else 0;
    }

    /// Updates AIMD burst sizing after a burst verify round that drafted `drafted` tokens and accepted `accepted`.
    pub fn observe(self: *BurstController, drafted: usize, accepted: usize, cap: usize) void {
        if (drafted == 0 or cap == 0) return;
        const hi = @max(cap, min_window);
        if (accepted >= drafted) {
            self.streak = self.streak +| 1;
            self.miss_period = 1;
            self.cooldown = 0;
            if (drafted >= self.window) {
                const grown = @max(@as(usize, self.window) * 2 + 1, @as(usize, self.window) + 8);
                // Require 2 clean accepts at 31 (streak >= 3 after 15->31) before jumping to 63-draft (64-row) verifies,
                // avoiding 134 ms overshoot on short 2-line code edits while costing only one 31-row round on long copies.
                if (!(self.window <= 31 and grown > 31 and self.streak < 3)) {
                    self.window = @intCast(@min(hi, grown));
                }
            }
        } else if (accepted * 4 >= drafted * 3 and accepted >= 6) {
            // Hit the end of a verbatim hunk with >=75% acceptance: stay warm instead of crashing to narrow.
            self.streak = 0;
            self.miss_period = 1;
            self.cooldown = 0;
            self.window = @intCast(std.math.clamp(accepted + 4, min_window, hi));
        } else if (accepted >= 4) {
            self.streak = 0;
            self.miss_period = 1;
            self.cooldown = 0;
            const next = @max(accepted + 2, @as(usize, self.window) / 2);
            self.window = @intCast(std.math.clamp(next, min_window, hi));
        } else {
            self.streak = 0;
            self.window = @intCast(std.math.clamp(@as(usize, self.window) / 2, min_window, init_window));
            self.cooldown = self.miss_period;
            self.miss_period = @min(self.miss_period * 2, max_cooldown);
        }
    }
};

/// Draft cap for a match: a strong copy match may use the wide lookup cap, every shorter match
/// stays at the weak cap (the neural MTP cap when one is set), so wide verify rows are spent only
/// on confirmed copies.
pub fn capForMatch(wide_cap: u32, weak_cap: u32, suffix: u32) u32 {
    return if (suffix >= STRONG_SUFFIX) wide_cap else @min(wide_cap, weak_cap);
}

/// Trims `m`'s draft slice to `capForMatch(wide_cap, weak_cap, m.suffix)` before `gate`, so weak
/// matches are priced at the draft count they will actually verify.
pub fn capMatch(m: ?Match, wide_cap: u32, weak_cap: u32) ?Match {
    var got = m orelse return null;
    const cap = capForMatch(wide_cap, weak_cap, got.suffix);
    if (cap == 0) return null;
    if (got.draft.len > cap) got.draft = got.draft[0..cap];
    return got;
}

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
    try testing.expectEqual(@as(u32, 7), capForMatch(7, 2, STRONG_SUFFIX));
    try testing.expectEqual(@as(u32, 2), capForMatch(7, 2, STRONG_SUFFIX - 1));
    try testing.expectEqual(@as(u32, 2), capForMatch(2, 2, STRONG_SUFFIX));
    try testing.expectEqual(@as(u32, 2), capForMatch(2, 6, STRONG_SUFFIX));
    try testing.expectEqual(@as(u32, 2), capForMatch(2, 6, STRONG_SUFFIX - 1));
    try testing.expectEqual(@as(u32, 0), capForMatch(0, 2, STRONG_SUFFIX));
    try testing.expectEqual(@as(u32, 0), capForMatch(7, 0, STRONG_SUFFIX - 1));
    try testing.expect(capMatch(null, 7, 2) == null);
    try testing.expect(capMatch(strong, 0, 2) == null);
    try testing.expect(capMatch(ordinary, 7, 0) == null);
    try testing.expectEqual(@as(usize, 7), capMatch(strong, 7, 2).?.draft.len);
    try testing.expectEqual(@as(usize, 2), capMatch(ordinary, 7, 2).?.draft.len);
    try testing.expectEqual(@as(usize, 3), capMatch(.{ .draft = d[0..3], .suffix = STRONG_SUFFIX }, 7, 2).?.draft.len);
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
    var zero = CopyBackoff{ .stage_ms_per_token = 10.0, .kept = 4.0, .whole = 0 };
    zero.observeCopy(0, 0, 24.0, 7);
    try testing.expectEqual(@as(u32, 0), zero.whole);
    try testing.expectEqual(@as(f32, 4.0), zero.kept);
    try testing.expectEqual(@as(u32, 0), zero.owed);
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
    try expectError(error.OutOfMemory, t.ensureTotalCapacity(testing.allocator, std.math.maxInt(usize)));
    try expectError(error.OutOfMemory, t.ensureUnusedCapacity(testing.allocator, std.math.maxInt(usize)));
}

/// One token per byte: shadow views read as the text they render.
const ByteCodec = struct {
    pub fn decode(_: ByteCodec, allocator: std.mem.Allocator, ids: []const u32) ![]u8 {
        const out = try allocator.alloc(u8, ids.len);
        for (out, ids) |*o, id| o.* = @intCast(id);
        return out;
    }

    pub fn encode(_: ByteCodec, allocator: std.mem.Allocator, text: []const u8) ![]u32 {
        const out = try allocator.alloc(u32, text.len);
        for (out, text) |*o, c| o.* = c;
        return out;
    }

    pub fn hasNewline(_: ByteCodec, id: u32) bool {
        return id == '\n';
    }
};

const EmptyCodec = struct {
    pub fn decode(_: EmptyCodec, allocator: std.mem.Allocator, _: []const u32) ![]u8 {
        return allocator.alloc(u8, 0);
    }

    pub fn encode(_: EmptyCodec, _: std.mem.Allocator, _: []const u8) ![]u32 {
        return error.Unreachable;
    }
};

fn byteIds(comptime text: []const u8) [text.len]u32 {
    var out: [text.len]u32 = undefined;
    for (&out, text) |*o, c| o.* = c;
    return out;
}

fn draftText(allocator: std.mem.Allocator, m: Match) ![]u8 {
    return ByteCodec.decode(.{}, allocator, m.draft);
}

/// A file read into the prompt twice: `1 2 3 4` is followed by `50 51 52 ...` in the earlier copy, the latest one is
/// deeper in context. Queries after `90 91 92 105` agree 10 tokens with the first, after `100 .. 105` 10 with the second.
fn duplicateCopies(idx: *Index, lead_filler: usize) !void {
    var filler: [600]u32 = undefined;
    for (&filler, 0..) |*t, i| t.* = @intCast(1000 + i);
    try idx.extend(filler[0..lead_filler], ByteCodec{});
    try idx.extend(&.{ 70, 71, 90, 91, 92, 105, 1, 2, 3, 4, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59 }, ByteCodec{});
    try idx.extend(filler[0..20], ByteCodec{});
    try idx.extend(&.{ 100, 101, 102, 103, 104, 105, 1, 2, 3, 4, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59 }, ByteCodec{});
}

test "lookup cursor: a candidate inside the window after the last copy beats a longer one on another duplicate" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try duplicateCopies(&idx, 0);
    try idx.extend(&.{ 100, 101, 102, 103, 104, 105, 1, 2, 3 }, ByteCodec{});
    const stale = idx.matchBest(4, 3) orelse return error.NoMatch;
    try testing.expect(!stale.locked_cursor);
    try testing.expectEqual(@as(u32, 10), stale.suffix);
    try testing.expectEqualSlices(u32, &.{ 50, 51, 52 }, stale.draft);
    try testing.expect(stale.pos > 20);

    // The cursor stands on the first copy's `4` (index 9): its continuation is the next candidate.
    idx.last_match_end = 9;
    const warm = idx.matchBest(4, 3) orelse return error.NoMatch;
    try testing.expect(warm.locked_cursor);
    try testing.expectEqual(@as(u32, 5), warm.suffix);
    try testing.expectEqual(@as(usize, 10), warm.pos);
    try testing.expectEqualSlices(u32, &.{ 50, 51, 52 }, warm.draft);

    // The window ends `CURSOR_WINDOW` past the cursor: a cursor that far behind the copy does not lock it.
    var far = Index.init(testing.allocator);
    defer far.deinit();
    try duplicateCopies(&far, CURSOR_WINDOW + 40);
    try far.extend(&.{ 100, 101, 102, 103, 104, 105, 1, 2, 3 }, ByteCodec{});
    far.last_match_end = 9;
    const cold = far.matchBest(4, 3) orelse return error.NoMatch;
    try testing.expect(!cold.locked_cursor);
    try testing.expectEqual(@as(u32, 10), cold.suffix);
    far.last_match_end = CURSOR_WINDOW + 40 + 9 - CURSOR_WINDOW;
    try testing.expect((far.matchBest(4, 3) orelse return error.NoMatch).locked_cursor);
}

test "lookup cursor: locks the active file occurrence across edit hunks, waits at the edit, and clears on a miss" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try duplicateCopies(&idx, 0);
    try idx.extend(&.{ 70, 71, 90, 91, 92, 105, 1, 2, 3 }, ByteCodec{});
    const first = idx.matchBest(4, 4) orelse return error.NoMatch;
    try testing.expectEqual(@as(usize, 10), first.pos);
    idx.lock(first);
    try testing.expectEqual(@as(?usize, 9), idx.last_match_end);

    // The model copies `4 50 51`, rewrites the next line (77 for 52) and carries on with `53 54 55`.
    try idx.extend(&.{ 4, 50, 51 }, ByteCodec{});
    try testing.expectEqual(@as(?usize, 12), idx.last_match_end);
    try idx.extend(&.{ 77, 53, 54, 55 }, ByteCodec{});
    try testing.expectEqual(@as(?usize, 12), idx.last_match_end);

    // The later copy ties the first on agreement; the cursor keeps the first.
    const hunk = idx.matchBest(56, 3) orelse return error.NoMatch;
    try testing.expect(hunk.locked_cursor);
    try testing.expectEqual(@as(usize, 17), hunk.pos);
    try testing.expectEqualSlices(u32, &.{ 57, 58, 59 }, hunk.draft);
    idx.clearCursor();
    const tie = idx.matchBest(56, 3) orelse return error.NoMatch;
    try testing.expect(!tie.locked_cursor);
    try testing.expect(tie.pos > hunk.pos);

    // A cursor with no hit for the whole window goes.
    idx.lock(hunk);
    try idx.extend(&.{ 56, 57 }, ByteCodec{});
    try testing.expectEqual(@as(?usize, 18), idx.last_match_end);
    try idx.extend(&.{800}, ByteCodec{});
    var noise: [CURSOR_WINDOW - 1]u32 = undefined;
    for (&noise, 0..) |*t, i| t.* = @intCast(2000 + i);
    try idx.extend(&noise, ByteCodec{});
    try testing.expectEqual(@as(?usize, 18), idx.last_match_end);
    try idx.extend(&.{900}, ByteCodec{});
    try testing.expectEqual(@as(?usize, null), idx.last_match_end);
}

test "lookup cursor: a copy that never lands past the matched tokens clears the cursor it set" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try duplicateCopies(&idx, 0);
    try idx.extend(&.{ 70, 71, 90, 91, 92, 105, 1, 2, 3 }, ByteCodec{});
    idx.lock(idx.matchBest(4, 4) orelse return error.NoMatch);
    try idx.extend(&.{ 4, 99 }, ByteCodec{});
    try testing.expectEqual(@as(?usize, null), idx.last_match_end);
    try testing.expectEqual(@as(u8, 0), idx.last_match_view);
}

test "lookup shadow: JSON escaping and diff line prefixes" {
    const json = try jsonEscape(testing.allocator, "a\n\"b\\\t\r\x01");
    defer testing.allocator.free(json);
    try testing.expectEqualStrings("a\\n\\\"b\\\\\\t\\r\\u0001", json);
    const plus = try prefixLines(testing.allocator, "ab\ncd\n", '+');
    defer testing.allocator.free(plus);
    try testing.expectEqualStrings("+ab\n+cd\n", plus);
    const space = try prefixLines(testing.allocator, "ab\n\ncd", ' ');
    defer testing.allocator.free(space);
    try testing.expectEqualStrings(" ab\n \n cd", space);
    const none_left = try prefixLines(testing.allocator, "", '+');
    defer testing.allocator.free(none_left);
    try testing.expectEqual(@as(usize, 0), none_left.len);
}

const shadow_prompt = "fn main() {\n    let x = \"hi\";\n    println!(\"{}\", x);\n}\n";

const Found = struct {
    draft: []u8,
    shadow: bool,
    suffix: u32,
    age: usize,
    committed_len: usize,
    available: usize,

    fn deinit(self: Found) void {
        testing.allocator.free(self.draft);
    }
};

/// The prompt is indexed (with its shadow views when `shadow`), the model has written `committed` and is about to write `t1`.
fn continuation(shadow: bool, prompt: []const u8, committed: []const u8, t1: u8) !?Found {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    const prompt_ids = try ByteCodec.encode(.{}, testing.allocator, prompt);
    defer testing.allocator.free(prompt_ids);
    const committed_ids = try ByteCodec.encode(.{}, testing.allocator, committed);
    defer testing.allocator.free(committed_ids);
    try idx.extend(prompt_ids, ByteCodec{});
    if (shadow) try idx.buildShadow(ByteCodec{}, ByteCodec{}, prompt_ids);
    try idx.extend(committed_ids, ByteCodec{});
    const m = idx.matchBest(t1, 40) orelse return null;
    return .{
        .draft = try draftText(testing.allocator, m),
        .shadow = m.shadow,
        .suffix = m.suffix,
        .age = m.age,
        .committed_len = idx.toks.items.len,
        .available = idx.copyAvailable(t1, m, 4),
    };
}

test "lookup shadow: a JSON-escaped continuation of the prompt's file is found in the escaped view" {
    const escaped_so_far = "fn main() {\\n    let x = \\\"hi\\\";\\n    pri";
    const expected = "tln!(\\\"{}\\\", x);\\n}\\n";
    const found = (try continuation(true, shadow_prompt, escaped_so_far, 'n')) orelse return error.NoMatch;
    defer found.deinit();
    try testing.expectEqualStrings(expected, found.draft);
    try testing.expect(found.shadow);
    try testing.expect(found.suffix >= SHADOW_MIN_SUFFIX);
    try testing.expect(found.age >= escaped_so_far.len and found.age < found.committed_len);
    try testing.expectEqual(expected.len, found.available);

    // The raw index alone copies `"` where the JSON string needs `\"`.
    const raw = (try continuation(false, shadow_prompt, escaped_so_far, 'n')) orelse return error.NoMatch;
    defer raw.deinit();
    try testing.expect(!raw.shadow);
    try testing.expectEqual(@as(u8, '"'), raw.draft[5]);
}

test "lookup shadow: unified-diff added and context lines are found behind their prefixes" {
    const added = (try continuation(true, shadow_prompt, "+fn main() {\n+    let x = \"hi\";\n+    pri", 'n')) orelse return error.NoMatch;
    defer added.deinit();
    try testing.expectEqualStrings("tln!(\"{}\", x);\n+}\n", added.draft);
    try testing.expect(added.shadow);

    const context = (try continuation(true, shadow_prompt, " fn main() {\n     let x = \"hi\";\n     pri", 'n')) orelse return error.NoMatch;
    defer context.deinit();
    try testing.expectEqualStrings("tln!(\"{}\", x);\n }\n", context.draft);
    try testing.expect(context.shadow);
}

test "lookup shadow: a short coincidence with the escaped view loses to the raw history, and no shadow means no shadow matches" {
    // A 4-token coincidence matches in every view; a shadow match needs `SHADOW_MIN_SUFFIX` to take over.
    const found = (try continuation(true, shadow_prompt, "zz x)", ';')) orelse return error.NoMatch;
    defer found.deinit();
    try testing.expect(!found.shadow);
    var bare = Index.init(testing.allocator);
    defer bare.deinit();
    try bare.extend(&byteIds("abcdefgh"), ByteCodec{});
    try bare.buildShadow(EmptyCodec{}, ByteCodec{}, &byteIds("abcdefgh"));
    try testing.expect(bare.shadow == null);
}

test "lookup shadow: only the prompt's tail is rendered" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(testing.allocator);
    for ("head-marker line\n") |c| try prompt.append(testing.allocator, c);
    while (prompt.items.len < 3 * SHADOW_MAX_BYTES) {
        for ("let value_0000 = compute(a, b);\n") |c| try prompt.append(testing.allocator, c);
    }
    try idx.extend(prompt.items, ByteCodec{});
    try idx.buildShadow(ByteCodec{}, ByteCodec{}, prompt.items);
    const shadow = idx.shadow orelse return error.NoShadow;
    for (shadow.views) |view| {
        try testing.expect(view.toks.items.len <= 2 * SHADOW_MAX_TOKENS + 4);
        try testing.expectEqual(prompt.items.len - SHADOW_MAX_TOKENS, view.shadow_origin.?);
        try testing.expect(std.mem.find(u32, view.toks.items, &byteIds("head-marker")) == null);
    }
    try testing.expect(std.mem.find(u32, shadow.views[1].toks.items, &byteIds("+let value_0000")) != null);
}

/// A prompt of numbered lines, `lines` of them.
fn numberedPrompt(lines: usize) !std.ArrayList(u8) {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(testing.allocator);
    var buf: [48]u8 = undefined;
    for (0..lines) |i| try out.appendSlice(testing.allocator, try std.fmt.bufPrint(&buf, "line {d:0>4}: value computed here\n", .{i}));
    return out;
}

/// The JSON-escaped continuation of numbered line `line` (nine bytes in, so its last n-gram is its own), after the two lines before it.
fn escapedAfterLines(prompt: []const u8, line: usize, t1: *u8) ![]u8 {
    const line_len = "line 0000: value computed here\n".len;
    const start = (line - 2) * line_len;
    const raw = prompt[start .. line * line_len + 9];
    t1.* = prompt[line * line_len + 9];
    return jsonEscape(testing.allocator, raw);
}

test "lookup shadow: a match in the prompt's last tokens stays inside the drafter window, one from its head does not" {
    var prompt = try numberedPrompt(1000);
    defer prompt.deinit(testing.allocator);
    try testing.expect(prompt.items.len > 5000);
    for ([_]struct { line: usize, blind: bool }{ .{ .line = 990, .blind = false }, .{ .line = 5, .blind = true } }) |c| {
        var t1: u8 = undefined;
        const committed = try escapedAfterLines(prompt.items, c.line, &t1);
        defer testing.allocator.free(committed);
        const found = (try continuation(true, prompt.items, committed, t1)) orelse return error.NoMatch;
        defer found.deinit();
        try testing.expect(found.shadow);
        try testing.expectEqual(c.blind, found.age > 4096);
    }
}

test "lookup cursor: only a long agreement arms the cursor, and wide copies need the cursor or a quoted span" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try idx.extend(&.{ 803, 1, 2, 3, 4, 50, 51, 52, 53, 54, 55, 56, 57, 58 }, ByteCodec{});
    try idx.extend(&.{ 900, 1, 2, 3 }, ByteCodec{});
    var m = idx.matchBest(4, 8) orelse return error.NoMatch;
    try testing.expectEqual(@as(u32, NGRAM), m.suffix);

    idx.lock(m);
    try testing.expectEqual(@as(?usize, null), idx.last_match_end);
    try testing.expect(!wideCopyOk(m));
    try testing.expectEqual(@as(usize, 0), idx.copyAvailable(4, m, 2));

    // A locked match skips the second-occurrence check only from `CURSOR_MIN_SUFFIX` of agreement.
    m.locked_cursor = true;
    try testing.expect(wideCopyOk(m));
    try testing.expectEqual(@as(usize, 0), idx.copyAvailable(4, m, 2));
    m.suffix = CURSOR_MIN_SUFFIX;
    try testing.expectEqual(m.draft.len, idx.copyAvailable(4, m, 2));

    m.locked_cursor = false;
    m.suffix = LOCK_SUFFIX;
    idx.lock(m);
    try testing.expectEqual(@as(?usize, m.pos - 1), idx.last_match_end);
    try testing.expect(!wideCopyOk(m));
    m.suffix = STRONG_SUFFIX;
    try testing.expect(wideCopyOk(m));
}

test "lookup shadow: a match that agrees with the whole query stops at its start, in a view longer than the query" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try idx.extend(&byteIds("\\\\\\\\"), ByteCodec{});
    try idx.buildShadow(ByteCodec{}, ByteCodec{}, &byteIds("\\\\\\\\\\\\\\\\"));
    const found = idx.matchBest('\\', 4) orelse return error.NoMatch;
    try testing.expect(found.shadow);
    try testing.expectEqual(@as(u32, 5), found.suffix);
}

test "lookup cursor: a cursor stays inside its shadow view" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    const prompt = byteIds(shadow_prompt);
    try idx.extend(&prompt, ByteCodec{});
    try idx.buildShadow(ByteCodec{}, ByteCodec{}, &prompt);
    const shadow = idx.shadow orelse return error.NoShadow;
    // The cursor stands at the end of the `+` view; the query only agrees in the ` ` view.
    try idx.extend(&byteIds(" fn ma"[0..5]), ByteCodec{});
    idx.last_match_end = shadow.views[1].toks.items.len - 2;
    idx.last_match_view = 2;
    const found = idx.matchBest('a', 4) orelse return error.NoMatch;
    try testing.expect(!found.locked_cursor);
}

test "lookup shadow: a source far back in a view that expands each prompt token is not aged past the drafter window" {
    // Each NUL is a six-token escape in the JSON view, so the view runs far longer than the prompt.
    const prompt = "A\"BCDEFGHIJK" ++ @as([1400]u8, @splat(0));
    const found = (try continuation(true, prompt, "A\\\"BCDEFGHI", 'J')) orelse return error.NoMatch;
    defer found.deinit();
    try testing.expect(found.shadow);
    try testing.expect(found.age <= 4096);
}

test "lookup shadow: a single line longer than a chunk keeps its second half in the views" {
    var prompt: std.ArrayList(u8) = .empty;
    defer prompt.deinit(testing.allocator);
    var buf: [8]u8 = undefined;
    for (0..250) |i| try prompt.appendSlice(testing.allocator, try std.fmt.bufPrint(&buf, "w{d:0>4}\"", .{i}));
    const word = 6;
    const cut = word * 203 + 5;
    const committed = try jsonEscape(testing.allocator, prompt.items[0..cut]);
    defer testing.allocator.free(committed);
    const rest = try jsonEscape(testing.allocator, prompt.items[cut..]);
    defer testing.allocator.free(rest);
    const found = (try continuation(true, prompt.items, committed, rest[0])) orelse return error.NoMatch;
    defer found.deinit();
    try testing.expect(found.shadow);
    try testing.expect(found.draft.len >= 20);
    try testing.expectEqualStrings(rest[1..][0..found.draft.len], found.draft);
}

test "lookup shadow: each view holds the prompt tail whole, with no text dropped at chunk joins" {
    var prompt: std.ArrayList(u8) = .empty;
    defer prompt.deinit(testing.allocator);
    var buf: [48]u8 = undefined;
    for (0..60) |i| try prompt.appendSlice(testing.allocator, try std.fmt.bufPrint(&buf, "let s{d:0>3} = \"quoted\\text\";\n", .{i}));
    try testing.expect(prompt.items.len > 3 * SHADOW_CHUNK);
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    const prompt_ids = try ByteCodec.encode(.{}, testing.allocator, prompt.items);
    defer testing.allocator.free(prompt_ids);
    try idx.buildShadow(ByteCodec{}, ByteCodec{}, prompt_ids);
    const shadow = idx.shadow orelse return error.NoShadow;
    const renders = [_][]u8{
        try jsonEscape(testing.allocator, prompt.items),
        try prefixLines(testing.allocator, prompt.items, '+'),
        try prefixLines(testing.allocator, prompt.items, ' '),
    };
    defer for (renders) |r| testing.allocator.free(r);
    for (renders, shadow.views) |rendered, view| {
        const got = try ByteCodec.decode(.{}, testing.allocator, view.toks.items);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(rendered, got);
    }
}

test "lookup shadow: a tail clipped mid-line starts at its first full line, even when that is past the first chunk" {
    var prompt: std.ArrayList(u8) = .empty;
    defer prompt.deinit(testing.allocator);
    try prompt.appendNTimes(testing.allocator, 'z', SHADOW_CHUNK + 1);
    try prompt.appendSlice(testing.allocator, "0123456789partial\n");
    while (prompt.items.len < SHADOW_MAX_TOKENS + 1) try prompt.appendSlice(testing.allocator, "line\n");
    prompt.shrinkRetainingCapacity(SHADOW_MAX_TOKENS + 1);
    // `+0123456789` would agree with a view that put its diff prefix on the clipped half line.
    if (try continuation(true, prompt.items, "+012345678", '9')) |found| {
        defer found.deinit();
        try testing.expect(!found.shadow);
    }
}

test "lookup shadow: a single-occurrence prompt phrase does not self-corroborate across shadow views" {
    const prompt = "alpha beta gamma delta epsilon zeta eta theta iota kappa\n";
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    const prompt_ids = try ByteCodec.encode(.{}, testing.allocator, prompt);
    defer testing.allocator.free(prompt_ids);
    try idx.extend(prompt_ids, ByteCodec{});
    try idx.buildShadow(ByteCodec{}, ByteCodec{}, prompt_ids);
    // Append a short prefix matching a single-occurrence line inside the `' '`-prefixed view.
    const committed = try ByteCodec.encode(.{}, testing.allocator, " alpha b");
    defer testing.allocator.free(committed);
    try idx.extend(committed, ByteCodec{});
    const m = idx.matchBest('e', 16) orelse return error.NoMatch;
    try testing.expect(m.shadow);
    try testing.expect(m.suffix < COPY_SUFFIX);
    // Only one occurrence exists in each shadow view: must not self-corroborate across the 3 views.
    try testing.expectEqual(@as(usize, 0), idx.copyAvailable('e', m, 4));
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

/// A prompt whose tail repeats ` abcd` on `fillers` lines before the lines in `tail`: the n-gram `abcd` recurs in all
/// three shadow views at every one of them.
fn crowdedPrompt(fillers: usize, tail: []const u8) !std.ArrayList(u8) {
    var prompt: std.ArrayList(u8) = .empty;
    errdefer prompt.deinit(testing.allocator);
    var buf: [48]u8 = undefined;
    for (0..fillers) |i| try prompt.appendSlice(testing.allocator, try std.fmt.bufPrint(&buf, "filler_{d:0>2} abcd other\n", .{i}));
    try prompt.appendSlice(testing.allocator, tail);
    return prompt;
}

test "lookup shadow: a 4-gram repeated across the prompt tail still reaches the JSON-escaped view" {
    // 13 sites of `abcd` per view: one shared chain would spend all `CANDIDATES` on the `' '` and `+` views first.
    var prompt = try crowdedPrompt(12, "say \"unique_start abcd alpha_continues_here\"\n");
    defer prompt.deinit(testing.allocator);
    const found = (try continuation(true, prompt.items, "say \\\"unique_start abc", 'd')) orelse return error.NoMatch;
    defer found.deinit();
    try testing.expect(found.shadow);
    try testing.expect(found.suffix > 20);
    try testing.expectEqualStrings(" alpha_continues_here\\\"\\n", found.draft);
    try testing.expectEqual(found.draft.len, found.available);
}

test "lookup shadow: copyAvailable sees a disagreeing equal-suffix occurrence in the matched view among many repeats" {
    var prompt = try crowdedPrompt(12, "say \"unique_start abcd alpha\"\nsay \"unique_start abcd beta\"\n");
    defer prompt.deinit(testing.allocator);
    const found = (try continuation(true, prompt.items, "say \\\"unique_start abc", 'd')) orelse return error.NoMatch;
    defer found.deinit();
    try testing.expect(found.shadow);
    // Both continuations agree with the query equally far back and then differ: no copy is safe.
    try testing.expectEqual(@as(usize, 0), found.available);
}

/// Two copies of a line the model is editing; the first continues `50..`, the second (a later duplicate) `60..`.
fn divergentCopies(idx: *Index) !void {
    try idx.extend(&.{ 70, 71, 90, 91, 92, 105, 1, 2, 3, 4, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59 }, ByteCodec{});
    var filler: [20]u32 = undefined;
    for (&filler, 0..) |*t, i| t.* = @intCast(1000 + i);
    try idx.extend(&filler, ByteCodec{});
    try idx.extend(&.{ 100, 101, 102, 103, 104, 105, 1, 2, 3, 4, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69 }, ByteCodec{});
    try idx.extend(&.{ 70, 71, 90, 91, 92, 105, 1, 2, 3 }, ByteCodec{});
}

test "lookup cursor: an unproven cursor does not steer the round after a copy that accepted no draft" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    try divergentCopies(&idx);
    const first = idx.matchBest(4, 4) orelse return error.NoMatch;
    try testing.expectEqual(@as(usize, 10), first.pos);
    idx.lock(first);
    // The round's copy accepted nothing: only `4` committed, and the trunk's own token `60` waits as the next round's query.
    try idx.extend(&.{4}, ByteCodec{});
    try testing.expectEqual(@as(?usize, 10), idx.last_match_end);
    const next = idx.matchBest(60, 4) orelse return error.NoMatch;
    try testing.expect(!next.locked_cursor);
    try testing.expect(!wideCopyOk(next));

    // The same position with a trunk token the cursor's source agrees with stays warm.
    var agree = Index.init(testing.allocator);
    defer agree.deinit();
    try divergentCopies(&agree);
    agree.lock(agree.matchBest(4, 4) orelse return error.NoMatch);
    try agree.extend(&.{4}, ByteCodec{});
    const warm = agree.matchBest(50, 4) orelse return error.NoMatch;
    try testing.expect(warm.locked_cursor);
    try testing.expectEqual(@as(usize, 11), warm.pos);
}

test "drafter lookup: two proposed rows complete a gram only with enough history and a continuation" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    const tail = [_]u32{ 12, 13 };
    try testing.expect(idx.matchTail(&tail, 6) == null);
    for ([_]u32{ 10, 11, 12, 13 }) |id| {
        try idx.extend(&.{id}, TestLines{});
        try testing.expect(idx.matchTail(&tail, 6) == null);
    }
    try idx.extend(&.{ 10, 11 }, TestLines{});
    const m = idx.matchTail(&tail, 6) orelse return error.NoMatch;
    try testing.expectEqual(@as(u32, NGRAM), m.suffix);
    try testing.expectEqualSlices(u32, &.{ 10, 11 }, m.draft);
}

test "burst edit: 8-gram hit locks warm cursor, O(1) direct continuation, and 3-gram/4-gram resync after edit" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();

    // Build a 160-token source file in prompt history: tokens 100..260.
    var file_toks: [160]u32 = undefined;
    for (&file_toks, 0..) |*v, i| v.* = @intCast(100 + i);
    try idx.extend(&file_toks, TestLines{});

    // Generation starts echoing from token 110 (8 tokens: 110..117 -> 7 committed + t1=117).
    // Stock `copyAvailable` requires COPY_SUFFIX=16, so stock declines; BurstEdit hits on 8-gram!
    try idx.extend(&.{ 999, 998, 110, 111, 112, 113, 114, 115, 116 }, TestLines{});
    const m1 = idx.matchBurst(117, 63, 5) orelse return error.NoMatch;
    try testing.expectEqual(BurstTier.long_ngram, m1.tier);
    try testing.expectEqual(@as(u32, 8), m1.match.suffix);
    try testing.expectEqual(@as(usize, 63), m1.available);
    try testing.expectEqual(@as(u32, 118), m1.match.draft[0]);
    idx.lockBurst(m1);

    // Commit t1=117 and 11 accepted drafts (118..128): warm cursor advances to 129 (`pos=29`).
    try idx.extend(&.{ 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128 }, TestLines{});
    // Next token t1=129 hits O(1) cursor_direct!
    const m2 = idx.matchBurst(129, 63, 5) orelse return error.NoMatch;
    try testing.expectEqual(BurstTier.cursor_direct, m2.tier);
    try testing.expect(m2.match.locked_cursor);
    try testing.expectEqual(@as(u32, 130), m2.match.draft[0]);
    try testing.expectEqual(@as(usize, 63), m2.available);
    idx.lockBurst(m2);

    // Now simulate a 5-token edit hunk (`900..904`) that skips 10 tokens in the file (to 140), then 3 matching tokens (140, 141, t1=142).
    try idx.extend(&.{ 129, 900, 901, 902, 903, 904, 140, 141 }, TestLines{});
    const m3 = idx.matchBurst(142, 63, 5) orelse return error.NoMatch;
    try testing.expectEqual(BurstTier.cursor_resync, m3.tier);
    try testing.expect(m3.match.locked_cursor);
    try testing.expectEqual(@as(u32, 143), m3.match.draft[0]);
}

test "burst edit: OpenAI prediction view anchors early, wins over stale prompt, and progresses with cursor" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();

    // Prompt has old content 10..40; prediction has updated content 500..580.
    var prompt_toks: [32]u32 = undefined;
    for (&prompt_toks, 0..) |*v, i| v.* = @intCast(10 + i);
    try idx.extend(&prompt_toks, TestLines{});

    var pred_toks: [80]u32 = undefined;
    for (&pred_toks, 0..) |*v, i| v.* = @intCast(500 + i);
    try idx.initPrediction(&pred_toks, TestLines{});

    // Generation token 1 on a non-empty prompt immediately triggers the 1-token prediction start anchor!
    const m0 = idx.matchBurst(500, 63, 5) orelse return error.NoMatch;
    try testing.expect(m0.from_prediction);
    try testing.expectEqual(BurstTier.prediction, m0.tier);
    try testing.expectEqual(@as(u32, 501), m0.match.draft[0]);

    // After 2 committed tokens from prediction (500, 501) + t1=502 -> 3-gram early latch on prediction!
    try idx.extend(&.{ 500, 501 }, TestLines{});
    const m1 = idx.matchBurst(502, 63, 5) orelse return error.NoMatch;
    try testing.expect(m1.from_prediction);
    try testing.expectEqual(BurstTier.prediction, m1.tier);
    try testing.expectEqual(@as(u32, 503), m1.match.draft[0]);
    idx.lockBurst(m1);

    // Commit 502..517 -> cursor advances cleanly to 518 in prediction view!
    var commit_slice: [16]u32 = undefined;
    for (&commit_slice, 0..) |*v, i| v.* = @intCast(502 + i);
    try idx.extend(&commit_slice, TestLines{});
    const m2 = idx.matchBurst(518, 63, 5) orelse return error.NoMatch;
    try testing.expect(m2.from_prediction);
    try testing.expectEqual(BurstTier.cursor_direct, m2.tier);
    try testing.expectEqual(@as(u32, 519), m2.match.draft[0]);
}

test "burst edit: AIMD BurstController ramps 15 -> 31 -> 63 on resident hardware, trims gently on hunk end, backs off on cold miss" {
    var ctrl: BurstController = .{};
    var dummy_draft: [63]u32 = undefined;
    for (&dummy_draft, 0..) |*v, i| v.* = @intCast(i + 1);
    const bm_direct: BurstMatch = .{
        .match = .{ .draft = &dummy_draft, .suffix = 16, .locked_cursor = true },
        .tier = .cursor_direct,
        .available = 63,
        .from_prediction = false,
    };

    // Resident hardware (e.g. 2x M5 Ultra TP2): bypasses copy_narrow=7 and starts at 15 drafts (16 rows).
    const w1 = ctrl.propose(bm_direct, 63, 5, true, 7);
    try testing.expectEqual(@as(usize, 15), w1);
    ctrl.observe(w1, 15, 63); // 15/15 full hit -> grows to 31
    const w2 = ctrl.propose(bm_direct, 63, 5, true, 7);
    try testing.expectEqual(@as(usize, 31), w2);
    ctrl.observe(w2, 31, 63); // 1st 31/31 (streak=2) holds at 31 to guard short edits
    const w2b = ctrl.propose(bm_direct, 63, 5, true, 7);
    try testing.expectEqual(@as(usize, 31), w2b);
    ctrl.observe(w2b, 31, 63); // 2nd 31/31 (streak=3) -> grows to 63
    const w3 = ctrl.propose(bm_direct, 63, 5, true, 7);
    try testing.expectEqual(@as(usize, 63), w3);

    // Hit hunk boundary with 48/63 (>=75%): gentle trim (52), zero cooldown!
    ctrl.observe(63, 48, 63);
    try testing.expectEqual(@as(u8, 0), ctrl.cooldown);
    try testing.expectEqual(@as(u16, 52), ctrl.window);

    // Cold miss on a non-cursor long_ngram: shrinks window and arms cooldown.
    const bm_ngram: BurstMatch = .{
        .match = .{ .draft = &dummy_draft, .suffix = 8, .locked_cursor = false },
        .tier = .long_ngram,
        .available = 63,
        .from_prediction = false,
    };
    ctrl.observe(11, 1, 63);
    try testing.expectEqual(@as(u8, 1), ctrl.cooldown);
    try testing.expectEqual(@as(usize, 0), ctrl.propose(bm_ngram, 63, 5, true, 7));
    // Next round after cooldown expires can probe again.
    try testing.expect(ctrl.propose(bm_ngram, 63, 5, true, 7) > 5);

    // Streamed (non-resident) hardware stays within narrow=7 until streak >= 2.
    var streamed: BurstController = .{};
    try testing.expectEqual(@as(usize, 7), streamed.propose(bm_direct, 63, 5, false, 7));
    streamed.observe(7, 7, 63);
    streamed.observe(7, 7, 63);
    try testing.expect(streamed.propose(bm_direct, 63, 5, false, 7) > 7);

    // Stale prediction thrash guard: repeated misses lower window below init_window and enforce cooldown.
    var stale: BurstController = .{};
    const bm_pred: BurstMatch = .{
        .match = .{ .draft = &dummy_draft, .suffix = 4, .locked_cursor = true },
        .tier = .prediction,
        .available = 63,
        .from_prediction = true,
    };
    stale.observe(15, 0, 63); // miss_period 1 -> 2, window 15 -> 7, cooldown 1 (bypassed once while miss_period <= 2)
    try testing.expectEqual(@as(usize, 7), stale.propose(bm_pred, 63, 5, true, 7));
    stale.observe(7, 0, 63); // miss_period 2 -> 4, cooldown 2 -> must now pause!
    try testing.expectEqual(@as(usize, 0), stale.propose(bm_pred, 63, 5, true, 7));
}

test "burst edit: unproven prediction lock evicts immediately on 0-accept miss and 1-token prompt anchors prediction" {
    // 1. Unproven prediction match: lockBurst must NOT mark cursor_proven, so a 0-accept miss clears cursor immediately.
    var idx = Index.init(testing.allocator);
    defer idx.deinit();
    var pred_toks: [32]u32 = undefined;
    for (&pred_toks, 0..) |*v, i| v.* = @intCast(500 + i);
    try idx.extend(&.{ 10, 11, 12, 13 }, TestLines{});
    try idx.initPrediction(&pred_toks, TestLines{});

    const m0 = idx.matchBurst(500, 15, 5) orelse return error.NoMatch;
    try testing.expect(m0.from_prediction);
    idx.lockBurst(m0);
    try testing.expect(!idx.cursor_proven);
    try testing.expect(idx.cursor_pending_prove);

    // Commit only t1=500 (0 drafts accepted), then diverging token 999 -> cursor must clear immediately (not pin for 2048).
    try idx.extend(&.{ 500, 999 }, TestLines{});
    try testing.expectEqual(@as(?usize, null), idx.last_match_end);
    try testing.expect(!idx.cursor_proven);

    // 2. 1-token prompt (`q.head.len == 1, q.len() == 2 < 3`) still triggers 1-token prediction start anchor.
    var short_idx = Index.init(testing.allocator);
    defer short_idx.deinit();
    try short_idx.extend(&.{42}, TestLines{});
    try short_idx.initPrediction(&pred_toks, TestLines{});
    const m_short = short_idx.matchBurst(500, 15, 5) orelse return error.NoMatch;
    try testing.expect(m_short.from_prediction);
    try testing.expectEqual(BurstTier.prediction, m_short.tier);
    try testing.expectEqual(@as(u32, 501), m_short.match.draft[0]);
}

test "cross-req suffix view: isolates sentinels, locks warm cursor, and prefers raw history on ties" {
    var idx = Index.init(testing.allocator);
    defer idx.deinit();

    // Two distinct entries separated by CROSS_REQ_SENTINEL.
    var snap: [65]u32 = undefined;
    for (0..32) |i| snap[i] = @intCast(700 + i);
    snap[32] = CROSS_REQ_SENTINEL;
    for (0..32) |i| snap[33 + i] = @intCast(900 + i);

    try idx.extend(&.{ 700, 701, 702, 703, 704, 705, 706 }, TestLines{});
    try idx.initCrossReq(&snap, TestLines{});

    // 8-token match (700..707) locks onto CROSS_REQ_VIEW_ID and stops before CROSS_REQ_SENTINEL.
    const m0 = idx.matchBurst(707, 63, 5) orelse return error.NoMatch;
    try testing.expectEqual(CROSS_REQ_VIEW_ID, m0.match.view);
    try testing.expectEqual(BurstTier.long_ngram, m0.tier);
    try testing.expectEqual(@as(usize, 24), m0.available); // 708..731, never includes sentinel
    for (m0.match.draft) |tok| try testing.expect(tok != CROSS_REQ_SENTINEL);
    idx.lockBurst(m0);

    // Follow verbatim continuation -> O(1) cursor_direct on CROSS_REQ_VIEW_ID.
    try idx.extend(&.{ 707, 708, 709 }, TestLines{});
    const m1 = idx.matchBurst(710, 63, 5) orelse return error.NoMatch;
    try testing.expectEqual(CROSS_REQ_VIEW_ID, m1.match.view);
    try testing.expectEqual(BurstTier.cursor_direct, m1.tier);
    try testing.expectEqual(@as(u32, 711), m1.match.draft[0]);
    try testing.expectEqual(@as(usize, 21), m1.available);

    // Bridge attempt across sentinel (728..731 -> 900) must NOT match 900..903.
    var bridge = Index.init(testing.allocator);
    defer bridge.deinit();
    try bridge.extend(&.{ 728, 729, 730, 731, 900, 901, 902 }, TestLines{});
    try bridge.initCrossReq(&snap, TestLines{});
    try testing.expectEqual(@as(?BurstMatch, null), bridge.matchBurst(903, 63, 5));

    // Tie against raw request history must prefer view 0.
    var tie = Index.init(testing.allocator);
    defer tie.deinit();
    try tie.extend(&.{ 700, 701, 702, 703, 704, 705, 706, 707, 888, 889, 890, 891, 892, 893, 894, 895 }, TestLines{});
    try tie.extend(&.{ 700, 701, 702, 703, 704, 705, 706 }, TestLines{});
    try tie.initCrossReq(&snap, TestLines{});
    const mt = tie.matchBurst(707, 63, 5) orelse return error.NoMatch;
    try testing.expectEqual(@as(u8, 0), mt.match.view);
    try testing.expectEqual(@as(u32, 888), mt.match.draft[0]);
}
