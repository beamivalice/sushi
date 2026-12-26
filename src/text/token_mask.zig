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
//! (`by_first_single` / `by_first_multi` + `second_off` under `allowedBytes`),
//! and inside a string body every quote-free token is admitted without a walk.
//! Probed buckets pack their token bytes contiguously into `probe_bytes` in
//! walk order so probing streams linearly instead of chasing `bytes[id]`.
//! The naive full-vocab walk cost up to a second per generated token on a 248k
//! vocabulary.

const std = @import("std");
const grammar_mod = @import("json_grammar.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const tokenizer_types = @import("tokenizer_types.zig");

pub const Grammar = grammar_mod.Grammar;

/// Plain JSON-string token entry stored in `TokenBytes.string_plain` (SoA).
pub const PlainToken = struct {
    id: u32,
    chars: u32,
};

/// Probed token entry stored in `TokenBytes.string_body_noquote`,
/// `TokenBytes.string_body_quote`, and `TokenBytes.by_first_multi` (SoA),
/// indexing into `TokenBytes.probe_bytes`.
pub const ProbeToken = struct {
    id: u32,
    off: u32,
    len: u32,
};

/// Bounded, thread-safe cache of `string_body_noquote` probe results for tokens that cannot close
/// the string (no `"` in their bytes). Inside a string body their acceptance is a pure function
/// of `room`: the lexer state is content with no escape in flight, the schema only contributes
/// `maxLength` (already folded into `room`; `minLength` bites only on a closing quote), so the
/// key is `room` alone and requests with different schemas share entries. Unbounded strings
/// (`room == maxInt(u32)`) are an ordinary key. A hit skips those probes. Tokens carrying a quote
/// (`string_body_quote`) depend on the enclosing frame and are always probed.
///
/// Direct-mapped by `room`: a colliding room evicts the old entry, so the cache never wedges. One
/// `TokenBytes` is shared by every connection thread, so each slot is guarded lock-free: readers
/// pin a published slot, and a filler may only claim a slot nobody has pinned.
pub const StringBodyCache = struct {
    pub const slots = 16;
    pub const Slot = struct {
        /// 0 empty, 1 filling, 2 ready.
        state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
        /// Readers (and a fresh filler) currently using `bits`; a slot is only rewritten at 0.
        pins: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        /// The room the bits describe, plus one (0 is never a key).
        key_room: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        /// One bit per `string_body_noquote` entry, in table order.
        bits: []u64 = &.{},
    };

    /// Pinned bits; `release` must be called once the caller is done reading them.
    pub const Hit = struct {
        bits: []const u64,
        slot: *Slot,

        pub fn release(self: Hit) void {
            _ = self.slot.pins.fetchSub(1, .release);
        }
    };

    slots_buf: [slots]Slot = @splat(Slot{}),

    fn slotFor(self: *StringBodyCache, room: u32) *Slot {
        return &self.slots_buf[room % slots];
    }

    /// The published bits for `room`, pinned, when its slot holds them.
    pub fn lookup(self: *StringBodyCache, room: u32) ?Hit {
        const want: u64 = @as(u64, room) + 1;
        const slot = self.slotFor(room);
        if (slot.state.load(.acquire) != 2 or slot.key_room.load(.monotonic) != want) return null;
        // Pin first, then re-check: a filler claims (state := 1) before it reads `pins`, so
        // either it sees this pin and backs off, or this load sees the claim and misses.
        _ = slot.pins.fetchAdd(1, .seq_cst);
        if (slot.state.load(.seq_cst) == 2 and slot.key_room.load(.monotonic) == want) {
            return .{ .bits = slot.bits, .slot = slot };
        }
        _ = slot.pins.fetchSub(1, .release);
        return null;
    }

    /// Claims `room`'s slot (evicting its old entry; null when another thread is filling it or
    /// still reads it) and fills it with `probeToken(grammar, snap, bytes) == true` for every
    /// `string_body_noquote` entry. The returned bits are pinned like a `lookup` hit.
    pub fn fill(
        self: *StringBodyCache,
        room: u32,
        noquote_offs: []const u32,
        noquote_lens: []const u32,
        probe_bytes: []const u8,
        grammar: *Grammar,
        snap: *const Grammar.Snapshot,
        probed: *u32,
    ) ?Hit {
        const want: u64 = @as(u64, room) + 1;
        const slot = self.slotFor(room);
        const prior = slot.state.load(.acquire);
        if (prior == 1) return null;
        if (slot.state.cmpxchgStrong(prior, 1, .seq_cst, .monotonic) != null) return null;
        if (slot.pins.load(.seq_cst) != 0) {
            // A reader still holds the old entry (`prior` was 2); leave it published.
            slot.state.store(prior, .release);
            return null;
        }
        slot.key_room.store(0, .monotonic);
        @memset(slot.bits, 0);
        for (noquote_offs, noquote_lens, 0..) |off, len, k| {
            probed.* += 1;
            if (probeToken(grammar, snap, probe_bytes[off..][0..len])) {
                slot.bits[k >> 6] |= @as(u64, 1) << @intCast(k & 63);
            }
        }
        slot.key_room.store(want, .monotonic);
        // Atomic RMW (not store) so a concurrent speculative `lookup` that bumped `pins`
        // while `state == 1` is never clobbered before its rollback `fetchSub`.
        _ = slot.pins.fetchAdd(1, .acq_rel);
        slot.state.store(2, .release);
        return .{ .bits = slot.bits, .slot = slot };
    }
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
    /// Contiguous decoded bytes for all probed tokens: `string_body_noquote`,
    /// `string_body_quote`, followed by each `by_first_multi[b]` bucket in `(b, c)` order
    /// (2-byte entries before 3+-byte entries within each `(b, c)` run).
    probe_bytes: []const u8,
    /// Single-byte probe-able token ids (non-null, not EOS) grouped by first byte.
    by_first_single: [256][]const u32,
    /// Multi-byte probe-able tokens grouped by first byte and ordered by second
    /// byte, stored in a SoA layout indexing into `probe_bytes`.
    by_first_multi: [256]std.MultiArrayList(ProbeToken).Slice,
    /// `by_first_multi[b]` slice `second_off[b][c]..second_off[b][c + 1]` is the
    /// run of multi-byte tokens with second byte `c` inside bucket `b`.
    second_off: [256][SECOND_BYTES + 1]u32,
    /// Partition point inside each `(b, c)` run:
    /// `[second_off[b][c]..second_two_end[b][c])` holds all `len == 2` tokens (branchless admit);
    /// `[second_two_end[b][c]..second_off[b][c + 1])` holds all `len >= 3` tokens (probed from `bc_snap`).
    second_two_end: [256][SECOND_BYTES]u32,
    /// Probe-able tokens legal anywhere in a JSON string body: valid complete
    /// UTF-8 with no quote, backslash, or control byte, sorted ascending by
    /// `chars` in a SoA layout with precomputed UTF-8 character counts.
    string_plain: std.MultiArrayList(PlainToken).Slice,
    /// Prefix counts into `string_plain` (length `max_plain_chars + 1`):
    /// `plain_chars_off[r]` is the number of plain tokens with `chars <= r`.
    plain_chars_off: []const u32,
    /// Precomputed `[bytes.len]bool` mask with `true` iff `id` is in `string_plain`,
    /// enabling a single `@memcpy` on unbounded string-body steps.
    string_plain_mask: []const bool,
    /// Maximum `chars` across all entries in `string_plain` (0 when empty).
    max_plain_chars: u32,
    /// Quote-free non-plain probe-able tokens that can legally begin inside a JSON string
    /// body (cached in `string_body_cache` by `room`), indexing into `probe_bytes`.
    string_body_noquote: std.MultiArrayList(ProbeToken).Slice,
    /// Quote-bearing non-plain probe-able tokens that can legally begin inside a JSON string
    /// body (always probed because a closing `"` depends on the enclosing frame).
    string_body_quote: std.MultiArrayList(ProbeToken).Slice,
    /// Bounded cache of the `string_body_noquote` probe results, keyed by `room`.
    /// Held through a pointer so a `*const TokenBytes` can still record a freshly probed set.
    string_body_cache: *StringBodyCache,
    arena: std.heap.ArenaAllocator,

    /// Index `bytes` (which must live in `arena`) directly into `out`; takes ownership of the arena.
    /// Reuses `out.second_off`, `out.second_two_end`, and `out.by_first_multi` in place so callers
    /// writing into heap storage (`BoxedTokenBytes`) avoid MiB-scale stack frames on connection threads.
    pub fn initInto(out: *TokenBytes, arena: std.heap.ArenaAllocator, bytes: []const ?[]const u8, eos_id: ?u32) BuildError!void {
        out.bytes = bytes;
        out.eos_id = eos_id;
        out.probe_bytes = &.{};
        @memset(&out.by_first_single, &.{});
        @memset(&out.by_first_multi, .empty);
        @memset(std.mem.asBytes(&out.second_off), 0);
        @memset(std.mem.asBytes(&out.second_two_end), 0);
        out.string_plain = .empty;
        out.plain_chars_off = &.{};
        out.string_plain_mask = &.{};
        out.max_plain_chars = 0;
        out.string_body_noquote = .empty;
        out.string_body_quote = .empty;
        out.string_body_cache = undefined;
        out.arena = arena;
        errdefer out.arena.deinit();
        const a = out.arena.allocator();

        var single_counts: [256]u32 = @splat(0);
        var small_char_counts: [256]u32 = @splat(0);
        var n_plain: usize = 0;
        var n_body_noquote: usize = 0;
        var n_body_quote: usize = 0;
        var max_plain_chars: u32 = 0;
        var total_probe_bytes: u64 = 0;
        for (bytes, 0..) |maybe, id| {
            const b = probeable(maybe, id, eos_id) orelse continue;
            if (b.len == 1) {
                single_counts[b[0]] += 1;
            } else {
                out.second_off[b[0]][@as(usize, b[1]) + 1] += 1;
                if (b.len == 2) out.second_two_end[b[0]][b[1]] += 1;
                total_probe_bytes += b.len;
            }
            if (isStringPlain(b)) {
                const chars: u32 = @intCast(charCount(b));
                std.debug.assert(chars > 0);
                n_plain += 1;
                if (chars > max_plain_chars) max_plain_chars = chars;
                if (chars < small_char_counts.len) small_char_counts[chars] += 1;
            } else if (canStartInStringBody(b)) {
                if (std.mem.indexOfScalar(u8, b, '"') != null) {
                    n_body_quote += 1;
                } else {
                    n_body_noquote += 1;
                }
                total_probe_bytes += b.len;
            }
        }
        const total_probe_len = std.math.cast(u32, total_probe_bytes) orelse return error.OutOfMemory;

        for (0..256) |b| {
            var acc: u32 = 0;
            for (0..SECOND_BYTES) |c| {
                const cnt = out.second_off[b][c + 1];
                const two_cnt = out.second_two_end[b][c];
                out.second_off[b][c] = acc;
                out.second_two_end[b][c] = acc + two_cnt;
                acc += cnt;
            }
            out.second_off[b][SECOND_BYTES] = acc;
        }

        const plain_chars_off = try a.alloc(u32, @as(usize, max_plain_chars) + 1);
        if (max_plain_chars < small_char_counts.len) {
            var acc: u32 = 0;
            for (0..@as(usize, max_plain_chars) + 1) |c| {
                plain_chars_off[c] = acc;
                acc += small_char_counts[c];
            }
        } else {
            @memset(plain_chars_off, 0);
            for (bytes, 0..) |maybe, id| {
                const b = probeable(maybe, id, eos_id) orelse continue;
                if (isStringPlain(b)) plain_chars_off[charCount(b)] += 1;
            }
            var acc: u32 = 0;
            for (plain_chars_off) |*slot| {
                const cnt = slot.*;
                slot.* = acc;
                acc += cnt;
            }
        }

        const plain_mask = try a.alloc(bool, bytes.len);
        @memset(plain_mask, false);

        const probe_buf = try a.alloc(u8, total_probe_len);
        var single_buckets: [256][]u32 = undefined;
        for (&single_buckets, single_counts) |*bucket, n| bucket.* = try a.alloc(u32, n);

        for (0..256) |b| {
            const multi_len = out.second_off[b][SECOND_BYTES];
            if (multi_len > 0) {
                var list: std.MultiArrayList(ProbeToken) = .empty;
                try list.setCapacity(a, multi_len);
                list.len = multi_len;
                out.by_first_multi[b] = list.slice();
            }
        }

        var plain: std.MultiArrayList(PlainToken) = .empty;
        if (n_plain > 0) {
            try plain.setCapacity(a, n_plain);
            plain.len = n_plain;
        }
        const plain_ids = plain.items(.id);
        const plain_chars = plain.items(.chars);

        var body_noquote: std.MultiArrayList(ProbeToken) = .empty;
        if (n_body_noquote > 0) try body_noquote.setCapacity(a, n_body_noquote);
        var body_quote: std.MultiArrayList(ProbeToken) = .empty;
        if (n_body_quote > 0) try body_quote.setCapacity(a, n_body_quote);

        // Reuse `single_counts` as the write cursor for `single_buckets`, and advance
        // `out.second_off[b][c]` (S_c -> M_c) and `out.second_two_end[b][c]` (M_c -> S_{c+1})
        // in place as write cursors, then restore both tables in one linear pass below.
        @memset(&single_counts, 0);

        for (bytes, 0..) |maybe, id| {
            const b = probeable(maybe, id, eos_id) orelse continue;
            const id32 = std.math.cast(u32, id) orelse return error.OutOfMemory;
            if (b.len == 1) {
                const first_byte = b[0];
                single_buckets[first_byte][single_counts[first_byte]] = id32;
                single_counts[first_byte] += 1;
            } else {
                const first_byte = b[0];
                const second_byte = b[1];
                const pos = if (b.len == 2) blk: {
                    const p = out.second_off[first_byte][second_byte];
                    out.second_off[first_byte][second_byte] = p + 1;
                    break :blk p;
                } else blk: {
                    const p = out.second_two_end[first_byte][second_byte];
                    out.second_two_end[first_byte][second_byte] = p + 1;
                    break :blk p;
                };
                out.by_first_multi[first_byte].items(.id)[pos] = id32;
            }
            if (isStringPlain(b)) {
                const chars: u32 = @intCast(charCount(b));
                const pos = plain_chars_off[chars];
                plain_chars_off[chars] = pos + 1;
                plain_ids[pos] = id32;
                plain_chars[pos] = chars;
                plain_mask[id] = true;
            } else if (canStartInStringBody(b)) {
                if (std.mem.indexOfScalar(u8, b, '"') != null) {
                    body_quote.appendAssumeCapacity(.{ .id = id32, .off = 0, .len = @intCast(b.len) });
                } else {
                    body_noquote.appendAssumeCapacity(.{ .id = id32, .off = 0, .len = @intCast(b.len) });
                }
            }
        }
        std.debug.assert(plain_chars_off[max_plain_chars] == n_plain);

        // Restore `out.second_off[b][c] = S_c` and `out.second_two_end[b][c] = M_c` in place:
        // after the fill loop, `out.second_off[b][c] == M_c` and `out.second_two_end[b][c] == S_{c+1}`.
        for (0..256) |b| {
            var prev_end: u32 = 0;
            for (0..SECOND_BYTES) |c| {
                const two_end = out.second_off[b][c];
                const run_end = out.second_two_end[b][c];
                out.second_off[b][c] = prev_end;
                out.second_two_end[b][c] = two_end;
                prev_end = run_end;
            }
            std.debug.assert(out.second_off[b][SECOND_BYTES] == prev_end);
        }

        // Pack probe_bytes contiguously in exact walk order:
        // 1) string_body_noquote, 2) string_body_quote, 3) by_first_multi[0..256].
        var probe_cursor: u32 = 0;
        for (body_noquote.items(.id), body_noquote.items(.off), body_noquote.items(.len)) |id, *off, *len| {
            const tok = bytes[id].?;
            const tok_len: u32 = @intCast(tok.len);
            @memcpy(probe_buf[probe_cursor..][0..tok.len], tok);
            off.* = probe_cursor;
            len.* = tok_len;
            probe_cursor += tok_len;
        }
        for (body_quote.items(.id), body_quote.items(.off), body_quote.items(.len)) |id, *off, *len| {
            const tok = bytes[id].?;
            const tok_len: u32 = @intCast(tok.len);
            @memcpy(probe_buf[probe_cursor..][0..tok.len], tok);
            off.* = probe_cursor;
            len.* = tok_len;
            probe_cursor += tok_len;
        }
        for (0..256) |b| {
            out.by_first_single[b] = single_buckets[b];
            const slice = out.by_first_multi[b];
            const ids = slice.items(.id);
            const offs = slice.items(.off);
            const lens = slice.items(.len);
            for (ids, offs, lens) |id, *off, *len| {
                const tok = bytes[id].?;
                const tok_len: u32 = @intCast(tok.len);
                @memcpy(probe_buf[probe_cursor..][0..tok.len], tok);
                off.* = probe_cursor;
                len.* = tok_len;
                probe_cursor += tok_len;
            }
        }
        std.debug.assert(probe_cursor == total_probe_len);

        out.probe_bytes = probe_buf;
        out.string_plain = plain.slice();
        out.plain_chars_off = plain_chars_off;
        out.string_plain_mask = plain_mask;
        out.max_plain_chars = max_plain_chars;
        out.string_body_noquote = body_noquote.slice();
        out.string_body_quote = body_quote.slice();
        const cache = try a.create(StringBodyCache);
        // `create` leaves the memory undefined: the slots must start empty (state 0), not as stack garbage.
        cache.* = .{};
        const bits_len = (n_body_noquote + 63) / 64;
        if (bits_len > 0) {
            for (&cache.slots_buf) |*slot| slot.bits = try a.alloc(u64, bits_len);
        }
        out.string_body_cache = cache;
    }

    /// Index `bytes` (which must live in `arena`); takes ownership of the arena.
    pub fn init(arena: std.heap.ArenaAllocator, bytes: []const ?[]const u8, eos_id: ?u32) BuildError!TokenBytes {
        var self: TokenBytes = undefined;
        try initInto(&self, arena, bytes, eos_id);
        return self;
    }

    pub fn deinit(self: *TokenBytes) void {
        self.arena.deinit();
    }
};

/// Number of distinct second-byte values for multi-byte tokens (`0..255`).
const SECOND_BYTES = 256;

fn probeable(maybe: ?[]const u8, id: usize, eos_id: ?u32) ?[]const u8 {
    const b = maybe orelse return null;
    if (b.len == 0 or (eos_id != null and id == eos_id.?)) return null;
    return b;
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

/// True iff `b` could ever be accepted starting from a `Grammar.stringBodyRoom()`
/// state (`in_string`, `phase == .content`, `utf8_cont == 0`, `!high`).
/// Simulates the JSON string lexer with unbounded length (`min=0, max=null`) up to
/// the first closing `"`: drops only tokens with raw `< 0x20`, invalid UTF-8
/// sequences, or invalid `\`-escapes/surrogates before `"`, while keeping tokens
/// that end mid-escape or in truncated valid multi-byte UTF-8 lead bytes `0xC2..0xF4`.
fn canStartInStringBody(b: []const u8) bool {
    const Phase = enum { content, after_backslash, unicode_hex };
    var phase: Phase = .content;
    var utf8_cont: u2 = 0;
    var utf8_lo: u8 = 0x80;
    var utf8_hi: u8 = 0xBF;
    var hex_left: u3 = 0;
    var unit: u16 = 0;
    var high = false;

    for (b) |byte| {
        switch (phase) {
            .content => {
                if (utf8_cont > 0) {
                    if (high or byte < utf8_lo or byte > utf8_hi) return false;
                    utf8_cont -= 1;
                    utf8_lo = 0x80;
                    utf8_hi = 0xBF;
                    continue;
                }
                if (byte == '"') return !high;
                if (byte == '\\') {
                    phase = .after_backslash;
                    continue;
                }
                if (high) return false;
                switch (byte) {
                    0x20...0x7F => {},
                    0xC2...0xDF => {
                        utf8_cont = 1;
                        utf8_lo = 0x80;
                        utf8_hi = 0xBF;
                    },
                    0xE0 => {
                        utf8_cont = 2;
                        utf8_lo = 0xA0;
                        utf8_hi = 0xBF;
                    },
                    0xE1...0xEC, 0xEE...0xEF => {
                        utf8_cont = 2;
                        utf8_lo = 0x80;
                        utf8_hi = 0xBF;
                    },
                    0xED => {
                        utf8_cont = 2;
                        utf8_lo = 0x80;
                        utf8_hi = 0x9F;
                    },
                    0xF0 => {
                        utf8_cont = 3;
                        utf8_lo = 0x90;
                        utf8_hi = 0xBF;
                    },
                    0xF1...0xF3 => {
                        utf8_cont = 3;
                        utf8_lo = 0x80;
                        utf8_hi = 0xBF;
                    },
                    0xF4 => {
                        utf8_cont = 3;
                        utf8_lo = 0x80;
                        utf8_hi = 0x8F;
                    },
                    else => return false,
                }
            },
            .after_backslash => {
                if (byte == 'u') {
                    phase = .unicode_hex;
                    hex_left = 4;
                    unit = 0;
                    continue;
                }
                switch (byte) {
                    '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                        if (high) return false;
                        phase = .content;
                    },
                    else => return false,
                }
            },
            .unicode_hex => {
                const d: u16 = switch (byte) {
                    '0'...'9' => byte - '0',
                    'a'...'f' => byte - 'a' + 10,
                    'A'...'F' => byte - 'A' + 10,
                    else => return false,
                };
                unit = (unit << 4) | d;
                const known: u3 = 5 - hex_left;
                const shift: u5 = @intCast(4 * (4 - @as(u32, known)));
                const first = @as(u32, unit) << shift;
                const last = first + ((@as(u32, 1) << shift) - 1);
                const ok = if (high)
                    (first <= 0xDFFF and last >= 0xDC00)
                else
                    (first <= 0xDBFF or last >= 0xE000);
                if (!ok) return false;
                hex_left -= 1;
                if (hex_left == 0) {
                    if (high and unit >= 0xDC00 and unit <= 0xDFFF) {
                        high = false;
                    } else {
                        high = (unit >= 0xD800 and unit <= 0xDBFF);
                    }
                    phase = .content;
                }
            },
        }
    }
    return true;
}

pub const BuildError = error{OutOfMemory};

/// Precompute the byte sequence for every token id in `tokenizer` directly into `out`.
///
/// This reverses the GPT-2 byte→unicode mapping. Special tokens
/// (BOS/EOS/PAD/chat-template tags) decode to `null`.
pub fn buildInto(out: *TokenBytes, gpa: std.mem.Allocator, tokenizer: *const Tokenizer) BuildError!void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    var arena_owned = true;
    errdefer if (arena_owned) arena.deinit();
    const a = arena.allocator();

    if (tokenizer.tekken) |*tk| {
        const bytes = try a.alloc(?[]const u8, tk.tokens.len);
        @memset(bytes, null);
        for (tk.control.len..tk.tokens.len) |i| {
            bytes[i] = try a.dupe(u8, tk.tokens[i]);
        }
        arena_owned = false;
        return TokenBytes.initInto(out, arena, bytes, tokenizer.eos_id);
    }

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
    return TokenBytes.initInto(out, arena, bytes, tokenizer.eos_id);
}

/// Precompute the byte sequence for every token id in `tokenizer`.
pub fn build(gpa: std.mem.Allocator, tokenizer: *const Tokenizer) BuildError!TokenBytes {
    var self: TokenBytes = undefined;
    try buildInto(&self, gpa, tokenizer);
    return self;
}

fn decodeSingle(arena: std.mem.Allocator, tokenizer: *const Tokenizer, id: u32) ![]const u8 {
    const ids: [1]u32 = .{id};
    // The tokenizer's existing decode reverses the byte-level unicode→byte mapping.
    return try tokenizer.decode(arena, &ids);
}

pub const MaskResult = tokenizer_types.MaskResult;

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
) MaskResult {
    std.debug.assert(mask.len >= token_bytes.bytes.len);
    const active = mask[0..token_bytes.bytes.len];

    if (grammar.isDead()) {
        @memset(active, true);
        return .{ .allowed = @intCast(active.len), .probed = 0 };
    }

    // Outer snapshot in pre-allocated slot 0 — zero heap allocations, 100% infallible.
    var snap: Grammar.Snapshot = undefined;
    grammar.snapshotIntoSlot(0, &snap);

    var count: u32 = 0;
    var probed: u32 = 0;
    if (grammar.stringBodyRoom()) |room| {
        const ids = token_bytes.string_plain.items(.id);
        if (room >= token_bytes.max_plain_chars) {
            @memcpy(active, token_bytes.string_plain_mask);
            count = @intCast(ids.len);
        } else {
            @memset(active, false);
            if (room > 0) {
                const limit = token_bytes.plain_chars_off[room];
                for (ids[0..limit]) |id| active[id] = true;
                count = limit;
            }
        }
        const noquote_ids = token_bytes.string_body_noquote.items(.id);
        const noquote_offs = token_bytes.string_body_noquote.items(.off);
        const noquote_lens = token_bytes.string_body_noquote.items(.len);
        // Quote-free tokens' acceptance is a pure function of `(room, token table)`: on cache
        // hit, iterate only set bits via `@ctz` in O(popcount). Quote-bearing tokens always probe.
        const hit = token_bytes.string_body_cache.lookup(room) orelse token_bytes.string_body_cache.fill(
            room,
            noquote_offs,
            noquote_lens,
            token_bytes.probe_bytes,
            grammar,
            &snap,
            &probed,
        );
        defer if (hit) |h| h.release();
        if (hit) |h| {
            for (h.bits, 0..) |word, wi| {
                var w = word;
                const base = wi << 6;
                while (w != 0) : (w &= w - 1) {
                    active[noquote_ids[base | @ctz(w)]] = true;
                    count += 1;
                }
            }
        } else {
            for (noquote_ids, noquote_offs, noquote_lens) |id, off, len| {
                probed += 1;
                if (probeToken(grammar, &snap, token_bytes.probe_bytes[off..][0..len])) {
                    active[id] = true;
                    count += 1;
                }
            }
        }
        const quote_ids = token_bytes.string_body_quote.items(.id);
        const quote_offs = token_bytes.string_body_quote.items(.off);
        const quote_lens = token_bytes.string_body_quote.items(.len);
        for (quote_ids, quote_offs, quote_lens) |id, off, len| {
            probed += 1;
            if (probeToken(grammar, &snap, token_bytes.probe_bytes[off..][0..len])) {
                active[id] = true;
                count += 1;
            }
        }
    } else {
        @memset(active, false);
        // Two-level trie walk over set bits (`@ctz`): single-byte and partitioned 2-byte
        // tokens (`[lo..two_end)`) are admitted branchlessly; 3+-byte tokens (`[two_end..hi)`)
        // take `bc_snap` once outside the inner loop and probe only `tok[2..]`.
        const first = grammar.allowedBytes();
        var b_snap: Grammar.Snapshot = undefined;
        var bc_snap: Grammar.Snapshot = undefined;
        for (0..4) |w1| {
            var bits1 = first.bits[w1];
            while (bits1 != 0) : (bits1 &= bits1 - 1) {
                const b: usize = (w1 << 6) | @ctz(bits1);
                const singles = token_bytes.by_first_single[b];
                for (singles) |id| active[id] = true;
                count += @intCast(singles.len);
                const multi = token_bytes.by_first_multi[b];
                if (multi.len == 0) continue;
                grammar.restoreFromPtr(&snap);
                _ = grammar.acceptByteFast(@intCast(b));
                grammar.snapshotIntoSlot(1, &b_snap);
                const second = grammar.allowedBytes();
                const ids = multi.items(.id);
                const offs = multi.items(.off);
                const lens = multi.items(.len);
                const sec_off = token_bytes.second_off[b];
                const sec_two_end = token_bytes.second_two_end[b];
                for (0..4) |w2| {
                    var bits2 = second.bits[w2];
                    while (bits2 != 0) : (bits2 &= bits2 - 1) {
                        const c: usize = (w2 << 6) | @ctz(bits2);
                        const lo = sec_off[c];
                        const hi = sec_off[c + 1];
                        if (lo == hi) continue;
                        const two_end = sec_two_end[c];
                        for (ids[lo..two_end]) |id| active[id] = true;
                        count += two_end - lo;
                        if (two_end < hi) {
                            grammar.restoreFromPtr(&b_snap);
                            _ = grammar.acceptByteFast(@intCast(c));
                            grammar.snapshotIntoSlot(2, &bc_snap);
                            for (ids[two_end..hi], offs[two_end..hi], lens[two_end..hi]) |id, off, len| {
                                probed += 1;
                                if (probeToken(grammar, &bc_snap, token_bytes.probe_bytes[off + 2 ..][0 .. len - 2])) {
                                    active[id] = true;
                                    count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    grammar.restoreFromPtr(&snap);

    // Set EOS *after* `@memcpy(active, string_plain_mask)` / `@memset` and state restore.
    if (token_bytes.eos_id) |eos| {
        if (eos < active.len and grammar.isComplete()) {
            active[eos] = true;
            count += 1;
        }
    }

    return .{ .allowed = count, .probed = probed };
}

/// Marks `mask[ids[k]] = chars[k] <= room` and returns the count of allowed tokens.
/// Branchless `@Vector(4, u32)` compare with vector-lane accumulation avoids branch
/// mispredictions across arbitrary `room` distributions while keeping per-token scatter flat.
fn applyPlainCharBound(mask: []bool, ids: []const u32, chars: []const u32, room: u32) u32 {
    std.debug.assert(ids.len == chars.len);
    var i: usize = 0;
    const V4 = @Vector(4, u32);
    const room_v: V4 = @splat(room);
    const ones: V4 = @splat(1);
    const zeros: V4 = @splat(0);
    var acc: V4 = zeros;
    while (i + 4 <= chars.len) : (i += 4) {
        const ch: V4 = chars[i..][0..4].*;
        const ok = ch <= room_v;
        mask[ids[i]] = ok[0];
        mask[ids[i + 1]] = ok[1];
        mask[ids[i + 2]] = ok[2];
        mask[ids[i + 3]] = ok[3];
        acc += @select(u32, ok, ones, zeros);
    }
    var count: u32 = @reduce(.Add, acc);
    while (i < chars.len) : (i += 1) {
        const ok = chars[i] <= room;
        mask[ids[i]] = ok;
        count += @intFromBool(ok);
    }
    return count;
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

inline fn probeToken(grammar: *Grammar, snap: *const Grammar.Snapshot, bytes: []const u8) bool {
    grammar.restoreFromPtr(snap);
    for (bytes) |b| {
        if (!grammar.acceptByteFast(b)) return false;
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
    const count = (buildMask(&g, &tb, &mask)).allowed;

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

    _ = g.acceptByte('t');
    _ = g.acceptByte('r');
    _ = g.acceptByte('u');
    _ = g.acceptByte('e');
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
    _ = buildMask(&g, &tb, &mask);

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
    _ = g.acceptByte('{');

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
    _ = buildMask(&g, &tb, &mask);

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
    const count = (buildMask(&g, &tb, &mask)).allowed;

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
        grammar.restoreFrom(snap);
        var ok = true;
        for (bytes) |b| {
            if (!grammar.acceptByteFast(b)) {
                ok = false;
                break;
            }
        }
        mask[id] = ok;
    }
    grammar.restoreFrom(snap);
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
        _ = buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        for (fast, brute, 0..) |f, b, id| {
            if (f != b) {
                std.debug.print("mismatch at doc[{d}] token {d} {s}: fast={} brute={}\n", .{ i, id, vocab[id].?, f, b });
                return error.MaskMismatch;
            }
        }
        try testing.expect(g.acceptByte(byte));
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
    var r = buildMask(&g, &tb, mask);
    try testing.expect(r.probed < 64);
    // String body: the quote-free majority is admitted without a walk.
    for ("{\"name\":\"he") |b| try testing.expect(g.acceptByte(b));
    r = buildMask(&g, &tb, mask);
    try testing.expect(r.probed <= tb.string_body_noquote.len + tb.string_body_quote.len);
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
        _ = buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, brute, fast);
        if (i == 1) try testing.expect(fast[nihon.?]);
        try testing.expect(g.acceptByte(byte));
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

    try testing.expect(g.acceptByte('"'));
    var mask: [5]bool = undefined;
    var brute: [5]bool = undefined;
    _ = buildMask(&g, &tb, &mask);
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
            if (probeToken(grammar, &snap, b)) {
                mask[id] = true;
                allowed += 1;
            }
        }
    }
    grammar.restoreFrom(snap);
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
        try testing.expect(g.acceptByte('"'));
        try testing.expectEqual(@as(?u32, std.math.maxInt(u32)), g.stringBodyRoom());

        const res = buildMask(&g, &tb, fast);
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
        try testing.expect(g.acceptByte('"'));

        // Walk room from max_len down to 0 by feeding single ASCII characters.
        var step: u32 = 0;
        while (step <= max_len) : (step += 1) {
            const room = g.stringBodyRoom().?;
            try testing.expectEqual(max_len - step, room);

            const res = buildMask(&g, &tb, fast);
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
                try testing.expect(g.acceptByte('x'));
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
        try testing.expect(g.acceptByte('"'));

        const res = buildMask(&g, &tb, &fast);
        const naive_allowed = try naiveStringBodyMask(&g, &tb, &naive);
        try bruteMask(&g, &tb, &brute);
        try testing.expectEqualSlices(bool, &naive, &fast);
        try testing.expectEqualSlices(bool, &brute, &fast);
        try testing.expectEqual(naive_allowed, res.allowed);
    }
}

fn verifyProbeSoAInvariants(tb: *const TokenBytes) !void {
    var expected_probeable: usize = 0;
    var expected_body_other: usize = 0;
    for (tb.bytes, 0..) |maybe, id| {
        const tok = probeable(maybe, id, tb.eos_id) orelse continue;
        expected_probeable += 1;
        if (!isStringPlain(tok) and canStartInStringBody(tok)) expected_body_other += 1;
    }

    var cursor: u32 = 0;

    // 1. string_body_noquote then string_body_quote occupy the front of `probe_bytes` sequentially.
    const nq_ids = tb.string_body_noquote.items(.id);
    const nq_offs = tb.string_body_noquote.items(.off);
    const nq_lens = tb.string_body_noquote.items(.len);
    const q_ids = tb.string_body_quote.items(.id);
    const q_offs = tb.string_body_quote.items(.off);
    const q_lens = tb.string_body_quote.items(.len);
    try testing.expectEqual(expected_body_other, tb.string_body_noquote.len + tb.string_body_quote.len);
    for (nq_ids, nq_offs, nq_lens) |id, off, len| {
        const tok = tb.bytes[id].?;
        try testing.expect(!isStringPlain(tok));
        try testing.expect(canStartInStringBody(tok));
        try testing.expect(std.mem.indexOfScalar(u8, tok, '"') == null);
        try testing.expectEqual(cursor, off);
        try testing.expectEqual(@as(u32, @intCast(tok.len)), len);
        try testing.expectEqualSlices(u8, tok, tb.probe_bytes[off..][0..len]);
        cursor += len;
    }
    for (q_ids, q_offs, q_lens) |id, off, len| {
        const tok = tb.bytes[id].?;
        try testing.expect(!isStringPlain(tok));
        try testing.expect(canStartInStringBody(tok));
        try testing.expect(std.mem.indexOfScalar(u8, tok, '"') != null);
        try testing.expectEqual(cursor, off);
        try testing.expectEqual(@as(u32, @intCast(tok.len)), len);
        try testing.expectEqualSlices(u8, tok, tb.probe_bytes[off..][0..len]);
        cursor += len;
    }

    // 1b. string_plain is sorted ascending by `chars`, and `plain_chars_off` / `string_plain_mask` agree.
    const plain_ids = tb.string_plain.items(.id);
    const plain_chars = tb.string_plain.items(.chars);
    var prev_chars: u32 = 0;
    for (plain_ids, plain_chars) |id, ch| {
        try testing.expect(ch >= prev_chars);
        try testing.expect(tb.string_plain_mask[id]);
        prev_chars = ch;
    }
    try testing.expectEqual(@as(usize, tb.max_plain_chars) + 1, tb.plain_chars_off.len);
    try testing.expectEqual(@as(u32, 0), tb.plain_chars_off[0]);
    try testing.expectEqual(@as(u32, @intCast(tb.string_plain.len)), tb.plain_chars_off[tb.max_plain_chars]);
    for (0..tb.plain_chars_off.len) |r| {
        const limit = tb.plain_chars_off[r];
        for (plain_chars[0..limit]) |ch| try testing.expect(ch <= r);
        for (plain_chars[limit..]) |ch| try testing.expect(ch > r);
    }
    try testing.expectEqual(tb.bytes.len, tb.string_plain_mask.len);
    var mask_true_count: usize = 0;
    for (tb.string_plain_mask) |v| mask_true_count += @intFromBool(v);
    try testing.expectEqual(tb.string_plain.len, mask_true_count);

    // 2. by_first_single and by_first_multi (in `(b, c)` walk order).
    var bucket_total: usize = 0;
    for (0..256) |b| {
        for (tb.by_first_single[b]) |id| {
            const tok = tb.bytes[id].?;
            try testing.expectEqual(@as(usize, 1), tok.len);
            try testing.expectEqual(@as(u8, @intCast(b)), tok[0]);
            bucket_total += 1;
        }
        const multi = tb.by_first_multi[b];
        const offs_table = tb.second_off[b];
        const two_ends = tb.second_two_end[b];
        try testing.expectEqual(@as(u32, 0), offs_table[0]);
        try testing.expectEqual(@as(u32, @intCast(multi.len)), offs_table[SECOND_BYTES]);
        const ids = multi.items(.id);
        const offs = multi.items(.off);
        const lens = multi.items(.len);
        try testing.expectEqual(multi.len, ids.len);
        try testing.expectEqual(multi.len, offs.len);
        try testing.expectEqual(multi.len, lens.len);
        for (0..SECOND_BYTES) |c| {
            const lo = offs_table[c];
            const two_end = two_ends[c];
            const hi = offs_table[c + 1];
            try testing.expect(lo <= two_end and two_end <= hi);
            for (ids[lo..two_end], offs[lo..two_end], lens[lo..two_end]) |id, off, len| {
                const tok = tb.bytes[id].?;
                try testing.expectEqual(@as(usize, 2), tok.len);
                try testing.expectEqual(@as(u8, @intCast(b)), tok[0]);
                try testing.expectEqual(@as(u8, @intCast(c)), tok[1]);
                try testing.expectEqual(cursor, off);
                try testing.expectEqual(@as(u32, 2), len);
                try testing.expectEqualSlices(u8, tok, tb.probe_bytes[off..][0..len]);
                cursor += len;
                bucket_total += 1;
            }
            for (ids[two_end..hi], offs[two_end..hi], lens[two_end..hi]) |id, off, len| {
                const tok = tb.bytes[id].?;
                try testing.expect(tok.len >= 3);
                try testing.expectEqual(@as(u8, @intCast(b)), tok[0]);
                try testing.expectEqual(@as(u8, @intCast(c)), tok[1]);
                try testing.expectEqual(cursor, off);
                try testing.expectEqual(@as(u32, @intCast(tok.len)), len);
                try testing.expectEqualSlices(u8, tok, tb.probe_bytes[off..][0..len]);
                cursor += len;
                bucket_total += 1;
            }
        }
    }

    try testing.expectEqual(tb.probe_bytes.len, @as(usize, cursor));
    try testing.expectEqual(expected_probeable, bucket_total);
}

fn countMaskTrue(mask: []const bool) u32 {
    var n: u32 = 0;
    for (mask) |v| n += @intFromBool(v);
    return n;
}

/// Comprehensive vocab covering all 256 single bytes, all 256 second-byte classes
/// across key prefixes, multi-byte JSON fragments, `string_other` edge cases, and
/// duplicate byte sequences at distinct token IDs.
fn comprehensiveProbeVocab(a: std.mem.Allocator) ![]?[]const u8 {
    var list: std.ArrayList(?[]const u8) = .empty;

    // All 256 single-byte tokens.
    for (0..256) |b| try list.append(a, try a.dupe(u8, &[_]u8{@intCast(b)}));

    // Duplicate single-byte tokens at distinct IDs.
    for ([_]u8{ '{', '}', '[', ']', '"', ',', ':', '\\', 't', 'f', '0', '-', 'a', '\n', 0x00, 0x80 }) |b| {
        try list.append(a, try a.dupe(u8, &[_]u8{b}));
    }

    // All 256 second-byte classes (0x00..0xFF) for multiple representative first bytes.
    for ([_]u8{ '{', '"', '[', 't', 'f', '-', '0', ',', ':', '\\', 'a' }) |first_b| {
        for (0..256) |sec_b| {
            try list.append(a, try a.dupe(u8, &[_]u8{ first_b, @intCast(sec_b) }));
        }
    }

    // Multi-byte JSON tokens, escapes, control chars, incomplete/invalid UTF-8, and duplicates.
    const frags = [_][]const u8{
        "{\"",
        "{\"ok\":",
        "\"ok\":true,",
        "\"ok\":false,",
        "\"num\":-12.5e+2,",
        "\"arr\":[1,2,3],",
        "\"mode\":\"fast\",",
        "\"mode\":\"slow\",",
        "\"text\":\"",
        "true",
        "true", // duplicate
        "false",
        "false", // duplicate
        "null",
        "fast",
        "slow",
        "\"fast\"",
        "\"slow\"",
        "\"fast\"", // duplicate
        "-12.5e+2",
        "0.25",
        "1e-3",
        "123",
        "[1,",
        "2,3]",
        "],\"",
        "}\n",
        "\"\"",
        "\\\"",
        "\\\\",
        "\\n",
        "\\n", // duplicate string_other
        "\\t",
        "\\u00",
        "\\u00e9",
        "\\u00e9\"",
        "a\"b",
        "a\"b", // duplicate string_other
        "x\\y",
        "hi\x00lo",
        "hi\x1flo",
        "line\nbreak",
        "tab\there",
        "\xc3", // truncated 2-byte UTF-8
        "\xe4\xb8", // truncated 3-byte UTF-8
        "\xf0\x9f\x98", // truncated 4-byte UTF-8
        "\x80\xbf", // stray continuations
        "a\x80b", // invalid interior continuation
        "\xff\xfe", // invalid UTF-8 bytes
        "hello",
        "hello", // duplicate string_plain
        "日本",
        "😀!",
        "\"}}",
    };
    for (frags) |f| try list.append(a, try a.dupe(u8, f));

    // Non-probeable entries (empty, null, EOS).
    try list.append(a, try a.dupe(u8, ""));
    try list.append(a, null);
    try list.append(a, null); // EOS at last index
    return list.toOwnedSlice(a);
}

test "TokenBytes ProbeToken SoA: probe_bytes layout, second_off ranges, and byte invariants" {
    // 1. Synthetic vocab
    {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        const vocab = try syntheticVocab(arena.allocator());
        var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
        defer tb.deinit();
        try verifyProbeSoAInvariants(&tb);
    }
    // 2. UTF-8 rich vocab
    {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        const vocab = try utf8RichVocab(arena.allocator());
        var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
        defer tb.deinit();
        try verifyProbeSoAInvariants(&tb);
    }
    // 3. Comprehensive vocab with all 256 second-byte classes and duplicates
    {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        const vocab = try comprehensiveProbeVocab(arena.allocator());
        var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
        defer tb.deinit();
        try verifyProbeSoAInvariants(&tb);
    }
    // 4. Completely empty / non-probeable vocab
    {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        const a = arena.allocator();
        const vocab = try a.alloc(?[]const u8, 3);
        vocab[0] = try a.dupe(u8, "");
        vocab[1] = null;
        vocab[2] = null;
        var tb = try TokenBytes.init(arena, vocab, 2);
        defer tb.deinit();
        try verifyProbeSoAInvariants(&tb);
        try testing.expectEqual(@as(usize, 0), tb.probe_bytes.len);
        try testing.expectEqual(@as(usize, 0), tb.string_body_noquote.len + tb.string_body_quote.len);
        try testing.expectEqual(@as(usize, 0), tb.string_plain.len);
    }
}

test "buildMask: ProbeToken SoA bit-exact parity across JSON states, second classes, duplicates, and string_other" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{
        \\  "ok":{"type":"boolean"},
        \\  "num":{"type":"number"},
        \\  "arr":{"type":"array","items":{"type":"integer"}},
        \\  "mode":{"enum":["fast","slow"]},
        \\  "text":{"type":"string","maxLength":16},
        \\  "nested":{"type":"object","properties":{"flag":{"type":"boolean"}},"required":["flag"],"additionalProperties":false}
        \\},"required":["ok","num","arr","mode","text","nested"],"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try comprehensiveProbeVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();

    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);

    const doc = "{\"ok\":false,\"num\":-12.5e+2,\"arr\":[0,1,23],\"mode\":\"fast\",\"text\":\"a\\\"b\\\\\\n\\u00e9日本\",\"nested\":{\"flag\":true}}";
    for (doc) |byte| {
        const res = buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, brute, fast);
        try testing.expectEqual(countMaskTrue(brute), res.allowed);
        try testing.expect(g.acceptByte(byte));
    }
    try testing.expect(g.isComplete());

    // Final complete state (EOS allowed, trailing structural rejected).
    const final_res = buildMask(&g, &tb, fast);
    try bruteMask(&g, &tb, brute);
    try testing.expectEqualSlices(bool, brute, fast);
    try testing.expectEqual(countMaskTrue(brute), final_res.allowed);
    try testing.expect(fast[vocab.len - 1]);
}

test "buildMask: empty buckets, single-only buckets, multi-only buckets, and duplicates match bruteMask" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"string","maxLength":4},"b":{"type":"boolean"}},"required":["a","b"],"additionalProperties":false}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const a = arena.allocator();
    const pieces = [_]?[]const u8{
        "{", // single-only bucket '{' (duplicated below)
        "{",
        "\"a\":", // multi-only bucket '"' has both single & multi; 't' below is multi-only
        "\"",
        "\"b\":",
        "\"x\"",
        "\"x\"", // duplicate multi-byte string_other
        "x", // single-only bucket 'x'
        "true", // multi-only bucket 't' (no single-byte 't')
        "true", // duplicate multi-only
        "tr",
        ",", // single-only bucket ','
        "}", // single-only bucket '}'
        "\\n", // multi-only bucket '\\'
        "\x80", // single-only invalid UTF-8
        "\xc3", // single-only truncated UTF-8
        "",
        null, // EOS
    };
    const vocab = try a.alloc(?[]const u8, pieces.len);
    for (pieces, 0..) |maybe, i| vocab[i] = if (maybe) |p| try a.dupe(u8, p) else null;

    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();
    try verifyProbeSoAInvariants(&tb);

    // Verify expected bucket shapes: empty, single-only, multi-only.
    try testing.expectEqual(@as(usize, 0), tb.by_first_single['z'].len);
    try testing.expectEqual(@as(usize, 0), tb.by_first_multi['z'].len);
    try testing.expectEqual(@as(usize, 2), tb.by_first_single['{'].len);
    try testing.expectEqual(@as(usize, 0), tb.by_first_multi['{'].len);
    try testing.expectEqual(@as(usize, 0), tb.by_first_single['t'].len);
    try testing.expectEqual(@as(usize, 3), tb.by_first_multi['t'].len);

    var fast: [pieces.len]bool = undefined;
    var brute: [pieces.len]bool = undefined;

    const doc = "{\"a\":\"x\\n\",\"b\":true}";
    for (doc) |byte| {
        const res = buildMask(&g, &tb, &fast);
        try bruteMask(&g, &tb, &brute);
        try testing.expectEqualSlices(bool, &brute, &fast);
        try testing.expectEqual(countMaskTrue(&brute), res.allowed);
        try testing.expect(g.acceptByte(byte));
    }
    const final_res = buildMask(&g, &tb, &fast);
    try bruteMask(&g, &tb, &brute);
    try testing.expectEqualSlices(bool, &brute, &fast);
    try testing.expectEqual(countMaskTrue(&brute), final_res.allowed);
}

fn applyPlainCharBoundScalarRef(mask: []bool, ids: []const u32, chars: []const u32, room: u32) u32 {
    var count: u32 = 0;
    for (ids, chars) |id, ch| {
        const ok = ch <= room;
        mask[id] = ok;
        count += @intFromBool(ok);
    }
    return count;
}

test "applyPlainCharBound: SIMD parity across lengths, all 4-lane masks, tails, and room boundaries" {
    const a = testing.allocator;
    const vocab_size: usize = 300;
    const ref_mask = try a.alloc(bool, vocab_size);
    defer a.free(ref_mask);
    const got_mask = try a.alloc(bool, vocab_size);
    defer a.free(got_mask);

    // Exhaustive 4-lane mask combinations (0..15) at chunk 0, chunk 1, and odd tails.
    for (0..16) |pat| {
        var ids: [11]u32 = undefined;
        var chars: [11]u32 = undefined;
        for (0..11) |k| {
            ids[k] = @intCast(299 - k * 17);
            const bit_set = ((pat >> @intCast(k & 3)) & 1) != 0;
            chars[k] = if (bit_set) 3 else 4;
        }
        for ([_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11 }) |len| {
            for ([_]u32{ 0, 2, 3, 4, std.math.maxInt(u32) }) |room| {
                @memset(ref_mask, false);
                @memset(got_mask, false);
                const want_cnt = applyPlainCharBoundScalarRef(ref_mask, ids[0..len], chars[0..len], room);
                const got_cnt = applyPlainCharBound(got_mask, ids[0..len], chars[0..len], room);
                try testing.expectEqual(want_cnt, got_cnt);
                try testing.expectEqualSlices(bool, ref_mask, got_mask);
            }
        }
    }

    // Boundary lengths 0..257 with mixed char lengths and scattered ids.
    var ids257: [257]u32 = undefined;
    var chars257: [257]u32 = undefined;
    for (0..257) |k| {
        ids257[k] = @intCast((k * 131 + 7) % vocab_size);
        chars257[k] = @intCast(1 + (k % 12));
    }
    // Ensure distinct ids for exact parity with TokenBytes invariant.
    var seen: [vocab_size]bool = @splat(false);
    var n_unique: usize = 0;
    for (0..257) |k| {
        if (!seen[ids257[k]]) {
            seen[ids257[k]] = true;
            ids257[n_unique] = ids257[k];
            chars257[n_unique] = chars257[k];
            n_unique += 1;
        }
    }
    for ([_]usize{ 0, 1, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 64, n_unique }) |len| {
        const l = @min(len, n_unique);
        for ([_]u32{ 0, 1, 3, 6, 12, 100 }) |room| {
            @memset(ref_mask, false);
            @memset(got_mask, false);
            const want_cnt = applyPlainCharBoundScalarRef(ref_mask, ids257[0..l], chars257[0..l], room);
            const got_cnt = applyPlainCharBound(got_mask, ids257[0..l], chars257[0..l], room);
            try testing.expectEqual(want_cnt, got_cnt);
            try testing.expectEqualSlices(bool, ref_mask, got_mask);
        }
    }
}

test "canStartInStringBody & buildMask: prefilter drops provably-dead tokens, keeps truncated UTF-8, and matches bruteMask on additionalProperties:true" {
    // 1. Explicitly check truncated UTF-8 leads, partial escapes, closing quotes + trailing ws, vs dead tokens.
    for ([_][]const u8{
        "\"",
        "\"\n",
        "\"}",
        "a\"b",
        "\\",
        "x\\",
        "\\n",
        "\\u00",
        "\\u00e9",
        "\\uD83D",
        "\\uD83D\\uDE00",
        "\xC3", // truncated 2-byte UTF-8 lead
        "\xE4\xB8", // truncated 3-byte UTF-8
        "\xF0\x9F\x98", // truncated 4-byte UTF-8
        "abc\xF4", // valid ASCII ending in truncated 4-byte lead
    }) |keep| {
        try testing.expect(canStartInStringBody(keep));
    }
    for ([_][]const u8{
        "\n",
        "\r\n",
        "\t",
        "\x00",
        "hi\n\"",
        "\x80",
        "\xBF",
        "\xC0\xAF",
        "\xE0\x80\xAF",
        "\xED\xA0\x80",
        "\xF4\x90\x80\x80",
        "\xFF",
        "\xC3\"",
        "x\\y",
        "\\u12g4",
        "\\uDC00",
        "\\uD83Da",
        "\\uD83D\"",
    }) |drop| {
        try testing.expect(!canStartInStringBody(drop));
    }

    // 2. Full byte-by-byte bruteMask parity on `additionalProperties: true` (exercises 2-level @ctz walk,
    // len==2 direct mark, and bc_snap for len>=3) + unbounded string body with truncated UTF-8 tokens.
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"k":{"type":"string"}},"additionalProperties":true}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try comprehensiveProbeVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();

    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);

    const doc = "{\"\\u006b\":\"hi\\n\\u00e9日本\",\"free\":[1,true,null]}";
    for (doc) |byte| {
        const res = buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, brute, fast);
        try testing.expectEqual(countMaskTrue(brute), res.allowed);
        try testing.expect(g.acceptByte(byte));
    }
    const final_res = buildMask(&g, &tb, fast);
    try bruteMask(&g, &tb, brute);
    try testing.expectEqualSlices(bool, brute, fast);
    try testing.expectEqual(countMaskTrue(brute), final_res.allowed);
    try testing.expect(fast[vocab.len - 1]); // EOS allowed on complete root
}

test "buildMask: a bounded string body reuses the probed set for a room it already filled" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":6}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();
    const n_other: u32 = @intCast(tb.string_body_noquote.len + tb.string_body_quote.len);
    const quotes: u32 = @intCast(tb.string_body_quote.len);
    try testing.expect(n_other > 0);
    try testing.expect(quotes > 0 and quotes < n_other);

    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);

    try testing.expect(g.acceptByte('"'));
    try testing.expectEqual(@as(?u32, 6), g.stringBodyRoom());
    const cold = buildMask(&g, &tb, fast);
    try testing.expectEqual(n_other, cold.probed);
    const warm = buildMask(&g, &tb, fast);
    try testing.expectEqual(quotes, warm.probed);
    try testing.expectEqual(cold.allowed, warm.allowed);
    try bruteMask(&g, &tb, brute);
    try testing.expectEqualSlices(bool, brute, fast);

    // A second room fills a new slot and agrees with the full walk again.
    try testing.expect(g.acceptByte('a'));
    try testing.expectEqual(@as(?u32, 5), g.stringBodyRoom());
    const room5 = buildMask(&g, &tb, fast);
    try testing.expectEqual(n_other, room5.probed);
    try bruteMask(&g, &tb, brute);
    try testing.expectEqualSlices(bool, brute, fast);
    try testing.expectEqual(quotes, buildMask(&g, &tb, fast).probed);
    const hit = tb.string_body_cache.lookup(5) orelse return error.TestExpectedEqual;
    hit.release();
}

test "buildMask: an unbounded string body caches under its own room and a minLength quote is still probed" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"minLength\":2}");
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

    const quotes: u32 = @intCast(tb.string_body_quote.len);
    const n_other: u32 = @intCast(tb.string_body_noquote.len + tb.string_body_quote.len);

    try testing.expect(g.acceptByte('"'));
    try testing.expectEqual(@as(?u32, std.math.maxInt(u32)), g.stringBodyRoom());
    try testing.expectEqual(n_other, buildMask(&g, &tb, fast).probed);
    try testing.expectEqual(quotes, buildMask(&g, &tb, fast).probed);
    try bruteMask(&g, &tb, brute);
    try testing.expectEqualSlices(bool, brute, fast);
    const hit = tb.string_body_cache.lookup(std.math.maxInt(u32)) orelse return error.TestExpectedEqual;
    hit.release();
}

test "buildMask: the room-keyed cache replaces old entries instead of wedging, and is shared across schemas" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();
    const fast = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(fast);
    const brute = try testing.allocator.alloc(bool, vocab.len);
    defer testing.allocator.free(brute);
    const quotes: u32 = @intCast(tb.string_body_quote.len);

    // Far more distinct rooms than slots: every step must still fill (and agree with the full walk).
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":200}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try testing.expect(g.acceptByte('"'));
    for (0..StringBodyCache.slots * 3) |_| {
        const res = buildMask(&g, &tb, fast);
        try testing.expect(res.probed > quotes);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, brute, fast);
        try testing.expect(g.acceptByte('a'));
    }
    // A different schema with the same room reuses the entry the first one left behind.
    _ = buildMask(&g, &tb, fast);
    const room = g.stringBodyRoom().?;
    var other = try parseSchema(testing.allocator, "{\"type\":\"string\",\"maxLength\":200}");
    defer other.deinit();
    var g2 = try Grammar.init(testing.allocator, &other);
    defer g2.deinit();
    try testing.expect(g2.acceptByte('"'));
    for (0..StringBodyCache.slots * 3) |_| try testing.expect(g2.acceptByte('a'));
    try testing.expectEqual(@as(?u32, room), g2.stringBodyRoom());
    const shared = tb.string_body_cache.lookup(room) orelse return error.TestExpectedEqual;
    shared.release();
    try testing.expectEqual(quotes, buildMask(&g2, &tb, fast).probed);
    try bruteMask(&g2, &tb, brute);
    try testing.expectEqualSlices(bool, brute, fast);
}

test "StringBodyCache: a pinned slot is never rewritten, and a collision after release replaces it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try testing.expect(g.acceptByte('"'));
    var snap: Grammar.Snapshot = undefined;
    g.snapshotIntoSlot(0, &snap);

    const cache = tb.string_body_cache;
    const offs = tb.string_body_noquote.items(.off);
    const lens = tb.string_body_noquote.items(.len);
    var probed: u32 = 0;
    const first = cache.fill(3, offs, lens, tb.probe_bytes, &g, &snap, &probed).?;
    // Same slot (3 + slots), pinned by `first`: the filler must back off and leave room 3 intact.
    const clash: u32 = 3 + StringBodyCache.slots;
    try testing.expect(cache.fill(clash, offs, lens, tb.probe_bytes, &g, &snap, &probed) == null);
    first.release();
    try testing.expect(cache.lookup(clash) == null);
    const hit3 = cache.lookup(3) orelse return error.TestExpectedEqual;
    hit3.release();
    const second = cache.fill(clash, offs, lens, tb.probe_bytes, &g, &snap, &probed).?;
    second.release();
    try testing.expect(cache.lookup(3) == null);
    const hit = cache.lookup(clash) orelse return error.TestExpectedEqual;
    hit.release();
}

test "buildMask: deep recursive seen_heap (> 8 words) and padded-vocab mask preserve tail and match bruteMask" {
    const a = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    const vocab = try syntheticVocab(arena.allocator());
    var tb = try TokenBytes.init(arena, vocab, @intCast(vocab.len - 1));
    defer tb.deinit();

    var schema = try parseSchema(a, "{\"type\":\"object\",\"properties\":{\"a\":{\"$ref\":\"#\"},\"b\":{\"type\":\"string\",\"maxLength\":5}},\"additionalProperties\":false}");
    defer schema.deinit();
    var g = try Grammar.init(a, &schema);
    defer g.deinit();
    try testing.expect(g.seen_heap != null);

    // Allocate padded mask longer than tb.bytes.len with pre-zeroed tail.
    const pad_len = vocab.len + 17;
    const padded = try a.alloc(bool, pad_len);
    defer a.free(padded);
    @memset(padded, false);
    const brute = try a.alloc(bool, vocab.len);
    defer a.free(brute);

    // Descend 12 levels deep (12 seen words > 8 inline cap) so all 3 snapshot slots exercise seen_heap.
    for (0..12) |_| {
        for ("{\"a\":") |ch| try testing.expect(g.acceptByte(ch));
    }
    try testing.expect(g.seen_len == 12);

    // Probe non-string and string-body states at depth 12.
    for ("{\"b\":\"hi\"}") |ch| {
        _ = buildMask(&g, &tb, padded);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, brute, padded[0..vocab.len]);
        for (padded[vocab.len..]) |tail_bit| try testing.expect(!tail_bit);
        try testing.expect(g.acceptByte(ch));
    }
}

test "StringBodyCache partial last word (len % 64 != 0) and second_two_end all-2 / all-3+ / mixed / empty buckets" {
    const a = testing.allocator;

    // 1. Construct vocabs with string_body_noquote.len in {0, 1, 63, 64, 65, 127, 129} to hammer @ctz bitset tail!
    for ([_]usize{ 0, 1, 63, 64, 65, 127, 129 }) |n_nq| {
        var arena = std.heap.ArenaAllocator.init(a);
        const aa = arena.allocator();
        var vocab: std.ArrayList(?[]const u8) = .empty;
        // Core JSON tokens + second_two_end bucket edge cases:
        // - ('{', '"'): all len == 2
        // - ('{', ' '): all len >= 3
        // - ('"', 'a'): mixed len == 2 and len >= 3
        // - ('[', ']'): single 2-byte token
        const base = [_][]const u8{
            "{", "}", "[", "]", ":", ",", "\"", " ", "1", "true", "false", "null",
            "{\"", // len 2 only in ('{', '"')
            "{  ", "{   \"", // len >= 3 only in ('{', ' ')
            "\"a", "\"ab", "\"a\":1", // mixed len 2 & >= 3 in ('"', 'a')
            "[]", // single len 2
            "a\"",   "\\\"\"", // quote-bearing string body tokens
            "plain",
        };
        for (base) |t| try vocab.append(aa, try aa.dupe(u8, t));
        // Add `n_nq` distinct quote-free non-plain string-body tokens (e.g. `\n`, `\t`, `\u0041`, truncated UTF-8 lead `\xC3`, etc.)
        for (0..n_nq) |k| {
            const tok = try std.fmt.allocPrint(aa, "\\n{d}", .{k});
            try vocab.append(aa, tok);
        }
        try vocab.append(aa, null); // EOS

        var tb = try TokenBytes.init(arena, vocab.items, @intCast(vocab.items.len - 1));
        defer tb.deinit();
        try testing.expectEqual(n_nq, tb.string_body_noquote.len);

        // Verify second_two_end invariants across all (b, c).
        for (0..256) |b| {
            for (0..SECOND_BYTES) |c| {
                const lo = tb.second_off[b][c];
                const two_end = tb.second_two_end[b][c];
                const hi = tb.second_off[b][c + 1];
                try testing.expect(lo <= two_end and two_end <= hi);
                const lens = tb.by_first_multi[b].items(.len);
                for (lo..two_end) |idx| try testing.expectEqual(@as(u32, 2), lens[idx]);
                for (two_end..hi) |idx| try testing.expect(lens[idx] >= 3);
            }
        }

        // Compare buildMask vs bruteMask across string-body (cold fill + warm hit + room=0,1,2,3,unbounded) and non-string states!
        var schema = try parseSchema(a, "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":4}},\"additionalProperties\":false}");
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();

        const fast = try a.alloc(bool, vocab.items.len);
        defer a.free(fast);
        const brute = try a.alloc(bool, vocab.items.len);
        defer a.free(brute);

        for ("{\"a\":\"hi\"}") |ch| {
            // Run twice at each position: first fills StringBodyCache, second hits it!
            for (0..2) |_| {
                const res = buildMask(&g, &tb, fast);
                try bruteMask(&g, &tb, brute);
                try testing.expectEqualSlices(bool, brute, fast);
                var want_allowed: u32 = 0;
                for (brute) |ok| want_allowed += @intFromBool(ok);
                try testing.expectEqual(want_allowed, res.allowed);
            }
            try testing.expect(g.acceptByte(ch));
        }
        // Also check complete state (EOS allowed).
        _ = buildMask(&g, &tb, fast);
        try bruteMask(&g, &tb, brute);
        try testing.expectEqualSlices(bool, brute, fast);
    }
}

test "token_mask.build decodes normal Tekken BPE tokens and leaves specials null" {
    const a = testing.allocator;
    const io = testing.io;
    const tokenizer_mod = @import("tokenizer.zig");
    const tekken_mod = @import("tokenizer_tekken.zig");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"version\":\"v15\",\"default_vocab_size\":260,\"default_num_special_tokens\":3,\"pattern\":\"");
    for (tekken_mod.pattern) |ch| {
        if (ch == '\\' or ch == '"') try buf.append(a, '\\');
        try buf.append(a, ch);
    }
    try buf.appendSlice(a, "\"},\"special_tokens\":[{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true},{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}],\"vocab\":[");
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
    const multi_enc = encoder.encode(&b64_buf, "{\"a\":");
    const extra = try std.fmt.allocPrint(a, ",{{\"rank\":256,\"token_bytes\":\"{s}\"}}]", .{multi_enc});
    defer a.free(extra);
    try buf.appendSlice(a, extra);
    try buf.append(a, '}');

    try tmp.dir.writeFile(io, .{ .sub_path = "tekken.json", .data = buf.items });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);

    var tok = try tokenizer_mod.loadTokenizer(io, a, path_buf[0..dir_len]);
    defer tok.deinit();

    var tb = try build(a, &tok);
    defer tb.deinit();

    try testing.expectEqual(@as(usize, 260), tb.bytes.len);
    try testing.expectEqual(@as(?u32, 2), tb.eos_id);
    try testing.expect(tb.bytes[0] == null);
    try testing.expect(tb.bytes[1] == null);
    try testing.expect(tb.bytes[2] == null);
    try testing.expectEqualStrings("{", tb.bytes[3 + '{'].?);
    try testing.expectEqualStrings("{\"a\":", tb.bytes[259].?);
}

test "token_mask: TokenBytes.initInto writes in-place with exact parity and cleans up arena on OOM" {
    const a = testing.allocator;
    const vocab = [_]?[]const u8{
        "{",     "}",    "a",    "ab",  "abc",
        "ac",    "acd",  "a\"b", "\\n", "\"end",
        "hello",
        "héllo",
        "ab",    "abcd", null,   "",    "<eos>",
    };
    const eos_id: u32 = @intCast(vocab.len - 1);

    const box = try a.create(TokenBytes);
    defer {
        box.deinit();
        a.destroy(box);
    }
    const arena = std.heap.ArenaAllocator.init(a);
    try TokenBytes.initInto(box, arena, &vocab, eos_id);

    // Verify in-place restored second_off / second_two_end partition invariant for every (b, c):
    // [second_off[b][c]..second_two_end[b][c]) holds len == 2 tokens,
    // [second_two_end[b][c]..second_off[b][c+1]) holds len >= 3 tokens.
    for (0..256) |b| {
        const slice = box.by_first_multi[b];
        const ids = slice.items(.id);
        const offs = slice.items(.off);
        const lens = slice.items(.len);
        try testing.expectEqual(box.second_off[b][SECOND_BYTES], @as(u32, @intCast(ids.len)));
        for (0..SECOND_BYTES) |c| {
            const s = box.second_off[b][c];
            const m = box.second_two_end[b][c];
            const e = box.second_off[b][c + 1];
            try testing.expect(s <= m and m <= e);
            for (s..m) |k| {
                const tok = vocab[ids[k]].?;
                try testing.expectEqual(@as(usize, 2), tok.len);
                try testing.expectEqual(@as(u8, @intCast(b)), tok[0]);
                try testing.expectEqual(@as(u8, @intCast(c)), tok[1]);
                try testing.expectEqualStrings(tok, box.probe_bytes[offs[k]..][0..lens[k]]);
            }
            for (m..e) |k| {
                const tok = vocab[ids[k]].?;
                try testing.expect(tok.len >= 3);
                try testing.expectEqual(@as(u8, @intCast(b)), tok[0]);
                try testing.expectEqual(@as(u8, @intCast(c)), tok[1]);
                try testing.expectEqualStrings(tok, box.probe_bytes[offs[k]..][0..lens[k]]);
            }
        }
    }

    // Verify OOM during initInto frees the passed arena without leaking.
    var fail_index: usize = 0;
    while (fail_index < 32) : (fail_index += 1) {
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        const oom_box = try a.create(TokenBytes);
        defer a.destroy(oom_box);
        const oom_arena = std.heap.ArenaAllocator.init(failing.allocator());
        if (TokenBytes.initInto(oom_box, oom_arena, &vocab, eos_id)) |_| {
            oom_box.deinit();
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
}
