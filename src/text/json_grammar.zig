//! Streaming JSON grammar state machine constrained by a `json_schema.Schema`.
//!
//! Architecture
//! ============
//! The grammar holds a single Config = a stack of Frames. Each Frame represents
//! an in-progress JSON value being parsed against a schema node. Bytes are fed in
//! one-at-a-time via `acceptByte`. The `allowedBytes` query enumerates which next
//! bytes would not be rejected — this is what the token-mask layer uses to filter
//! the LLM's vocabulary.
//!
//! Snapshots support speculative lookahead: the token-mask builder simulates each
//! candidate token's bytes through the grammar from a snapshot, accepting/rejecting
//! the token without permanently advancing real state.
//!
//! Schema construct support
//! ========================
//! Enforced strictly, with no limit on a schema's size:
//!   * JSON syntax (RFC 8259), including \uXXXX escapes and control-char rejection
//!   * `type`: object/array/string/number/integer/boolean/null
//!   * `properties` + `required` + `additionalProperties` (false, true or a schema)
//!   * `items` (homogeneous arrays)
//!   * `enum` / `const`: a string member by its decoded value, any other by its canonical JSON text
//!   * `minItems` / `maxItems`
//!   * `minLength` / `maxLength` on strings, in characters (code points), as JSON Schema counts them
//!   * `$ref` to a local pointer (resolved in json_schema.zig; others relax to any)
//! An object key is matched by its decoded value too, so `"\u0061"` names property `a`.
//! Best-effort (relaxed) — accept any valid JSON value, rely on prompt for shape:
//!   * `anyOf` / `oneOf` — treated as "any JSON value" inside the union
//!   * `pattern`, `minimum`, `maximum`, `exclusiveMinimum/Maximum` — soft prompt-only
//!
//! Why anyOf is relaxed
//! --------------------
//! Tagged-union anyOf (e.g., `{type:"text",content}` vs `{type:"cruise_cards",query}`)
//! requires multi-config parallel parsing or eager discriminator resolution. Either
//! adds significant complexity and is the most common cause of grammar bugs. We
//! accept the relaxation: the model still sees the schema in its system prompt and
//! produces structurally-valid JSON for the union; the grammar guarantees the
//! surrounding object/array is well-formed and that all *non-anyOf* parts of the
//! response strictly conform.

const std = @import("std");
const schema_mod = @import("json_schema.zig");
const utf8_seq = @import("utf8_seq.zig");

pub const Schema = schema_mod.Schema;
pub const Node = schema_mod.Node;
pub const Kind = schema_mod.Kind;

// ── ByteMask ──────────────────────────────────────────────────────────────────

pub const ByteMask = struct {
    bits: [4]u64 = @splat(0),

    pub fn empty() ByteMask {
        return .{};
    }

    pub fn full() ByteMask {
        return .{ .bits = .{ ~@as(u64, 0), ~@as(u64, 0), ~@as(u64, 0), ~@as(u64, 0) } };
    }

    pub fn add(self: *ByteMask, b: u8) void {
        self.bits[b >> 6] |= (@as(u64, 1) << @intCast(b & 63));
    }

    pub fn addRange(self: *ByteMask, lo: u8, hi: u8) void {
        var b: u16 = lo;
        while (b <= hi) : (b += 1) self.add(@intCast(b));
    }

    pub fn contains(self: *const ByteMask, b: u8) bool {
        return (self.bits[b >> 6] >> @intCast(b & 63)) & 1 == 1;
    }

    pub fn isEmpty(self: *const ByteMask) bool {
        return self.bits[0] == 0 and self.bits[1] == 0 and self.bits[2] == 0 and self.bits[3] == 0;
    }

    pub fn merge(self: *ByteMask, other: ByteMask) void {
        self.bits[0] |= other.bits[0];
        self.bits[1] |= other.bits[1];
        self.bits[2] |= other.bits[2];
        self.bits[3] |= other.bits[3];
    }
};

const mask_ws: ByteMask = blk: {
    var m = ByteMask.empty();
    m.add(' ');
    m.add('\t');
    m.add('\n');
    m.add('\r');
    break :blk m;
};

const mask_digits: ByteMask = blk: {
    var m = ByteMask.empty();
    m.addRange('0', '9');
    break :blk m;
};

const mask_number_start: ByteMask = blk: {
    var m = ByteMask.empty();
    m.add('-');
    m.addRange('0', '9');
    break :blk m;
};

const mask_any_scalar_start: ByteMask = blk: {
    var m = ByteMask.empty();
    m.add('"');
    m.add('t');
    m.add('f');
    m.add('n');
    m.add('-');
    m.addRange('0', '9');
    break :blk m;
};

const mask_json_simple_escapes: ByteMask = blk: {
    var m = ByteMask.empty();
    for ("\"\\/bfnrt") |c| m.add(c);
    break :blk m;
};

const mask_str_raw_lead: ByteMask = blk: {
    var m = ByteMask.empty();
    var b: u16 = 0;
    while (b < 256) : (b += 1) {
        const byte: u8 = @intCast(b);
        if (byte != '"' and byte != '\\' and utf8Lead(byte) != null) m.add(byte);
    }
    break :blk m;
};

fn isWs(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

// ── Frame state types ─────────────────────────────────────────────────────────

const StrPhase = enum(u2) { content, after_backslash, unicode_hex };

/// Lexes a JSON string body one raw byte at a time. What a byte means (a raw byte, or a UTF-16 code unit an escape
/// spells) is put to a sink, which decides whether the value may go on that way (`stepStr`).
const StrLex = struct {
    phase: StrPhase = .content,
    hex_left: u3 = 0,
    /// Remaining continuation bytes required to finish the current raw UTF-8 sequence.
    utf8_cont: u2 = 0,
    /// Legal inclusive range for the next UTF-8 continuation byte (tightened for `0xE0`, `0xED`, `0xF0`, `0xF4`
    /// to reject overlong encodings, UTF-16 surrogates, and code points past U+10FFFF).
    utf8_lo: u8 = 0x80,
    utf8_hi: u8 = 0xBF,
    /// The hex digits of the `\u` escape read so far.
    unit: u16 = 0,
};

/// A string value, counted in characters (code points) for `minLength` / `maxLength`.
const StringState = struct {
    lex: StrLex = .{},
    chars: u32 = 0,
    /// The last thing typed was a high-surrogate escape: a low one now completes that character.
    high: bool = false,
};

/// Which names of a sorted list a string being typed can still decode to: `[lo, hi)` share the `pos` decoded bytes
/// so far, and `high` holds a high-surrogate escape waiting for its low half (0 = none).
const Match = struct {
    lo: u32,
    hi: u32,
    pos: u32 = 0,
    high: u16 = 0,
};

const NumberPhase = enum {
    after_minus,
    leading_zero,
    int_digits,
    after_dot,
    frac_digits,
    after_exp,
    after_exp_sign,
    exp_digits,
};

const NumberState = struct {
    phase: NumberPhase,
};

const ObjectPhase = enum {
    expect_first_key_or_close,
    expect_key, // after `,`
    in_key,
    after_key,
    expect_value,
    after_value,
};

const ObjectState = struct {
    phase: ObjectPhase,
    /// Where this object's words start in `Grammar.seen`: one bit per entry of `obj_properties`.
    seen_at: u32,
    /// Properties seen, and how many of those are required.
    seen_count: u32 = 0,
    required_seen: u32 = 0,
    key: StrLex = .{},
    key_match: Match = .{ .lo = 0, .hi = 0 },
    /// Resolved when the key closes: index of the property whose value comes next,
    /// or null for an additional-property (free-form key).
    current_prop: ?u32 = null,
};

const ArrayPhase = enum {
    expect_first_value_or_close,
    expect_value,
    after_value,
};

const ArrayState = struct {
    phase: ArrayPhase,
    count: u32 = 0,
};

/// A non-string enum member being typed: `enum_literals[lo..hi]` start with the `pos` bytes so far.
const EnumState = struct {
    lo: u32,
    hi: u32,
    pos: u32 = 0,
};

/// A string enum member being typed, matched by decoded value against `enum_strings`.
const EnumStringState = struct {
    lex: StrLex = .{},
    match: Match,
};

const KeywordState = struct {
    target: []const u8,
    pos: u8,
};

const FrameSub = union(enum) {
    expect_value,
    in_string: StringState,
    in_number: NumberState,
    in_object: ObjectState,
    in_array: ArrayState,
    in_enum: EnumState,
    in_enum_string: EnumStringState,
    in_keyword: KeywordState,
    accepted,
};

const Frame = struct {
    schema: *const Node,
    sub: FrameSub,
};

// ── Grammar ───────────────────────────────────────────────────────────────────

pub const MAX_STACK = 64;
comptime {
    std.debug.assert(MAX_STACK == schema_mod.max_schema_depth);
}
/// Consecutive free-whitespace bytes the grammar admits between tokens.
pub const MAX_FREE_WS = 16;

pub const Grammar = struct {
    pub const seen_inline_cap: usize = 8;

    gpa: std.mem.Allocator,
    schema: *const Schema,
    stack_buf: [MAX_STACK]Frame = undefined,
    stack_len: u8 = 0,
    /// Inline seen-property words when `schema.max_seen_words <= seen_inline_cap` (zero heap alloc).
    seen_inline: [seen_inline_cap]u64 = undefined,
    /// Pre-allocated fixed backing slice when `schema.max_seen_words > seen_inline_cap`:
    /// `[0..seen_cap)` stores live `seen` bits; `[seen_cap .. 4 * seen_cap)` stores 3 public
    /// scratch snapshot slots (`0..2`) for callers such as `buildMask`, and
    /// `[4 * seen_cap .. 5 * seen_cap)` is reserved for `acceptByte` so it never aliases a
    /// caller-held slot-0 snapshot.
    seen_heap: ?[]u64 = null,
    seen_cap: u32 = seen_inline_cap,
    seen_len: u32 = 0,
    /// Set true once all configurations have rejected and recovery is impossible.
    dead: bool = false,
    ws_run: u16 = 0,

    const accept_byte_slot: u2 = 3;

    pub fn init(gpa: std.mem.Allocator, schema: *const Schema) std.mem.Allocator.Error!Grammar {
        const need: usize = schema.max_seen_words;
        var seen_heap: ?[]u64 = null;
        var seen_cap: u32 = seen_inline_cap;
        if (need > seen_inline_cap) {
            seen_heap = try gpa.alloc(u64, need * 5);
            seen_cap = @intCast(need);
        }
        var g: Grammar = .{
            .gpa = gpa,
            .schema = schema,
            .seen_heap = seen_heap,
            .seen_cap = seen_cap,
        };
        // anyOf at the root is relaxed to "any JSON" (see header doc).
        const root = if (schema.root.kind == .any_of) anyNode() else schema.root;
        g.stack_buf[0] = .{ .schema = root, .sub = .expect_value };
        g.stack_len = 1;
        return g;
    }

    pub fn deinit(self: *Grammar) void {
        if (self.seen_heap) |h| self.gpa.free(h);
    }

    inline fn seenStorage(self: *Grammar) []u64 {
        return if (self.seen_heap) |h| h[0..self.seen_cap] else &self.seen_inline;
    }

    inline fn seenStorageConst(self: *const Grammar) []const u64 {
        return if (self.seen_heap) |h| h[0..self.seen_cap] else &self.seen_inline;
    }

    inline fn pushFrame(self: *Grammar, frame: Frame) void {
        std.debug.assert(self.stack_len < MAX_STACK);
        self.stack_buf[self.stack_len] = frame;
        self.stack_len += 1;
    }

    inline fn pushSeenZero(self: *Grammar, words: usize) u32 {
        const seen_at = self.seen_len;
        const next_len = seen_at + @as(u32, @intCast(words));
        std.debug.assert(next_len <= self.seen_cap);
        if (words > 0) @memset(self.seenStorage()[seen_at..next_len], 0);
        self.seen_len = next_len;
        return seen_at;
    }

    pub fn isDead(self: *const Grammar) bool {
        return self.dead;
    }

    /// True once the root value has been fully parsed. A root number has no
    /// closing byte, so it is complete as soon as it could end.
    pub fn isComplete(self: *const Grammar) bool {
        if (self.stack_len != 1) return false;
        const root = self.stack_buf[0];
        return switch (root.sub) {
            .accepted => true,
            .in_number => |n| switch (n.phase) {
                .leading_zero, .int_digits, .frac_digits, .exp_digits => true,
                .after_minus, .after_dot, .after_exp, .after_exp_sign => false,
            },
            .in_enum => |e| enumLiteralWhole(root.schema, e),
            else => false,
        };
    }

    /// Characters still admissible in the string body the next byte lands in
    /// (content phase, no escape in flight): `maxLength` minus what was typed,
    /// or `maxInt` when unbounded. Null in every other state.
    pub fn stringBodyRoom(self: *const Grammar) ?u32 {
        if (self.dead) return null;
        const frame = self.topConst();
        const s = switch (frame.sub) {
            .in_string => |st| st,
            else => return null,
        };
        if (s.lex.phase != .content or s.lex.utf8_cont != 0 or s.high) return null;
        const max = frame.schema.str_max_len orelse return std.math.maxInt(u32);
        return max -| s.chars;
    }

    /// Bitset of bytes that would be accepted by the grammar in its current state.
    /// Computed analytically from the top frame (with at most one parent-replay step
    /// for terminable numbers/enums) in O(1) without heap allocations or snapshots.
    pub fn allowedBytes(self: *const Grammar) ByteMask {
        if (self.dead) return ByteMask.empty();
        std.debug.assert(self.stack_len >= 1 and self.stack_len <= MAX_STACK);
        if (self.stack_len == 1 and self.stack_buf[0].sub == .accepted) return ByteMask.empty();
        return self.allowedAt(self.stack_len - 1, self.ws_run);
    }

    fn allowedAt(self: *const Grammar, depth: usize, ws_run: u16) ByteMask {
        const stack_len = depth + 1;
        if (stack_len == 1 and self.stack_buf[0].sub == .accepted) return ByteMask.empty();
        std.debug.assert(stack_len <= MAX_STACK);

        const frame = &self.stack_buf[depth];
        const before_root = stack_len == 1 and frame.sub == .expect_value;

        var mask = ByteMask.empty();
        if (!before_root and ws_run < MAX_FREE_WS and canAcceptFreeWhitespace(frame)) {
            mask.merge(mask_ws);
        }

        switch (frame.sub) {
            .expect_value => mask.merge(allowedExpectValue(frame.schema, stack_len)),
            .in_keyword => |k| {
                if (k.pos < k.target.len) mask.add(k.target[k.pos]);
            },
            .in_string => |s| {
                const full = if (frame.schema.str_max_len) |max| s.chars >= max else false;
                switch (s.lex.phase) {
                    .content => {
                        if (s.lex.utf8_cont > 0) {
                            if (!s.high) mask.addRange(s.lex.utf8_lo, s.lex.utf8_hi);
                        } else {
                            if (!s.high and s.chars >= (frame.schema.str_min_len orelse 0)) mask.add('"');
                            if (s.high or !full) mask.add('\\');
                            if (!s.high and !full) mask.merge(mask_str_raw_lead);
                        }
                    },
                    .after_backslash => {
                        mask.add('u');
                        if (!s.high and !full) mask.merge(mask_json_simple_escapes);
                    },
                    .unicode_hex => {
                        const known: u3 = 5 - s.lex.hex_left;
                        var d: u16 = 0;
                        while (d < 16) : (d += 1) {
                            const next_unit: u16 = (s.lex.unit << 4) | d;
                            const ok = if (s.high)
                                admitsSurrogateUnit(true, known, next_unit)
                            else
                                (!full and admitsSurrogateUnit(false, known, next_unit));
                            if (ok) addHexDigit(&mask, @intCast(d));
                        }
                    },
                }
            },
            .in_number => |n| {
                const integer_only = frame.schema.kind == .integer;
                var can_end = false;
                switch (n.phase) {
                    .after_minus => mask.merge(mask_digits),
                    .leading_zero => {
                        if (!integer_only) {
                            mask.add('.');
                            mask.add('e');
                            mask.add('E');
                        }
                        can_end = true;
                    },
                    .int_digits => {
                        mask.merge(mask_digits);
                        if (!integer_only) {
                            mask.add('.');
                            mask.add('e');
                            mask.add('E');
                        }
                        can_end = true;
                    },
                    .after_dot => mask.merge(mask_digits),
                    .frac_digits => {
                        mask.merge(mask_digits);
                        mask.add('e');
                        mask.add('E');
                        can_end = true;
                    },
                    .after_exp => {
                        mask.merge(mask_digits);
                        mask.add('+');
                        mask.add('-');
                    },
                    .after_exp_sign => mask.merge(mask_digits),
                    .exp_digits => {
                        mask.merge(mask_digits);
                        can_end = true;
                    },
                }
                if (can_end and depth > 0) {
                    mask.merge(self.allowedAt(depth - 1, ws_run));
                }
            },
            .in_enum => |e| {
                addDistinctBytes(&mask, StringNames{ .names = frame.schema.enum_literals }, e.lo, e.hi, e.pos);
                if (enumLiteralWhole(frame.schema, e) and depth > 0) {
                    mask.merge(self.allowedAt(depth - 1, ws_run));
                }
            },
            .in_enum_string => |e| {
                allowedMatchStr(&mask, e.lex, e.match, StringNames{ .names = frame.schema.enum_strings }, false);
            },
            .in_object => |o| {
                const schema = frame.schema;
                switch (o.phase) {
                    .expect_first_key_or_close => {
                        if (o.required_seen >= schema.obj_required) mask.add('}');
                        if (keyRemainsAt(self, schema, o, stack_len)) mask.add('"');
                    },
                    .expect_key => {
                        if (keyRemainsAt(self, schema, o, stack_len)) mask.add('"');
                    },
                    .in_key => {
                        const names: PropertyNames = .{
                            .node = schema,
                            .seen = self.seenStorageConst()[o.seen_at..][0..seenWords(schema.obj_properties.len)],
                            .stack_len = stack_len,
                        };
                        const free = schema.obj_additional and canAcceptChildAt(stack_len, schema.obj_additional_schema orelse anyNode());
                        allowedMatchStr(&mask, o.key, o.key_match, names, free);
                    },
                    .after_key => mask.add(':'),
                    .expect_value => {
                        const child = if (o.current_prop) |idx|
                            schema.obj_properties[idx].schema
                        else
                            schema.obj_additional_schema orelse anyNode();
                        if (canAcceptChildAt(stack_len, child)) {
                            mask.merge(allowedExpectValue(child, stack_len + 1));
                        }
                    },
                    .after_value => {
                        if (keyRemainsAt(self, schema, o, stack_len)) mask.add(',');
                        if (o.required_seen >= schema.obj_required) mask.add('}');
                    },
                }
            },
            .in_array => |a| {
                const schema = frame.schema;
                switch (a.phase) {
                    .expect_first_value_or_close => {
                        if (schema.arr_min_items == null or a.count >= schema.arr_min_items.?) mask.add(']');
                        if (schema.arr_max_items == null or a.count < schema.arr_max_items.?) {
                            const child = schema.arr_items orelse anyNode();
                            if (canAcceptChildAt(stack_len, child)) {
                                mask.merge(allowedExpectValue(child, stack_len + 1));
                            }
                        }
                    },
                    .expect_value => {
                        if (schema.arr_max_items == null or a.count < schema.arr_max_items.?) {
                            const child = schema.arr_items orelse anyNode();
                            if (canAcceptChildAt(stack_len, child)) {
                                mask.merge(allowedExpectValue(child, stack_len + 1));
                            }
                        }
                    },
                    .after_value => {
                        if ((schema.arr_max_items == null or a.count < schema.arr_max_items.?) and
                            canAcceptChildAt(stack_len, schema.arr_items orelse anyNode()))
                        {
                            mask.add(',');
                        }
                        if (schema.arr_min_items == null or a.count >= schema.arr_min_items.?) mask.add(']');
                    },
                }
            },
            .accepted => {},
        }
        return mask;
    }

    /// Try to consume one byte. Returns true if accepted (state advanced),
    /// false if rejected (state unchanged). Uses the dedicated internal scratch slot so
    /// caller-held `snapshotIntoSlot(0..2)` snapshots are never aliased.
    pub fn acceptByte(self: *Grammar, byte: u8) bool {
        if (self.dead) return false;
        var snap: Snapshot = undefined;
        self.snapshotIntoSlotUnchecked(accept_byte_slot, &snap);
        const ok = self.tryAdvance(byte);
        if (!ok) self.restoreFromPtr(&snap);
        return ok;
    }

    /// Speculative variant of `acceptByte` that does NOT take an internal snapshot.
    /// On rejection, the grammar may be left in an indeterminate state — the caller
    /// MUST hold an outer snapshot and restore it. Used by the token-mask builder
    /// to amortise away ~100k redundant per-byte allocations.
    pub inline fn acceptByteFast(self: *Grammar, byte: u8) bool {
        std.debug.assert(!self.dead);
        return self.tryAdvance(byte);
    }

    /// Internal: advance state by one byte. May replay (e.g., when a number ends
    /// before its actual terminator byte). Returns true on success, false on reject.
    fn tryAdvance(self: *Grammar, byte: u8) bool {
        var b: u8 = byte;
        // Bounded replay loop: consume at most a few replays per input byte.
        var iter: u32 = 0;
        while (iter < 8) : (iter += 1) {
            const r = advanceOne(self, b);
            switch (r) {
                .consumed, .consumed_ws => return true,
                .replay => |nb| b = nb,
                .reject => return false,
            }
        }
        return false;
    }

    // ── Snapshot / restore ────────────────────────────────────────────────────
    // A snapshot stores the bounded Frame stack inline (`MAX_STACK == 64`) and
    // keeps up to 8 `seen` words (512 object properties) inline as well, avoiding
    // heap allocations on the common snapshot/restore path.

    pub const Snapshot = struct {
        stack_buf: [MAX_STACK]Frame = undefined,
        stack_len: u8 = 0,
        seen_inline: [seen_inline_cap]u64 = undefined,
        seen_heap: ?[]u64 = null,
        seen_owned: bool = false,
        seen_len: u32 = 0,
        dead: bool = false,
        ws_run: u16 = 0,
    };

    /// Infallible snapshot into pre-allocated scratch slot `slot` (`0..2`).
    /// Valid while `self` is alive and until the same `slot` is overwritten.
    pub fn snapshotIntoSlot(self: *const Grammar, slot: u2, out: *Snapshot) void {
        std.debug.assert(slot < 3);
        self.snapshotIntoSlotUnchecked(slot, out);
    }

    inline fn snapshotIntoSlotUnchecked(self: *const Grammar, slot: u2, out: *Snapshot) void {
        const slen = self.stack_len;
        std.debug.assert(slen >= 1 and slen <= MAX_STACK);
        out.stack_len = slen;
        @memcpy(out.stack_buf[0..slen], self.stack_buf[0..slen]);
        const seen_len = self.seen_len;
        out.seen_len = seen_len;
        out.seen_owned = false;
        if (seen_len <= seen_inline_cap) {
            if (seen_len > 0) @memcpy(out.seen_inline[0..seen_len], self.seenStorageConst()[0..seen_len]);
            out.seen_heap = null;
        } else {
            const h = self.seen_heap.?;
            const base = (@as(usize, slot) + 1) * @as(usize, self.seen_cap);
            const dst = h[base .. base + seen_len];
            @memcpy(dst, h[0..seen_len]);
            out.seen_heap = dst;
        }
        out.dead = self.dead;
        out.ws_run = self.ws_run;
    }

    pub fn snapshotInto(self: *const Grammar, out: *Snapshot) std.mem.Allocator.Error!void {
        const slen = self.stack_len;
        std.debug.assert(slen >= 1 and slen <= MAX_STACK);
        out.stack_len = slen;
        @memcpy(out.stack_buf[0..slen], self.stack_buf[0..slen]);
        const seen_len = self.seen_len;
        out.seen_len = seen_len;
        if (seen_len <= seen_inline_cap) {
            if (seen_len > 0) @memcpy(out.seen_inline[0..seen_len], self.seenStorageConst()[0..seen_len]);
            out.seen_heap = null;
            out.seen_owned = false;
        } else {
            out.seen_heap = try self.gpa.dupe(u64, self.seenStorageConst()[0..seen_len]);
            out.seen_owned = true;
        }
        out.dead = self.dead;
        out.ws_run = self.ws_run;
    }

    pub fn snapshot(self: *const Grammar) std.mem.Allocator.Error!Snapshot {
        var snap: Snapshot = undefined;
        try self.snapshotInto(&snap);
        return snap;
    }

    pub fn restoreFromPtr(self: *Grammar, snap: *const Snapshot) void {
        const slen = snap.stack_len;
        std.debug.assert(slen >= 1 and slen <= MAX_STACK);
        self.stack_len = slen;
        @memcpy(self.stack_buf[0..slen], snap.stack_buf[0..slen]);
        const seen_len = snap.seen_len;
        std.debug.assert(seen_len <= self.seen_cap);
        self.seen_len = seen_len;
        if (seen_len > 0) {
            const src = if (snap.seen_heap) |h| h[0..seen_len] else snap.seen_inline[0..seen_len];
            @memcpy(self.seenStorage()[0..seen_len], src);
        }
        self.dead = snap.dead;
        self.ws_run = snap.ws_run;
    }

    pub fn restoreFrom(self: *Grammar, snap: Snapshot) void {
        self.restoreFromPtr(&snap);
    }

    pub fn discardSnapshot(self: *const Grammar, snap: Snapshot) void {
        if (snap.seen_owned) {
            if (snap.seen_heap) |h| self.gpa.free(h);
        }
    }

    pub inline fn discardSnapshotPtr(self: *const Grammar, snap: *const Snapshot) void {
        if (snap.seen_owned) {
            if (snap.seen_heap) |h| self.gpa.free(h);
        }
    }

    inline fn top(self: *Grammar) *Frame {
        std.debug.assert(self.stack_len >= 1 and self.stack_len <= MAX_STACK);
        return &self.stack_buf[self.stack_len - 1];
    }

    inline fn topConst(self: *const Grammar) *const Frame {
        std.debug.assert(self.stack_len >= 1 and self.stack_len <= MAX_STACK);
        return &self.stack_buf[self.stack_len - 1];
    }
};

// ── Advance result ────────────────────────────────────────────────────────────

const StepResult = union(enum) {
    consumed,
    consumed_ws,
    replay: u8,
    reject,
};

fn advanceOne(g: *Grammar, byte: u8) StepResult {
    const r = advanceOneInner(g, byte);
    if (r == .consumed) g.ws_run = 0;
    return r;
}

/// Free whitespace is capped per run: a masked model whose real argmax is
/// off-schema otherwise idles on whitespace until the loop guard cuts it.
fn freeWhitespace(g: *Grammar) StepResult {
    if (g.ws_run >= MAX_FREE_WS) return .reject;
    g.ws_run += 1;
    return .consumed_ws;
}

fn advanceOneInner(g: *Grammar, byte: u8) StepResult {
    // Nothing outside the root value: whitespace there is a greedy near-tie
    // the model pads with (`\r   \r   \r  {`) or idles on, and it carries no
    // formatting the model prefers. Inside the root its own layout stays.
    std.debug.assert(g.stack_len >= 1 and g.stack_len <= MAX_STACK);
    if (g.stack_len == 1 and g.stack_buf[0].sub == .accepted) return .reject;
    const before_root = g.stack_len == 1 and g.stack_buf[0].sub == .expect_value;

    // Free whitespace handling for between-token positions.
    if (isWs(byte) and !before_root and canAcceptFreeWhitespace(g.topConst())) {
        return freeWhitespace(g);
    }

    const frame = g.top();
    return switch (frame.sub) {
        .expect_value => stepExpectValue(g, byte),
        .in_string => stepString(g, byte),
        .in_number => stepNumber(g, byte),
        .in_object => stepObject(g, byte),
        .in_array => stepArray(g, byte),
        .in_enum => stepEnum(g, byte),
        .in_enum_string => stepEnumString(g, byte),
        .in_keyword => stepKeyword(g, byte),
        .accepted => .reject,
    };
}

fn canAcceptFreeWhitespace(frame: *const Frame) bool {
    return switch (frame.sub) {
        .expect_value, .accepted => true,
        .in_string, .in_keyword, .in_enum, .in_enum_string => false,
        .in_number => false,
        .in_object => |o| switch (o.phase) {
            .expect_first_key_or_close, .expect_key, .after_key, .expect_value, .after_value => true,
            .in_key => false,
        },
        .in_array => |a| switch (a.phase) {
            .expect_first_value_or_close, .expect_value, .after_value => true,
        },
    };
}

// ── expect_value dispatch ─────────────────────────────────────────────────────

fn stepExpectValue(g: *Grammar, byte: u8) StepResult {
    const schema = g.top().schema;
    return switch (schema.kind) {
        .null_ => startKeyword(g, byte, "null"),
        .boolean => switch (byte) {
            't' => startKeyword(g, byte, "true"),
            'f' => startKeyword(g, byte, "false"),
            else => .reject,
        },
        .integer, .number => startNumber(g, byte),
        .string => startString(g, byte),
        .array => startArray(g, byte),
        .object => startObject(g, byte),
        .enum_ => startEnum(g, byte),
        // The parser keeps `false` only where it forbids a key, so no value is ever asked of it.
        .never => .reject,
        .any, .any_of => blk: {
            // Relaxed: accept any valid JSON value here. A parsed `any` node allows
            // no extra keys, so swap in the free-form one and re-dispatch.
            g.top().schema = anyNode();
            break :blk startAnyValue(g, byte);
        },
    };
}

fn startAnyValue(g: *Grammar, byte: u8) StepResult {
    return switch (byte) {
        '"' => startString(g, byte),
        '{' => startObject(g, byte),
        '[' => startArray(g, byte),
        't' => startKeyword(g, byte, "true"),
        'f' => startKeyword(g, byte, "false"),
        'n' => startKeyword(g, byte, "null"),
        '-', '0'...'9' => startNumber(g, byte),
        else => .reject,
    };
}

// ── keyword (true/false/null) ─────────────────────────────────────────────────

fn startKeyword(g: *Grammar, byte: u8, target: []const u8) StepResult {
    if (target.len == 0 or target[0] != byte) return .reject;
    g.top().sub = .{ .in_keyword = .{ .target = target, .pos = 1 } };
    if (target.len == 1) popAccepted(g);
    return .consumed;
}

fn stepKeyword(g: *Grammar, byte: u8) StepResult {
    var k = g.top().sub.in_keyword;
    if (k.pos >= k.target.len) return .reject;
    if (k.target[k.pos] != byte) return .reject;
    k.pos += 1;
    g.top().sub = .{ .in_keyword = k };
    if (k.pos == k.target.len) popAccepted(g);
    return .consumed;
}

// ── string body: lexing, length, and matching by decoded value ────────────────

const StrStep = enum { reject, consumed, close };

fn isHighSurrogate(u: u32) bool {
    return u >= 0xD800 and u <= 0xDBFF;
}

fn isLowSurrogate(u: u32) bool {
    return u >= 0xDC00 and u <= 0xDFFF;
}

/// A UTF-8 continuation byte: it extends the character before it.
fn isContinuation(b: u8) bool {
    return b & 0xC0 == 0x80;
}

fn hexDigit(b: u8) ?u16 {
    return switch (b) {
        '0'...'9' => b - '0',
        'a'...'f' => b - 'a' + 10,
        'A'...'F' => b - 'A' + 10,
        else => null,
    };
}

/// Whether some code unit whose top `known` hex digits are `prefix` lies in `[lo, hi]`.
fn unitPrefixMeets(known: u3, prefix: u16, lo: u32, hi: u32) bool {
    const shift: u5 = @intCast(4 * (4 - @as(u32, known)));
    const first = @as(u32, prefix) << shift;
    const last = first + ((@as(u32, 1) << shift) - 1);
    return first <= hi and last >= lo;
}

const Utf8Lead = struct { cont: u2, lo: u8 = 0x80, hi: u8 = 0xBF };

/// Classifies a non-escape raw byte starting a UTF-8 sequence inside a JSON string (RFC 3629 + RFC 8259).
fn utf8Lead(byte: u8) ?Utf8Lead {
    return switch (byte) {
        0x20...0x7F => .{ .cont = 0 },
        0xC2...0xDF => .{ .cont = 1 },
        0xE0 => .{ .cont = 2, .lo = 0xA0, .hi = 0xBF },
        0xE1...0xEC, 0xEE...0xEF => .{ .cont = 2 },
        0xED => .{ .cont = 2, .lo = 0x80, .hi = 0x9F },
        0xF0 => .{ .cont = 3, .lo = 0x90, .hi = 0xBF },
        0xF1...0xF3 => .{ .cont = 3 },
        0xF4 => .{ .cont = 3, .lo = 0x80, .hi = 0x8F },
        else => null,
    };
}

/// One byte of a string body. The sink answers exactly (some continuation exists), so the grammar never enters a
/// state with no legal byte: `admitsUnit(k, p)` is whether some code unit whose first `k` hex digits are `p` may
/// come next (`k` 0: any unit at all).
fn stepStr(lex: *StrLex, byte: u8, sink: anytype) StrStep {
    switch (lex.phase) {
        .content => {
            if (lex.utf8_cont > 0) {
                if (byte < lex.utf8_lo or byte > lex.utf8_hi) return .reject;
                if (!sink.admitsByte(byte)) return .reject;
                sink.takeByte(byte);
                lex.utf8_cont -= 1;
                lex.utf8_lo = 0x80;
                lex.utf8_hi = 0xBF;
                return .consumed;
            }
            if (byte == '"') return if (sink.admitsClose()) .close else .reject;
            if (byte == '\\') {
                if (!sink.admitsUnit(0, 0)) return .reject;
                lex.phase = .after_backslash;
                return .consumed;
            }
            const lead = utf8Lead(byte) orelse return .reject;
            if (!sink.admitsByte(byte)) return .reject;
            sink.takeByte(byte);
            lex.utf8_cont = lead.cont;
            lex.utf8_lo = lead.lo;
            lex.utf8_hi = lead.hi;
            return .consumed;
        },
        .after_backslash => {
            if (byte == 'u') {
                lex.* = .{ .phase = .unicode_hex, .hex_left = 4 };
                return .consumed;
            }
            const unit: u16 = switch (byte) {
                '"', '\\', '/' => byte,
                'b' => 0x08,
                'f' => 0x0C,
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                else => return .reject,
            };
            if (!sink.admitsUnit(4, unit)) return .reject;
            sink.takeUnit(unit);
            lex.phase = .content;
            return .consumed;
        },
        .unicode_hex => {
            const unit = (lex.unit << 4) | (hexDigit(byte) orelse return .reject);
            if (!sink.admitsUnit(5 - lex.hex_left, unit)) return .reject;
            lex.unit = unit;
            lex.hex_left -= 1;
            if (lex.hex_left == 0) {
                sink.takeUnit(unit);
                lex.phase = .content;
            }
            return .consumed;
        },
    }
}

/// Whether a UTF-16 code unit matching `(known, prefix)` is valid given whether a high surrogate is pending.
fn admitsSurrogateUnit(pending_high: bool, known: u3, prefix: u16) bool {
    if (pending_high) return unitPrefixMeets(known, prefix, 0xDC00, 0xDFFF);
    return unitPrefixMeets(known, prefix, 0x0000, 0xDBFF) or unitPrefixMeets(known, prefix, 0xE000, 0xFFFF);
}

/// A string value's characters against its `minLength` / `maxLength`.
const LengthSink = struct {
    s: *StringState,
    node: *const Node,

    fn full(self: *const LengthSink) bool {
        const max = self.node.str_max_len orelse return false;
        return self.s.chars >= max;
    }

    fn admitsClose(self: *const LengthSink) bool {
        if (self.s.high) return false;
        return self.s.chars >= (self.node.str_min_len orelse 0);
    }

    fn admitsByte(self: *const LengthSink, b: u8) bool {
        if (self.s.high) return false;
        return isContinuation(b) or !self.full();
    }

    fn takeByte(self: *LengthSink, b: u8) void {
        if (!isContinuation(b)) self.s.chars +|= 1;
        self.s.high = false;
    }

    fn admitsUnit(self: *const LengthSink, known: u3, prefix: u16) bool {
        if (self.s.high) return admitsSurrogateUnit(true, known, prefix);
        if (self.full()) return false;
        return admitsSurrogateUnit(false, known, prefix);
    }

    fn takeUnit(self: *LengthSink, unit: u16) void {
        if (self.s.high and isLowSurrogate(unit)) {
            self.s.high = false;
            return;
        }
        self.s.chars +|= 1;
        self.s.high = isHighSurrogate(unit);
    }
};

/// The next UTF-16 code unit `name` holds at byte `pos`, after the pending high surrogate `high` (0 = none); null
/// when the name ends there, or `pos` is inside a character, or `high` is not this character's high half.
fn nextUnit(name: []const u8, pos: u32, high: u16) ?u16 {
    if (pos >= name.len) return null;
    const n = std.unicode.utf8ByteSequenceLength(name[pos]) catch return null;
    if (pos + n > name.len) return null;
    const cp: u32 = utf8_seq.decode(name[pos..][0..n]) orelse return null;
    if (cp < 0x10000) return if (high == 0) @intCast(cp) else null;
    const hi_half: u16 = @intCast(0xD800 + ((cp - 0x10000) >> 10));
    if (high == 0) return hi_half;
    return if (hi_half == high) @intCast(0xDC00 + ((cp - 0x10000) & 0x3FF)) else null;
}

/// The names of a sorted list a string is matched against, and which of them it may still become.
const PropertyNames = struct {
    node: *const Node,
    seen: []const u64,
    stack_len: usize,

    fn name(self: PropertyNames, i: u32) []const u8 {
        return self.node.obj_properties[i].name;
    }

    /// A key may name a property once, never one whose schema is `false`,
    /// and only when the remaining stack frames fit `schema.min_depth`.
    fn eligible(self: PropertyNames, i: u32) bool {
        const s = self.node.obj_properties[i].schema;
        if (s.kind == .never or isSeen(self.seen, i)) return false;
        return self.stack_len + 1 + s.min_depth <= MAX_STACK;
    }
};

const StringNames = struct {
    names: []const []const u8,

    fn name(self: StringNames, i: u32) []const u8 {
        return self.names[i];
    }

    fn eligible(_: StringNames, _: u32) bool {
        return true;
    }
};

/// The first index of `[lo, hi)` (names sharing `pos` bytes, so a name that ends at `pos` sorts first) whose
/// byte at `pos` is at least `b`. Uses branchless Khuong/Morin search with `@branchHint(.unpredictable)`.
fn lowerBound(names: anytype, lo: u32, hi: u32, pos: u32, b: i32) u32 {
    var base = lo;
    var n = hi - lo;
    while (n > 1) {
        const half = n >> 1;
        const probe = base + half;
        const name = names.name(probe);
        const at: i32 = if (name.len > pos) name[pos] else -1;
        if (at < b) {
            @branchHint(.unpredictable);
            base = probe;
        }
        n -= half;
    }
    if (n > 0) {
        const name = names.name(base);
        const at: i32 = if (name.len > pos) name[pos] else -1;
        if (at < b) base += 1;
    }
    return base;
}

/// `[lo, hi)` narrowed to the names whose byte at `pos` is `b`.
fn narrow(names: anytype, lo: u32, hi: u32, pos: u32, b: u8) struct { lo: u32, hi: u32 } {
    const from = lowerBound(names, lo, hi, pos, b);
    return .{ .lo = from, .hi = lowerBound(names, from, hi, pos, @as(i32, b) + 1) };
}

/// A string matched by decoded value against sorted `names` (an object key, a string enum member). `free`: any
/// string may be typed (a key under `additionalProperties`), and the match only says which property it names.
fn MatchSink(comptime Names: type) type {
    return struct {
        m: *Match,
        names: Names,
        free: bool,

        const Self = @This();

        /// The name the string so far decodes to exactly, if it is one.
        fn exact(self: *const Self) ?u32 {
            const m = self.m;
            if (m.high != 0 or m.lo == m.hi or self.names.name(m.lo).len != m.pos) return null;
            return m.lo;
        }

        /// The eligible name the closed string named; null for a free string.
        fn matched(self: *const Self) ?u32 {
            const i = self.exact() orelse return null;
            return if (self.names.eligible(i)) i else null;
        }

        fn anyEligible(self: *const Self, lo: u32, hi: u32) bool {
            var i = lo;
            while (i < hi) : (i += 1) if (self.names.eligible(i)) return true;
            return false;
        }

        fn admitsClose(self: *const Self) bool {
            if (self.m.high != 0) return false;
            // A string that spells an ineligible name exactly is refused even when free: a key named twice, or
            // named although its schema is `false`.
            if (self.exact()) |i| return self.names.eligible(i);
            return self.free;
        }

        fn admitsByte(self: *const Self, b: u8) bool {
            if (self.m.high != 0) return false;
            if (self.free) return true;
            const r = narrow(self.names, self.m.lo, self.m.hi, self.m.pos, b);
            return self.anyEligible(r.lo, r.hi);
        }

        fn takeByte(self: *Self, b: u8) void {
            if (self.m.high != 0) return self.diverge(); // a lone high surrogate names nothing
            const r = narrow(self.names, self.m.lo, self.m.hi, self.m.pos, b);
            self.m.lo = r.lo;
            self.m.hi = r.hi;
            self.m.pos += 1;
        }

        fn admitsUnit(self: *const Self, known: u3, prefix: u16) bool {
            if (self.free) return admitsSurrogateUnit(self.m.high != 0, known, prefix);
            var i = self.m.lo;
            while (i < self.m.hi) : (i += 1) {
                if (!self.names.eligible(i)) continue;
                const u = nextUnit(self.names.name(i), self.m.pos, self.m.high) orelse continue;
                if (unitPrefixMeets(known, prefix, u, u)) return true;
            }
            return false;
        }

        fn takeUnit(self: *Self, unit: u16) void {
            if (self.m.high != 0) {
                if (!isLowSurrogate(unit)) return self.diverge();
                const cp: u21 = @intCast(0x10000 + ((@as(u32, self.m.high) - 0xD800) << 10) + (unit - 0xDC00));
                self.m.high = 0;
                return self.takeCodepoint(cp);
            }
            if (isHighSurrogate(unit)) {
                self.m.high = unit;
                return;
            }
            if (isLowSurrogate(unit)) return self.diverge();
            self.takeCodepoint(unit);
        }

        fn takeCodepoint(self: *Self, cp: u21) void {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch unreachable; // never a surrogate here
            for (buf[0..n]) |b| self.takeByte(b);
        }

        fn diverge(self: *Self) void {
            self.m.lo = self.m.hi;
            self.m.high = 0;
        }
    };
}

fn startString(g: *Grammar, byte: u8) StepResult {
    if (byte != '"') return .reject;
    g.top().sub = .{ .in_string = .{} };
    return .consumed;
}

fn stepString(g: *Grammar, byte: u8) StepResult {
    const frame = g.top();
    var s = frame.sub.in_string;
    var sink: LengthSink = .{ .s = &s, .node = frame.schema };
    switch (stepStr(&s.lex, byte, &sink)) {
        .reject => return .reject,
        .close => popAccepted(g),
        .consumed => frame.sub = .{ .in_string = s },
    }
    return .consumed;
}

// ── number ────────────────────────────────────────────────────────────────────

fn startNumber(g: *Grammar, byte: u8) StepResult {
    var phase: NumberPhase = undefined;
    switch (byte) {
        '-' => phase = .after_minus,
        '0' => phase = .leading_zero,
        '1'...'9' => phase = .int_digits,
        else => return .reject,
    }
    g.top().sub = .{ .in_number = .{ .phase = phase } };
    return .consumed;
}

fn stepNumber(g: *Grammar, byte: u8) StepResult {
    var n = g.top().sub.in_number;
    const integer_only = g.top().schema.kind == .integer;

    switch (n.phase) {
        .after_minus => switch (byte) {
            '0' => n.phase = .leading_zero,
            '1'...'9' => n.phase = .int_digits,
            else => return .reject,
        },
        .leading_zero => switch (byte) {
            '.' => {
                if (integer_only) return numberEndAndReplay(g, byte);
                n.phase = .after_dot;
            },
            'e', 'E' => {
                if (integer_only) return numberEndAndReplay(g, byte);
                n.phase = .after_exp;
            },
            else => return numberEndAndReplay(g, byte),
        },
        .int_digits => switch (byte) {
            '0'...'9' => {},
            '.' => {
                if (integer_only) return numberEndAndReplay(g, byte);
                n.phase = .after_dot;
            },
            'e', 'E' => {
                if (integer_only) return numberEndAndReplay(g, byte);
                n.phase = .after_exp;
            },
            else => return numberEndAndReplay(g, byte),
        },
        .after_dot => switch (byte) {
            '0'...'9' => n.phase = .frac_digits,
            else => return .reject,
        },
        .frac_digits => switch (byte) {
            '0'...'9' => {},
            'e', 'E' => n.phase = .after_exp,
            else => return numberEndAndReplay(g, byte),
        },
        .after_exp => switch (byte) {
            '+', '-' => n.phase = .after_exp_sign,
            '0'...'9' => n.phase = .exp_digits,
            else => return .reject,
        },
        .after_exp_sign => switch (byte) {
            '0'...'9' => n.phase = .exp_digits,
            else => return .reject,
        },
        .exp_digits => switch (byte) {
            '0'...'9' => {},
            else => return numberEndAndReplay(g, byte),
        },
    }
    g.top().sub = .{ .in_number = n };
    return .consumed;
}

fn numberEndAndReplay(g: *Grammar, byte: u8) StepResult {
    const phase = g.top().sub.in_number.phase;
    switch (phase) {
        .after_minus, .after_dot, .after_exp, .after_exp_sign => return .reject,
        else => {},
    }
    popAccepted(g);
    return .{ .replay = byte };
}

// ── enum ──────────────────────────────────────────────────────────────────────

fn startEnum(g: *Grammar, byte: u8) StepResult {
    const schema = g.top().schema;
    if (byte == '"' and schema.enum_strings.len > 0) {
        g.top().sub = .{ .in_enum_string = .{ .match = .{ .lo = 0, .hi = @intCast(schema.enum_strings.len) } } };
        return .consumed;
    }
    g.top().sub = .{ .in_enum = .{ .lo = 0, .hi = @intCast(schema.enum_literals.len) } };
    return stepEnum(g, byte);
}

/// A literal typed whole, though a longer one may still follow it (`1` before `10`).
fn enumLiteralWhole(schema: *const Node, e: EnumState) bool {
    return e.lo < e.hi and schema.enum_literals[e.lo].len == e.pos;
}

fn stepEnum(g: *Grammar, byte: u8) StepResult {
    const e = g.top().sub.in_enum;
    const schema = g.top().schema;
    const r = narrow(StringNames{ .names = schema.enum_literals }, e.lo, e.hi, e.pos, byte);
    if (r.lo == r.hi) {
        // A whole literal followed by a byte that extends none ends before it: a number's terminator.
        if (!enumLiteralWhole(schema, e)) return .reject;
        popAccepted(g);
        return .{ .replay = byte };
    }
    const next: EnumState = .{ .lo = r.lo, .hi = r.hi, .pos = e.pos + 1 };
    g.top().sub = .{ .in_enum = next };
    // Done once every literal left ends here.
    if (schema.enum_literals[next.hi - 1].len == next.pos) popAccepted(g);
    return .consumed;
}

fn stepEnumString(g: *Grammar, byte: u8) StepResult {
    const frame = g.top();
    var e = frame.sub.in_enum_string;
    var sink: MatchSink(StringNames) = .{ .m = &e.match, .names = .{ .names = frame.schema.enum_strings }, .free = false };
    switch (stepStr(&e.lex, byte, &sink)) {
        .reject => return .reject,
        .close => popAccepted(g),
        .consumed => frame.sub = .{ .in_enum_string = e },
    }
    return .consumed;
}

// ── object ────────────────────────────────────────────────────────────────────

/// Opening `{` or `[` requires at least 1 frame of headroom (and `schema.min_depth` when the
/// container has mandatory nested values) so the grammar never enters a dead-end container.
fn canOpenContainer(g: *const Grammar) bool {
    const need: usize = @max(@as(usize, 1), g.topConst().schema.min_depth);
    return @as(usize, g.stack_len) + need <= MAX_STACK;
}

/// Analytical allowed-bytes helpers (matching `stepExpectValue` / `stepStr` / `MatchSink`).
fn allowedExpectValue(schema: *const Node, stack_len: usize) ByteMask {
    var m = ByteMask.empty();
    switch (schema.kind) {
        .null_ => m.add('n'),
        .boolean => {
            m.add('t');
            m.add('f');
        },
        .integer, .number => m.merge(mask_number_start),
        .string => m.add('"'),
        .array => {
            const need: usize = @max(@as(usize, 1), schema.min_depth);
            if (stack_len + need <= MAX_STACK) m.add('[');
        },
        .object => {
            const need: usize = @max(@as(usize, 1), schema.min_depth);
            if (stack_len + need <= MAX_STACK) m.add('{');
        },
        .enum_ => {
            if (schema.enum_strings.len > 0) m.add('"');
            if (schema.enum_literals.len > 0) {
                addDistinctBytes(&m, StringNames{ .names = schema.enum_literals }, 0, @intCast(schema.enum_literals.len), 0);
            }
        },
        .never => {},
        .any, .any_of => {
            m.merge(mask_any_scalar_start);
            if (stack_len + 1 <= MAX_STACK) {
                m.add('{');
                m.add('[');
            }
        },
    }
    return m;
}

fn addHexDigit(mask: *ByteMask, d: u4) void {
    if (d < 10) {
        mask.add('0' + @as(u8, d));
    } else {
        mask.add('a' + @as(u8, d - 10));
        mask.add('A' + @as(u8, d - 10));
    }
}

fn addDistinctBytes(mask: *ByteMask, names: anytype, lo: u32, hi: u32, pos: u32) void {
    var idx = lowerBound(names, lo, hi, pos, 0);
    while (idx < hi) {
        const b = names.name(idx)[pos];
        const next_idx = lowerBound(names, idx, hi, pos, @as(i32, b) + 1);
        var k = idx;
        while (k < next_idx) : (k += 1) {
            if (names.eligible(k)) {
                mask.add(b);
                break;
            }
        }
        idx = next_idx;
    }
}

fn addDistinctBytesInRange(mask: *ByteMask, names: anytype, lo: u32, hi: u32, pos: u32, min_b: u8, max_b: u8) void {
    var idx = lowerBound(names, lo, hi, pos, min_b);
    while (idx < hi) {
        const b = names.name(idx)[pos];
        if (b > max_b) break;
        const next_idx = lowerBound(names, idx, hi, pos, @as(i32, b) + 1);
        var k = idx;
        while (k < next_idx) : (k += 1) {
            if (names.eligible(k)) {
                mask.add(b);
                break;
            }
        }
        idx = next_idx;
    }
}

fn addDistinctRawLeadBytes(mask: *ByteMask, names: anytype, lo: u32, hi: u32, pos: u32) void {
    var idx = lowerBound(names, lo, hi, pos, 0x20);
    while (idx < hi) {
        const b = names.name(idx)[pos];
        const next_idx = lowerBound(names, idx, hi, pos, @as(i32, b) + 1);
        if (mask_str_raw_lead.contains(b)) {
            var k = idx;
            while (k < next_idx) : (k += 1) {
                if (names.eligible(k)) {
                    mask.add(b);
                    break;
                }
            }
        }
        idx = next_idx;
    }
}

fn allowedMatchStr(mask: *ByteMask, lex: StrLex, m: Match, names: anytype, free: bool) void {
    var m_copy = m;
    const sink: MatchSink(@TypeOf(names)) = .{ .m = &m_copy, .names = names, .free = free };
    switch (lex.phase) {
        .content => {
            if (lex.utf8_cont > 0) {
                if (m.high == 0) {
                    if (free) {
                        mask.addRange(lex.utf8_lo, lex.utf8_hi);
                    } else {
                        addDistinctBytesInRange(mask, names, m.lo, m.hi, m.pos, lex.utf8_lo, lex.utf8_hi);
                    }
                }
            } else {
                if (sink.admitsClose()) mask.add('"');
                if (sink.admitsUnit(0, 0)) mask.add('\\');
                if (m.high == 0) {
                    if (free) {
                        mask.merge(mask_str_raw_lead);
                    } else {
                        addDistinctRawLeadBytes(mask, names, m.lo, m.hi, m.pos);
                    }
                }
            }
        },
        .after_backslash => {
            mask.add('u');
            if (free) {
                if (m.high == 0) mask.merge(mask_json_simple_escapes);
            } else {
                const simple = [_]struct { ch: u8, unit: u16 }{
                    .{ .ch = '"', .unit = '"' },
                    .{ .ch = '\\', .unit = '\\' },
                    .{ .ch = '/', .unit = '/' },
                    .{ .ch = 'b', .unit = 0x08 },
                    .{ .ch = 'f', .unit = 0x0C },
                    .{ .ch = 'n', .unit = '\n' },
                    .{ .ch = 'r', .unit = '\r' },
                    .{ .ch = 't', .unit = '\t' },
                };
                inline for (simple) |esc| {
                    if (sink.admitsUnit(4, esc.unit)) mask.add(esc.ch);
                }
            }
        },
        .unicode_hex => {
            const known: u3 = 5 - lex.hex_left;
            var d: u16 = 0;
            while (d < 16) : (d += 1) {
                const next_unit: u16 = (lex.unit << 4) | d;
                if (sink.admitsUnit(known, next_unit)) addHexDigit(mask, @intCast(d));
            }
        },
    }
}

/// Whether the container at `stack_len` may push a child frame for `child_schema`
/// and still have enough frames (`<= MAX_STACK`) to satisfy `child_schema.min_depth`.
fn canAcceptChildAt(stack_len: usize, child_schema: *const Node) bool {
    return stack_len + 1 + child_schema.min_depth <= MAX_STACK;
}

/// Whether the container on top of `g.stack` may push a child frame for `child_schema`
/// and still have enough frames (`<= MAX_STACK`) to satisfy `child_schema.min_depth`.
fn canAcceptChild(g: *const Grammar, child_schema: *const Node) bool {
    return canAcceptChildAt(g.stack_len, child_schema);
}

fn seenWords(n_props: usize) usize {
    return (n_props + 63) / 64;
}

fn isSeen(seen: []const u64, i: u32) bool {
    return (seen[i / 64] >> @intCast(i % 64)) & 1 != 0;
}

fn startObject(g: *Grammar, byte: u8) StepResult {
    if (byte != '{' or !canOpenContainer(g)) return .reject;
    const seen_at = g.pushSeenZero(seenWords(g.top().schema.obj_properties.len));
    g.top().sub = .{ .in_object = .{ .phase = .expect_first_key_or_close, .seen_at = seen_at } };
    return .consumed;
}

/// Some key can still be opened: a free-form one, or an eligible property not yet seen.
fn keyRemainsAt(g: *const Grammar, schema: *const Node, o: ObjectState, stack_len: usize) bool {
    if (stack_len + 1 + schema.obj_max_prop_min_depth <= MAX_STACK) {
        return schema.obj_additional or o.seen_count < schema.obj_open;
    }
    if (stack_len >= MAX_STACK) return false;
    if (schema.obj_additional and canAcceptChildAt(stack_len, schema.obj_additional_schema orelse anyNode())) return true;
    const seen = g.seenStorageConst()[o.seen_at..][0..seenWords(schema.obj_properties.len)];
    for (schema.obj_properties, 0..) |p, idx| {
        if (p.schema.kind != .never and !isSeen(seen, @intCast(idx)) and canAcceptChildAt(stack_len, p.schema)) return true;
    }
    return false;
}

fn keyRemains(g: *const Grammar, schema: *const Node, o: ObjectState) bool {
    return keyRemainsAt(g, schema, o, g.stack_len);
}

fn stepObject(g: *Grammar, byte: u8) StepResult {
    var o = g.top().sub.in_object;
    const schema = g.top().schema;

    switch (o.phase) {
        .expect_first_key_or_close, .expect_key => |phase| {
            if (phase == .expect_first_key_or_close and byte == '}') {
                if (o.required_seen < schema.obj_required) return .reject;
                popAccepted(g);
                return .consumed;
            }
            if (byte != '"') return .reject;
            // A key with no property left to match and no free-form keys is a dead end.
            if (!keyRemains(g, schema, o)) return .reject;
            o.phase = .in_key;
            o.key = .{};
            o.key_match = .{ .lo = 0, .hi = @intCast(schema.obj_properties.len) };
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .in_key => {
            const names: PropertyNames = .{
                .node = schema,
                .seen = g.seenStorageConst()[o.seen_at..][0..seenWords(schema.obj_properties.len)],
                .stack_len = g.stack_len,
            };
            const free = schema.obj_additional and canAcceptChild(g, schema.obj_additional_schema orelse anyNode());
            var sink: MatchSink(PropertyNames) = .{ .m = &o.key_match, .names = names, .free = free };
            switch (stepStr(&o.key, byte, &sink)) {
                .reject => return .reject,
                .consumed => {},
                .close => {
                    o.current_prop = sink.matched();
                    o.phase = .after_key;
                },
            }
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .after_key => {
            if (byte != ':') return .reject;
            o.phase = .expect_value;
            g.top().sub = .{ .in_object = o };
            return .consumed;
        },
        .expect_value => {
            var child = schema.obj_additional_schema orelse anyNode();
            if (o.current_prop) |idx| {
                child = schema.obj_properties[idx].schema;
            }
            if (!canAcceptChild(g, child)) return .reject;
            if (o.current_prop) |idx| {
                const prop = schema.obj_properties[idx];
                g.seenStorage()[o.seen_at + idx / 64] |= @as(u64, 1) << @intCast(idx % 64);
                o.seen_count += 1;
                o.required_seen += @intFromBool(prop.required);
            }
            o.phase = .after_value;
            g.top().sub = .{ .in_object = o };
            g.pushFrame(.{ .schema = child, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .after_value => {
            if (byte == ',') {
                // A comma promises another key. With additionalProperties off
                // and every declared property seen there is none, and the
                // expect_key state it leads to has no legal byte at all — an
                // empty mask, which the sampler cannot express. Reject here so
                // `}` stays the only way out.
                if (!keyRemains(g, schema, o)) return .reject;
                o.phase = .expect_key;
                g.top().sub = .{ .in_object = o };
                return .consumed;
            }
            if (byte == '}') {
                if (o.required_seen < schema.obj_required) return .reject;
                popAccepted(g);
                return .consumed;
            }
            return .reject;
        },
    }
}

// ── array ─────────────────────────────────────────────────────────────────────

fn startArray(g: *Grammar, byte: u8) StepResult {
    if (byte != '[' or !canOpenContainer(g)) return .reject;
    g.top().sub = .{ .in_array = .{ .phase = .expect_first_value_or_close } };
    return .consumed;
}

fn stepArray(g: *Grammar, byte: u8) StepResult {
    var a = g.top().sub.in_array;
    const schema = g.top().schema;

    switch (a.phase) {
        .expect_first_value_or_close => {
            if (byte == ']') {
                if (schema.arr_min_items) |min| if (a.count < min) return .reject;
                popAccepted(g);
                return .consumed;
            }
            if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
            const child = schema.arr_items orelse anyNode();
            if (!canAcceptChild(g, child)) return .reject;
            a.phase = .after_value;
            a.count += 1;
            g.top().sub = .{ .in_array = a };
            g.pushFrame(.{ .schema = child, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .expect_value => {
            if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
            const child = schema.arr_items orelse anyNode();
            if (!canAcceptChild(g, child)) return .reject;
            a.phase = .after_value;
            a.count += 1;
            g.top().sub = .{ .in_array = a };
            g.pushFrame(.{ .schema = child, .sub = .expect_value });
            return .{ .replay = byte };
        },
        .after_value => {
            if (byte == ',') {
                if (schema.arr_max_items) |max| if (a.count >= max) return .reject;
                if (!canAcceptChild(g, schema.arr_items orelse anyNode())) return .reject;
                a.phase = .expect_value;
                g.top().sub = .{ .in_array = a };
                return .consumed;
            }
            if (byte == ']') {
                if (schema.arr_min_items) |min| if (a.count < min) return .reject;
                popAccepted(g);
                return .consumed;
            }
            return .reject;
        },
    }
}

// ── helpers ───────────────────────────────────────────────────────────────────

fn popAccepted(g: *Grammar) void {
    const frame = g.top();
    // A closed object's seen bits are the top of `seen`: objects close innermost first.
    if (frame.sub == .in_object) {
        std.debug.assert(frame.sub.in_object.seen_at <= g.seen_len);
        g.seen_len = frame.sub.in_object.seen_at;
    }
    frame.sub = .accepted;
    if (g.stack_len <= 1) return; // root accepted, leave on stack
    g.stack_len -= 1;
    // Parent state is already in its post-value phase (e.g., object.after_value);
    // it'll naturally handle the next byte.
}

/// A "no-constraints" schema node. Used when a sub-tree is unconstrained:
///   * inside `anyOf` (relaxed branch — see header doc)
///   * for objects with no `properties`
///   * for arrays with no `items`
///   * for additional-property values when `additionalProperties: true`
///
/// `obj_additional = true` so any property name is accepted; `arr_items = null`
/// so any items kind is accepted (recurses to `any` automatically).
fn anyNode() *const Node {
    const S = struct {
        const node: Node = .{ .kind = .any, .obj_additional = true };
    };
    return &S.node;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn parseSchema(gpa: std.mem.Allocator, src: []const u8) !Schema {
    const v = try std.json.parseFromSlice(std.json.Value, gpa, src, .{});
    defer v.deinit();
    return schema_mod.parse(gpa, v.value);
}

fn feed(g: *Grammar, input: []const u8) !void {
    for (input) |c| {
        const ok = g.acceptByte(c);
        if (!ok) return error.GrammarRejected;
    }
}

test "grammar accepts simple object matching schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "{\"name\":\"alice\"}");
    try testing.expect(g.isComplete());
}

test "grammar rejects missing required" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // Empty object is missing required `name`
    try testing.expectError(error.GrammarRejected, feed(&g, "{}"));
}

test "grammar rejects unknown property when additional=false" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}},"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    // After typing "age" through the prefix-match phase, `e"` tries to close the key — but `age`
    // isn't a known property and additional is false, so it should reject when matching.
    // (Our grammar rejects sooner — when the second char doesn't extend `name`.)
    try testing.expectError(error.GrammarRejected, feed(&g, "{\"a"));
}

test "grammar enforces enum values" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"role":{"enum":["admin","user"]}},"required":["role"]}
    );
    defer schema.deinit();

    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "{\"role\":\"admin\"}");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "{\"role\":\"guest"));
    }
}

test "grammar accepts array of integers" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "[1, 2, 30, -7]");
    try testing.expect(g.isComplete());
}

test "grammar rejects float in integer array" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try testing.expectError(error.GrammarRejected, feed(&g, "[1.5"));
}

test "grammar handles string escapes and unicode" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "\"hi\\n\\u00e9!\"");
    try testing.expect(g.isComplete());
}

test "grammar rejects unescaped control char in string" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"string\"}");
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try testing.expectError(error.GrammarRejected, feed(&g, "\"hi\nthere\""));
}

test "grammar respects minLength and maxLength" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"string","minLength":2,"maxLength":3}
    );
    defer schema.deinit();
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "\"a\""));
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "\"abc\"");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "\"abcd"));
    }
}

test "grammar respects minItems and maxItems" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":3}
    );
    defer schema.deinit();
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "[1]"));
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, "[1,2,3]");
        try testing.expect(g.isComplete());
    }
    {
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try testing.expectError(error.GrammarRejected, feed(&g, "[1,2,3,4"));
    }
}

// The model keeps its own layout inside the root; outside it nothing is admitted.
test "grammar admits free whitespace inside the root value only" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for (" \t\n\r") |ws| try testing.expect(!g.allowedBytes().contains(ws));
    try testing.expect(!g.acceptByte('\n'));
    try feed(&g, "{\n  \"x\" : 42\n}");
    try testing.expect(g.isComplete());
    for (" \t\n\r") |ws| try testing.expect(!g.allowedBytes().contains(ws));
    try testing.expect(!g.acceptByte(' '));
}

test "grammar relaxes anyOf to any-json" {
    var schema = try parseSchema(testing.allocator,
        \\{"anyOf":[{"type":"string"},{"type":"object"}]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "[1,2,3]"); // an array — also accepted under "any"
    try testing.expect(g.isComplete());
}

test "allowedBytes initial returns object opener" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    const mask = g.allowedBytes();
    try testing.expect(mask.contains('{'));
    try testing.expect(!mask.contains('['));
    try testing.expect(!mask.contains('"'));
}

test "allowedBytes after { restricts to property prefixes" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    _ = g.acceptByte('{');
    _ = g.acceptByte('"');
    const mask = g.allowedBytes();
    try testing.expect(mask.contains('n')); // start of "name"
    try testing.expect(mask.contains('a')); // start of "age"
    try testing.expect(!mask.contains('z'));
}

test "no comma after the last property when additionalProperties is false" {
    // The mask is the only thing standing between the model and off-schema
    // output, so a state it can enter must always have a legal next byte. With
    // every declared property seen and `additionalProperties:false`, a comma
    // leads to expect_key where NOTHING is legal — the mask comes back empty,
    // argmax over an all-(-inf) row picks id 0, and the resulting byte kills
    // the grammar (live 2026-08-11: `"!__employee_id__"` spliced into an
    // otherwise conforming object once enforcement switched off).
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for ("{\"name\":\"a\",\"age\":1") |b| try testing.expect(g.acceptByte(b));

    const mask = g.allowedBytes();
    try testing.expect(mask.contains('}'));
    try testing.expect(!mask.contains(','));
    try testing.expect(!g.acceptByte(','));
}

test "comma still allowed while a property remains unseen" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    for ("{\"name\":\"a\"") |b| try testing.expect(g.acceptByte(b));

    const mask = g.allowedBytes();
    try testing.expect(mask.contains(','));
    // `}` is not: `age` is required and still unseen.
    try testing.expect(!mask.contains('}'));
}

test "snapshot/restore roundtrip" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    _ = g.acceptByte('{');
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);

    _ = g.acceptByte('"');
    _ = g.acceptByte('a');
    _ = g.acceptByte('"');
    g.restoreFrom(snap);

    // After restore we're back at expect_first_key_or_close. `"` is allowed
    // (start the required key); `}` is NOT allowed because required `a` is unseen.
    const mask = g.allowedBytes();
    try testing.expect(mask.contains('"'));
    try testing.expect(!mask.contains('}'));
}

test "cruise-app-style nested schema parses sample response" {
    const src =
        \\{
        \\  "type":"object",
        \\  "properties":{
        \\    "blocks":{
        \\      "type":"array",
        \\      "items":{
        \\        "anyOf":[
        \\          {"type":"object","properties":{"type":{"enum":["text"]},"content":{"type":"string"}},"required":["type","content"],"additionalProperties":false}
        \\        ]
        \\      }
        \\    }
        \\  },
        \\  "required":["blocks"],
        \\  "additionalProperties":false
        \\}
    ;
    var schema = try parseSchema(testing.allocator, src);
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try feed(&g, "{\"blocks\":[{\"type\":\"text\",\"content\":\"hi\"}]}");
    try testing.expect(g.isComplete());
}

// A masked model whose real argmax is off-schema falls back to whitespace,
// which the grammar admitted forever; the bar is that a free-whitespace run
// ends and structure is forced.
test "free whitespace is capped so a masked model cannot idle forever" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();

    try testing.expect(g.acceptByte('{'));
    var i: usize = 0;
    while (i < MAX_FREE_WS) : (i += 1) try testing.expect(g.acceptByte('\n'));
    try testing.expect(!g.acceptByte('\n'));
    const capped = g.allowedBytes();
    try testing.expect(!capped.contains(' '));
    try testing.expect(capped.contains('"'));

    // A snapshot carries the run; a structural byte resets it.
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    try feed(&g, "\"x\":");
    try testing.expect(g.acceptByte(' '));
    g.restoreFrom(snap);
    try testing.expect(!g.acceptByte(' '));

    try feed(&g, "\"x\":1}");
    try testing.expect(g.isComplete());
}

fn expectLegal(g: *Grammar, byte: u8, legal: bool) !void {
    const mask = g.allowedBytes();
    try testing.expectEqual(legal, mask.contains(byte));
}

// A number has no closing byte: its end is the stream's end, so a terminable
// root number must accept EOS or the mask leaves only more digits.
test "a terminable root number is complete" {
    var integer = try parseSchema(testing.allocator, "{\"type\":\"integer\"}");
    defer integer.deinit();
    var g = try Grammar.init(testing.allocator, &integer);
    defer g.deinit();
    try testing.expect(!g.isComplete());
    try feed(&g, "-");
    try testing.expect(!g.isComplete());
    try feed(&g, "4");
    try testing.expect(g.isComplete());
    try feed(&g, "2");
    try testing.expect(g.isComplete());
    try expectLegal(&g, '.', false);

    var number = try parseSchema(testing.allocator, "{\"type\":\"number\"}");
    defer number.deinit();
    inline for (.{ "0", "12", "1.5", "-1.5e3", "2E+10" }) |text| {
        var n = try Grammar.init(testing.allocator, &number);
        defer n.deinit();
        try feed(&n, text);
        try testing.expect(n.isComplete());
    }
    inline for (.{ "-", "1.", "1e", "1e+" }) |text| {
        var n = try Grammar.init(testing.allocator, &number);
        defer n.deinit();
        try feed(&n, text);
        try testing.expect(!n.isComplete());
    }
}

test "a nested number is not complete before its parent closes" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "[42");
    try testing.expect(!g.isComplete());
    try feed(&g, "]");
    try testing.expect(g.isComplete());
}

test "root keyword and string values complete on their last byte" {
    inline for (.{
        .{ "{\"type\":\"boolean\"}", "true" },
        .{ "{\"type\":\"boolean\"}", "false" },
        .{ "{\"type\":\"null\"}", "null" },
        .{ "{\"type\":\"string\"}", "\"hi\"" },
    }) |case| {
        var schema = try parseSchema(testing.allocator, case[0]);
        defer schema.deinit();
        var g = try Grammar.init(testing.allocator, &schema);
        defer g.deinit();
        try feed(&g, case[1]);
        try testing.expect(g.isComplete());
    }
}

test "a full array offers only its closing bracket" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"array","items":{"type":"integer"},"maxItems":3}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "[1,2,3");
    try expectLegal(&g, ',', false);
    try feed(&g, "]");
    try testing.expect(g.isComplete());
}

test "an object with no admissible key offers only its closing brace" {
    var schema = try parseSchema(testing.allocator, "{\"type\":\"object\"}");
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{");
    try expectLegal(&g, '"', false);
    try feed(&g, "}");
    try testing.expect(g.isComplete());
}

test "a string at maxLength offers only its closing quote" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"string","maxLength":2}
    );
    defer schema.deinit();
    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "\"a\\n");
    try expectLegal(&g, '\\', false);
    try expectLegal(&g, 'b', false);
    try feed(&g, "\"");
    try testing.expect(g.isComplete());
}

// Every state the grammar can reach has a legal byte or is a finished root.
test "no reachable grammar state is a dead end" {
    const schemas = [_][]const u8{
        "{\"type\":\"integer\"}",
        "{\"type\":\"number\"}",
        "{\"type\":\"object\"}",
        "{\"type\":\"object\",\"additionalProperties\":true}",
        "{\"type\":\"array\",\"maxItems\":2}",
        "{\"type\":\"array\",\"items\":{\"type\":\"object\"},\"minItems\":1,\"maxItems\":2}",
        "{\"type\":\"string\",\"minLength\":1,\"maxLength\":3}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":2},\"b\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"maxItems\":2}},\"required\":[\"a\"]}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\"},\"b\":{\"type\":\"boolean\"}},\"required\":[\"a\",\"b\"]}",
        "{\"type\":\"array\",\"items\":{\"enum\":[\"x\",\"yz\",3]},\"maxItems\":3}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"number\"},\"ab\":{\"type\":\"null\"}},\"required\":[\"a\",\"ab\"]}",
        "{\"type\":\"array\",\"items\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"maxLength\":1},\"maxItems\":1},\"minItems\":1}",
        "{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"string\"}]}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"é😀\":{\"type\":\"null\"},\"ab\":{\"enum\":[\"x\",\"é\",1,10]}},\"required\":[\"a\"],\"additionalProperties\":false}",
        "{\"type\":\"string\",\"minLength\":1,\"maxLength\":2}",
        "{\"type\":\"object\",\"required\":[\"b\"],\"additionalProperties\":{\"type\":\"integer\"}}",
        "{\"type\":\"array\",\"items\":false}",
        "{\"enum\":[1,10,1.5,\"1\",\"😀\"]}",
        "{}",
        "{\"type\":\"array\",\"items\":{\"$ref\":\"#\"}}",
        "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"v\":{\"type\":\"integer\"}},\"required\":[\"v\"],\"additionalProperties\":false}",
        "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"meta\":{\"type\":\"object\",\"additionalProperties\":false}},\"required\":[\"meta\"],\"additionalProperties\":false}",
        "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"items\":{\"type\":\"array\",\"items\":{\"type\":\"object\"},\"minItems\":1}},\"additionalProperties\":false}",
    };
    for (schemas) |src| {
        var schema = try parseSchema(testing.allocator, src);
        defer schema.deinit();
        // A random walk samples the states: 12 walks a schema, each up to 300 bytes deep.
        var seed: u64 = 0;
        while (seed < 12) : (seed += 1) {
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            var g = try Grammar.init(testing.allocator, &schema);
            defer g.deinit();
            var steps: usize = 0;
            while (steps < 300 and !g.isComplete()) : (steps += 1) {
                const mask = g.allowedBytes();
                var legal: [256]u8 = undefined;
                var n: usize = 0;
                for (0..256) |b| {
                    if (mask.contains(@intCast(b)) and !isWs(@intCast(b))) {
                        legal[n] = @intCast(b);
                        n += 1;
                    }
                }
                if (n == 0) {
                    std.debug.print("dead end: schema {s} seed {d} step {d}\n", .{ src, seed, steps });
                    return error.GrammarDeadEnd;
                }
                try testing.expect(g.acceptByte(legal[rnd.uintLessThan(usize, n)]));
            }
        }
    }
}

test "a value whose schema names no type accepts any object" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","required":["meta"],"properties":{"meta":{"description":"free-form"}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"meta\":{\"k\":[1,{\"x\":null}]}}");
    try testing.expect(g.isComplete());
}

test "grammar enforces a $ref into $defs like the inlined schema" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false,"required":["facts"],
        \\ "properties":{"facts":{"type":"array","items":{"$ref":"#/$defs/Fact"}}},
        \\ "$defs":{"Fact":{"type":"object","additionalProperties":false,"required":["kind"],
        \\   "properties":{"kind":{"enum":["fact"]}}}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"facts\":[{\"kind\":\"fact\"}]}");
    try testing.expect(g.isComplete());

    var bad = try Grammar.init(testing.allocator, &schema);
    defer bad.deinit();
    try testing.expectError(error.GrammarRejected, feed(&bad, "{\"facts\":[false"));
}

test "grammar enforces a recursive $ref at every depth" {
    var schema = try parseSchema(testing.allocator,
        \\{"type":"object","additionalProperties":false,"required":["name"],
        \\ "properties":{"name":{"type":"string"},"children":{"type":"array","items":{"$ref":"#"}}}}
    );
    defer schema.deinit();

    var g = try Grammar.init(testing.allocator, &schema);
    defer g.deinit();
    try feed(&g, "{\"name\":\"a\",\"children\":[{\"name\":\"b\",\"children\":[{\"name\":\"c\"}]}]}");
    try testing.expect(g.isComplete());

    var bad = try Grammar.init(testing.allocator, &schema);
    defer bad.deinit();
    try testing.expectError(error.GrammarRejected, feed(&bad, "{\"name\":\"a\",\"children\":[{\"x"));
}

/// Whether the grammar takes `doc` whole as a finished value of `schema_src`.
fn conforms(gpa: std.mem.Allocator, schema_src: []const u8, doc: []const u8) !bool {
    var schema = try parseSchema(gpa, schema_src);
    defer schema.deinit();
    var g = try Grammar.init(gpa, &schema);
    defer g.deinit();
    for (doc) |b| if (!g.acceptByte(b)) return false;
    return g.isComplete();
}

// The grammar admits a document exactly when it is valid under the schema: never a valid one masked away, never an
// invalid one let through. Lengths count characters and strings compare by decoded value, as JSON Schema does.
test "the grammar admits exactly the documents the schema accepts" {
    const Case = struct { schema: []const u8, doc: []const u8, valid: bool };
    const max2 = "{\"type\":\"string\",\"maxLength\":2}";
    const max1 = "{\"type\":\"string\",\"maxLength\":1}";
    const min2 = "{\"type\":\"string\",\"minLength\":2}";
    const req_b = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"b\"],\"additionalProperties\":true}";
    const extra_int = "{\"type\":\"object\",\"required\":[\"b\"],\"additionalProperties\":{\"type\":\"integer\"}}";
    const key_a = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"],\"additionalProperties\":false}";
    const no_x = "{\"type\":\"object\",\"properties\":{\"x\":false},\"additionalProperties\":true}";
    const nums = "{\"enum\":[1,10,1.5,\"1\"]}";
    const cases = [_]Case{
        .{ .schema = max2, .doc = "\"éé\"", .valid = true },
        .{ .schema = max2, .doc = "\"ééé\"", .valid = false },
        .{ .schema = max2, .doc = "\"日本\"", .valid = true },
        .{ .schema = min2, .doc = "\"é\"", .valid = false },
        .{ .schema = min2, .doc = "\"\\u00e9\"", .valid = false },
        .{ .schema = min2, .doc = "\"é\\n\"", .valid = true },
        .{ .schema = max1, .doc = "\"😀\"", .valid = true },
        .{ .schema = max1, .doc = "\"\\ud83d\\ude00\"", .valid = true },
        .{ .schema = max1, .doc = "\"\\u00e9\\u00e9\"", .valid = false },
        .{ .schema = max1, .doc = "\"\\ud83dx\"", .valid = false },
        .{ .schema = req_b, .doc = "{\"a\":1}", .valid = false },
        .{ .schema = req_b, .doc = "{\"a\":1,\"b\":[2]}", .valid = true },
        .{ .schema = extra_int, .doc = "{\"b\":\"x\"}", .valid = false },
        .{ .schema = extra_int, .doc = "{\"c\":1,\"b\":2}", .valid = true },
        .{ .schema = extra_int, .doc = "{\"b\":2,\"c\":true}", .valid = false },
        .{ .schema = key_a, .doc = "{\"\\u0061\":1}", .valid = true },
        .{ .schema = key_a, .doc = "{\"\\u0062\":1}", .valid = false },
        .{ .schema = "{\"type\":\"string\",\"enum\":[\"é\"]}", .doc = "\"\\u00e9\"", .valid = true },
        .{ .schema = "{\"enum\":[\"😀\",\"x\"]}", .doc = "\"\\ud83d\\ude00\"", .valid = true },
        .{ .schema = "{\"enum\":[\"😀\",\"x\"]}", .doc = "\"\\ud83d\"", .valid = false },
        .{ .schema = "{\"type\":\"array\",\"items\":false}", .doc = "[]", .valid = true },
        .{ .schema = "{\"type\":\"array\",\"items\":false}", .doc = "[1]", .valid = false },
        .{ .schema = no_x, .doc = "{\"x\":1}", .valid = false },
        .{ .schema = no_x, .doc = "{\"y\":1}", .valid = true },
        .{ .schema = nums, .doc = "10", .valid = true },
        .{ .schema = nums, .doc = "1", .valid = true },
        .{ .schema = nums, .doc = "1.5", .valid = true },
        .{ .schema = nums, .doc = "\"1\"", .valid = true },
        .{ .schema = nums, .doc = "15", .valid = false },
        .{ .schema = "{\"type\":\"array\",\"items\":{\"enum\":[1,10]}}", .doc = "[10,1]", .valid = true },
    };
    for (cases) |c| {
        const got = try conforms(testing.allocator, c.schema, c.doc);
        errdefer std.debug.print("\nschema {s}\ndoc {s}: admitted={}\n", .{ c.schema, c.doc, got });
        try testing.expectEqual(c.valid, got);
    }
}

// A schema's size is no limit: every enum member and every property stays reachable and required.
test "the grammar enforces enums and objects past 64 members and names past 256 bytes" {
    const a = testing.allocator;
    var src: std.ArrayListUnmanaged(u8) = .empty;
    defer src.deinit(a);
    try src.appendSlice(a, "{\"enum\":[");
    for (0..200) |i| try src.print(a, "{s}\"v{d}\"", .{ if (i > 0) "," else "", i });
    try src.appendSlice(a, "]}");
    try testing.expect(try conforms(a, src.items, "\"v64\""));
    try testing.expect(try conforms(a, src.items, "\"v199\""));
    try testing.expect(!try conforms(a, src.items, "\"v200\""));

    src.clearRetainingCapacity();
    try src.appendSlice(a, "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{");
    for (0..65) |i| try src.print(a, "{s}\"p{d:0>3}\":{{\"type\":\"integer\"}}", .{ if (i > 0) "," else "", i });
    try src.appendSlice(a, "},\"required\":[");
    for (0..65) |i| try src.print(a, "{s}\"p{d:0>3}\"", .{ if (i > 0) "," else "", i });
    try src.appendSlice(a, "]}");
    var doc: std.ArrayListUnmanaged(u8) = .empty;
    defer doc.deinit(a);
    try doc.append(a, '{');
    for (0..64) |i| try doc.print(a, "{s}\"p{d:0>3}\":0", .{ if (i > 0) "," else "", i });
    const missing_last = doc.items.len;
    try doc.append(a, '}');
    try testing.expect(!try conforms(a, src.items, doc.items));
    doc.shrinkRetainingCapacity(missing_last);
    try doc.appendSlice(a, ",\"p064\":0}");
    try testing.expect(try conforms(a, src.items, doc.items));

    const long: [300]u8 = @splat('k');
    const long_schema = "{\"type\":\"object\",\"properties\":{\"" ++ long ++ "\":{\"type\":\"null\"}},\"required\":[\"" ++ long ++ "\"]}";
    try testing.expect(try conforms(a, long_schema, "{\"" ++ long ++ "\":null}"));
}

test "nesting at MAX_STACK - 1 masks { and [ so constraints stay alive through closing (M-01)" {
    const a = testing.allocator;

    // 1. Free-form JSON (`{}` -> any): 63 nested `[`s leave only scalar values and `]`.
    {
        var schema = try parseSchema(a, "{}");
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();

        for (0..MAX_STACK - 1) |_| try testing.expect(g.acceptByte('['));
        try testing.expectEqual(@as(usize, MAX_STACK - 1), @as(usize, g.stack_len));
        try testing.expect(!g.isDead());

        const mask = g.allowedBytes();
        try testing.expect(!mask.contains('['));
        try testing.expect(!mask.contains('{'));
        try testing.expect(mask.contains(']'));
        try testing.expect(mask.contains('1'));
        try testing.expect(mask.contains('"'));
        try testing.expect(mask.contains('t'));

        try testing.expect(!g.acceptByte('['));
        try testing.expect(!g.acceptByte('{'));
        try testing.expect(!g.isDead());

        try feed(&g, "1");
        for (0..MAX_STACK - 1) |_| try testing.expect(g.acceptByte(']'));
        try testing.expect(!g.isDead());
        try testing.expect(g.isComplete());
    }

    // 2. Free-form object (`additionalProperties: true`): 63 nested `{"a":` masks `{`/`[` before frame 64.
    {
        var schema = try parseSchema(a, "{\"type\":\"object\",\"additionalProperties\":true}");
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();

        for (0..MAX_STACK - 1) |_| try feed(&g, "{\"a\":");
        try testing.expectEqual(@as(usize, MAX_STACK - 1), @as(usize, g.stack_len));
        try testing.expect(!g.isDead());

        const mask = g.allowedBytes();
        try testing.expect(!mask.contains('{'));
        try testing.expect(!mask.contains('['));
        try testing.expect(mask.contains('t'));
        try testing.expect(mask.contains('"'));
        try testing.expect(mask.contains('1'));

        try testing.expect(!g.acceptByte('{'));
        try testing.expect(!g.acceptByte('['));
        try testing.expect(!g.isDead());

        try feed(&g, "true");
        for (0..MAX_STACK - 1) |_| try testing.expect(g.acceptByte('}'));
        try testing.expect(!g.isDead());
        try testing.expect(g.isComplete());
    }

    // 3. Recursive typed array and object schemas stay dead-end-free at depth 63.
    {
        var arr_schema = try parseSchema(a, "{\"type\":\"array\",\"items\":{\"$ref\":\"#\"}}");
        defer arr_schema.deinit();
        var g = try Grammar.init(a, &arr_schema);
        defer g.deinit();

        for (0..MAX_STACK - 1) |_| try testing.expect(g.acceptByte('['));
        const mask = g.allowedBytes();
        try testing.expect(!mask.contains('['));
        try testing.expect(!mask.contains('{'));
        try testing.expect(mask.contains(']'));
        for (0..MAX_STACK - 1) |_| try testing.expect(g.acceptByte(']'));
        try testing.expect(!g.isDead());
        try testing.expect(g.isComplete());
    }
    {
        var obj_schema = try parseSchema(
            a,
            "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"v\":{\"type\":\"integer\"}},\"required\":[\"v\"],\"additionalProperties\":false}",
        );
        defer obj_schema.deinit();
        var g = try Grammar.init(a, &obj_schema);
        defer g.deinit();

        for (0..MAX_STACK - 2) |_| try feed(&g, "{\"c\":");
        try testing.expect(g.acceptByte('{'));
        try testing.expectEqual(@as(usize, MAX_STACK - 1), @as(usize, g.stack_len));
        // At depth 63, `"c"` requires a nested object at frame 64 and must be masked out; only `"v"` is eligible.
        try testing.expect(g.acceptByte('"'));
        const key_mask = g.allowedBytes();
        try testing.expect(key_mask.contains('v'));
        try testing.expect(!key_mask.contains('c'));
        try feed(&g, "v\":1");
        const after_mask = g.allowedBytes();
        try testing.expect(!after_mask.contains(','));
        try testing.expect(after_mask.contains('}'));
        try testing.expect(g.acceptByte('}'));
        for (0..MAX_STACK - 2) |_| try feed(&g, ",\"v\":1}");
        try testing.expect(!g.isDead());
        try testing.expect(g.isComplete());
    }
}

test "required nested container and minItems>=1 container array stay dead-end-free via min_depth (M-01)" {
    const a = testing.allocator;

    // Repro 1: recursive object with a required nested object property (`meta`, min_depth=1 -> root min_depth=2).
    // At frame 62 (`len == MAX_STACK - 2`), `"c"` (min_depth=2 -> 63+2 > 64) must be masked out while `"meta"` fits.
    {
        var schema = try parseSchema(
            a,
            "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"meta\":{\"type\":\"object\",\"additionalProperties\":false}},\"required\":[\"meta\"],\"additionalProperties\":false}",
        );
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();

        for (0..MAX_STACK - 3) |_| try feed(&g, "{\"c\":");
        try testing.expect(g.acceptByte('{'));
        try testing.expectEqual(@as(usize, MAX_STACK - 2), @as(usize, g.stack_len));

        try testing.expect(g.acceptByte('"'));
        const key_mask = g.allowedBytes();
        try testing.expect(key_mask.contains('m'));
        try testing.expect(!key_mask.contains('c'));

        try feed(&g, "meta\":{}");
        const after_mask = g.allowedBytes();
        try testing.expect(!after_mask.contains(','));
        try testing.expect(after_mask.contains('}'));
        try testing.expect(g.acceptByte('}'));
        for (0..MAX_STACK - 3) |_| try feed(&g, ",\"meta\":{}}");
        try testing.expect(!g.isDead());
        try testing.expect(g.isComplete());
    }

    // Repro 2: recursive object with optional `items` array (`minItems:1`, `items:{type:object}`, min_depth=2).
    // At frame 62 (`len == MAX_STACK - 2`), `"items"` (63+2 > 64) must be masked out so it cannot dead-end at frame 63.
    {
        var schema = try parseSchema(
            a,
            "{\"type\":\"object\",\"properties\":{\"c\":{\"$ref\":\"#\"},\"items\":{\"type\":\"array\",\"items\":{\"type\":\"object\"},\"minItems\":1}},\"additionalProperties\":false}",
        );
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();

        for (0..MAX_STACK - 3) |_| try feed(&g, "{\"c\":");
        try testing.expect(g.acceptByte('{'));
        try testing.expectEqual(@as(usize, MAX_STACK - 2), @as(usize, g.stack_len));

        try testing.expect(g.acceptByte('"'));
        const key_mask = g.allowedBytes();
        try testing.expect(key_mask.contains('c'));
        try testing.expect(!key_mask.contains('i'));
        try feed(&g, "c\":{}");
        try testing.expect(g.acceptByte('}'));
        for (0..MAX_STACK - 3) |_| try testing.expect(g.acceptByte('}'));
        try testing.expect(!g.isDead());
        try testing.expect(g.isComplete());
    }
}

test "maxLength: 0 rejects raw UTF-8 continuation bytes" {
    try testing.expect(!try conforms(testing.allocator, "{\"type\":\"string\",\"maxLength\":0}", "\"\x80\x80\x80\x80\x80\x80\x80\x80\""));
    try testing.expect(try conforms(testing.allocator, "{\"type\":\"string\",\"maxLength\":0}", "\"\""));
}

test "maxLength: 1 rejects stray continuation bytes, truncated leads, and invalid UTF-8 sequences" {
    const schema = "{\"type\":\"string\",\"maxLength\":1}";
    try testing.expect(!try conforms(testing.allocator, schema, "\"a\x80\x80\x80\""));
    try testing.expect(!try conforms(testing.allocator, schema, "\"\xF0\""));
    try testing.expect(!try conforms(testing.allocator, schema, "\"\xC0\xAF\""));
    try testing.expect(!try conforms(testing.allocator, schema, "\"\xE0\x80\xAF\""));
    try testing.expect(!try conforms(testing.allocator, schema, "\"\xED\xA0\x80\""));
    try testing.expect(!try conforms(testing.allocator, schema, "\"\xF4\x90\x80\x80\""));
    try testing.expect(!try conforms(testing.allocator, schema, "\"\xF5\x80\x80\x80\""));
    try testing.expect(try conforms(testing.allocator, schema, "\"😀\""));
}

test "R5C-10: JSON grammar must reject invalid lone UTF-16 surrogate escapes that fail strict std.json parsing" {
    const a = testing.allocator;
    const schema = "{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\"}},\"required\":[\"s\"],\"additionalProperties\":false}";
    // Valid surrogate pair (U+1F600) must still be accepted.
    try testing.expect(try conforms(a, schema, "{\"s\":\"\\uD83D\\uDE00\"}"));
    // Invalid lone high surrogate, lone low surrogate, and high surrogate followed by non-low surrogate
    // are all rejected by std.json.parseFromSlice and must NOT be admitted by the constrained grammar.
    for ([_][]const u8{
        "{\"s\":\"\\uD83D\"}",
        "{\"s\":\"\\uDC00\"}",
        "{\"s\":\"\\uD83Da\"}",
        "{\"s\":\"\\uD83D\\u0041\"}",
        "{\"s\":\"\\uD83D\\n\"}",
    }) |bad_json| {
        try testing.expectError(error.SyntaxError, std.json.parseFromSlice(std.json.Value, a, bad_json, .{}));
        try testing.expect(!try conforms(a, schema, bad_json));
    }

    // Free-mode object keys (`additionalProperties: true`) must enforce the same UTF-16 surrogate pairing.
    const free_obj = "{\"type\":\"object\",\"additionalProperties\":true}";
    try testing.expect(try conforms(a, free_obj, "{\"\\uD83D\\uDE00\":1}"));
    for ([_][]const u8{
        "{\"\\uD83D\":1}",
        "{\"\\uDC00\":1}",
        "{\"\\uD83Da\":1}",
        "{\"\\uD83D\\u0041\":1}",
    }) |bad_key_json| {
        try testing.expectError(error.SyntaxError, std.json.parseFromSlice(std.json.Value, a, bad_key_json, .{}));
        try testing.expect(!try conforms(a, free_obj, bad_key_json));
    }
}

/// Reference brute-force `allowedBytes`: tries every byte 0..255 via `tryAdvance`.
fn bruteAllowedBytes(g: *Grammar) !ByteMask {
    var mask = ByteMask.empty();
    if (g.dead) return mask;
    const snap = try g.snapshot();
    defer g.discardSnapshot(snap);
    var b: u16 = 0;
    while (b < 256) : (b += 1) {
        g.restoreFromPtr(&snap);
        if (g.tryAdvance(@intCast(b))) mask.add(@intCast(b));
    }
    g.restoreFromPtr(&snap);
    return mask;
}

test "allowedBytes: analytical bit-exact parity with 256-byte trial across schemas, escapes, surrogates, and depth limits" {
    const a = testing.allocator;
    const Case = struct { schema: []const u8, doc: []const u8 };
    const cases = [_]Case{
        // Declared keys with \uXXXX escapes, surrogates, control chars, quotes, and multi-byte UTF-8
        .{
            .schema = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"a\\nb\":{\"type\":\"null\"},\"a\\\"b\":{\"type\":\"boolean\"},\"é😀\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":3}},\"required\":[\"a\"],\"additionalProperties\":false}",
            .doc = "{\"\\u0061\": 42, \"a\\nb\": null, \"a\\\"b\": true, \"\\u00e9\\ud83d\\ude00\": \"\\ud83d\\ude00\\n\"}",
        },
        // Free-form keys (additionalProperties: true) with escape/surrogate & ineligible key ("x": false)
        .{
            .schema = "{\"type\":\"object\",\"properties\":{\"x\":false,\"ok\":{\"type\":\"number\"}},\"additionalProperties\":true}",
            .doc = "{\"\\u006f\\u006b\": -0.5e+2, \"\\ud83d\\ude00\": [1, \"hi\", {}]}",
        },
        // Mixed numeric & string enums with prefix overlap (1, 10, 1.5, "1", "é", "😀", "a\nb")
        .{
            .schema = "{\"type\":\"array\",\"items\":{\"enum\":[1,10,1.5,\"1\",\"é\",\"😀\",\"a\\nb\"]},\"minItems\":1,\"maxItems\":5}",
            .doc = "[1, 10, 1.5, \"\\u0031\", \"\\ud83d\\ude00\"]",
        },
        // Unbounded & free whitespace runs up to MAX_FREE_WS
        .{
            .schema = "{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"integer\"}},\"required\":[\"v\"],\"additionalProperties\":false}",
            .doc = "{                \"v\" : 0}",
        },
        // Root number / integer / boolean / null / string
        .{ .schema = "{\"type\":\"integer\"}", .doc = "-123" },
        .{ .schema = "{\"type\":\"number\"}", .doc = "-0.25E-3" },
        .{ .schema = "{\"type\":\"boolean\"}", .doc = "false" },
        .{ .schema = "{\"type\":\"null\"}", .doc = "null" },
        .{ .schema = "{\"type\":\"string\",\"minLength\":2,\"maxLength\":2}", .doc = "\"é😀\"" },
    };

    for (cases) |c| {
        var schema = try parseSchema(a, c.schema);
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();

        for (c.doc) |byte| {
            const fast = g.allowedBytes();
            const brute = try bruteAllowedBytes(&g);
            try testing.expectEqual(brute.bits, fast.bits);
            try testing.expect(g.acceptByte(byte));
        }
        const fast_end = g.allowedBytes();
        const brute_end = try bruteAllowedBytes(&g);
        try testing.expectEqual(brute_end.bits, fast_end.bits);
    }

    // Heap-fallback Snapshot test (> 512 properties so seen_len > 8 inline words) + allowedBytes parity.
    var big_src: std.ArrayListUnmanaged(u8) = .empty;
    defer big_src.deinit(a);
    try big_src.appendSlice(a, "{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{");
    for (0..600) |i| try big_src.print(a, "{s}\"p{d:0>3}\":{{\"type\":\"integer\"}}", .{ if (i > 0) "," else "", i });
    try big_src.appendSlice(a, "}}");
    var big_schema = try parseSchema(a, big_src.items);
    defer big_schema.deinit();
    var big_g = try Grammar.init(a, &big_schema);
    defer big_g.deinit();
    for ("{\"p000\":1,\"p599\":2}") |byte| {
        const fast = big_g.allowedBytes();
        const brute = try bruteAllowedBytes(&big_g);
        try testing.expectEqual(brute.bits, fast.bits);
        try testing.expect(big_g.acceptByte(byte));
    }

    // MAX_STACK - 1 nesting boundary parity.
    {
        var schema = try parseSchema(a, "{}");
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        for (0..MAX_STACK - 1) |_| try testing.expect(g.acceptByte('['));
        const fast = g.allowedBytes();
        const brute = try bruteAllowedBytes(&g);
        try testing.expectEqual(brute.bits, fast.bits);
    }
}

test "Grammar infallibility: zero heap allocs for inline seen, pre-allocated seen_heap for deep recursive nesting" {
    const a = testing.allocator;
    // 1. Non-recursive schema with <= 8 seen words: Grammar.init succeeds even with failing_allocator!
    {
        var schema = try parseSchema(a, "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"object\",\"properties\":{\"c\":{\"type\":\"string\"}}}},\"required\":[\"a\"]}");
        defer schema.deinit();
        try testing.expect(schema.max_seen_words <= Grammar.seen_inline_cap);
        var g = try Grammar.init(testing.failing_allocator, &schema);
        defer g.deinit();
        try testing.expect(g.seen_heap == null);
        try feed(&g, "{\"a\":1,\"b\":{\"c\":\"ok\"}}");
        try testing.expect(g.isComplete());
    }

    // 2. Deep recursive object schema (> 8 simultaneous seen words across 20 nested objects):
    // Grammar.init pre-allocates seen_heap once; all acceptByte / snapshotIntoSlot / restoreFromPtr
    // operations execute with zero further heap allocations.
    {
        var schema = try parseSchema(a, "{\"type\":\"object\",\"properties\":{\"n\":{\"$ref\":\"#\"},\"v\":{\"type\":\"integer\"}},\"additionalProperties\":false}");
        defer schema.deinit();
        try testing.expect(schema.max_seen_words > Grammar.seen_inline_cap);
        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        try testing.expect(g.seen_heap != null);

        // Open 20 nested objects (20 seen words > 8 inline cap) and verify snapshotIntoSlot 0/1/2 + restoreFromPtr.
        for (0..20) |_| try feed(&g, "{\"n\":");
        try testing.expect(g.seen_len == 20);
        var s0: Grammar.Snapshot = undefined;
        var s1: Grammar.Snapshot = undefined;
        var s2: Grammar.Snapshot = undefined;
        g.snapshotIntoSlot(0, &s0);
        try testing.expect(g.acceptByteFast('{'));
        g.snapshotIntoSlot(1, &s1);
        try testing.expect(g.acceptByteFast('"'));
        g.snapshotIntoSlot(2, &s2);
        try testing.expect(g.acceptByteFast('v'));
        // Restore out of order and confirm exact state parity.
        g.restoreFromPtr(&s2);
        try testing.expect(g.allowedBytes().contains('v'));
        g.restoreFromPtr(&s1);
        try testing.expect(g.allowedBytes().contains('"'));
        g.restoreFromPtr(&s0);
        try testing.expectEqual(@as(u32, 20), g.seen_len);
        // Close all 20 objects cleanly.
        try feed(&g, "{}");
        for (0..20) |_| try testing.expect(g.acceptByte('}'));
        try testing.expect(g.isComplete());
        try testing.expectEqual(@as(u32, 0), g.seen_len);
    }
}

test "Grammar: MAX_STACK deep recursive multi-word seen, 512/513 boundary, mutual $ref, and acceptByte slot-0 isolation" {
    const a = testing.allocator;

    // 1. Recursive object with 130 properties (3 seen words per frame) descended all the way to MAX_STACK=64!
    {
        var sb: std.ArrayList(u8) = .empty;
        defer sb.deinit(a);
        try sb.appendSlice(a, "{\"type\":\"object\",\"properties\":{\"rec\":{\"$ref\":\"#\"}");
        for (0..129) |i| {
            try sb.print(a, ",\"p{d:0>3}\":{{\"type\":\"integer\"}}", .{i});
        }
        try sb.appendSlice(a, "},\"additionalProperties\":false}");

        var schema = try parseSchema(a, sb.items);
        defer schema.deinit();
        // 130 properties -> ceil(130/64) = 3 seen words per object frame; max depth = 64 -> 192 words.
        try testing.expectEqual(@as(u32, 3 * MAX_STACK), schema.max_seen_words);

        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        try testing.expect(g.seen_heap != null);
        try testing.expectEqual(@as(u32, 3 * MAX_STACK), g.seen_cap);

        // Open 62 nested objects via "rec": (frames 0..61 open; child frame 62 is pushed when '{' arrives).
        for (0..MAX_STACK - 2) |_| {
            try feed(&g, "{\"rec\":");
        }
        try testing.expectEqual(@as(u8, MAX_STACK - 2), g.stack_len);
        try testing.expectEqual(@as(u32, 3 * (MAX_STACK - 2)), g.seen_len);

        // Open the 63rd (deepest legal) object: pushes frame 62 (stack_len == 63) and uses words [186..189).
        try testing.expect(g.acceptByte('{'));
        try testing.expectEqual(@as(u8, MAX_STACK - 1), g.stack_len);
        try testing.expectEqual(@as(u32, 3 * (MAX_STACK - 1)), g.seen_len);

        // At depth 63, "rec" cannot open a 64th object (63 + 1 + 1 > 64),
        // so opening "rec" must be rejected cleanly without overflowing stack or seen!
        try testing.expect(!g.allowedBytes().contains('{'));
        try feed(&g, "\"p000\":1,\"p064\":2,\"p128\":3");

        // Exercise all 3 public scratch snapshot slots at max legal seen_len == 189 with distinct
        // mutations across words 0/1/2, using acceptByte() (must NOT alias slot 0!).
        var s0: Grammar.Snapshot = undefined;
        var s1: Grammar.Snapshot = undefined;
        var s2: Grammar.Snapshot = undefined;
        g.snapshotIntoSlot(0, &s0);
        try feed(&g, ",\"p001\":10");
        g.snapshotIntoSlot(1, &s1);
        try feed(&g, ",\"p065\":20");
        g.snapshotIntoSlot(2, &s2);
        try feed(&g, ",\"p127\":30");

        // Verify out-of-order restores preserve exact seen bits across all 3 words of frame 62
        // even after acceptByte() ran while s0/s1/s2 were live.
        g.restoreFromPtr(&s0);
        try testing.expectEqual(@as(u32, 3 * (MAX_STACK - 1)), g.seen_len);
        // p001, p065, p127 must all be unseen again in s0!
        try feed(&g, ",\"p001\":1,\"p065\":2,\"p127\":3}");
        g.restoreFromPtr(&s2);
        // In s2, p001 and p065 were seen, p127 was NOT seen yet!
        try testing.expect(!g.acceptByte('x'));
        try feed(&g, ",\"p127\":3}");
        g.restoreFromPtr(&s2);
        // Duplicate p065 must be rejected in s2!
        {
            var rejected = false;
            for (",\"p065\"") |ch| {
                if (!g.acceptByte(ch)) {
                    rejected = true;
                    break;
                }
            }
            try testing.expect(rejected);
        }
        g.restoreFromPtr(&s1);
        // In s1, p001 seen, p065 unseen!
        try feed(&g, ",\"p065\":9}");
        // Close all 63 objects cleanly from s0.
        g.restoreFromPtr(&s0);
        for (0..MAX_STACK - 1) |_| try testing.expect(g.acceptByte('}'));
        try testing.expect(g.isComplete());
        try testing.expectEqual(@as(u32, 0), g.seen_len);
    }

    // 2. Exact inline/heap boundary: 512 props (8 words -> inline!) vs 513 props (9 words -> heap!)
    for ([_]usize{ 64, 65, 512, 513 }) |nprops| {
        var sb: std.ArrayList(u8) = .empty;
        defer sb.deinit(a);
        try sb.appendSlice(a, "{\"type\":\"object\",\"properties\":{");
        for (0..nprops) |i| {
            if (i > 0) try sb.append(a, ',');
            try sb.print(a, "\"k{d:0>4}\":{{\"type\":\"integer\"}}", .{i});
        }
        try sb.appendSlice(a, "},\"additionalProperties\":false}");
        var schema = try parseSchema(a, sb.items);
        defer schema.deinit();
        const want_words: u32 = @intCast((nprops + 63) / 64);
        try testing.expectEqual(want_words, schema.max_seen_words);

        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        try testing.expectEqual(nprops > 512, g.seen_heap != null);

        var buf: [32]u8 = undefined;
        const last_key = try std.fmt.bufPrint(&buf, "{{\"k{d:0>4}\":1", .{nprops - 1});
        try feed(&g, last_key);
        try testing.expectEqual(want_words, g.seen_len);

        // Snapshot into slot 0, slot 1, slot 2, plus heap-owned snapshot().
        var s0: Grammar.Snapshot = undefined;
        g.snapshotIntoSlot(0, &s0);
        const owned = try g.snapshot();
        defer g.discardSnapshot(owned);
        for (",\"k0000\":2}") |ch| try testing.expect(g.acceptByteFast(ch));
        try testing.expect(g.isComplete());

        g.restoreFromPtr(&s0);
        try testing.expectEqual(want_words, g.seen_len);
        // Last key was already seen in s0, so repeating it must fail.
        var dup_buf: [32]u8 = undefined;
        const dup_key = try std.fmt.bufPrint(&dup_buf, ",\"k{d:0>4}\"", .{nprops - 1});
        var dup_rej = false;
        for (dup_key) |ch| {
            if (!g.acceptByteFast(ch)) {
                dup_rej = true;
                break;
            }
        }
        try testing.expect(dup_rej);

        g.restoreFrom(owned);
        try testing.expect(g.acceptByte('}'));
        try testing.expect(g.isComplete());
    }

    // 3. Mutually recursive $ref through array & additionalProperties to full MAX_STACK=64!
    {
        const src =
            \\{
            \\  "$defs": {
            \\    "A": { "type": "object", "properties": { "arr": { "type": "array", "items": { "$ref": "#/$defs/B" } } }, "additionalProperties": { "$ref": "#/$defs/B" } },
            \\    "B": { "type": "object", "properties": { "a": { "$ref": "#/$defs/A" }, "v": { "type": "integer" } }, "additionalProperties": false }
            \\  },
            \\  "$ref": "#/$defs/A"
            \\}
        ;
        var schema = try parseSchema(a, src);
        defer schema.deinit();
        var g = try Grammar.init(a, &schema);
        defer g.deinit();
        // Alternate A -> additionalProperties("x") -> B -> "a" -> A -> "arr" -> [ B -> "a" -> A ... ]
        var depth: usize = 0;
        var close_stack: [MAX_STACK]u8 = undefined;
        var close_len: usize = 0;
        // Descend 30 A-B pairs (60 frames) via A."x":B."a":A, then A."x":B{} -> 62 objects total.
        for (0..30) |_| {
            try feed(&g, "{\"x\":{\"a\":");
            close_stack[close_len] = '}';
            close_len += 1;
            close_stack[close_len] = '}';
            close_len += 1;
            depth += 2;
        }
        try feed(&g, "{\"x\":{}");
        try testing.expect(g.acceptByte('}'));
        while (close_len > 0) {
            close_len -= 1;
            try testing.expect(g.acceptByte(close_stack[close_len]));
        }
        try testing.expect(g.isComplete());
        try testing.expectEqual(@as(u32, 0), g.seen_len);
    }
}

test "repro: enum and const honor sibling type, length, item, and numeric constraints" {
    const a = testing.allocator;

    // Codepoint maxLength filters out "éé" while keeping "é".
    const s1 = "{\"type\":\"string\",\"enum\":[\"é\",\"éé\"],\"maxLength\":1}";
    try testing.expect(try conforms(a, s1, "\"é\""));
    try testing.expect(!try conforms(a, s1, "\"éé\""));

    // Impossible const + maxLength collapses to `.never` (refused as false schema at root, pruned inside anyOf,
    // and disallowed as an optional object property).
    const s2 = "{\"type\":\"string\",\"const\":\"éé\",\"maxLength\":1}";
    if (parseSchema(a, s2)) |ok| {
        var s = ok;
        s.deinit();
        return error.TestExpectedError;
    } else |err| {
        try testing.expectEqual(error.InvalidSchema, err);
    }
    const s2_any = "{\"anyOf\":[{\"type\":\"string\",\"const\":\"éé\",\"maxLength\":1},{\"type\":\"null\"}]}";
    var any_schema = try parseSchema(a, s2_any);
    defer any_schema.deinit();
    try testing.expectEqual(@as(usize, 1), any_schema.root.any_of_options.len);
    try testing.expectEqual(.null_, any_schema.root.any_of_options[0].kind);
    const s2_obj = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"const\":\"éé\",\"maxLength\":1}},\"additionalProperties\":false}";
    try testing.expect(try conforms(a, s2_obj, "{}"));
    try testing.expect(!try conforms(a, s2_obj, "{\"a\":\"éé\"}"));

    // Sibling type filters out non-integer enum entries.
    const s3 = "{\"type\":\"integer\",\"enum\":[1,\"bad\",1.5]}";
    try testing.expect(try conforms(a, s3, "1"));
    try testing.expect(!try conforms(a, s3, "\"bad\""));
    try testing.expect(!try conforms(a, s3, "1.5"));

    // Sibling array item bounds and numeric bounds filter enum entries.
    const s4 = "{\"type\":\"array\",\"enum\":[[1],[1,2]],\"maxItems\":1}";
    try testing.expect(try conforms(a, s4, "[1]"));
    try testing.expect(!try conforms(a, s4, "[1,2]"));

    const s5 = "{\"type\":\"number\",\"enum\":[0,5,10],\"minimum\":1,\"maximum\":9}";
    try testing.expect(try conforms(a, s5, "5"));
    try testing.expect(!try conforms(a, s5, "0"));
    try testing.expect(!try conforms(a, s5, "10"));

    // Non-string enum schemas ignore inapplicable string keywords (matching `parseSingleType`).
    const s6 = "{\"type\":\"integer\",\"enum\":[1,2],\"pattern\":\"(unclosed\",\"minLength\":5,\"maxLength\":1}";
    try testing.expect(try conforms(a, s6, "1"));
    try testing.expect(!try conforms(a, s6, "3"));

    // Disjoint const+enum still validates sibling keywords rather than masking invalid schema types.
    if (parseSchema(a, "{\"const\":\"a\",\"enum\":[\"b\"],\"type\":\"bogus\"}")) |ok| {
        var s = ok;
        s.deinit();
        return error.TestExpectedError;
    } else |err| {
        try testing.expectEqual(error.UnsupportedConstruct, err);
    }

    // Sibling array `items` and object `required`/`properties`/`additionalProperties` filter enum entries.
    const s7 = "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"enum\":[[1],[\"bad\"],[1,2]]}";
    try testing.expect(try conforms(a, s7, "[1]"));
    try testing.expect(try conforms(a, s7, "[1,2]"));
    try testing.expect(!try conforms(a, s7, "[\"bad\"]"));

    const s8 = "{\"type\":\"object\",\"required\":[\"a\"],\"properties\":{\"a\":{\"type\":\"integer\"}},\"enum\":[{},{\"a\":\"bad\"},{\"a\":1},{\"a\":1,\"b\":2}]}";
    try testing.expect(!try conforms(a, s8, "{}"));
    try testing.expect(!try conforms(a, s8, "{\"a\":\"bad\"}"));
    try testing.expect(try conforms(a, s8, "{\"a\":1}"));
    try testing.expect(try conforms(a, s8, "{\"a\":1,\"b\":2}"));

    const s9 = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"additionalProperties\":false,\"enum\":[{\"a\":1},{\"a\":1,\"b\":2}]}";
    try testing.expect(try conforms(a, s9, "{\"a\":1}"));
    try testing.expect(!try conforms(a, s9, "{\"a\":1,\"b\":2}"));

    const s10 = "{\"type\":\"object\",\"enum\":[{\"a\":1}]}";
    try testing.expect(try conforms(a, s10, "{\"a\":1}"));
}

test "repro: a1-long-local-ref resolves $defs $ref segments longer than 256 bytes" {
    const a = testing.allocator;

    const long_name: [257]u8 = @splat('x');
    const schema_plain = "{\"$defs\":{\"" ++ long_name ++ "\":{\"type\":\"boolean\"}},\"$ref\":\"#/$defs/" ++ long_name ++ "\"}";
    try testing.expect(try conforms(a, schema_plain, "true"));
    try testing.expect(!try conforms(a, schema_plain, "null"));

    // Escaped pointer segment (~1 -> '/') > 256 bytes.
    const esc_prefix: [256]u8 = @splat('y');
    const schema_esc = "{\"$defs\":{\"" ++ esc_prefix ++ "/z\":{\"type\":\"boolean\"}},\"$ref\":\"#/$defs/" ++ esc_prefix ++ "~1z\"}";
    try testing.expect(try conforms(a, schema_esc, "false"));
    try testing.expect(!try conforms(a, schema_esc, "null"));
}

test "repro: cyclic $ref in enum siblings respects visit budget and re-filters resolved refs" {
    const a = testing.allocator;

    // 1. Self-referential 2-branch anyOf $ref + enum must fail fast on visit budget (never hang).
    {
        const bad_anyof =
            \\{"$defs":{"a":{"anyOf":[{"$ref":"#/$defs/a"},{"$ref":"#/$defs/a"}]}},"type":"array","items":{"$ref":"#/$defs/a"},"enum":[[1]]}
        ;
        const v = try std.json.parseFromSlice(std.json.Value, a, bad_anyof, .{});
        defer v.deinit();
        var detail: schema_mod.Detail = .{};
        const got = schema_mod.parseExplained(a, v.value, &detail);
        if (got) |ok| {
            var owned = ok;
            owned.deinit();
            return error.TestExpectedError;
        } else |err| {
            try testing.expectEqual(error.InvalidSchema, err);
            try testing.expect(std.mem.indexOf(u8, detail.text(), "budget") != null);
        }
    }

    // 2. Self-referential array enum where no member conforms collapses to `.never` and fails schema.
    {
        const self_arr = "{\"type\":\"array\",\"items\":{\"$ref\":\"#\"},\"enum\":[[123]]}";
        if (parseSchema(a, self_arr)) |ok| {
            var owned = ok;
            owned.deinit();
            return error.TestExpectedError;
        } else |err| {
            try testing.expectEqual(error.InvalidSchema, err);
        }
    }

    // 3. Self-referential array enum with a valid base case keeps conforming values and rejects invalid ones.
    {
        const self_arr_ok = "{\"type\":\"array\",\"items\":{\"$ref\":\"#\"},\"enum\":[[],[123],[[]]]}";
        try testing.expect(try conforms(a, self_arr_ok, "[]"));
        try testing.expect(try conforms(a, self_arr_ok, "[[]]"));
        try testing.expect(!try conforms(a, self_arr_ok, "[123]"));
    }

    // 4. Mutually-recursive object property enum rejects values violating the resolved root ref.
    {
        const mutual_obj =
            \\{"type":"object","properties":{"x":{"type":"object","properties":{"back":{"$ref":"#"}},"enum":[{"back":42}]}}}
        ;
        try testing.expect(try conforms(a, mutual_obj, "{}"));
        try testing.expect(!try conforms(a, mutual_obj, "{\"x\":{\"back\":42}}"));
    }

    // 5. const+enum intersection enforces visit budget upfront and sets detail on deep nesting.
    {
        var deep: std.ArrayListUnmanaged(u8) = .empty;
        defer deep.deinit(a);
        try deep.appendSlice(a, "{\"const\":");
        for (0..schema_mod.max_schema_depth + 4) |_| try deep.append(a, '[');
        try deep.append(a, '1');
        for (0..schema_mod.max_schema_depth + 4) |_| try deep.append(a, ']');
        try deep.appendSlice(a, ",\"enum\":[1]}");
        const v = try std.json.parseFromSlice(std.json.Value, a, deep.items, .{});
        defer v.deinit();
        var detail: schema_mod.Detail = .{};
        const got = schema_mod.parseExplained(a, v.value, &detail);
        if (got) |ok| {
            var owned = ok;
            owned.deinit();
            return error.TestExpectedError;
        } else |err| {
            try testing.expectEqual(error.InvalidSchema, err);
            try testing.expect(detail.text().len > 0);
        }
    }
}

test "numeric equivalence treats negative zero and zero as identical in const and enum" {
    const a = testing.allocator;
    const s1 = "{\"const\":0,\"enum\":[-0.0]}";
    try testing.expect(try conforms(a, s1, "0"));
    try testing.expect(!try conforms(a, s1, "1"));

    const s2 = "{\"const\":-0.0,\"enum\":[0]}";
    try testing.expect(try conforms(a, s2, "0"));
    try testing.expect(!try conforms(a, s2, "1"));
}
