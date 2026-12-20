//! Minimal regex engine for JSON Schema `pattern` constraints and file search.
//!
//! Supports:
//!   * literal characters (escaped with `\` for metachars / ASCII punctuation)
//!   * `.` — any byte except newline
//!   * `[abc]` `[^abc]` `[a-z]` — character classes (with negation, ranges, escapes)
//!   * `\d` `\D` `\w` `\W` `\s` `\S` — built-in classes
//!   * `\n` `\t` `\r` `\f` `\v` `\0` `\xHH` `\uXXXX` `\u{...}` `\\` `\/` `\"` — escape sequences
//!   * `*` `+` `?` `{n}` `{n,m}` — quantifiers (greedy; greedy/lazy doesn't matter for matching membership)
//!   * `|` — alternation
//!   * `(...)` `(?:...)` — non-capturing groups (we never capture)
//!   * `^` `$` `\A` `\z` `\b` `\B` — line/text anchors and word-boundary assertions
//!
//! NOT supported (returns `error.UnsupportedConstruct`): backreferences (`\1`–`\9`),
//! lookaround, named groups, Unicode property classes (`\p{...}`), octal escapes,
//! and multi-byte `\u` escapes inside `[...]`.
//!
//! The compiled form is a Thompson NFA. Matching is performed via simultaneous-states
//! simulation (no backtracking) so `step()` is O(states × bytes) per byte.
//!
//! Storage is flat: every state's outgoing edges live in one contiguous `Nfa.edges`
//! array addressed by `Nfa.edge_start` run offsets, and the per-state `accept` flags sit
//! in a parallel array, so a transition walks flat memory instead of chasing a slice per state.
//!
//! Lifetime: the NFA borrows the arena passed to `compile`. Free the arena to free the NFA.

const std = @import("std");

pub const Error = error{
    InvalidPattern,
    UnsupportedConstruct,
    RegexTooDeep,
    OutOfMemory,
};

const StateIndex = u32;

/// Counted-quantifier bound, NFA size cap, and parenthesized group depth cap:
/// patterns are untrusted input and each repeat clones its atom.
pub const max_repeat: u32 = 1000;
pub const max_states: usize = 4096;
pub const max_parse_depth: u16 = 64;

const AssertKind = enum(u3) {
    /// `^` — start of input or immediately after `\n`.
    line_start,
    /// `$` — end of input or immediately before `\n`.
    line_end,
    /// `\A` — start of input only.
    text_start,
    /// `\z` — end of input only.
    text_end,
    /// `\b` — word boundary (`\w` on one side, non-`\w` or input boundary on the other).
    word_boundary,
    /// `\B` — non-word boundary (both sides `\w` or both sides non-`\w`/boundary).
    non_word_boundary,
};

const Transition = union(enum) {
    /// Matches a specific byte.
    byte: u8,
    /// Index into `Nfa.classes`; matches any byte where bitset[byte/8] & (1 << byte%8) != 0.
    class: u32,
    /// Matches without consuming input (epsilon).
    epsilon,
    /// Zero-width position assertion evaluated between `prev_byte` and `next_byte`.
    assert: AssertKind,
};

const EdgeKind = enum(u2) {
    byte = 0,
    class = 1,
    epsilon = 2,
    assert = 3,
};

const ByteClass = struct {
    /// 256-bit set; one bit per byte value.
    bits: [32]u8,

    fn empty() ByteClass {
        return .{ .bits = @splat(0) };
    }

    pub fn contains(self: *const ByteClass, b: u8) bool {
        return (self.bits[b >> 3] >> @intCast(b & 7)) & 1 == 1;
    }

    fn add(self: *ByteClass, b: u8) void {
        self.bits[b >> 3] |= @as(u8, 1) << @intCast(b & 7);
    }

    fn addRange(self: *ByteClass, lo: u8, hi: u8) void {
        var b: u16 = lo;
        while (b <= hi) : (b += 1) self.add(@intCast(b));
    }

    fn invert(self: *ByteClass) void {
        for (&self.bits) |*byte| byte.* = ~byte.*;
    }
};

/// Compact 4-byte CSR edge (`packed struct(u32)`), 3x denser than `{ Transition, StateIndex }`.
/// Fits 16 edges per 64-byte cache line (32 per 128-byte Apple Silicon cache line).
const Edge = packed struct(u32) {
    kind: EdgeKind,
    /// Target state index (`< max_states == 4096`).
    target: u12,
    /// Byte literal (`u8`), class index (`< max_states`), or `AssertKind` (`u3`).
    payload: u18,

    fn init(t: Transition, target: StateIndex) Edge {
        std.debug.assert(target < max_states);
        return switch (t) {
            .byte => |b| .{ .kind = .byte, .target = @intCast(target), .payload = b },
            .class => |cls| .{ .kind = .class, .target = @intCast(target), .payload = @intCast(cls) },
            .epsilon => .{ .kind = .epsilon, .target = @intCast(target), .payload = 0 },
            .assert => |k| .{ .kind = .assert, .target = @intCast(target), .payload = @backingInt(k) },
        };
    }

    inline fn byteVal(self: Edge) u8 {
        return @truncate(self.payload);
    }

    inline fn classIdx(self: Edge) usize {
        return self.payload;
    }

    inline fn assertKind(self: Edge) AssertKind {
        return @fromBackingInt(@as(u3, @truncate(self.payload)));
    }
};

comptime {
    std.debug.assert(max_states <= (1 << 12));
    std.debug.assert(max_states % 64 == 0);
    std.debug.assert(@sizeOf(Edge) == 4);
}

const StackBitSet = struct {
    words: [max_states / 64]u64 = undefined,

    /// Zero only the active words for `state_count` via a plain loop (avoids runtime `_bzero`
    /// call overhead on small NFAs while skipping the unused tail of the 512-byte backing array).
    inline fn initZeroed(state_count: usize) StackBitSet {
        var self: StackBitSet = .{};
        const n_words = (state_count + 63) >> 6;
        for (0..n_words) |i| self.words[i] = 0;
        return self;
    }

    inline fn isSet(self: *const StackBitSet, idx: usize) bool {
        return (self.words[idx >> 6] >> @intCast(idx & 63)) & 1 == 1;
    }

    inline fn set(self: *StackBitSet, idx: usize) void {
        self.words[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
    }
};

fn isWordByte(mb: ?u8) bool {
    const b = mb orelse return false;
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or (b >= '0' and b <= '9') or b == '_';
}

fn evalAssert(kind: AssertKind, prev: ?u8, next: ?u8) bool {
    return switch (kind) {
        .line_start => prev == null or prev.? == '\n',
        .line_end => next == null or next.? == '\n',
        .text_start => prev == null,
        .text_end => next == null,
        .word_boundary => isWordByte(prev) != isWordByte(next),
        .non_word_boundary => isWordByte(prev) == isWordByte(next),
    };
}

pub const Nfa = struct {
    /// Run offsets into `edges`: state `s` owns `edges[edge_start[s]..edge_start[s + 1]]`,
    /// in compile order. Length is `stateCount() + 1`, so the last entry is `edges.len`.
    edge_start: []StateIndex,
    /// Every outgoing edge of every state, contiguous and grouped by source state.
    edges: []Edge,
    /// Per-state accepting flag; `accept.len == stateCount()`.
    accept: []bool,
    /// Unique Thompson accepting state index (`accept[accept_state] == true`).
    accept_state: StateIndex,
    classes: []ByteClass,
    start: StateIndex,
    /// Precomputed fast start-position prefilter for `search` when `cur.isEmpty()`.
    prefilter: SearchPrefilter = .none,

    /// Number of NFA states.
    pub fn stateCount(self: *const Nfa) usize {
        return self.accept.len;
    }

    /// A state's outgoing transitions; empty for a zero-edge state (the accept of a literal).
    fn outEdges(self: *const Nfa, state: usize) []const Edge {
        return self.edges[self.edge_start[state]..self.edge_start[state + 1]];
    }

    /// Populate `out` with the initial state set using caller-provided `worklist`
    /// (`worklist.len >= self.stateCount()`). Boundary assertions are deferred until
    /// `stepInto` (when the next byte is known) or `isAccepting` (at end-of-input).
    /// Zero allocations.
    pub fn startStatesInto(self: *const Nfa, out: *StateSet, worklist: []StateIndex) void {
        _ = worklist;
        out.clear();
        out.bits.set(self.start);
    }

    /// Initial state set.
    pub fn startStates(self: *const Nfa, arena: std.mem.Allocator) Error!StateSet {
        var ss: StateSet = try .initEmpty(arena, self.stateCount());
        errdefer ss.deinit(arena);
        var stack_wl: [512]StateIndex = undefined;
        const heap_wl: ?[]StateIndex = if (self.stateCount() > stack_wl.len)
            try arena.alloc(StateIndex, self.stateCount())
        else
            null;
        defer if (heap_wl) |wl| arena.free(wl);
        const wl: []StateIndex = heap_wl orelse stack_wl[0..self.stateCount()];
        self.startStatesInto(&ss, wl);
        return ss;
    }

    fn hasAccept(self: *const Nfa, states: *const StateSet) bool {
        return states.contains(self.accept_state);
    }

    /// Returns true if any state in `states` can reach an accepting state at end-of-input
    /// (`(states.prev_byte, null)`) via epsilon and satisfied zero-width assertions.
    /// Zero heap allocations.
    pub fn isAccepting(self: *const Nfa, states: *const StateSet) bool {
        const n_states = self.stateCount();
        std.debug.assert(n_states <= max_states);
        if (states.contains(self.accept_state)) return true;
        var visited: StackBitSet = .initZeroed(n_states);
        var worklist: [max_states]u16 = undefined;
        var sp: usize = 0;
        var it = states.iterator();
        while (it.next()) |s_idx| {
            if (!visited.isSet(s_idx)) {
                visited.set(s_idx);
                worklist[sp] = @intCast(s_idx);
                sp += 1;
            }
        }
        while (sp > 0) {
            sp -= 1;
            const state = worklist[sp];
            for (self.outEdges(state)) |edge| {
                const follow = switch (edge.kind) {
                    .epsilon => true,
                    .assert => evalAssert(edge.assertKind(), states.prev_byte, null),
                    .byte, .class => false,
                };
                const target: usize = edge.target;
                if (follow and !visited.isSet(target)) {
                    if (target == self.accept_state) return true;
                    visited.set(target);
                    worklist[sp] = edge.target;
                    sp += 1;
                }
            }
        }
        return false;
    }

    /// Step `current` by one input byte into pre-allocated `next` using caller-provided
    /// `worklist` (`worklist.len >= self.stateCount()`). Evaluates all zero-width assertions
    /// at the exact `(current.prev_byte, byte)` boundary before consuming `byte`.
    /// Zero heap allocations.
    pub fn stepInto(
        self: *const Nfa,
        current: *const StateSet,
        byte: u8,
        next: *StateSet,
        worklist: []StateIndex,
    ) void {
        const n_states = self.stateCount();
        std.debug.assert(n_states <= max_states);
        next.clear();
        next.prev_byte = byte;
        var visited: StackBitSet = .initZeroed(n_states);
        var sp: usize = 0;
        var it = current.iterator();
        while (it.next()) |s_idx| {
            if (!visited.isSet(s_idx)) {
                visited.set(s_idx);
                worklist[sp] = @intCast(s_idx);
                sp += 1;
            }
        }
        while (sp > 0) {
            sp -= 1;
            const state = worklist[sp];
            for (self.outEdges(state)) |edge| {
                const target: StateIndex = edge.target;
                switch (edge.kind) {
                    .epsilon => if (!visited.isSet(target)) {
                        visited.set(target);
                        worklist[sp] = target;
                        sp += 1;
                    },
                    .assert => if (evalAssert(edge.assertKind(), current.prev_byte, byte) and !visited.isSet(target)) {
                        visited.set(target);
                        worklist[sp] = target;
                        sp += 1;
                    },
                    .byte => if (edge.byteVal() == byte) next.bits.set(target),
                    .class => if (self.classes[edge.classIdx()].contains(byte)) next.bits.set(target),
                }
            }
        }
    }

    fn stepAtInto(
        self: *const Nfa,
        current: *const StateSet,
        byte: u8,
        next_byte: ?u8,
        next: *StateSet,
        worklist: []StateIndex,
    ) void {
        next.clear();
        var it = current.iterator();
        while (it.next()) |s_idx| {
            for (self.outEdges(s_idx)) |edge| {
                const matched = switch (edge.kind) {
                    .byte => edge.byteVal() == byte,
                    .class => self.classes[edge.classIdx()].contains(byte),
                    .epsilon, .assert => false,
                };
                if (matched) addClosureAt(self, next, worklist, edge.target, byte, next_byte);
            }
        }
    }

    /// Step the state set by one input byte. Returns a new (allocated) state set.
    /// Caller frees with `set.deinit(arena)`.
    pub fn step(self: *const Nfa, current: *const StateSet, byte: u8, arena: std.mem.Allocator) Error!StateSet {
        var next: StateSet = try .initEmpty(arena, self.stateCount());
        errdefer next.deinit(arena);
        var stack_wl: [512]StateIndex = undefined;
        const heap_wl: ?[]StateIndex = if (self.stateCount() > stack_wl.len)
            try arena.alloc(StateIndex, self.stateCount())
        else
            null;
        defer if (heap_wl) |wl| arena.free(wl);
        const wl: []StateIndex = heap_wl orelse stack_wl[0..self.stateCount()];
        self.stepInto(current, byte, &next, wl);
        return next;
    }
};

/// Iterative epsilon + assertion closure at a known `(prev, next)` byte boundary using
/// a bounded caller-supplied worklist (no recursion, no allocation). Every state index
/// transitions from unset to set at most once, so `worklist.len >= nfa.stateCount()`
/// can never overflow.
fn addClosureAt(
    nfa: *const Nfa,
    set: *StateSet,
    worklist: []StateIndex,
    start: StateIndex,
    prev: ?u8,
    next: ?u8,
) void {
    if (set.contains(start)) return;
    set.bits.set(start);
    var sp: usize = 0;
    worklist[sp] = start;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const state = worklist[sp];
        for (nfa.outEdges(state)) |edge| {
            const follow = switch (edge.kind) {
                .epsilon => true,
                .assert => evalAssert(edge.assertKind(), prev, next),
                .byte, .class => false,
            };
            const target: StateIndex = edge.target;
            if (follow and !set.contains(target)) {
                set.bits.set(target);
                worklist[sp] = target;
                sp += 1;
            }
        }
    }
}

/// A set of NFA states. Backed by a dynamic bit set.
pub const StateSet = struct {
    bits: std.DynamicBitSetUnmanaged,
    prev_byte: ?u8 = null,

    pub fn initEmpty(arena: std.mem.Allocator, capacity: usize) Error!StateSet {
        return .{ .bits = try .initEmpty(arena, capacity), .prev_byte = null };
    }

    pub fn deinit(self: *StateSet, arena: std.mem.Allocator) void {
        self.bits.deinit(arena);
    }

    pub fn clear(self: *StateSet) void {
        self.bits.unsetAll();
        self.prev_byte = null;
    }

    pub fn contains(self: *const StateSet, idx: StateIndex) bool {
        return self.bits.isSet(idx);
    }

    pub fn add(self: *StateSet, arena: std.mem.Allocator, idx: StateIndex) Error!void {
        _ = arena;
        self.bits.set(idx);
    }

    pub fn count(self: *const StateSet) usize {
        return self.bits.count();
    }

    pub fn isEmpty(self: *const StateSet) bool {
        return self.count() == 0;
    }

    pub fn iterator(self: *const StateSet) std.DynamicBitSetUnmanaged.Iterator(.{}) {
        return self.bits.iterator(.{});
    }
};

const SearchPrefilter = union(enum) {
    none,
    /// Mandatory literal prefix of length `2..16`, scanned via `std.mem.indexOfPos`.
    literal: struct {
        buf: [16]u8,
        len: u8,
    },
    /// 1..4 distinct possible first bytes, scanned via `@Vector(16, u8)`.
    bytes: struct {
        vals: [4]u8,
        len: u8,
    },
    /// Single contiguous byte range `[lo, hi]` (`hi - lo <= 32`), scanned via `@Vector(16, u8)`.
    range: struct {
        lo: u8,
        hi: u8,
    },

    fn findNext(self: SearchPrefilter, haystack: []const u8, start: usize) ?usize {
        if (start >= haystack.len) return null;
        return switch (self) {
            .none => start,
            .literal => |lit| std.mem.indexOfPos(u8, haystack, start, lit.buf[0..lit.len]),
            .bytes => |b| findNextBytes(haystack, start, b.vals, b.len),
            .range => |r| findNextRange(haystack, start, r.lo, r.hi),
        };
    }
};

fn findNextBytes(haystack: []const u8, start: usize, vals: [4]u8, len: u8) ?usize {
    const V16 = @Vector(16, u8);
    var i = start;
    switch (len) {
        1 => {
            const b0: V16 = @splat(vals[0]);
            while (i + 16 <= haystack.len) : (i += 16) {
                const v: V16 = haystack[i..][0..16].*;
                const hit = v == b0;
                if (@reduce(.Or, hit)) return i + std.simd.firstTrue(hit).?;
            }
            while (i < haystack.len) : (i += 1) {
                if (haystack[i] == vals[0]) return i;
            }
            return null;
        },
        2 => {
            const b0: V16 = @splat(vals[0]);
            const b1: V16 = @splat(vals[1]);
            while (i + 16 <= haystack.len) : (i += 16) {
                const v: V16 = haystack[i..][0..16].*;
                const hit = (v == b0) | (v == b1);
                if (@reduce(.Or, hit)) return i + std.simd.firstTrue(hit).?;
            }
            while (i < haystack.len) : (i += 1) {
                const c = haystack[i];
                if (c == vals[0] or c == vals[1]) return i;
            }
            return null;
        },
        3 => {
            const b0: V16 = @splat(vals[0]);
            const b1: V16 = @splat(vals[1]);
            const b2: V16 = @splat(vals[2]);
            while (i + 16 <= haystack.len) : (i += 16) {
                const v: V16 = haystack[i..][0..16].*;
                const hit = (v == b0) | (v == b1) | (v == b2);
                if (@reduce(.Or, hit)) return i + std.simd.firstTrue(hit).?;
            }
            while (i < haystack.len) : (i += 1) {
                const c = haystack[i];
                if (c == vals[0] or c == vals[1] or c == vals[2]) return i;
            }
            return null;
        },
        4 => {
            const b0: V16 = @splat(vals[0]);
            const b1: V16 = @splat(vals[1]);
            const b2: V16 = @splat(vals[2]);
            const b3: V16 = @splat(vals[3]);
            while (i + 16 <= haystack.len) : (i += 16) {
                const v: V16 = haystack[i..][0..16].*;
                const hit = (v == b0) | (v == b1) | (v == b2) | (v == b3);
                if (@reduce(.Or, hit)) return i + std.simd.firstTrue(hit).?;
            }
            while (i < haystack.len) : (i += 1) {
                const c = haystack[i];
                if (c == vals[0] or c == vals[1] or c == vals[2] or c == vals[3]) return i;
            }
            return null;
        },
        else => unreachable,
    }
}

fn findNextRange(haystack: []const u8, start: usize, lo: u8, hi: u8) ?usize {
    const V16 = @Vector(16, u8);
    const lo_v: V16 = @splat(lo);
    const span: V16 = @splat(hi - lo);
    var i = start;
    while (i + 16 <= haystack.len) : (i += 16) {
        const v: V16 = haystack[i..][0..16].*;
        const hit = (v -% lo_v) <= span;
        if (@reduce(.Or, hit)) return i + std.simd.firstTrue(hit).?;
    }
    while (i < haystack.len) : (i += 1) {
        if (haystack[i] >= lo and haystack[i] <= hi) return i;
    }
    return null;
}

/// Analyze a compiled NFA once to extract a sound start-position prefilter for `search`:
/// - `.none` if the empty string can be matched via epsilon/assertion edges,
/// - `.literal` when every match must begin with a fixed 2..16-byte literal prefix,
/// - `.bytes` when 1..4 distinct first bytes are possible,
/// - `.range` when the possible first bytes form a compact contiguous range (`hi - lo <= 32`).
fn computePrefilter(nfa: *const Nfa) SearchPrefilter {
    const n_states = nfa.stateCount();
    if (n_states == 0 or n_states > max_states) return .none;

    var curr = StackBitSet.initZeroed(n_states);
    var closure = StackBitSet.initZeroed(n_states);
    var next_set = StackBitSet.initZeroed(n_states);
    var wl: [max_states]u16 = undefined;
    const n_words = (n_states + 63) >> 6;

    curr.set(nfa.start);

    var prefix: [16]u8 = undefined;
    var prefix_len: u8 = 0;
    var first_bytes = ByteClass.empty();
    var have_first = false;

    while (prefix_len < prefix.len) {
        for (0..n_words) |w| closure.words[w] = 0;
        var sp: usize = 0;
        for (0..n_words) |w| {
            var bits = curr.words[w];
            while (bits != 0) : (bits &= bits - 1) {
                const s: usize = (w << 6) | @ctz(bits);
                closure.set(s);
                wl[sp] = @intCast(s);
                sp += 1;
            }
        }
        while (sp > 0) {
            sp -= 1;
            const s = wl[sp];
            for (nfa.outEdges(s)) |edge| {
                switch (edge.kind) {
                    .epsilon, .assert => {
                        const t: usize = edge.target;
                        if (!closure.isSet(t)) {
                            closure.set(t);
                            wl[sp] = edge.target;
                            sp += 1;
                        }
                    },
                    .byte, .class => {},
                }
            }
        }

        if (closure.isSet(nfa.accept_state)) {
            if (prefix_len == 0) return .none;
            break;
        }

        var step_bytes = ByteClass.empty();
        for (0..n_words) |w| {
            var bits = closure.words[w];
            while (bits != 0) : (bits &= bits - 1) {
                const s: usize = (w << 6) | @ctz(bits);
                for (nfa.outEdges(s)) |edge| {
                    switch (edge.kind) {
                        .byte => step_bytes.add(edge.byteVal()),
                        .class => {
                            const cls = &nfa.classes[edge.classIdx()];
                            for (&step_bytes.bits, cls.bits) |*dst, src| dst.* |= src;
                        },
                        .epsilon, .assert => {},
                    }
                }
            }
        }

        if (!have_first) {
            first_bytes = step_bytes;
            have_first = true;
        }

        var bit_count: u16 = 0;
        var only_byte: u8 = 0;
        for (step_bytes.bits, 0..) |byte_mask, idx| {
            if (byte_mask != 0) {
                bit_count += @popCount(byte_mask);
                only_byte = @intCast((idx << 3) | @ctz(byte_mask));
            }
        }
        if (bit_count != 1) break;

        prefix[prefix_len] = only_byte;
        prefix_len += 1;

        for (0..n_words) |w| next_set.words[w] = 0;
        var any_next = false;
        for (0..n_words) |w| {
            var bits = closure.words[w];
            while (bits != 0) : (bits &= bits - 1) {
                const s: usize = (w << 6) | @ctz(bits);
                for (nfa.outEdges(s)) |edge| {
                    const matched = switch (edge.kind) {
                        .byte => edge.byteVal() == only_byte,
                        .class => nfa.classes[edge.classIdx()].contains(only_byte),
                        .epsilon, .assert => false,
                    };
                    if (matched) {
                        next_set.set(edge.target);
                        any_next = true;
                    }
                }
            }
        }
        if (!any_next) break;
        for (0..n_words) |w| curr.words[w] = next_set.words[w];
    }

    if (prefix_len >= 2) {
        return .{ .literal = .{ .buf = prefix, .len = prefix_len } };
    }
    if (!have_first) return .none;

    var vals: [4]u8 = .{ 0, 0, 0, 0 };
    var count: u16 = 0;
    var lo: u16 = 256;
    var hi: u16 = 0;
    for (first_bytes.bits, 0..) |byte_mask, idx| {
        var m = byte_mask;
        while (m != 0) : (m &= m - 1) {
            const b: u8 = @intCast((idx << 3) | @ctz(m));
            if (count < 4) vals[count] = b;
            count += 1;
            if (b < lo) lo = b;
            if (b > hi) hi = b;
        }
    }
    if (count == 0) return .none;
    if (count <= 4) {
        return .{ .bytes = .{ .vals = vals, .len = @intCast(count) } };
    }
    if (count == hi - lo + 1 and (hi - lo) <= 32) {
        return .{ .range = .{ .lo = @intCast(lo), .hi = @intCast(hi) } };
    }
    return .none;
}

// ── Compiler ──────────────────────────────────────────────────────────────────

const Frag = struct {
    start: StateIndex,
    accept: StateIndex,
};

const Builder = struct {
    arena: std.mem.Allocator,
    /// Compile-time adjacency lists: one arena slice of outgoing edges per state.
    /// `finish` packs them into the flat CSR `Nfa` the matcher reads.
    out: std.ArrayListUnmanaged([]Edge) = .empty,
    classes: std.ArrayListUnmanaged(ByteClass) = .empty,
    state_limit: usize = max_states,

    fn deinit(self: *Builder) void {
        for (self.out.items) |out| {
            if (out.len > 0) self.arena.free(out);
        }
        self.out.deinit(self.arena);
        self.classes.deinit(self.arena);
    }

    fn newState(self: *Builder) Error!StateIndex {
        if (self.out.items.len >= self.state_limit) return error.InvalidPattern;
        try self.out.append(self.arena, &.{});
        return @intCast(self.out.items.len - 1);
    }

    fn addEdge(self: *Builder, from: StateIndex, t: Transition, to: StateIndex) Error!void {
        const old = self.out.items[from];
        var new = try self.arena.alloc(Edge, old.len + 1);
        @memcpy(new[0..old.len], old);
        new[old.len] = Edge.init(t, to);
        if (old.len > 0) self.arena.free(old);
        self.out.items[from] = new;
    }

    fn lit(self: *Builder, b: u8) Error!Frag {
        const s0 = try self.newState();
        const s1 = try self.newState();
        try self.addEdge(s0, .{ .byte = b }, s1);
        return .{ .start = s0, .accept = s1 };
    }

    fn class(self: *Builder, c: ByteClass) Error!Frag {
        const s0 = try self.newState();
        const s1 = try self.newState();
        try self.classes.append(self.arena, c);
        const cls_idx: u32 = @intCast(self.classes.items.len - 1);
        try self.addEdge(s0, .{ .class = cls_idx }, s1);
        return .{ .start = s0, .accept = s1 };
    }

    fn concat(self: *Builder, a: Frag, b: Frag) Error!Frag {
        try self.addEdge(a.accept, .epsilon, b.start);
        return .{ .start = a.start, .accept = b.accept };
    }

    fn alt(self: *Builder, a: Frag, b: Frag) Error!Frag {
        const s = try self.newState();
        const e = try self.newState();
        try self.addEdge(s, .epsilon, a.start);
        try self.addEdge(s, .epsilon, b.start);
        try self.addEdge(a.accept, .epsilon, e);
        try self.addEdge(b.accept, .epsilon, e);
        return .{ .start = s, .accept = e };
    }

    fn star(self: *Builder, a: Frag) Error!Frag {
        const s = try self.newState();
        const e = try self.newState();
        try self.addEdge(s, .epsilon, a.start);
        try self.addEdge(s, .epsilon, e);
        try self.addEdge(a.accept, .epsilon, a.start);
        try self.addEdge(a.accept, .epsilon, e);
        return .{ .start = s, .accept = e };
    }

    fn plus(self: *Builder, a: Frag) Error!Frag {
        const s = try self.newState();
        const e = try self.newState();
        try self.addEdge(s, .epsilon, a.start);
        try self.addEdge(a.accept, .epsilon, a.start);
        try self.addEdge(a.accept, .epsilon, e);
        return .{ .start = s, .accept = e };
    }

    fn opt(self: *Builder, a: Frag) Error!Frag {
        const s = try self.newState();
        const e = try self.newState();
        try self.addEdge(s, .epsilon, a.start);
        try self.addEdge(s, .epsilon, e);
        try self.addEdge(a.accept, .epsilon, e);
        return .{ .start = s, .accept = e };
    }

    fn empty(self: *Builder) Error!Frag {
        const s = try self.newState();
        return .{ .start = s, .accept = s };
    }

    fn assert(self: *Builder, kind: AssertKind) Error!Frag {
        const s0 = try self.newState();
        const s1 = try self.newState();
        try self.addEdge(s0, .{ .assert = kind }, s1);
        return .{ .start = s0, .accept = s1 };
    }

    /// Pack the adjacency lists into the flat NFA: every state's edges copied in order into
    /// one contiguous array, `edge_start` marking each state's run, `accept` a flat flag row.
    fn finish(self: *Builder, frag: Frag) Error!*const Nfa {
        const state_count = self.out.items.len;
        std.debug.assert(state_count > 0);
        std.debug.assert(frag.start < state_count);
        std.debug.assert(frag.accept < state_count);
        var total: usize = 0;
        for (self.out.items) |out| total += out.len;
        std.debug.assert(total <= std.math.maxInt(StateIndex));

        const edges = try self.arena.alloc(Edge, total);
        errdefer self.arena.free(edges);
        const edge_start = try self.arena.alloc(StateIndex, state_count + 1);
        errdefer self.arena.free(edge_start);
        var w: usize = 0;
        for (self.out.items, 0..) |out, s| {
            @memcpy(edges[w .. w + out.len], out);
            edge_start[s] = @intCast(w);
            w += out.len;
        }
        edge_start[state_count] = @intCast(w);

        const accept = try self.arena.alloc(bool, state_count);
        errdefer self.arena.free(accept);
        @memset(accept, false);
        accept[frag.accept] = true;

        const nfa = try self.arena.create(Nfa);
        errdefer self.arena.destroy(nfa);
        nfa.* = .{
            .edge_start = edge_start,
            .edges = edges,
            .accept = accept,
            .accept_state = frag.accept,
            .classes = try self.classes.toOwnedSlice(self.arena),
            .start = frag.start,
        };
        nfa.prefilter = computePrefilter(nfa);
        return nfa;
    }
};

const Parser = struct {
    src: []const u8,
    pos: usize = 0,
    b: *Builder,

    fn peek(self: *Parser) ?u8 {
        if (self.pos >= self.src.len) return null;
        return self.src[self.pos];
    }

    fn next(self: *Parser) ?u8 {
        if (self.pos >= self.src.len) return null;
        const c = self.src[self.pos];
        self.pos += 1;
        return c;
    }

    fn parseExpr(self: *Parser, depth: u16) Error!Frag {
        if (depth > max_parse_depth) return error.RegexTooDeep;
        var left = try self.parseConcat(depth);
        while (self.peek()) |c| {
            if (c != '|') break;
            _ = self.next();
            const right = try self.parseConcat(depth);
            left = try self.b.alt(left, right);
        }
        return left;
    }

    fn parseConcat(self: *Parser, depth: u16) Error!Frag {
        var result: ?Frag = null;
        while (self.peek()) |c| {
            if (c == '|' or c == ')') break;
            const atom = try self.parseAtomQuantified(depth);
            result = if (result) |r| try self.b.concat(r, atom) else atom;
        }
        return result orelse try self.b.empty();
    }

    fn parseAtomQuantified(self: *Parser, depth: u16) Error!Frag {
        const atom_start = self.pos;
        const atom = try self.parseAtom(depth);
        const atom_end = self.pos;
        if (self.peek()) |c| {
            switch (c) {
                '*' => {
                    _ = self.next();
                    try self.consumeLazyOrPossessive();
                    return try self.b.star(atom);
                },
                '+' => {
                    _ = self.next();
                    try self.consumeLazyOrPossessive();
                    return try self.b.plus(atom);
                },
                '?' => {
                    _ = self.next();
                    try self.consumeLazyOrPossessive();
                    return try self.b.opt(atom);
                },
                '{' => return try self.parseCounted(atom, atom_start, atom_end, depth),
                else => {},
            }
        }
        return atom;
    }

    fn consumeLazyOrPossessive(self: *Parser) Error!void {
        // Greedy/lazy makes no difference for membership; possessive quantifiers
        // suppress backtracking and change language membership, so reject them.
        if (self.peek()) |c| switch (c) {
            '?' => _ = self.next(),
            '+' => return error.UnsupportedConstruct,
            else => {},
        };
    }

    /// Re-parse the atom span to produce a fresh, independent NFA fragment.
    /// We use a sub-parser over the saved span — atoms are self-contained
    /// (groups balance their own parens), so this is safe.
    fn cloneAtom(self: *Parser, atom_start: usize, atom_end: usize, depth: u16) Error!Frag {
        var sub: Parser = .{ .src = self.src[atom_start..atom_end], .pos = 0, .b = self.b };
        return try sub.parseAtom(depth);
    }

    fn parseCounted(self: *Parser, atom: Frag, atom_start: usize, atom_end: usize, depth: u16) Error!Frag {
        _ = self.next(); // consume '{'
        const n_start = self.pos;
        while (self.peek()) |c| {
            if (c >= '0' and c <= '9') _ = self.next() else break;
        }
        const n_str = self.src[n_start..self.pos];
        if (n_str.len == 0) return error.InvalidPattern;
        const n = std.fmt.parseInt(u32, n_str, 10) catch return error.InvalidPattern;

        var m: ?u32 = n;
        if (self.peek() == @as(?u8, ',')) {
            _ = self.next();
            const m_start = self.pos;
            while (self.peek()) |cc| {
                if (cc >= '0' and cc <= '9') _ = self.next() else break;
            }
            const m_str = self.src[m_start..self.pos];
            m = if (m_str.len == 0) null else (std.fmt.parseInt(u32, m_str, 10) catch return error.InvalidPattern);
        }
        if (self.next() != '}') return error.InvalidPattern;
        try self.consumeLazyOrPossessive();
        if (n > max_repeat or (m orelse 0) > max_repeat) return error.InvalidPattern;

        // Build n required copies (the first one is the already-parsed atom).
        var result = if (n == 0) try self.b.empty() else atom;
        var i: u32 = 1;
        while (i < n) : (i += 1) {
            const cloned = try self.cloneAtom(atom_start, atom_end, depth);
            result = try self.b.concat(result, cloned);
        }

        if (m) |max| {
            if (max < n) return error.InvalidPattern;
            const optional_count = max - n;
            var j: u32 = 0;
            while (j < optional_count) : (j += 1) {
                const cloned = try self.cloneAtom(atom_start, atom_end, depth);
                const opt_frag = try self.b.opt(cloned);
                result = try self.b.concat(result, opt_frag);
            }
        } else {
            const tail = try self.cloneAtom(atom_start, atom_end, depth);
            const star_frag = try self.b.star(tail);
            result = try self.b.concat(result, star_frag);
        }
        return result;
    }

    fn parseAtom(self: *Parser, depth: u16) Error!Frag {
        const c = self.next() orelse return error.InvalidPattern;
        switch (c) {
            '(' => {
                if (depth >= max_parse_depth) return error.RegexTooDeep;
                // Optional non-capturing prefix `?:` is allowed and ignored.
                if (self.peek() == @as(?u8, '?')) {
                    _ = self.next();
                    if (self.next() != ':') return error.UnsupportedConstruct;
                }
                const inner = try self.parseExpr(depth + 1);
                if (self.next() != ')') return error.InvalidPattern;
                return inner;
            },
            '[' => return try self.parseClass(),
            '.' => {
                var cls = ByteClass.empty();
                cls.invert();
                cls.bits['\n' >> 3] &= ~(@as(u8, 1) << @intCast('\n' & 7));
                return try self.b.class(cls);
            },
            '^' => return try self.b.assert(.line_start),
            '$' => return try self.b.assert(.line_end),
            '\\' => return try self.parseEscapeFrag(),
            ')', '|', '*', '+', '?', '{', '}' => return error.InvalidPattern,
            else => {
                if (c >= 0x80) {
                    const seq_len = std.unicode.utf8ByteSequenceLength(c) catch return error.InvalidPattern;
                    if (self.pos - 1 + seq_len > self.src.len) return error.InvalidPattern;
                    const seq = self.src[self.pos - 1 .. self.pos - 1 + seq_len];
                    if (!std.unicode.utf8ValidateSlice(seq)) return error.InvalidPattern;
                    self.pos += seq_len - 1;
                    var frag = try self.b.lit(seq[0]);
                    for (seq[1..]) |byte| {
                        frag = try self.b.concat(frag, try self.b.lit(byte));
                    }
                    return frag;
                }
                return try self.b.lit(c);
            },
        }
    }

    fn parseClass(self: *Parser) Error!Frag {
        var cls = ByteClass.empty();
        var negate = false;
        if (self.peek() == @as(?u8, '^')) {
            _ = self.next();
            negate = true;
        }
        var first = true;
        while (self.peek()) |c| {
            if (c == ']' and !first) break;
            first = false;
            const lo = try self.parseClassChar();
            // Range?
            if (self.peek() == @as(?u8, '-')) {
                // Look ahead — `-` followed by `]` is a literal dash
                if (self.pos + 1 < self.src.len and self.src[self.pos + 1] != ']') {
                    _ = self.next(); // consume '-'
                    const hi = try self.parseClassChar();
                    if (lo.kind == .single and hi.kind == .single) {
                        const a = lo.byte;
                        const b = hi.byte;
                        if (b < a) return error.InvalidPattern;
                        cls.addRange(a, b);
                        continue;
                    }
                    return error.InvalidPattern;
                }
            }
            switch (lo.kind) {
                .single => cls.add(lo.byte),
                .class => {
                    for (lo.class.bits, 0..) |bit_byte, idx| {
                        cls.bits[idx] |= bit_byte;
                    }
                },
            }
        }
        if (self.next() != ']') return error.InvalidPattern;
        if (negate) cls.invert();
        return try self.b.class(cls);
    }

    const ClassChar = struct {
        kind: enum { single, class },
        byte: u8 = 0,
        class: ByteClass = ByteClass.empty(),
    };

    fn parseHexDigit(self: *Parser) Error!u4 {
        const c = self.next() orelse return error.InvalidPattern;
        return switch (c) {
            '0'...'9' => @intCast(c - '0'),
            'a'...'f' => @intCast(c - 'a' + 10),
            'A'...'F' => @intCast(c - 'A' + 10),
            else => error.InvalidPattern,
        };
    }

    fn parseHexByte(self: *Parser) Error!u8 {
        const hi: u8 = try self.parseHexDigit();
        const lo: u8 = try self.parseHexDigit();
        return (hi << 4) | lo;
    }

    fn parseHex4(self: *Parser) Error!u16 {
        var val: u16 = 0;
        for (0..4) |_| {
            val = (val << 4) | @as(u16, try self.parseHexDigit());
        }
        return val;
    }

    fn parseUnicodeEscape(self: *Parser) Error!u21 {
        if (self.peek() == @as(?u8, '{')) {
            _ = self.next(); // consume '{'
            var val: u32 = 0;
            var digits: usize = 0;
            while (self.peek()) |c| {
                if (c == '}') {
                    _ = self.next();
                    if (digits == 0 or (val >= 0xD800 and val <= 0xDFFF)) return error.InvalidPattern;
                    return @intCast(val);
                }
                const d = try self.parseHexDigit();
                digits += 1;
                val = (val << 4) | @as(u32, d);
                if (val > 0x10FFFF) return error.InvalidPattern;
            }
            return error.InvalidPattern;
        }
        const unit = try self.parseHex4();
        if (unit >= 0xD800 and unit <= 0xDBFF) {
            // High surrogate: must be immediately followed by a \uXXXX low surrogate.
            if (self.pos + 6 <= self.src.len and self.src[self.pos] == '\\' and self.src[self.pos + 1] == 'u') {
                const saved = self.pos;
                self.pos += 2;
                const low = self.parseHex4() catch {
                    self.pos = saved;
                    return error.InvalidPattern;
                };
                if (low >= 0xDC00 and low <= 0xDFFF) {
                    const hi_off: u21 = @intCast(unit - 0xD800);
                    const lo_off: u21 = @intCast(low - 0xDC00);
                    return 0x10000 + (hi_off << 10) + lo_off;
                }
                self.pos = saved;
            }
            return error.InvalidPattern;
        }
        if (unit >= 0xDC00 and unit <= 0xDFFF) return error.InvalidPattern;
        return @intCast(unit);
    }

    fn parseClassChar(self: *Parser) Error!ClassChar {
        const c = self.next() orelse return error.InvalidPattern;
        if (c == '\\') {
            const esc = self.next() orelse return error.InvalidPattern;
            return switch (esc) {
                'd', 'D', 'w', 'W', 's', 'S' => blk: {
                    var cls = ByteClass.empty();
                    fillBuiltinClass(esc, &cls);
                    break :blk .{ .kind = .class, .class = cls };
                },
                'n' => .{ .kind = .single, .byte = '\n' },
                't' => .{ .kind = .single, .byte = '\t' },
                'r' => .{ .kind = .single, .byte = '\r' },
                'f' => .{ .kind = .single, .byte = 0x0C },
                'v' => .{ .kind = .single, .byte = 0x0B },
                '0' => blk: {
                    if (self.peek()) |next_c| {
                        if (next_c >= '0' and next_c <= '9') return error.UnsupportedConstruct;
                    }
                    break :blk .{ .kind = .single, .byte = 0 };
                },
                '1'...'9' => error.UnsupportedConstruct,
                'x' => .{ .kind = .single, .byte = try self.parseHexByte() },
                'u' => blk: {
                    const cp = try self.parseUnicodeEscape();
                    if (cp > 0x7F) return error.UnsupportedConstruct;
                    break :blk .{ .kind = .single, .byte = @intCast(cp) };
                },
                else => {
                    if (isAsciiAlpha(esc)) return error.UnsupportedConstruct;
                    if (isEscapablePunct(esc)) return .{ .kind = .single, .byte = esc };
                    return error.InvalidPattern;
                },
            };
        }
        if (c >= 0x80) return error.UnsupportedConstruct;
        return .{ .kind = .single, .byte = c };
    }

    fn parseEscapeFrag(self: *Parser) Error!Frag {
        const c = self.next() orelse return error.InvalidPattern;
        switch (c) {
            'd', 'D', 'w', 'W', 's', 'S' => {
                var cls = ByteClass.empty();
                fillBuiltinClass(c, &cls);
                return try self.b.class(cls);
            },
            'n' => return try self.b.lit('\n'),
            't' => return try self.b.lit('\t'),
            'r' => return try self.b.lit('\r'),
            'f' => return try self.b.lit(0x0C),
            'v' => return try self.b.lit(0x0B),
            '0' => {
                if (self.peek()) |next_c| {
                    if (next_c >= '0' and next_c <= '9') return error.UnsupportedConstruct;
                }
                return try self.b.lit(0);
            },
            '1'...'9' => return error.UnsupportedConstruct,
            'A' => return try self.b.assert(.text_start),
            'z' => return try self.b.assert(.text_end),
            'b' => return try self.b.assert(.word_boundary),
            'B' => return try self.b.assert(.non_word_boundary),
            'x' => return try self.b.lit(try self.parseHexByte()),
            'u' => {
                const cp = try self.parseUnicodeEscape();
                var utf8: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &utf8) catch return error.InvalidPattern;
                var frag = try self.b.lit(utf8[0]);
                for (utf8[1..n]) |byte| {
                    frag = try self.b.concat(frag, try self.b.lit(byte));
                }
                return frag;
            },
            else => {
                if (isAsciiAlpha(c)) return error.UnsupportedConstruct;
                if (isEscapablePunct(c)) return try self.b.lit(c);
                return error.InvalidPattern;
            },
        }
    }
};

fn isAsciiAlpha(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z');
}

fn isEscapablePunct(c: u8) bool {
    return c >= 0x20 and c <= 0x7E and !isAsciiAlpha(c) and !(c >= '0' and c <= '9');
}

fn fillBuiltinClass(c: u8, cls: *ByteClass) void {
    switch (c) {
        'd' => cls.addRange('0', '9'),
        'D' => {
            cls.addRange('0', '9');
            cls.invert();
        },
        'w' => {
            cls.addRange('a', 'z');
            cls.addRange('A', 'Z');
            cls.addRange('0', '9');
            cls.add('_');
        },
        'W' => {
            cls.addRange('a', 'z');
            cls.addRange('A', 'Z');
            cls.addRange('0', '9');
            cls.add('_');
            cls.invert();
        },
        's' => {
            cls.add(' ');
            cls.add('\t');
            cls.add('\n');
            cls.add('\r');
            cls.add(0x0C);
            cls.add(0x0B);
        },
        'S' => {
            cls.add(' ');
            cls.add('\t');
            cls.add('\n');
            cls.add('\r');
            cls.add(0x0C);
            cls.add(0x0B);
            cls.invert();
        },
        else => unreachable,
    }
}

/// Compile a regex pattern with an explicit NFA state ceiling (`<= max_states`).
/// Returns an NFA owned by `arena`.
pub fn compileWithStateLimit(arena: std.mem.Allocator, pattern: []const u8, state_limit: usize) Error!*const Nfa {
    const cap = @min(max_states, state_limit);
    if (cap == 0) return error.InvalidPattern;
    var b: Builder = .{ .arena = arena, .state_limit = cap };
    defer b.deinit();
    var p: Parser = .{ .src = pattern, .b = &b };
    const frag = try p.parseExpr(0);
    if (p.peek() != null) return error.InvalidPattern;
    return b.finish(frag);
}

/// Compile a regex pattern. Returns an NFA owned by `arena`.
pub fn compile(arena: std.mem.Allocator, pattern: []const u8) Error!*const Nfa {
    return compileWithStateLimit(arena, pattern, max_states);
}

/// Convenience: full-match a complete string against a pattern using two pre-allocated
/// ping-pong state buffers (O(states) memory, zero per-byte heap growth).
pub fn match(arena: std.mem.Allocator, nfa: *const Nfa, input: []const u8) Error!bool {
    var cur: StateSet = try .initEmpty(arena, nfa.stateCount());
    defer cur.deinit(arena);
    var next: StateSet = try .initEmpty(arena, nfa.stateCount());
    defer next.deinit(arena);

    var stack_wl: [512]StateIndex = undefined;
    const heap_wl: ?[]StateIndex = if (nfa.stateCount() > stack_wl.len)
        try arena.alloc(StateIndex, nfa.stateCount())
    else
        null;
    defer if (heap_wl) |wl| arena.free(wl);
    const wl: []StateIndex = heap_wl orelse stack_wl[0..nfa.stateCount()];

    nfa.startStatesInto(&cur, wl);
    if (cur.isEmpty()) return false;
    for (input) |c| {
        nfa.stepInto(&cur, c, &next, wl);
        std.mem.swap(StateSet, &cur, &next);
        if (cur.isEmpty()) return false;
    }
    return nfa.isAccepting(&cur);
}

/// Substring search: returns true if `nfa` matches any slice of `input`,
/// evaluating anchors (`^`, `$`, `\A`, `\z`) and word boundaries (`\b`, `\B`).
/// Uses O(states) memory and O(states * input.len) time.
pub fn search(arena: std.mem.Allocator, nfa: *const Nfa, input: []const u8) Error!bool {
    var cur: StateSet = try .initEmpty(arena, nfa.stateCount());
    defer cur.deinit(arena);
    var next: StateSet = try .initEmpty(arena, nfa.stateCount());
    defer next.deinit(arena);

    var stack_wl: [512]StateIndex = undefined;
    const heap_wl: ?[]StateIndex = if (nfa.stateCount() > stack_wl.len)
        try arena.alloc(StateIndex, nfa.stateCount())
    else
        null;
    defer if (heap_wl) |wl| arena.free(wl);
    const wl: []StateIndex = heap_wl orelse stack_wl[0..nfa.stateCount()];

    var i: usize = 0;
    while (true) {
        if (nfa.prefilter != .none and cur.isEmpty()) {
            i = nfa.prefilter.findNext(input, i) orelse return false;
        }
        const prev_byte: ?u8 = if (i > 0) input[i - 1] else null;
        const next_byte: ?u8 = if (i < input.len) input[i] else null;
        addClosureAt(nfa, &cur, wl, nfa.start, prev_byte, next_byte);
        if (nfa.hasAccept(&cur)) return true;
        if (i == input.len) return false;
        const after_byte: ?u8 = if (i + 1 < input.len) input[i + 1] else null;
        nfa.stepAtInto(&cur, input[i], after_byte, &next, wl);
        std.mem.swap(StateSet, &cur, &next);
        i += 1;
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn matchTest(pattern: []const u8, input: []const u8) !bool {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const nfa = try compile(a, pattern);
    return try match(a, nfa, input);
}

fn searchTest(pattern: []const u8, input: []const u8) !bool {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const nfa = try compile(a, pattern);
    return try search(a, nfa, input);
}

test "literal match" {
    try testing.expect(try matchTest("hello", "hello"));
    try testing.expect(!try matchTest("hello", "world"));
    try testing.expect(!try matchTest("hello", "hell"));
    try testing.expect(!try matchTest("hello", "hello!"));
}

test "alternation" {
    try testing.expect(try matchTest("cat|dog", "cat"));
    try testing.expect(try matchTest("cat|dog", "dog"));
    try testing.expect(!try matchTest("cat|dog", "fox"));
}

test "star quantifier" {
    try testing.expect(try matchTest("a*", ""));
    try testing.expect(try matchTest("a*", "aaa"));
    try testing.expect(!try matchTest("a*", "ab"));
}

test "plus quantifier" {
    try testing.expect(!try matchTest("a+", ""));
    try testing.expect(try matchTest("a+", "a"));
    try testing.expect(try matchTest("a+", "aaaa"));
}

test "optional quantifier" {
    try testing.expect(try matchTest("ab?c", "ac"));
    try testing.expect(try matchTest("ab?c", "abc"));
    try testing.expect(!try matchTest("ab?c", "abbc"));
}

test "char classes" {
    try testing.expect(try matchTest("[abc]", "a"));
    try testing.expect(try matchTest("[abc]", "b"));
    try testing.expect(!try matchTest("[abc]", "d"));
    try testing.expect(try matchTest("[a-z]+", "hello"));
    try testing.expect(!try matchTest("[a-z]+", "Hello"));
}

test "negated char class" {
    try testing.expect(try matchTest("[^abc]", "d"));
    try testing.expect(!try matchTest("[^abc]", "a"));
}

test "builtin classes" {
    try testing.expect(try matchTest("\\d+", "123"));
    try testing.expect(!try matchTest("\\d+", "abc"));
    try testing.expect(try matchTest("\\w+", "hello_world1"));
    try testing.expect(try matchTest("\\s+", "  \t"));
}

test "anchors enforce start and end positions (M-03)" {
    // Full-match with ^ and $
    try testing.expect(try matchTest("^abc$", "abc"));
    try testing.expect(!try matchTest("^abc$", "xabc"));
    try testing.expect(!try matchTest("^abc$", "abcx"));
    try testing.expect(try matchTest("^$", ""));
    try testing.expect(!try matchTest("^$", "a"));

    // Mid-pattern anchors must fail instead of acting as no-ops.
    try testing.expect(!try matchTest("a^b", "ab"));
    try testing.expect(!try matchTest("a$b", "ab"));
    try testing.expect(!try matchTest(".*(^abc$).*", "xabc"));
    try testing.expect(!try matchTest(".*(^abc$).*", "abcx"));
    try testing.expect(try matchTest(".*(^abc$).*", "abc"));

    // Line anchors (^, $) vs whole-text anchors (\A, \z)
    try testing.expect(try matchTest("a$\\nb", "a\nb"));
    try testing.expect(try matchTest("a\\n^b", "a\nb"));
    try testing.expect(!try matchTest("a\\z\\nb", "a\nb"));
    try testing.expect(!try matchTest("a\\n\\Ab", "a\nb"));
    try testing.expect(try matchTest("\\Aabc\\z", "abc"));
    try testing.expect(!try matchTest("\\Aabc\\z", "abc\n"));

    // Substring search with ^, $, \A, \z
    try testing.expect(try searchTest("^hello", "hello world"));
    try testing.expect(!try searchTest("^hello", "say hello"));
    try testing.expect(try searchTest("world$", "hello world"));
    try testing.expect(!try searchTest("world$", "world cup"));
    try testing.expect(try searchTest("^foo$", "bar\nfoo\nbaz"));
    try testing.expect(!try searchTest("\\Afoo\\z", "bar\nfoo\nbaz"));
    try testing.expect(try searchTest("\\Abar", "bar\nfoo"));
    try testing.expect(!try searchTest("\\Afoo", "bar\nfoo"));
    try testing.expect(try searchTest("baz\\z", "foo\nbaz"));
    try testing.expect(!try searchTest("foo\\z", "foo\nbaz"));
    try testing.expect(try searchTest("^$", ""));
    try testing.expect(!try searchTest("^$", "a"));
    try testing.expect(try searchTest("^$", "a\n\nb"));
    try testing.expect(try searchTest("\\A\\z", ""));
    try testing.expect(!try searchTest("\\A\\z", "a\n\nb"));

    // Streaming step API respects ^ and $ anchors too.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const nfa = try compile(a, "^abc$");
    var s0 = try nfa.startStates(a);
    defer s0.deinit(a);
    try testing.expect(!nfa.isAccepting(&s0));
    var s1 = try nfa.step(&s0, 'a', a);
    defer s1.deinit(a);
    var s2 = try nfa.step(&s1, 'b', a);
    defer s2.deinit(a);
    var s3 = try nfa.step(&s2, 'c', a);
    defer s3.deinit(a);
    try testing.expect(nfa.isAccepting(&s3));
    var s4 = try nfa.step(&s3, 'd', a);
    defer s4.deinit(a);
    try testing.expect(s4.isEmpty());
    try testing.expect(!nfa.isAccepting(&s4));
}

/// Streaming `startStates`/`step`/`isAccepting` over an already-compiled NFA.
fn streamMatch(nfa: *const Nfa, input: []const u8) !bool {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cur = try nfa.startStates(a);
    defer cur.deinit(a);
    for (input) |c| {
        const next = try nfa.step(&cur, c, a);
        cur.deinit(a);
        cur = next;
        if (cur.isEmpty()) return false;
    }
    return nfa.isAccepting(&cur);
}

fn streamMatchTest(pattern: []const u8, input: []const u8) !bool {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const nfa = try compile(a, pattern);
    return try streamMatch(nfa, input);
}

test "streaming startStates/step/isAccepting matches match() across all assertions (M-03)" {
    const Case = struct { pat: []const u8, inp: []const u8, want: bool };
    const cases = [_]Case{
        .{ .pat = "\\bfoo\\b", .inp = "foo", .want = true },
        .{ .pat = "\\bfoo\\b", .inp = "bfoob", .want = false },
        .{ .pat = "foo\\b", .inp = "foo", .want = true },
        .{ .pat = "foo\\b", .inp = "foob", .want = false },
        .{ .pat = "\\bfoo", .inp = "foo", .want = true },
        .{ .pat = "\\bfoo", .inp = "afoo", .want = false },
        .{ .pat = "\\B", .inp = "", .want = true },
        .{ .pat = "\\b", .inp = "", .want = false },
        .{ .pat = "a\\Bb", .inp = "ab", .want = true },
        .{ .pat = "a\\Bb", .inp = "a b", .want = false },
        .{ .pat = "a\\b!", .inp = "a!", .want = true },
        .{ .pat = "a\\B!", .inp = "a!", .want = false },
        .{ .pat = "a$\\nb", .inp = "a\nb", .want = true },
        .{ .pat = "a$\\nb", .inp = "ab", .want = false },
        .{ .pat = "a\\n^b", .inp = "a\nb", .want = true },
        .{ .pat = "a\\z\\nb", .inp = "a\nb", .want = false },
        .{ .pat = "a\\n\\Ab", .inp = "a\nb", .want = false },
        .{ .pat = "[\\s\\S]*(^abc$)[\\s\\S]*", .inp = "x\nabc\ny", .want = true },
        .{ .pat = "[\\s\\S]*(^abc$)[\\s\\S]*", .inp = "xabc", .want = false },
        .{ .pat = "$^", .inp = "", .want = true },
        .{ .pat = "$^", .inp = "a", .want = false },
        .{ .pat = "^abc$", .inp = "abc", .want = true },
        .{ .pat = "^abc$", .inp = "abcd", .want = false },
        .{ .pat = "^$", .inp = "", .want = true },
        .{ .pat = "^$", .inp = "a", .want = false },
        .{ .pat = "a^b", .inp = "ab", .want = false },
        .{ .pat = "a$b", .inp = "ab", .want = false },
        .{ .pat = "\\Aabc\\z", .inp = "abc", .want = true },
        .{ .pat = "\\Aabc\\z", .inp = "abc\n", .want = false },
    };
    for (cases) |c| {
        const m = try matchTest(c.pat, c.inp);
        const s = try streamMatchTest(c.pat, c.inp);
        try testing.expectEqual(c.want, m);
        try testing.expectEqual(m, s);
    }
}

test "word boundary assertions \\b and \\B (M-03)" {
    try testing.expect(try searchTest("\\bfoo\\b", "bar foo baz"));
    try testing.expect(try searchTest("\\bfoo\\b", "foo"));
    try testing.expect(try searchTest("\\bfoo\\b", "(foo)"));
    try testing.expect(!try searchTest("\\bfoo\\b", "foobar"));
    try testing.expect(!try searchTest("\\bfoo\\b", "barfoo"));
    try testing.expect(!try searchTest("\\bfoo\\b", "foo_bar"));
    // Regression: \b must never silently match literal 'b'.
    try testing.expect(!try matchTest("\\bfoo\\b", "bfoob"));
    try testing.expect(!try searchTest("\\bfoo\\b", "bfoob"));

    try testing.expect(try searchTest("\\Bfoo\\B", "xfooy"));
    try testing.expect(!try searchTest("\\Bfoo\\B", "foo"));
    try testing.expect(!try searchTest("\\Bfoo\\B", " foo "));
    // Regression: \B must never silently match literal 'B' (full-match on "BfooB" must be false).
    try testing.expect(!try matchTest("\\Bfoo\\B", "BfooB"));
    try testing.expect(!try searchTest("\\Bfoo\\B", "B foo B"));

    try testing.expect(!try matchTest("\\b", ""));
    try testing.expect(try matchTest("\\B", ""));
    try testing.expect(try matchTest("\\babc\\b", "abc"));
    try testing.expect(!try matchTest("\\babc\\B", "abc"));
}

test "hex \\xHH and unicode \\uXXXX escapes work outside and inside char classes (M-03)" {
    try testing.expect(try matchTest("\\x41\\x42", "AB"));
    try testing.expect(!try matchTest("\\x41", "x41"));
    try testing.expect(try matchTest("\\x0a", "\n"));
    try testing.expect(try matchTest("\\xff", "\xff"));
    try testing.expect(try matchTest("[\\x41-\\x5a]+", "HELLO"));
    try testing.expect(!try matchTest("[\\x41-\\x5a]+", "hello"));
    try testing.expect(try matchTest("\\0", "\x00"));
    try testing.expect(try matchTest("\\f\\v", "\x0c\x0b"));

    // \uXXXX ASCII and multi-byte UTF-8
    try testing.expect(try matchTest("\\u0041", "A"));
    try testing.expect(!try matchTest("\\u0041", "u0041"));
    try testing.expect(try matchTest("\\u00e9", "\xc3\xa9"));
    try testing.expect(try matchTest("\\u00e9+", "\xc3\xa9\xc3\xa9"));
    try testing.expect(!try matchTest("\\u00e9+", "\xc3\xa9\xa9"));
    try testing.expect(try matchTest("\\u00e9{2}", "\xc3\xa9\xc3\xa9"));
    try testing.expect(try matchTest("\\u4e2d", "\xe4\xb8\xad"));
    // UTF-16 surrogate pair and ES6 braced code point escape
    try testing.expect(try matchTest("\\uD83D\\uDE00", "\xf0\x9f\x98\x80"));
    try testing.expect(try matchTest("\\u{1F600}", "\xf0\x9f\x98\x80"));
    try testing.expect(try matchTest("[\\u0041-\\u005a]+", "XYZ"));

    // Malformed \x and \u escapes fail explicitly.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{
        "\\x",
        "\\x4",
        "\\xGG",
        "[\\x4]",
        "\\u",
        "\\u004",
        "\\uZZZZ",
        "[\\u004]",
        "\\uD800",
        "\\uDC00",
        "\\uD800\\u0041",
        "\\u{}",
        "\\u{110000}",
        "\\u{D800}",
        "\\u{123",
    }) |bad| {
        try testing.expectError(error.InvalidPattern, compile(a, bad));
    }
    // Multi-byte \u inside single-byte character class is explicitly unsupported.
    try testing.expectError(error.UnsupportedConstruct, compile(a, "[\\u00e9]"));
}

test "backreferences and unsupported escapes return explicit compile errors instead of matching literals (M-03)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Numeric backreferences \1..\9 outside and inside character classes
    for ([_][]const u8{
        "(a)\\1",
        "\\1",
        "\\2",
        "\\9",
        "[\\1]",
        "[\\9]",
        "\\01",
        "[\\07]",
    }) |pat| {
        try testing.expectError(error.UnsupportedConstruct, compile(a, pat));
    }

    // Assertions inside character classes and other unsupported letter escapes
    for ([_][]const u8{
        "[\\b]",
        "[\\B]",
        "[\\A]",
        "[\\z]",
        "\\Z",
        "\\G",
        "\\p{L}",
        "\\P{N}",
        "\\k<name>",
        "\\cA",
        "(?=foo)",
        "(?!foo)",
    }) |pat| {
        try testing.expectError(error.UnsupportedConstruct, compile(a, pat));
    }

    // Standard escaped punctuation still matches literally.
    try testing.expect(try matchTest("\\/\\\"\\-\\[\\]\\^\\$", "/\"-[]^$"));
    try testing.expect(try matchTest("[\\-\\]\\/]+", "-]/"));
}

test "groups" {
    try testing.expect(try matchTest("(ab)+", "ababab"));
    try testing.expect(!try matchTest("(ab)+", "aba"));
    try testing.expect(try matchTest("(?:cat|dog)s?", "cats"));
}

test "dot doesn't match newline" {
    try testing.expect(try matchTest("a.b", "axb"));
    try testing.expect(!try matchTest("a.b", "a\nb"));
}

test "escape sequences" {
    try testing.expect(try matchTest("\\.", "."));
    try testing.expect(!try matchTest("\\.", "x"));
    try testing.expect(try matchTest("\\\\", "\\"));
}

test "counted quantifier exact" {
    try testing.expect(try matchTest("a{3}", "aaa"));
    try testing.expect(!try matchTest("a{3}", "aa"));
    try testing.expect(!try matchTest("a{3}", "aaaa"));
}

test "counted quantifier range" {
    try testing.expect(!try matchTest("a{2,4}", "a"));
    try testing.expect(try matchTest("a{2,4}", "aa"));
    try testing.expect(try matchTest("a{2,4}", "aaa"));
    try testing.expect(try matchTest("a{2,4}", "aaaa"));
    try testing.expect(!try matchTest("a{2,4}", "aaaaa"));
}

test "counted quantifier unbounded" {
    try testing.expect(try matchTest("a{2,}", "aa"));
    try testing.expect(try matchTest("a{2,}", "aaaaaaaa"));
    try testing.expect(!try matchTest("a{2,}", "a"));
}

test "common json schema patterns" {
    // Date-like
    try testing.expect(try matchTest("\\d{4}-\\d{2}-\\d{2}", "2025-04-24"));
    try testing.expect(!try matchTest("\\d{4}-\\d{2}-\\d{2}", "25-04-24"));
    // Email-ish
    try testing.expect(try matchTest("[a-z]+@[a-z]+\\.[a-z]+", "user@example.com"));
}

test "step-by-step matching tracks dead state" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const nfa = try compile(a, "abc");

    var ss = try nfa.startStates(a);
    defer ss.deinit(a);
    try testing.expect(!ss.isEmpty());
    try testing.expect(!nfa.isAccepting(&ss));

    var s2 = try nfa.step(&ss, 'a', a);
    defer s2.deinit(a);
    try testing.expect(!s2.isEmpty());
    try testing.expect(!nfa.isAccepting(&s2));

    var s3 = try nfa.step(&s2, 'x', a);
    defer s3.deinit(a);
    try testing.expect(s3.isEmpty()); // dead
}

test "repeat counts and NFA size are capped" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try testing.expectError(error.InvalidPattern, compile(a, "a{1001}"));
    try testing.expectError(error.InvalidPattern, compile(a, "a{1,1001}"));
    try testing.expectError(error.InvalidPattern, compile(a, "a{4000000}"));
    try testing.expectError(error.InvalidPattern, compile(a, "(((a{100}){100}){100})"));
    _ = try compile(a, "a{1000}");
}

test "deeply nested regex groups fail cleanly instead of overflowing stack (M-05)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 25,000 nested `(` previously caused SIGBUS / stack overflow on a 16 MiB stack.
    const payload = try testing.allocator.alloc(u8, 25_000);
    defer testing.allocator.free(payload);
    @memset(payload, '(');
    try testing.expectError(error.RegexTooDeep, compile(a, payload));

    // Exact max_parse_depth balanced groups compile; max_parse_depth + 1 is refused.
    var ok_buf: [2 * max_parse_depth + 1]u8 = undefined;
    @memset(ok_buf[0..max_parse_depth], '(');
    ok_buf[max_parse_depth] = 'a';
    @memset(ok_buf[max_parse_depth + 1 ..], ')');
    const nfa = try compile(a, &ok_buf);
    try testing.expect(try match(a, nfa, "a"));

    var too_deep: [2 * (max_parse_depth + 1) + 1]u8 = undefined;
    @memset(too_deep[0 .. max_parse_depth + 1], '(');
    too_deep[max_parse_depth + 1] = 'a';
    @memset(too_deep[max_parse_depth + 2 ..], ')');
    try testing.expectError(error.RegexTooDeep, compile(a, &too_deep));
}

test "matching a 1 MiB input uses constant O(states) memory without per-byte arena bloat (M-04)" {
    var compile_arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer compile_arena.deinit();
    const nfa = try compile(compile_arena.allocator(), "[a-z]+a{50}");

    const input = try testing.allocator.alloc(u8, 256 * 1024);
    defer testing.allocator.free(input);
    @memset(input, 'a');

    // A 4 KiB fixed-buffer arena is plenty for O(states) ping-pong buffers,
    // whereas per-byte StateSet allocations would require tens of MiB.
    var buf: [4 * 1024]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    var match_arena = std.heap.ArenaAllocator.init(fba.allocator());
    defer match_arena.deinit();
    try testing.expect(try match(match_arena.allocator(), nfa, input));
    try testing.expect(fba.end_index < 2 * 1024);

    // Also exercise heap worklist (> 512 states) with long epsilon chain (`a{0,1000}` -> 4001 states).
    const big_nfa = try compile(compile_arena.allocator(), "a{0,1000}");
    try testing.expect(big_nfa.stateCount() > 512);
    var big_buf: [32 * 1024]u8 = undefined;
    var big_fba = std.heap.FixedBufferAllocator.init(&big_buf);
    var big_arena = std.heap.ArenaAllocator.init(big_fba.allocator());
    defer big_arena.deinit();
    try testing.expect(try match(big_arena.allocator(), big_nfa, "aaaaaaaaaa"));
    try testing.expect(!try match(big_arena.allocator(), big_nfa, input[0..2048]));
}

test "single pattern state count and caller state limits are enforced (M-88)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 3 * a{1000} needs 6000 states, exceeding the tightened per-pattern cap (4096).
    try testing.expectError(error.InvalidPattern, compile(a, "a{1000}a{1000}a{1000}"));
    try testing.expectError(error.InvalidPattern, compileWithStateLimit(a, "a{100}", 100));
    const ok = try compileWithStateLimit(a, "a{10}", 64);
    try testing.expect(ok.stateCount() <= 64);
}

test "literal multi-byte UTF-8 atoms quantify as whole codepoints and [...] rejects non-ASCII" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // 2-byte UTF-8 atom with '+': must repeat the entire sequence (0xC3 0xA9), not just 0xA9.
    const nfa = try compile(a, "^[A-Z]\xc3\xa9+$");
    try testing.expect(try match(a, nfa, "A\xc3\xa9"));
    try testing.expect(try match(a, nfa, "A\xc3\xa9\xc3\xa9"));
    try testing.expect(!try match(a, nfa, "A\xc3\xa9\xa9"));

    // 3-byte UTF-8 atom with counted quantifier (exercises cloneAtom on multi-byte span).
    const jp = try compile(a, "^あ{2,3}$");
    try testing.expect(!try match(a, jp, "あ"));
    try testing.expect(try match(a, jp, "ああ"));
    try testing.expect(try match(a, jp, "あああ"));
    try testing.expect(!try match(a, jp, "ああああ"));

    // Invalid UTF-8 sequences in pattern must be rejected.
    try testing.expectError(error.InvalidPattern, compile(a, "\xc3"));
    try testing.expectError(error.InvalidPattern, compile(a, "\x80"));
    try testing.expectError(error.InvalidPattern, compile(a, "\xc3\x28"));

    // Literal non-ASCII inside [...] must return UnsupportedConstruct, matching [\u00e9].
    try testing.expectError(error.UnsupportedConstruct, compile(a, "[\\u00e9]"));
    try testing.expectError(error.UnsupportedConstruct, compile(a, "[\xc3\xa9]"));
}

test "possessive quantifiers return UnsupportedConstruct instead of degrading to greedy" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try testing.expectError(error.UnsupportedConstruct, compile(a, "a*+a"));
    try testing.expectError(error.UnsupportedConstruct, compile(a, "a++"));
    try testing.expectError(error.UnsupportedConstruct, compile(a, "a?+"));
    try testing.expectError(error.UnsupportedConstruct, compile(a, "a{1,2}+"));

    // Lazy quantifiers remain accepted.
    const lazy = try compile(a, "a*?b+?c??d{1,2}?");
    try testing.expect(try match(a, lazy, "abbd"));
}

/// The flat-layout contract every compiled NFA holds: `edge_start` is a monotone
/// run-length partition of `edges` (state `s` owns `edges[edge_start[s]..edge_start[s + 1]]`,
/// the final offset being `edges.len`), `accept` carries exactly one flag per state, and
/// every edge names a real state and class.
fn expectFlatLayout(nfa: *const Nfa) !void {
    const count = nfa.stateCount();
    const count_idx: StateIndex = @intCast(count);
    const class_count: StateIndex = @intCast(nfa.classes.len);
    try testing.expect(count > 0);
    try testing.expectEqual(count + 1, nfa.edge_start.len);
    try testing.expectEqual(count, nfa.accept.len);
    try testing.expect(nfa.start < count_idx);

    var prev: StateIndex = 0;
    var accept_count: usize = 0;
    for (0..count) |s| {
        const lo = nfa.edge_start[s];
        const hi = nfa.edge_start[s + 1];
        try testing.expectEqual(prev, lo);
        try testing.expect(hi >= lo);
        prev = hi;
        if (nfa.accept[s]) accept_count += 1;
    }
    try testing.expectEqual(@as(usize, 1), accept_count);
    try testing.expect(nfa.accept_state < count_idx);
    try testing.expect(nfa.accept[nfa.accept_state]);
    // The runs tile the single edge array exactly: no edge lives outside a state's run.
    try testing.expectEqual(@as(usize, prev), nfa.edges.len);
    try testing.expectEqual(@as(usize, 4), @sizeOf(Edge));
    for (nfa.edges) |edge| {
        try testing.expect(edge.target < count_idx);
        if (edge.kind == .class) try testing.expect(edge.classIdx() < class_count);
    }
}

test "flattened NFA holds flat CSR invariants across constructs and zero-edge states" {
    const patterns = [_][]const u8{
        "",
        "a",
        "cat|dog|bird",
        "(ab|cd)+ef",
        "(?:a|b)*c",
        "a{2,4}b?c*",
        "[a-z0-9_]+@[a-z0-9.-]+\\.(com|org)",
        "^\\w+\\s+\\w+$",
        "\\bfoo\\b",
        "[^\\d]+",
        "a\\Bb",
        "^$",
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var zero_edge_states: usize = 0;
    for (patterns) |pat| {
        const nfa = try compile(a, pat);
        try expectFlatLayout(nfa);
        for (0..nfa.stateCount()) |s| {
            if (nfa.edge_start[s] == nfa.edge_start[s + 1]) zero_edge_states += 1;
        }
    }
    // Thompson construction always ends on an accepting state that owns no edges.
    try testing.expect(zero_edge_states >= patterns.len);

    // The empty pattern is one accepting state, one offset pair, and no edges or classes.
    const empty = try compile(a, "");
    try testing.expectEqual(@as(usize, 1), empty.stateCount());
    try testing.expectEqual(@as(usize, 0), empty.edges.len);
    try testing.expectEqual(@as(usize, 0), empty.classes.len);
    try testing.expect(empty.accept[0]);
    try testing.expect(try match(a, empty, ""));
    try testing.expect(!try match(a, empty, "a"));
    try testing.expect(try search(a, empty, ""));
    try testing.expect(try search(a, empty, "a"));
    try testing.expect(try streamMatch(empty, ""));
    try testing.expect(!try streamMatch(empty, "a"));

    // A caller state limit still caps the flattened build.
    try testing.expectError(error.InvalidPattern, compileWithStateLimit(a, "", 0));
    try testing.expectError(error.InvalidPattern, compileWithStateLimit(a, "a|b", 5));
    const limited = try compileWithStateLimit(a, "a|b", 6);
    try expectFlatLayout(limited);
    try testing.expectEqual(@as(usize, 6), limited.stateCount());
    try testing.expect(try match(a, limited, "b"));
    try testing.expect(!try match(a, limited, "c"));
}

test "flattened NFA keeps match, streaming, and search results exact (characterization)" {
    const Case = struct { pat: []const u8, inp: []const u8, want: bool };
    const cases = [_]Case{
        .{ .pat = "cat|dog|bird", .inp = "dog", .want = true },
        .{ .pat = "cat|dog|bird", .inp = "dogg", .want = false },
        .{ .pat = "(ab|cd)+ef", .inp = "abcdcdef", .want = true },
        .{ .pat = "(ab|cd)+ef", .inp = "abce", .want = false },
        .{ .pat = "(?:a|b)*c", .inp = "ababc", .want = true },
        .{ .pat = "(?:a|b)*c", .inp = "ab", .want = false },
        .{ .pat = "a{0,2}b", .inp = "b", .want = true },
        .{ .pat = "a{0,2}b", .inp = "aab", .want = true },
        .{ .pat = "a{0,2}b", .inp = "bb", .want = false },
        .{ .pat = "a{2,4}", .inp = "aaaaa", .want = false },
        .{ .pat = "[a-z]+@[a-z]+\\.(com|org)", .inp = "x@example.com", .want = true },
        .{ .pat = "[a-z]+@[a-z]+\\.(com|org)", .inp = "x@example.net", .want = false },
        .{ .pat = "[^0-9]+", .inp = "a_c", .want = true },
        .{ .pat = "[^0-9]+", .inp = "a1c", .want = false },
        .{ .pat = "\\w{3,}", .inp = "abc", .want = true },
        .{ .pat = "^\\w+$", .inp = "abc", .want = true },
        .{ .pat = "^\\w+$", .inp = "a c", .want = false },
        .{ .pat = "\\A\\w+\\z", .inp = "abc\n", .want = false },
        .{ .pat = "\\bfoo\\b", .inp = "foo", .want = true },
        .{ .pat = "\\bfoo\\b", .inp = "foobar", .want = false },
        .{ .pat = "a\\Bb", .inp = "ab", .want = true },
        .{ .pat = "^$", .inp = "", .want = true },
    };
    for (cases) |c| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const nfa = try compile(a, c.pat);
        try expectFlatLayout(nfa);
        const matched = try match(a, nfa, c.inp);
        try testing.expectEqual(c.want, matched);
        // `stepInto` walks the same flat runs; streaming must agree with `match` exactly.
        try testing.expectEqual(matched, try streamMatch(nfa, c.inp));
    }

    // `search` reaches the same runs through `addClosureAt` and `stepAtInto`.
    const search_cases = [_]Case{
        .{ .pat = "^foo", .inp = "bar\nfoo", .want = true },
        .{ .pat = "bar\\z", .inp = "foo\nbar", .want = true },
        .{ .pat = "bar\\z", .inp = "bar\nfoo", .want = false },
        .{ .pat = "\\bfoo\\b", .inp = "a foo b", .want = true },
        .{ .pat = "\\bfoo\\b", .inp = "a foob", .want = false },
        .{ .pat = "(ab|cd)+ef", .inp = "xxabcdcdefyy", .want = true },
        .{ .pat = "[a-z]+@[a-z]+\\.(com|org)", .inp = "mail x@example.com now", .want = true },
        .{ .pat = "a{2,4}", .inp = "zaayq", .want = true },
        .{ .pat = "a{2,4}", .inp = "zayq", .want = false },
    };
    for (search_cases) |c| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const nfa = try compile(a, c.pat);
        try expectFlatLayout(nfa);
        try testing.expectEqual(c.want, try search(a, nfa, c.inp));
    }
}

/// Unfiltered reference `search` (original byte-by-byte Thompson NFA simulation).
fn searchUnfilteredRef(arena: std.mem.Allocator, nfa: *const Nfa, input: []const u8) Error!bool {
    var cur: StateSet = try .initEmpty(arena, nfa.stateCount());
    defer cur.deinit(arena);
    var next: StateSet = try .initEmpty(arena, nfa.stateCount());
    defer next.deinit(arena);

    var stack_wl: [512]StateIndex = undefined;
    const heap_wl: ?[]StateIndex = if (nfa.stateCount() > stack_wl.len)
        try arena.alloc(StateIndex, nfa.stateCount())
    else
        null;
    defer if (heap_wl) |wl| arena.free(wl);
    const wl: []StateIndex = heap_wl orelse stack_wl[0..nfa.stateCount()];

    var i: usize = 0;
    while (true) {
        const prev_byte: ?u8 = if (i > 0) input[i - 1] else null;
        const next_byte: ?u8 = if (i < input.len) input[i] else null;
        addClosureAt(nfa, &cur, wl, nfa.start, prev_byte, next_byte);
        if (nfa.hasAccept(&cur)) return true;
        if (i == input.len) return false;
        const after_byte: ?u8 = if (i + 1 < input.len) input[i + 1] else null;
        nfa.stepAtInto(&cur, input[i], after_byte, &next, wl);
        std.mem.swap(StateSet, &cur, &next);
        i += 1;
    }
}

test "search: SIMD start-byte, range, and literal-prefix prefilter exact parity across all lanes and anchor cases" {
    const patterns = [_]struct { pat: []const u8, kind: std.meta.Tag(SearchPrefilter) }{
        .{ .pat = "fn [a-z_]+\\(", .kind = .literal },
        .{ .pat = "err(or)?", .kind = .literal },
        .{ .pat = "^fn\\s+main", .kind = .literal },
        .{ .pat = "\\Ahello\\b", .kind = .literal },
        .{ .pat = "end\\z", .kind = .literal },
        .{ .pat = "abac", .kind = .literal },
        .{ .pat = "(aa)+b", .kind = .literal },
        .{ .pat = "TODO|FIXME", .kind = .bytes },
        .{ .pat = "cat|dog|bat|rat", .kind = .bytes },
        .{ .pat = "a+b", .kind = .bytes },
        .{ .pat = "a*b", .kind = .bytes },
        .{ .pat = "[xyz]", .kind = .bytes },
        .{ .pat = "[0-9]{4}-[0-9]{2}", .kind = .range },
        .{ .pat = "[A-Z]+:", .kind = .range },
        .{ .pat = "a*", .kind = .none },
        .{ .pat = "^$", .kind = .none },
        .{ .pat = "foo|", .kind = .none },
        .{ .pat = "[^a]", .kind = .none },
    };

    const inputs = [_][]const u8{
        "",
        "a",
        "b",
        "hello",
        "say hello",
        "hello_world",
        "fn main()",
        "x\nfn main()",
        "buffer_slice ffffffffffffffff fn foo(",
        "ababac",
        "aaab",
        "end\n",
        "foo\nend",
        "0123456789abcdef_TODO_tail",
        "0123456789abcdef_FIXME",
        "no match anywhere in this 64-byte line of normal lowercase text.",
        "date is 2026-12 here",
        "HEADER: value",
        "rat",
        "dog",
        "x",
    };

    for (patterns) |p| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const nfa = try compile(a, p.pat);
        try testing.expectEqual(p.kind, std.meta.activeTag(nfa.prefilter));

        for (inputs) |inp| {
            const want = try searchUnfilteredRef(a, nfa, inp);
            const got = try search(a, nfa, inp);
            try testing.expectEqual(want, got);
        }

        // Sweep match placement across all 16 SIMD lane offsets and buffer tail.
        var buf: [64]u8 = undefined;
        const needles = [_][]const u8{ "fn foo(", "TODO", "FIXME", "2026-12", "AB:", "abac", "end" };
        for (needles) |needle| {
            for ([_]usize{ 0, 1, 7, 14, 15, 16, 17, 31, 32, 48, buf.len - needle.len }) |off| {
                @memset(&buf, '.');
                @memcpy(buf[off .. off + needle.len], needle);
                const want = try searchUnfilteredRef(a, nfa, &buf);
                const got = try search(a, nfa, &buf);
                try testing.expectEqual(want, got);
            }
        }
    }
}
