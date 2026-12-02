//! Minimal regex engine for JSON Schema `pattern` constraints.
//!
//! Supports the subset most commonly seen in JSON Schemas:
//!   * literal characters (escaped with `\` for metachars)
//!   * `.` — any byte except newline
//!   * `[abc]` `[^abc]` `[a-z]` — character classes (with negation, ranges, escapes)
//!   * `\d` `\D` `\w` `\W` `\s` `\S` — built-in classes
//!   * `\n` `\t` `\r` `\\` `\/` `\"` — escape sequences
//!   * `*` `+` `?` `{n}` `{n,m}` — quantifiers (greedy; greedy/lazy doesn't matter for matching membership)
//!   * `|` — alternation
//!   * `(...)` — non-capturing groups (we never capture)
//!   * `^` `$` — anchors (we always full-match the whole string, so these are no-ops)
//!
//! NOT supported (errors out): backreferences, lookaround, named groups, Unicode property classes.
//!
//! The compiled form is a Thompson NFA. Matching is performed via simultaneous-states
//! simulation (no backtracking) so `step()` is O(states × bytes) per byte.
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

const Transition = union(enum) {
    /// Matches a specific byte.
    byte: u8,
    /// Index into `Nfa.classes`; matches any byte where bitset[byte/8] & (1 << byte%8) != 0.
    class: u32,
    /// Matches without consuming input (epsilon).
    epsilon,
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

const State = struct {
    /// Outgoing transitions. Index 0 is "primary"; additional indices are alternatives.
    out: []Edge,
    /// True if this state is an accepting state.
    accept: bool,
};

const Edge = struct {
    transition: Transition,
    /// Target state index.
    target: StateIndex,
};

pub const Nfa = struct {
    states: []State,
    classes: []ByteClass,
    start: StateIndex,

    /// Populate `out` with the initial epsilon-closed state set using caller-provided `worklist`
    /// (`worklist.len >= self.states.len`). Zero allocations.
    pub fn startStatesInto(self: *const Nfa, out: *StateSet, worklist: []StateIndex) void {
        out.clear();
        addClosureWorklist(self, out, worklist, self.start);
    }

    /// Initial state set (after applying epsilon-closure).
    pub fn startStates(self: *const Nfa, arena: std.mem.Allocator) Error!StateSet {
        var ss: StateSet = try .initEmpty(arena, self.states.len);
        errdefer ss.deinit(arena);
        var stack_wl: [512]StateIndex = undefined;
        const heap_wl: ?[]StateIndex = if (self.states.len > stack_wl.len)
            try arena.alloc(StateIndex, self.states.len)
        else
            null;
        defer if (heap_wl) |wl| arena.free(wl);
        const wl: []StateIndex = heap_wl orelse stack_wl[0..self.states.len];
        self.startStatesInto(&ss, wl);
        return ss;
    }

    pub fn isAccepting(self: *const Nfa, states: *const StateSet) bool {
        var it = states.iterator();
        while (it.next()) |s| {
            if (self.states[s].accept) return true;
        }
        return false;
    }

    /// Step `current` by one input byte into pre-allocated `next` using caller-provided
    /// `worklist` (`worklist.len >= self.states.len`). Zero allocations.
    pub fn stepInto(
        self: *const Nfa,
        current: *const StateSet,
        byte: u8,
        next: *StateSet,
        worklist: []StateIndex,
    ) void {
        next.clear();
        var it = current.iterator();
        while (it.next()) |s_idx| {
            for (self.states[s_idx].out) |edge| {
                const matched = switch (edge.transition) {
                    .byte => |b| b == byte,
                    .class => |cls_idx| self.classes[cls_idx].contains(byte),
                    .epsilon => false,
                };
                if (matched) addClosureWorklist(self, next, worklist, edge.target);
            }
        }
    }

    /// Step the state set by one input byte. Returns a new (allocated) state set.
    /// Caller frees with `set.deinit(arena)`.
    pub fn step(self: *const Nfa, current: *const StateSet, byte: u8, arena: std.mem.Allocator) Error!StateSet {
        var next: StateSet = try .initEmpty(arena, self.states.len);
        errdefer next.deinit(arena);
        var stack_wl: [512]StateIndex = undefined;
        const heap_wl: ?[]StateIndex = if (self.states.len > stack_wl.len)
            try arena.alloc(StateIndex, self.states.len)
        else
            null;
        defer if (heap_wl) |wl| arena.free(wl);
        const wl: []StateIndex = heap_wl orelse stack_wl[0..self.states.len];
        self.stepInto(current, byte, &next, wl);
        return next;
    }
};

/// Iterative epsilon-closure using a bounded caller-supplied worklist (no recursion, no allocation).
/// Every state index transitions from unset to set at most once, so `worklist.len >= nfa.states.len`
/// can never overflow.
fn addClosureWorklist(nfa: *const Nfa, set: *StateSet, worklist: []StateIndex, start: StateIndex) void {
    if (set.contains(start)) return;
    set.bits.set(start);
    var sp: usize = 0;
    worklist[sp] = start;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const state = worklist[sp];
        for (nfa.states[state].out) |edge| {
            if (edge.transition == .epsilon and !set.contains(edge.target)) {
                set.bits.set(edge.target);
                worklist[sp] = edge.target;
                sp += 1;
            }
        }
    }
}

/// A set of NFA states. Backed by a dynamic bit set.
pub const StateSet = struct {
    bits: std.DynamicBitSetUnmanaged,

    pub fn initEmpty(arena: std.mem.Allocator, capacity: usize) Error!StateSet {
        return .{ .bits = try .initEmpty(arena, capacity) };
    }

    pub fn deinit(self: *StateSet, arena: std.mem.Allocator) void {
        self.bits.deinit(arena);
    }

    pub fn clear(self: *StateSet) void {
        self.bits.unsetAll();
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

// ── Compiler ──────────────────────────────────────────────────────────────────

const Frag = struct {
    start: StateIndex,
    accept: StateIndex,
};

const Builder = struct {
    arena: std.mem.Allocator,
    states: std.ArrayListUnmanaged(State) = .empty,
    classes: std.ArrayListUnmanaged(ByteClass) = .empty,
    state_limit: usize = max_states,

    fn newState(self: *Builder) Error!StateIndex {
        if (self.states.items.len >= self.state_limit) return error.InvalidPattern;
        try self.states.append(self.arena, .{ .out = &.{}, .accept = false });
        return @intCast(self.states.items.len - 1);
    }

    fn addEdge(self: *Builder, from: StateIndex, t: Transition, to: StateIndex) Error!void {
        const old = self.states.items[from].out;
        var new = try self.arena.alloc(Edge, old.len + 1);
        @memcpy(new[0..old.len], old);
        new[old.len] = .{ .transition = t, .target = to };
        self.states.items[from].out = new;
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
                    self.consumeLazyOrPossessive();
                    return try self.b.star(atom);
                },
                '+' => {
                    _ = self.next();
                    self.consumeLazyOrPossessive();
                    return try self.b.plus(atom);
                },
                '?' => {
                    _ = self.next();
                    self.consumeLazyOrPossessive();
                    return try self.b.opt(atom);
                },
                '{' => return try self.parseCounted(atom, atom_start, atom_end, depth),
                else => {},
            }
        }
        return atom;
    }

    fn consumeLazyOrPossessive(self: *Parser) void {
        // Greedy/lazy makes no difference for membership; just accept and ignore.
        if (self.peek()) |c| if (c == '?' or c == '+') {
            _ = self.next();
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
        self.consumeLazyOrPossessive();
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
            '^', '$' => {
                // Anchors — treat as no-op since we always full-match.
                return try self.b.empty();
            },
            '\\' => {
                return try self.b.class(try parseEscape(self));
            },
            ')', '|', '*', '+', '?', '{', '}' => return error.InvalidPattern,
            else => {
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

    fn parseClassChar(self: *Parser) Error!ClassChar {
        const c = self.next() orelse return error.InvalidPattern;
        if (c == '\\') {
            // Escape inside class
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
                else => .{ .kind = .single, .byte = esc },
            };
        }
        return .{ .kind = .single, .byte = c };
    }
};

fn parseEscape(p: *Parser) Error!ByteClass {
    const c = p.next() orelse return error.InvalidPattern;
    var cls = ByteClass.empty();
    switch (c) {
        'd', 'D', 'w', 'W', 's', 'S' => fillBuiltinClass(c, &cls),
        'n' => cls.add('\n'),
        't' => cls.add('\t'),
        'r' => cls.add('\r'),
        else => cls.add(c),
    }
    return cls;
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
    var p: Parser = .{ .src = pattern, .b = &b };
    const frag = try p.parseExpr(0);
    if (p.peek() != null) return error.InvalidPattern;
    b.states.items[frag.accept].accept = true;

    const nfa = try arena.create(Nfa);
    nfa.* = .{
        .states = try b.states.toOwnedSlice(arena),
        .classes = try b.classes.toOwnedSlice(arena),
        .start = frag.start,
    };
    return nfa;
}

/// Compile a regex pattern. Returns an NFA owned by `arena`.
pub fn compile(arena: std.mem.Allocator, pattern: []const u8) Error!*const Nfa {
    return compileWithStateLimit(arena, pattern, max_states);
}

/// Convenience: full-match a complete string against a pattern using two pre-allocated
/// ping-pong state buffers (O(states) memory, zero per-byte heap growth).
pub fn match(arena: std.mem.Allocator, nfa: *const Nfa, input: []const u8) Error!bool {
    var cur: StateSet = try .initEmpty(arena, nfa.states.len);
    defer cur.deinit(arena);
    var next: StateSet = try .initEmpty(arena, nfa.states.len);
    defer next.deinit(arena);

    var stack_wl: [512]StateIndex = undefined;
    const heap_wl: ?[]StateIndex = if (nfa.states.len > stack_wl.len)
        try arena.alloc(StateIndex, nfa.states.len)
    else
        null;
    defer if (heap_wl) |wl| arena.free(wl);
    const wl: []StateIndex = heap_wl orelse stack_wl[0..nfa.states.len];

    nfa.startStatesInto(&cur, wl);
    if (cur.isEmpty()) return false;
    for (input) |c| {
        nfa.stepInto(&cur, c, &next, wl);
        std.mem.swap(StateSet, &cur, &next);
        if (cur.isEmpty()) return false;
    }
    return nfa.isAccepting(&cur);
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

test "anchors are no-ops" {
    try testing.expect(try matchTest("^abc$", "abc"));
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

    const input = try testing.allocator.alloc(u8, 1024 * 1024);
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
    try testing.expect(big_nfa.states.len > 512);
    var big_buf: [32 * 1024]u8 = undefined;
    var big_fba = std.heap.FixedBufferAllocator.init(&big_buf);
    var big_arena = std.heap.ArenaAllocator.init(big_fba.allocator());
    defer big_arena.deinit();
    try testing.expect(try match(big_arena.allocator(), big_nfa, "aaaaaaaaaa"));
    try testing.expect(!try match(big_arena.allocator(), big_nfa, input));
}

test "single pattern state count and caller state limits are enforced (M-88)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 3 * a{1000} needs 6000 states, exceeding the tightened per-pattern cap (4096).
    try testing.expectError(error.InvalidPattern, compile(a, "a{1000}a{1000}a{1000}"));
    try testing.expectError(error.InvalidPattern, compileWithStateLimit(a, "a{100}", 100));
    const ok = try compileWithStateLimit(a, "a{10}", 64);
    try testing.expect(ok.states.len <= 64);
}
